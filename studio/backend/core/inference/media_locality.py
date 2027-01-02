# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import functools
import re
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional

# Shared so every resolve_auto_cuda_ordinal caller sees the pin.
from core.inference.diffusion_device import _PLANNED_ORDINAL, _UNPLANNED
from core.inference.gpu_arbiter import DIFFUSION, VIDEO
from core.inference.media_model_index import MediaModelPick, _hf_cache_epoch
from core.inference.media_switch_backends import backend_for
from core.inference.media_switch_errors import UNSIZED_MISSING
from loggers import get_logger
from utils.hf_cache_settings import media_hub_cache

logger = get_logger(__name__)

_REPO_ID_RE = re.compile(r"\w[\w.-]{0,99}/\w[\w.-]{0,99}")

_EXTERNAL_ENCODER_FAMILIES = frozenset({"hidream-i1"})

# Encoder repos that always ship sharded: a missing index means an interrupted download
_SHARDED_ENCODER_REPOS = frozenset({"unsloth/Meta-Llama-3.1-8B-Instruct"})

_ENCODER_METADATA_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json")

_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".msgpack", ".onnx")

_TOKENIZER_ASSETS = (
    "tokenizer.json",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "spiece.model",
    "tokenizer.model",
    "sentencepiece.bpe.model",
)


def detected_image_family(pick: MediaModelPick) -> Any:
    from core.inference.diffusion_families import detect_family_for_pick
    for needle in (pick.model_path, pick.model_id):
        if not needle:
            continue
        try:
            fam = detect_family_for_pick(needle, pick.gguf_filename, None)
        except Exception:  # noqa: BLE001 -- a probe failure must not refuse a loadable pick
            continue
        if fam is not None:
            return fam
    return None


def normalized_pick(pick: MediaModelPick) -> MediaModelPick:
    from core.inference.diffusion import split_local_checkpoint_path
    from core.inference.diffusion_local_files import resolve_local_single_file

    if pick.model_kind or pick.gguf_filename:
        return pick
    split = split_local_checkpoint_path(pick.model_path)
    if split is not None:
        return replace(pick, model_path = split[0], gguf_filename = split[1], model_kind = "single_file")
    sole = resolve_local_single_file(pick.model_path)
    if sole is None:
        return pick
    return replace(pick, gguf_filename = sole, model_kind = "single_file")


def is_edit_only(pick: MediaModelPick) -> bool:
    from core.inference.diffusion import _family_workflows

    fam = detected_image_family(normalized_pick(pick))
    if fam is None:
        return False
    return "txt2img" not in _family_workflows(fam)


def _needs_external_encoder(pick: MediaModelPick) -> bool:
    fam = detected_image_family(pick)
    return fam is not None and getattr(fam, "name", "") in _EXTERNAL_ENCODER_FAMILIES


def _cached_snapshot_file(repo_id: str, filename: str) -> Optional[str]:
    from huggingface_hub import try_to_load_from_cache

    from core.inference.diffusion import hub_cache_dir

    hit = try_to_load_from_cache(repo_id, filename, cache_dir = hub_cache_dir())
    return hit if isinstance(hit, str) else None


def encoder_repo_complete(repo_id: str) -> bool:
    import json

    from core.inference.diffusion_families import _upstream_is_cached, cache_holds_files

    if not _upstream_is_cached(repo_id):
        return False
    if not cache_holds_files(repo_id, list(_ENCODER_METADATA_FILES)):
        return False
    index = _cached_snapshot_file(repo_id, "model.safetensors.index.json")
    if index is None:
        return repo_id not in _SHARDED_ENCODER_REPOS
    with open(index, encoding = "utf-8") as handle:
        shards = sorted(set((json.load(handle).get("weight_map") or {}).values()))
    return bool(shards) and cache_holds_files(repo_id, shards)


def _missing_external_encoder(pick: MediaModelPick) -> Optional[int]:
    if not _needs_external_encoder(pick):
        return 0
    from core.inference.diffusion_hidream import HIDREAM_LLAMA_REPO

    try:
        if encoder_repo_complete(HIDREAM_LLAMA_REPO):
            return 0
    except Exception as exc:  # noqa: BLE001 -- an unreadable cache is not proof of locality
        logger.debug("media auto-switch: hidream encoder probe failed: %s", exc)
        return None
    return UNSIZED_MISSING


def hidden_ltx23_extras(owner: str, pick: MediaModelPick) -> bool:
    """A renamed LTX-2.3 checkpoint: the planner judges by name, the loader by its header."""
    if owner != VIDEO or not pick.gguf_filename:
        return False
    try:
        from core.inference.diffusion_families import resolve_local_gguf_child
        from core.inference.video import _detect_load_family
        from core.inference.video_ltx2 import LTX23_EXTRAS_REPO, is_ltx23_checkpoint
    except Exception:  # noqa: BLE001 -- no ltx support here means nothing to hide
        return False
    fam = _detect_load_family(pick.model_path, pick.gguf_filename, None) or (
        _detect_load_family(pick.model_id, pick.gguf_filename, None) if pick.model_id else None
    )
    if fam is None or getattr(fam, "name", None) != "ltx-2":
        return False
    root = Path(pick.model_path).expanduser()
    try:
        if root.exists():
            checkpoint = resolve_local_gguf_child(root, pick.gguf_filename)
        else:
            cached = _cached_snapshot_file(pick.model_path, pick.gguf_filename)
            if cached is None:
                return False
            checkpoint = Path(cached)
    except Exception:  # noqa: BLE001 -- an unreadable pick is refused by the load itself
        return False
    if not is_ltx23_checkpoint(checkpoint):
        return False
    from core.inference.diffusion_families import cache_holds_files
    from core.inference.video_ltx2 import ltx23_extras_files

    extras = ltx23_extras_files(checkpoint)
    # Check the exact extras files: the repo's other checkpoints prove nothing here.
    return bool(extras) and not cache_holds_files(LTX23_EXTRAS_REPO, list(extras))


def predicted_engine(
    pick: MediaModelPick,
    fam: Any,
    *,
    with_loras: bool = False,
    engine: Optional[str] = None,
) -> str:
    from core.inference.diffusion import resolve_model_kind
    from core.inference.diffusion_engine_router import predict_engine
    from core.inference.mac_native_route import gguf_outgrows_torch

    kind = resolve_model_kind(pick.gguf_filename, pick.model_kind)
    loras = {"with_loras": True} if with_loras else {}
    outgrows_torch = gguf_outgrows_torch(
        fam, pick.model_path, pick.gguf_filename, model_kind = kind, allow_network = False, **loras
    )
    return predict_engine(
        fam,
        model_kind = kind,
        gguf_filename = pick.gguf_filename,
        **loras,
        **({"engine": engine} if engine else {}),
        **({"outgrows_torch": True} if outgrows_torch else {}),
    )


def denoiser_missing(pick: MediaModelPick) -> bool:
    from core.inference.diffusion_families import mirror_repo
    from core.inference.media_model_index import IMAGE_TASK, resolve_local_media_model
    from hub.utils.inventory_scan import snapshot_pipeline_missing_denoiser

    if pick.gguf_filename:
        return False
    if Path(pick.model_path).is_dir():
        return snapshot_pipeline_missing_denoiser(Path(pick.model_path))
    for repo in (pick.model_path, mirror_repo(pick.model_path)):
        local = resolve_local_media_model(repo, task = IMAGE_TASK) if repo else None
        if local is not None:
            return snapshot_pipeline_missing_denoiser(Path(local.model_path))
    return False


def planners_for(
    owner: str,
    pick: MediaModelPick,
    *,
    with_loras: bool = False,
) -> list:
    if owner != DIFFUSION:
        return [backend_for(owner)]
    from core.inference.diffusion_engine_router import engine_for, native_binary_installed
    from core.inference.sd_cpp_engine import ENGINE_DIFFUSERS, ENGINE_SD_CPP

    fam = detected_image_family(pick)
    if fam is None:
        return [backend_for(owner)]
    predicted = predicted_engine(pick, fam, with_loras = with_loras)
    names = [predicted]
    if predicted == ENGINE_SD_CPP and not native_binary_installed():
        names.append(ENGINE_DIFFUSERS)
    return [engine_for(name) for name in names]


def pin_planned_gpu_ordinal(ordinal: Optional[int]) -> Any:
    return _PLANNED_ORDINAL.set(ordinal)


def planned_gpu_ordinal() -> tuple[bool, Optional[int]]:
    ordinal = _PLANNED_ORDINAL.get()
    return (False, None) if ordinal is _UNPLANNED else (True, ordinal)


def _pick_card_rule(
    owner: Optional[str],
    pick: Optional[MediaModelPick],
    settings: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    if pick is None:
        return {}
    from core.inference.diffusion_device import auto_cuda_ranking_possible, card_rule

    try:
        pick = normalized_pick(pick)
        if not auto_cuda_ranking_possible():
            return {}
        if owner == VIDEO:
            from core.inference.video import _detect_load_family
            fam = _detect_load_family(pick.model_path, pick.gguf_filename, None, pick.model_id)
        else:
            fam = detected_image_family(pick)
    except Exception:  # noqa: BLE001 -- the load itself refuses an unreadable pick
        return {}
    if settings:
        pick = SimpleNamespace(**vars(pick), **settings)
    return card_rule(pick, fam) if fam is not None else {}


def plan_gpu_ordinal(
    owner: Optional[str] = None, pick: Optional[MediaModelPick] = None
) -> Optional[int]:
    pinned, ordinal = planned_gpu_ordinal()
    if pinned:
        return ordinal
    from core.inference.diffusion_device import auto_cuda_ordinal_for_load
    from core.inference.diffusion_memory import upcoming_load_budget

    with upcoming_load_budget():
        return auto_cuda_ordinal_for_load(**_pick_card_rule(owner, pick))


def catalog_gpu_ranker(
    settings: Optional[dict[str, Any]] = None,
) -> Callable[[str, Optional[MediaModelPick]], Optional[int]]:
    """Maps (owner, pick) to the planned card; None means the current device."""
    pinned, ordinal = planned_gpu_ordinal()
    from core.inference.diffusion_device import (
        auto_cuda_ordinal_for_load,
        auto_cuda_ranking_possible,
        rocm_card_with_torch_kernels,
    )
    from core.inference.diffusion_memory import upcoming_load_budget

    if pinned or not auto_cuda_ranking_possible():
        if not pinned:
            ordinal = rocm_card_with_torch_kernels()
        return lambda _owner, _pick: ordinal
    try:
        from utils.hardware import hardware as hw

        # If CUDA order differs from nvidia-smi's, mask ids are not its rows: compare every card.
        ids = hw.get_parent_visible_gpu_ids() if hw._cuda_order_matches_smi() else None
        if hw._cuda_cards_identical(ids) is True:
            return lambda _owner, _pick: None
    except Exception:  # noqa: BLE001
        pass
    ranked: dict[tuple, Optional[int]] = {}

    def rank(owner: str, pick: Optional[MediaModelPick]) -> Optional[int]:
        rule = _pick_card_rule(owner, pick, settings)
        key = tuple(sorted(rule.items()))
        if key not in ranked:
            with upcoming_load_budget():
                ranked[key] = auto_cuda_ordinal_for_load(**rule, quiet = True)
        return ranked[key]

    return rank


def load_cards(
    owner: str,
    models: list[str],
    settings: Optional[dict[str, Any]] = None,
) -> dict:
    from core.inference.diffusion_device import physical_gpu_id_for_ordinal
    from utils.hardware import hardware as hw

    if hw.IS_ROCM or not hw._cuda_order_matches_smi():
        return {"card": None, "cards": {}}
    rank = catalog_gpu_ranker(settings)
    card = physical_gpu_id_for_ordinal(rank(owner, None) or 0)
    cards: dict[str, int] = {}
    for repo in models if card is not None else ():
        if not _REPO_ID_RE.fullmatch(repo):
            continue
        file = f"{repo.split('/')[-1]}-Q4_K_M.gguf" if repo.lower().endswith("-gguf") else None
        index = physical_gpu_id_for_ordinal(rank(owner, MediaModelPick(repo, repo, file)) or 0)
        if index is not None and index != card:
            cards[repo] = index
    return {"card": card, "cards": cards}


def _pipeline_components_present(root: Path, *, display_repo_id: Optional[str] = None) -> bool:
    import json

    from utils.paths.path_utils import is_network_or_device_path

    from .diffusion_offline_source import loads_only_by_folder

    for name in ("model_index.json", "modular_model_index.json"):
        index_file = root / name
        if not index_file.is_file():
            continue
        try:
            with open(index_file, encoding = "utf-8-sig") as handle:
                index = json.load(handle)
        except Exception as exc:  # noqa: BLE001 -- an index the loader cannot read is not complete
            logger.debug("media auto-switch: unreadable pipeline index under %s: %s", root, exc)
            return False
        if not isinstance(index, dict):
            return False
        if name == "model_index.json" and index.get("_class_name") == "LTX2Pipeline":
            from .diffusion_families import local_pipeline_components_are_complete
            from .video_families import ltx25_is_dev
            from .video_ltx25 import ltx25_local_pipeline_folders

            dev = ltx25_is_dev(display_repo_id, str(root))
            folders = ltx25_local_pipeline_folders(root, dev = dev)
            if folders is not None:
                return local_pipeline_components_are_complete(
                    root, name, fixed_component_folders = folders
                )
        if name == "model_index.json" and loads_only_by_folder(root):
            # Cosmos3's modular index names unread parts, and FP8 copies name another repo.
            from .diffusion_families import local_pipeline_components_are_complete
            return local_pipeline_components_are_complete(root, name)
        if name == "modular_model_index.json" and _is_flux3_manifest(index):
            # FLUX.3 loads only fixed folders; its upsampler is in another repo.
            from core.inference.diffusion_families import local_pipeline_components_are_complete
            from core.inference.diffusion_flux3 import FLUX3_COMPONENT_FOLDERS

            if not local_pipeline_components_are_complete(
                root, name, fixed_component_folders = FLUX3_COMPONENT_FOLDERS
            ):
                return False
            continue
        for component, entry in index.items():
            if component.startswith("_") or not isinstance(entry, (list, tuple)):
                continue
            # [null, null] marks a component this pipeline deliberately ships without.
            if len(entry) not in (2, 3) or not entry[1]:
                continue
            hosted = _hosted_source(entry[2]) if len(entry) == 3 else None
            if hosted is not None:
                if not _hosted_component_cached(*hosted):
                    return False
                continue
            # Joining a share name gives the share itself, and probing it signs in to its host.
            if is_network_or_device_path(component) or not _component_present(root / component):
                return False
    return True


def flux3_seeded_cache_repo(path: Any) -> Optional[str]:
    """Hub repo id of a FLUX.3 snapshot lacking only dense transformer and text-encoder weights, else None."""
    import json
    try:
        snapshot = Path(path)
        repo_dir = snapshot.parent.parent
        if snapshot.parent.name != "snapshots" or not repo_dir.name.startswith("models--"):
            return None
        # Only refs/main's snapshot may be rewritten; a pinned or other one would be swapped.
        if (repo_dir / "refs" / "main").read_text(encoding = "utf-8").strip() != snapshot.name:
            return None
        index = json.loads((snapshot / "modular_model_index.json").read_text(encoding = "utf-8-sig"))
        if not isinstance(index, dict) or not _is_flux3_manifest(index):
            return None
        from core.inference.diffusion_families import local_pipeline_components_are_complete
        from core.inference.diffusion_flux3 import FLUX3_COMPONENT_FOLDERS

        if not local_pipeline_components_are_complete(
            snapshot,
            "modular_model_index.json",
            excluded_components = ("transformer", "text_encoder"),
            fixed_component_folders = FLUX3_COMPONENT_FOLDERS,
        ):
            return None
        owner, _, name = repo_dir.name[len("models--") :].partition("--")
        return f"{owner}/{name}" if owner and name else None
    except (OSError, ValueError):
        return None


def _main_snapshot_repo(path: Any) -> Optional[str]:
    try:
        snapshot = Path(path)
        repo_dir = snapshot.parent.parent
        if snapshot.parent.name != "snapshots" or not repo_dir.name.startswith("models--"):
            return None
        if (repo_dir / "refs" / "main").read_text(encoding = "utf-8").strip() != snapshot.name:
            return None
    except (OSError, ValueError):
        return None
    owner, _, name = repo_dir.name[len("models--") :].partition("--")
    return f"{owner}/{name}" if owner and name else None


def snapshot_load_repo(owner: str, pick: MediaModelPick) -> Optional[str]:
    path = pick.model_path
    if owner == DIFFUSION:
        repo = flux3_seeded_cache_repo(path)
        if repo is not None:
            return repo
    if _pipeline_components_present(Path(path), display_repo_id = pick.model_id):
        return None
    return _main_snapshot_repo(path)


def seeded_family_override(local_path: Any, repo_id: str) -> Optional[str]:
    from core.inference.diffusion_families import detect_family_for_pick

    local = detect_family_for_pick(str(local_path))
    by_repo = detect_family_for_pick(repo_id)
    if local is not None and (by_repo is None or by_repo.name != local.name):
        return local.name
    return None


def _is_flux3_manifest(index: dict) -> bool:
    from core.inference.diffusion_flux3 import flux3_index_family
    return flux3_index_family(index) is not None


def _hosted_source(spec: Any) -> Optional[tuple[str, str, str, str]]:
    """A spec may pin a commit or variant; checking the default snapshot would miss it."""
    if not isinstance(spec, dict):
        return None
    source = spec.get("pretrained_model_name_or_path") or spec.get("repo")
    if not isinstance(source, str) or not source.strip():
        return None

    def _text(key: str) -> str:
        value = spec.get(key)
        return value.strip() if isinstance(value, str) else ""

    return source.strip(), _text("subfolder"), _text("revision"), _text("variant")


def _cached_snapshot_root(repo_id: str, revision: str = "") -> Optional[Path]:
    from core.inference.diffusion import hub_cache_dir

    repo_dir = Path(hub_cache_dir()) / f"models--{repo_id.replace('/', '--')}"
    snapshots = repo_dir / "snapshots"
    # A pinned revision is the only candidate; a fallback to main is how a pin gets approved.
    for candidate in [revision] if revision else ["main"]:
        pinned = snapshots / candidate
        if pinned.is_dir():
            return pinned
        try:
            ref = (repo_dir / "refs" / candidate).read_text(encoding = "utf-8").strip()
        except (OSError, UnicodeDecodeError):
            continue
        resolved = snapshots / ref if ref else None
        if resolved is not None and resolved.is_dir():
            return resolved
    if revision:
        return None
    try:
        return next((child for child in sorted(snapshots.iterdir()) if child.is_dir()), None)
    except OSError:
        return None


def _hosted_component_cached(source: str, subfolder: str, revision: str, variant: str) -> bool:
    from utils.datasets.remote_images import is_network_share, private_sources_allowed
    from utils.paths.path_utils import is_network_or_device_path

    if is_network_or_device_path(subfolder) or is_network_or_device_path(revision):
        return False
    # The index came with a downloaded repo; touching a share it names signs in to that host (NTLM).
    if is_network_share(source) and not private_sources_allowed():
        return False
    local = Path(source).expanduser()
    try:
        if local.is_dir():
            return _component_present(local / subfolder if subfolder else local, variant)
    except OSError:
        return False
    snapshot = _cached_snapshot_root(source, revision)
    if snapshot is None:
        return False
    # An interrupted sharded pull leaves a single weight file, so use the component rules
    return _component_present(snapshot / subfolder if subfolder else snapshot, variant)


def _component_present(component: Path, variant: str = "") -> bool:
    """A symlink whose blob was deleted would pass a name-only check."""
    try:
        if not component.is_dir():
            return False
        entries = list(component.iterdir())
        files = [entry for entry in entries if entry.is_file()]
    except OSError:
        return False
    if not entries:
        return False
    if not _shards_present(component):
        return False
    if variant and not any(f".{variant}." in entry.name for entry in files):
        return False
    # Checks all entries, so an index whose blob is gone refuses.
    if any(entry.name.endswith(".index.json") for entry in entries):
        return _shards_declared(component)
    if (component / "config.json").is_file():
        return any(entry.suffix.lower() in _WEIGHT_SUFFIXES for entry in files)
    if (component / "tokenizer_config.json").is_file():
        return any((component / name).is_file() for name in _TOKENIZER_ASSETS)
    return any(entry.name.endswith("config.json") for entry in files)


def _shards_declared(component: Path) -> bool:
    import json
    for index_file in component.glob("*.index.json"):
        try:
            with open(index_file, encoding = "utf-8-sig") as handle:
                if (json.load(handle) or {}).get("weight_map"):
                    return True
        except Exception:  # noqa: BLE001 -- an unreadable index declares nothing
            return False
    return False


def _shards_present(component: Path) -> bool:
    import json

    from utils.paths.path_utils import is_network_or_device_path

    for index_file in component.glob("*.index.json"):
        try:
            with open(index_file, encoding = "utf-8-sig") as handle:
                weight_map = (json.load(handle) or {}).get("weight_map") or {}
        except Exception:  # noqa: BLE001 -- an unreadable shard index is not evidence of presence
            return False
        if any(
            is_network_or_device_path(shard) or not (component / shard).is_file()
            for shard in set(weight_map.values())
        ):
            return False
    return True


def missing_download_bytes(
    owner: str,
    pick: MediaModelPick,
    hf_token: Optional[str] = None,
    transformer_quant: Optional[str] = None,
    text_encoder_quant: Optional[str] = None,
    loras: Optional[list[dict]] = None,
) -> Optional[int]:
    """None when locality is unproven; zero bytes alone is not proof of a complete cache."""
    target = normalized_pick(pick)
    family_override = None
    local_pipeline = not target.gguf_filename and Path(target.model_path).is_dir()
    if local_pipeline and not _pipeline_components_present(
        Path(target.model_path), display_repo_id = target.model_id
    ):
        repo = snapshot_load_repo(owner, target)
        if repo is None:
            return UNSIZED_MISSING
        if owner == DIFFUSION:
            family_override = seeded_family_override(target.model_path, repo)
        target = replace(target, model_path = repo)
        local_pipeline = False
    if owner == DIFFUSION:
        # Single-file HiDream plans clean, but assembly loads the encoder repo.
        external = _missing_external_encoder(target)
        if external is None or external:
            return external
        if local_pipeline:
            return 0
    try:
        ordinal = plan_gpu_ordinal(owner, pick)
        plans = [
            planner.download_plan(
                target.model_path,
                gguf_filename = target.gguf_filename,
                model_kind = target.model_kind,
                gpu_ordinal = ordinal,
                hf_token = hf_token,
                # Verdict only, not the probe: must count the same files the load will fetch
                memory_verdict = False,
                **({"family_override": family_override} if family_override else {}),
                **({"transformer_quant": transformer_quant} if transformer_quant else {}),
                **({"text_encoder_quant": text_encoder_quant} if text_encoder_quant else {}),
                **({"loras": [(lora["id"], lora["weight"]) for lora in loras]} if loras else {}),
            )
            or {}
            for planner in planners_for(owner, target, **({"with_loras": True} if loras else {}))
        ]
    except Exception as exc:  # noqa: BLE001 -- see the docstring
        logger.warning("media auto-switch: download plan for %s failed: %s", pick.model_id, exc)
        return None
    if any(plan.get("plan_failed") for plan in plans):
        return None
    if any(plan.get("incompatible_reason") for plan in plans):
        return None
    if hidden_ltx23_extras(owner, target):
        return UNSIZED_MISSING
    missing = max((max(0, int(plan.get("total_bytes") or 0)) for plan in plans), default = 0)
    # Planners coerce an unknown size to zero, so entries decide.
    if not missing and any(plan.get("entries") for plan in plans):
        return UNSIZED_MISSING
    return missing


def offline_seed_cached(
    pick: MediaModelPick,
    fam: Any,
    loras: Optional[list[dict]] = None,
) -> bool:
    from core.inference.diffusion import get_diffusion_backend, hub_cache_dir
    from core.inference.diffusion_denoiser_prequant import denoiser_prequant_cached

    repo = pick.model_path
    if Path(repo).is_dir():
        repo = snapshot_load_repo(DIFFUSION, pick)
        if repo is None:
            return False
    ordinal = plan_gpu_ordinal(DIFFUSION, pick)
    backend = get_diffusion_backend()
    scheme = backend._pipeline_planned_denoiser_scheme(
        fam,
        base = repo,
        repo_id = repo,
        kind = "pipeline",
        transformer_quant = None,
        speed_mode = None,
        gpu_ordinal = ordinal,
        loras = [(lora["id"], lora["weight"]) for lora in loras or ()],
        local_files_only = True,
    )
    with backend._rocm_native_read_scope(fam, {"gpu_ordinal": ordinal}, scheme):
        return denoiser_prequant_cached(fam, scheme, base_repo = repo, cache_dir = hub_cache_dir())


def missing_parts(owner: str, pick: MediaModelPick) -> list[str]:
    target = normalized_pick(pick)
    try:
        plans = [
            planner.download_plan(
                target.model_path,
                gguf_filename = target.gguf_filename,
                model_kind = target.model_kind,
                memory_verdict = False,
            )
            or {}
            for planner in planners_for(owner, target)
        ]
    except Exception as exc:  # noqa: BLE001 -- only words for a refusal that stands anyway
        logger.debug("media auto-switch: missing parts of %s unknown: %s", pick.model_id, exc)
        return []
    entries = [entry for plan in plans for entry in plan.get("entries") or ()]
    return sorted({part for entry in entries for part in entry.get("missing_parts") or ()})


_CACHED_BUILD_AXES = (
    ("transformer_quant", ("fp8", "int8", "mxfp8", "nvfp4", "none")),
    ("text_encoder_quant", ("int8", "fp8", "nvfp4", "none")),
)


def _shortfall(missing: Optional[int]) -> float:
    return float("inf") if missing is None or missing < 0 else float(missing)


# Last search per pick (and LoRAs): (time, HF cache epoch, planned card, auto missing bytes, overrides or None).
_SEARCHES: dict[tuple, tuple[float, Any, Any, int, Optional[dict]]] = {}
_SEARCH_TTL_S = 300.0


def _reads_the_picks_folder(answer: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(answer)
    def wrapper(owner: str, pick: MediaModelPick, *args: Any, **kwargs: Any) -> Any:
        with media_hub_cache(getattr(pick, "reads_from", None)):
            return answer(owner, pick, *args, **kwargs)

    return wrapper


@_reads_the_picks_folder
def cached_build(
    owner: str,
    pick: MediaModelPick,
    hf_token: Optional[str] = None,
    *,
    reuse_miss: bool = False,
    loras: Optional[list[dict]] = None,
) -> tuple[Optional[int], dict]:
    """(missing bytes, overrides): auto build, else a downloaded one. reuse_miss: don't repeat a failed search."""
    fixed = {**({"hf_token": hf_token} if hf_token else {}), **({"loras": loras} if loras else {})}
    missing = missing_download_bytes(owner, pick, **fixed)
    # None: the planner did not answer, and each candidate would wait on it again.
    if not missing or normalized_pick(pick).gguf_filename:
        return missing, {}

    now = time.monotonic()
    state = (_hf_cache_epoch(), _PLANNED_ORDINAL.get(), missing)
    key = (owner, pick, *((lora["id"], lora["weight"]) for lora in loras or ()))
    last = _SEARCHES.get(key)
    if last is not None:
        found = last[-1]
        if found is not None:
            if missing_download_bytes(owner, pick, **found, **fixed) == 0:
                return 0, dict(found)
        elif reuse_miss and last[1:4] == state and now - last[0] < _SEARCH_TTL_S:
            return missing, {}
    found = _search_cached_build(owner, pick, missing, fixed)
    _SEARCHES[key] = (now, *state, found)
    return (missing, {}) if found is None else (0, dict(found))


def _search_cached_build(
    owner: str, pick: MediaModelPick, missing: int, fixed: dict
) -> Optional[dict]:
    (dit_axis, dit_values), (te_axis, te_values) = _CACHED_BUILD_AXES
    closer = []
    for value in dit_values:
        trial = {dit_axis: value}
        got = missing_download_bytes(owner, pick, **trial, **fixed)
        if got == 0:
            return trial
        if _shortfall(got) < _shortfall(missing):
            closer.append((_shortfall(got), trial))
    # A DiT pick can shrink the shortfall by luck, so try the encoder axis on more than one.
    for base in [trial for _gap, trial in sorted(closer, key = lambda c: c[0])[:2]] + [{}]:
        for value in te_values:
            trial = {**base, te_axis: value}
            if missing_download_bytes(owner, pick, **trial, **fixed) == 0:
                return trial
    return None


__all__ = [
    "cached_build",
    "denoiser_missing",
    "detected_image_family",
    "encoder_repo_complete",
    "hidden_ltx23_extras",
    "is_edit_only",
    "flux3_seeded_cache_repo",
    "seeded_family_override",
    "snapshot_load_repo",
    "missing_download_bytes",
    "missing_parts",
    "offline_seed_cached",
    "normalized_pick",
    "pin_planned_gpu_ordinal",
    "plan_gpu_ordinal",
    "planned_gpu_ordinal",
    "planners_for",
    "predicted_engine",
    "catalog_gpu_ranker",
    "load_cards",
]
