# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, replace
from typing import Optional

from core.inference.model_ids import public_model_id
from loggers import get_logger
from utils.scan_memo import in_scan_memo
from utils.account_context import (
    AccountContext,
    account_thread,
    current_account,
    current_account_id,
    is_owner_context,
    run_as,
)

logger = get_logger(__name__)


@dataclass(frozen = True)
class _LocalGgufEntry:
    loader_id: str
    load_path: str
    variants: tuple[str, ...]
    is_gguf: bool = True
    repo_level_companions: bool = False
    aliases: tuple[tuple[str, str], ...] = ()
    withheld: tuple[str, ...] = ()  # listed build keys that cannot be served (torn split sets)
    build_aliases: tuple[tuple[str, str], ...] = ()
    exact_builds: bool = False  # custom folder: a build-shaped suffix names one file, never a tag
    preferred_file: Optional[str] = None  # first shard of the quant the bare id selects
    variant_files: tuple[tuple[str, str], ...] = ()


_CACHE_TTL_S = 5.0
# Negative stamp: additions-only invalidation at -stamp.
_lock = threading.Lock()
_scan: tuple[float, dict[str, _LocalGgufEntry]] = (0.0, {})
_EMPTY_SCAN: tuple[float, dict[str, _LocalGgufEntry]] = (0.0, {})
_managed_scans: dict[str, tuple[float, dict[str, _LocalGgufEntry]]] = {}


def _snapshot() -> tuple[float, dict[str, _LocalGgufEntry]]:
    if is_owner_context():
        return _scan
    return _managed_scans.get(current_account_id(), _EMPTY_SCAN)


def _publish(snapshot: tuple[float, dict[str, _LocalGgufEntry]]) -> None:
    global _scan
    if is_owner_context():
        _scan = snapshot
    else:
        _managed_scans[current_account_id()] = snapshot


# Not _lock: that is held for the whole scan, so the request path would wait on it.
_warm_lock = threading.Lock()
# The request path must not report these downloaded repos absent.
_just_downloaded: set[str] = set()
_warming = False
_warm_pending = False
_warm_accounts: dict[Optional[str], AccountContext] = {}
_warm_active_account: Optional[AccountContext] = None
_warm_retry_scopes: set[Optional[str]] = set()
_last_scan_s = 0.0
_managed_last_scan_s: dict[str, float] = {}
# Rescan at most a tenth of the time: on the TTL alone a slow scan would run continuously.
_WARM_DUTY = 10.0


def _scope_for_account(account: AccountContext) -> Optional[str]:
    return None if account.is_owner else account.account_id


def _account_scope() -> Optional[str]:
    return _scope_for_account(current_account())


def _account_duty_window(account_id: Optional[str]) -> float:
    scan_s = _last_scan_s if account_id is None else _managed_last_scan_s.get(account_id, 0.0)
    return max(_CACHE_TTL_S, scan_s * _WARM_DUTY)


def _duty_window() -> float:
    return _account_duty_window(_account_scope())


def _record_scan_duration(duration: float) -> None:
    global _last_scan_s
    account_id = _account_scope()
    if account_id is None:
        _last_scan_s = duration
    else:
        _managed_last_scan_s[account_id] = duration


def _is_abs_path_id(value: str) -> bool:
    """Both POSIX and Windows forms count: ids outlive the machine that wrote them."""
    from pathlib import PurePosixPath, PureWindowsPath
    try:
        return PurePosixPath(value).is_absolute() or PureWindowsPath(value).is_absolute()
    except Exception:
        return False


def _advertised_loader_id(info) -> Optional[str]:
    """Never expose a host path: the ./models and LM Studio scanners report it as info.id."""
    from hub.services.models.ollama import is_ollama_manifest_ref

    raw_id = getattr(info, "id", None)
    if isinstance(raw_id, str) and is_ollama_manifest_ref(raw_id):
        return getattr(info, "model_id", None)
    if not raw_id or not _is_abs_path_id(raw_id):
        return raw_id
    for alt in (getattr(info, "model_id", None), getattr(info, "display_name", None)):
        if alt and not _is_abs_path_id(alt):
            return alt
    return public_model_id(raw_id) or raw_id


def _resolve_load_dir(p, loader_id: Optional[str] = None):
    from pathlib import Path

    load_dir = p
    try:
        if (p / "snapshots").is_dir():
            from routes.models import _resolve_hf_cache_realpath
            real = _resolve_hf_cache_realpath(p)
            if real:
                load_dir = Path(real)
    except Exception:
        pass
    try:
        from utils.audio_tokens import detect_local_tts_audio_type
        from utils.models.model_config import load_model_defaults

        llm_dir = load_dir / "LLM"
        if llm_dir.is_dir() and (
            (loader_id and (load_model_defaults(loader_id) or {}).get("audio_type") == "bicodec")
            or detect_local_tts_audio_type(llm_dir) == "bicodec"
        ):
            return llm_dir
    except Exception:
        pass
    return load_dir


def _resolve_gguf_load_snapshot(p):
    """Picks the newest complete snapshot: a newer revision may hold only a companion, not weights."""
    snapshots = p / "snapshots"
    try:
        if not snapshots.is_dir():
            return p
    except OSError:
        return None

    # Scoped to this exact repo dir so case-colliding repos cannot cross-load.
    from hub.utils.gguf import select_gguf_cache_snapshot_for_repo_dir

    selected = select_gguf_cache_snapshot_for_repo_dir(p)
    if selected is None:
        return None
    return selected


def local_gguf_snapshot(load_path: str):
    from pathlib import Path
    try:
        selected = Path(load_path)
        if (
            selected.parent.name == "snapshots"
            and selected.parent.parent.name.startswith("models--")
            and selected.is_dir()
        ):
            return selected
    except (OSError, TypeError, ValueError):
        return None
    return None


def local_gguf_companion_roots(load_path: str, *, repo_level: bool = False) -> tuple[str, ...]:
    from hub.utils.hf_cache_state import snapshot_selection_key

    selected = local_gguf_snapshot(load_path) if repo_level else None
    if selected is None:
        return ()
    snapshots = selected.parent
    repo = snapshots.parent
    # Siblings must resolve inside this repo dir: is_dir() follows symlinks.
    try:
        repo_resolved = repo.resolve()
        selected_resolved = selected.resolve()
    except OSError as exc:
        logger.debug("Stopping at unresolvable repo dir %s: %s", repo, exc)
        return ()
    siblings = []
    try:
        for path in snapshots.iterdir():
            if path == selected:
                continue
            try:
                if not path.is_dir():
                    continue
                path_resolved = path.resolve()
                if path_resolved == selected_resolved:
                    logger.debug("Skipping companion snapshot aliasing %s: %s", selected, path)
                    continue
                if repo_resolved not in path_resolved.parents:
                    logger.debug("Skipping companion snapshot outside %s: %s", repo_resolved, path)
                    continue
                siblings.append(path)
            except OSError as exc:
                logger.debug("Skipping unreadable companion snapshot %s: %s", path, exc)
    except OSError as exc:
        logger.debug("Stopping at unreadable companion snapshots dir %s: %s", snapshots, exc)
    siblings.sort(key = snapshot_selection_key, reverse = True)
    return (str(selected), *(str(path) for path in siblings))


def local_path_gguf_companion_roots(load_path: str) -> tuple[str, ...]:
    from hub.utils.gguf import select_gguf_cache_snapshot_for_repo_dir
    from hub.utils.hf_cache_state import same_existing_path

    selected = local_gguf_snapshot(load_path)
    if selected is None:
        return ()
    try:
        chosen = select_gguf_cache_snapshot_for_repo_dir(selected.parent.parent)
    except OSError as exc:
        logger.debug("Stopping at unreadable repo dir %s: %s", selected.parent.parent, exc)
        return ()
    # samefile, not string equality: spellings differ by symlink, or by case on Windows.
    if chosen is None or not same_existing_path(chosen[3], selected):
        return ()
    roots = local_gguf_companion_roots(load_path, repo_level = True)
    # A lone root is not inert: callers read `roots is not None` as allow_disjoint_search_root.
    return roots if len(roots) > 1 else ()


def local_gguf_companion_state(roots: tuple[str, ...]) -> tuple:
    from pathlib import Path

    state = []
    for root in roots:
        try:
            for path in sorted(Path(root).rglob("*")):
                if path.suffix.lower() != ".gguf":
                    continue
                try:
                    stat = path.stat()
                    state.append((str(path), stat.st_size, stat.st_mtime_ns))
                except OSError:
                    state.append((str(path), -1, -1))
        except OSError:
            state.append((root, -1, -1))
    return tuple(state)


def _legacy_variant_aliases(variants, on_disk = ()) -> tuple[tuple[str, str], ...]:
    """on_disk adds incomplete builds, which keep their names. Never raises: that drops the repo."""
    try:
        from hub.utils.gguf import bare_quant_alias
        from utils.gguf_names import in_tagged_quant_folder
        from utils.models.model_config import _extract_quant_label, _qualified_variant_name

        current = {str(v.quant).lower() for v in (*variants, *on_disk) if getattr(v, "quant", None)}
        seen: dict[str, Optional[str]] = {}
        for variant in variants:
            quant = getattr(variant, "quant", None)
            filename = getattr(variant, "filename", None)
            if not quant or not filename:
                continue
            names = {_qualified_variant_name(filename, _extract_quant_label(filename)).lower()}
            if in_tagged_quant_folder(str(quant)):
                names.add(bare_quant_alias(str(quant)).lower())
            for key in names - current - {""}:
                seen[key] = None if key in seen else str(quant)
        return tuple((legacy, quant) for legacy, quant in seen.items() if quant is not None)
    except Exception:
        return ()


def _build_family_aliases(variants) -> tuple[tuple[str, str], ...]:
    try:
        from hub.utils.gguf import gguf_variant_family

        current = {str(v.quant).lower() for v in variants if getattr(v, "quant", None)}
        seen: dict[str, Optional[str]] = {}
        for variant in variants:
            quant = getattr(variant, "quant", None)
            filename = getattr(variant, "filename", None)
            if not quant or not filename:
                continue
            relative = str(filename).replace("\\", "/")
            for spelling in {gguf_variant_family(relative).lower(), relative.lower()}:
                if not spelling or spelling in current:
                    continue
                seen[spelling] = None if spelling in seen else str(quant)
        return tuple((family, quant) for family, quant in seen.items() if quant is not None)
    except Exception:
        return ()


def _local_gguf_entry(
    loader_id: str,
    info,
    *,
    exact_snapshot: bool = False,
) -> Optional[_LocalGgufEntry]:
    """load_path must be local so /load never fetches remotely."""
    from pathlib import Path

    from hub.utils.gguf import list_local_gguf_variants
    from utils.models.model_config import detect_gguf_model, split_set_is_loadable

    path = getattr(info, "path", None)
    if not isinstance(path, str):
        return None
    p = Path(path)
    try:
        if p.is_file():
            # The standalone pass skips the dir scan's mmproj filter, so reject projectors here.
            selected = detect_gguf_model(str(p)) if p.suffix.lower() == ".gguf" else None
            if selected is None:
                return None
            return _LocalGgufEntry(loader_id, str(p), (), preferred_file = selected)
        cache_repo_dir = None
        on_disk = ()
        if getattr(info, "source", None) == "hf_cache":
            try:
                if p.name.startswith("models--") and (p / "snapshots").is_dir():
                    cache_repo_dir = p
            except OSError:
                return None
            if (
                cache_repo_dir is None
                and p.parent.name == "snapshots"
                and p.parent.parent.name.startswith("models--")
            ):
                cache_repo_dir = p.parent.parent
        if cache_repo_dir is not None:
            selected = _resolve_gguf_load_snapshot(cache_repo_dir)
            if selected is None:
                load_dir = p
                variants, _ = list_local_gguf_variants(str(load_dir), require_existing_files = True)
            else:
                selected_variants, _has_vision, complete, load_dir = selected
                variants, _ = list_local_gguf_variants(str(load_dir), require_existing_files = True)
                on_disk = variants
                complete_keys = {str(quant).casefold() for quant in complete}
                complete_files = {
                    str(variant.filename).casefold()
                    for variant in selected_variants
                    if getattr(variant, "filename", None)
                    and getattr(variant, "quant", None)
                    and str(variant.quant).casefold() in complete_keys
                }
                variants = [
                    variant
                    for variant in variants
                    if getattr(variant, "filename", None)
                    and str(variant.filename).casefold() in complete_files
                ]
        else:
            load_dir = _resolve_load_dir(p) if p.name.startswith("models--") else p
            variants, _ = list_local_gguf_variants(str(load_dir), require_existing_files = True)
            on_disk = variants
        if exact_snapshot:
            from hub.utils.gguf import list_local_gguf_variants as inventory_variants
            from hub.utils.inventory_scan import complete_snapshot_variants

            complete = complete_snapshot_variants(str(load_dir))
            offered, _ = inventory_variants(str(load_dir))
            complete_files = {str(v.filename).casefold() for v in offered if v.quant in complete}
            variants = [v for v in variants if str(v.filename).casefold() in complete_files]
        withheld: tuple[str, ...] = ()
        if cache_repo_dir is None:
            listed = variants
            variants = [
                variant
                for variant in variants
                if getattr(variant, "filename", None)
                and split_set_is_loadable(Path(load_dir) / variant.filename)
            ]
            kept = {str(v.quant).lower() for v in variants if getattr(v, "quant", None)}
            withheld = tuple(
                str(v.quant).lower()
                for v in listed
                if getattr(v, "quant", None) and str(v.quant).lower() not in kept
            )
        quants = tuple(v.quant for v in variants if getattr(v, "quant", None))
        if not quants:
            return None
        # A bare id must mean what a plain load takes; the largest quant can OOM.
        from core.inference.openai_auto_download import preferred_quant

        # Rank only default_gguf_scope, or a sibling checkpoint can win.
        from hub.utils.gguf import default_gguf_scope

        scope = default_gguf_scope(
            quants,
            getattr(info, "id", None),
            getattr(info, "model_id", None),
            loader_id,
            str(cache_repo_dir) if cache_repo_dir is not None else None,
        )
        best = preferred_quant(scope)
        from hub.utils.gguf import gguf_variant_key

        legacy_groups: dict[str, int] = {}
        for variant in variants:
            legacy = gguf_variant_key(variant.filename).casefold()
            legacy_groups[legacy] = legacy_groups.get(legacy, 0) + 1
        if any(count > 1 for count in legacy_groups.values()):
            try:
                detected = detect_gguf_model(str(load_dir))
                relative = (
                    Path(detected).relative_to(Path(load_dir)).as_posix() if detected else None
                )
                preferred = next((v for v in variants if v.quant == best), None)
                preferred_group = (
                    gguf_variant_key(preferred.filename).casefold() if preferred else None
                )
                selected = next(
                    (
                        variant
                        for variant in variants
                        if variant.filename == relative
                        and gguf_variant_key(variant.filename).casefold() == preferred_group
                        and legacy_groups.get(preferred_group, 0) > 1
                    ),
                    None,
                )
                if selected is not None and selected.quant in scope:
                    best = selected.quant
            except (OSError, RuntimeError, ValueError):
                pass
        if best and quants[0] != best:
            quants = (best, *(q for q in quants if q != best))
        # Reversed, so the first file listed for a quant wins.
        files = {v.quant: str(Path(load_dir) / v.filename) for v in reversed(variants)}
        return _LocalGgufEntry(
            loader_id,
            str(load_dir),
            quants,
            repo_level_companions = cache_repo_dir is not None,
            aliases = _legacy_variant_aliases(variants, on_disk),
            withheld = withheld,
            build_aliases = _build_family_aliases(variants) if cache_repo_dir is None else (),
            exact_builds = cache_repo_dir is None,
            preferred_file = files[quants[0]],
            variant_files = tuple((quant, files[quant]) for quant in quants),
        )
    except Exception:
        return None


# A LoRA dir with a copied config would resolve and download its base model.
_ADAPTER_MARKERS = ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin")
_SUPPORTED_CONDITIONAL_AUDIO_MODEL_TYPES = frozenset({"csm", "whisper"})
_MODALITY_KEY_WORDS = frozenset({"vision", "image", "img", "audio", "video", "projector"})
# video_token_index is the transformers 4 spelling; values may be null.
_VISUAL_TOKEN_ID_KEYS = (
    "image_token_id",
    "video_token_id",
    "video_token_index",
    "vision_start_token_id",
    "vision_end_token_id",
)


def _read_json(path):
    import json
    try:
        with path.open(encoding = "utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def _host_serves_mlx() -> bool:
    try:
        from utils.hardware import hardware as hw
        return hw.DEVICE == hw.DeviceType.MLX
    except Exception:
        return False


def _host_has_a_non_gguf_backend() -> bool:
    """Installed torch is not enough: without a supported GPU, the load fails after the swap unloads the GGUF."""
    if _host_serves_mlx():
        return True
    try:
        from utils.hardware import hardware as hw

        if hw.DEVICE not in (hw.DeviceType.CUDA, hw.DeviceType.XPU):
            return False
        from importlib.util import find_spec

        return find_spec("torch") is not None
    except Exception:
        return False


def _has_safetensors_weights(load_dir) -> bool:
    """A .bin checkpoint is pickle-backed, and an API request must not execute one."""
    import re

    if (load_dir / "model.safetensors").is_file():
        return True
    if (load_dir / "model.safetensors.index.json").is_file():
        return True
    try:
        return any(
            re.fullmatch(r"model-\d+-of-\d+\.safetensors", f.name) for f in load_dir.iterdir()
        )
    except OSError:
        return False


def _is_generative_chat_config(load_dir, config: dict) -> bool:
    architectures = config.get("architectures")
    # model_type cannot stand in for the list: transformers' causal mapping lists bert and bart
    if not isinstance(architectures, list) or not architectures:
        return False
    names = [name for name in architectures if isinstance(name, str)]
    if any(name.endswith(("ForCausalLM", "LMHeadModel")) for name in names):
        return True
    if not any(name.endswith("ForConditionalGeneration") for name in names):
        return False
    # Audio models declare no modality, so the classifier refuses them; chat uses transcription for them.
    if _model_type_is_audio(config.get("model_type")):
        return not _host_serves_mlx()
    # T5 and BART use the suffix too.
    if config.get("is_encoder_decoder") is True:
        return False
    if not _config_declares_multimodality(config):
        return False
    # None means inconclusive, which must not qualify here.
    from hub.services.models.common import _local_transformers_can_chat

    return _local_transformers_can_chat(load_dir) is True


def _config_declares_multimodality(config: dict) -> bool:
    """Matches whole key words, since substrings admit "revision"."""
    import re

    for key in config:
        if not isinstance(key, str):
            continue
        # text_config nests in text-only configs; audio_token_id would skip the audio allowlist.
        if key in ("text_config", "audio_token_id"):
            continue
        if key in _VISUAL_TOKEN_ID_KEYS:
            if _is_placeholder_token_id(config[key]):
                return True
            continue
        if _MODALITY_KEY_WORDS & set(re.split(r"[^a-z0-9]+", key.lower())):
            return True
    return False


def _is_placeholder_token_id(value) -> bool:
    """bool is an int, so true would read as token 1."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return value >= 0
    if isinstance(value, (list, tuple)):
        return bool(value) and all(_is_placeholder_token_id(item) for item in value)
    return False


def _model_type_is_audio(model_type) -> bool:
    return isinstance(model_type, str) and model_type in _SUPPORTED_CONDITIONAL_AUDIO_MODEL_TYPES


def _weights_are_servable(load_dir) -> bool:
    from hub.services.models.common import _is_diffusers_pipeline_dir
    from utils.checkpoint_config import holds_mistral_release

    if _is_diffusers_pipeline_dir(load_dir):
        return False
    if not holds_mistral_release(load_dir) and not (
        (load_dir / "config.json").is_file() and _has_safetensors_weights(load_dir)
    ):
        return False
    if any((load_dir / name).is_file() for name in _ADAPTER_MARKERS):
        return False
    # Clef / Laya models are served by the Decision API, not chat.
    from hub.services.models.common import _is_decision_folder

    if _is_decision_folder(load_dir):
        return False
    # Not is_embedding_model: its memo would pin one scan's verdict.
    return not (load_dir / "modules.json").is_file()


def _config_is_servable_here(approval_ids, load_dir, config: dict) -> bool:
    return _remote_code_is_servable(approval_ids, load_dir, config) and _is_generative_chat_config(
        load_dir, config
    )


def _remote_code_is_servable(
    approval_ids,
    load_dir,
    config: dict,
    read = None,
) -> bool:
    from utils.security.remote_code_approvals import approved_local_fingerprint
    from utils.security.remote_code_scan import REMOTE_CODE_CONFIG_FILES

    auto_map = False
    for name in REMOTE_CODE_CONFIG_FILES:
        if name == "config.json":
            candidate = config
        else:
            candidate = read(name) if read is not None else _read_json(load_dir / name)
        if not isinstance(candidate, dict):
            continue
        # model_file runs repo code and bypasses trust_remote_code (MLX loaders exec_module it).
        if candidate.get("model_file"):
            return False
        auto_map = auto_map or bool(candidate.get("auto_map"))
    # A switch can only pass on an approval the account already gave for exactly this code.
    return not auto_map or approved_local_fingerprint(
        current_account().username, approval_ids, str(load_dir)
    )


def _host_can_serve_minimax_music3() -> bool:
    import sys
    from importlib.util import find_spec
    from importlib.metadata import version
    from packaging.version import Version

    try:
        from core.inference.audio_device import audio_device_forces_cpu
        from utils.hardware import hardware as hw
        return (
            sys.version_info >= (3, 10)
            and hw.DEVICE == hw.DeviceType.CUDA
            and not hw.IS_ROCM
            and not audio_device_forces_cpu(None)
            and find_spec("diffusers") is not None
            and Version(version("diffusers")) >= Version("0.40.0")
        )
    except Exception:
        return False


def _native_audio_pipeline_is_servable_here(load_dir) -> bool:
    from core.inference.native_audio import (
        _MINIMAX_DOWNLOAD_COMPONENTS,
        minimax_music3_local_components_complete,
        native_audio_type_from_local_path,
    )
    from utils.security.remote_code_scan import REMOTE_CODE_CONFIG_FILES

    if (
        native_audio_type_from_local_path(str(load_dir)) != "minimax_music3"
        or not _host_can_serve_minimax_music3()
        or not minimax_music3_local_components_complete(load_dir)
    ):
        return False
    for directory in (
        load_dir,
        *(load_dir / component for component in _MINIMAX_DOWNLOAD_COMPONENTS),
    ):
        for name in REMOTE_CODE_CONFIG_FILES:
            config = _read_json(directory / name)
            if isinstance(config, dict) and config.get("auto_map"):
                return False
    return not any((load_dir / name).is_file() for name in (*_ADAPTER_MARKERS, "modules.json"))


def chat_weights_need_a_backend(info) -> bool:
    """A checkpoint this server would list if its host could load anything but GGUF."""
    return not _host_has_a_non_gguf_backend() and (
        _local_weights_entry(getattr(info, "id", "") or "", info, any_host = True) is not None
    )


def _local_weights_entry(
    loader_id: str,
    info,
    any_host: bool = False,
) -> Optional[_LocalGgufEntry]:
    from pathlib import Path

    from utils.checkpoint_config import read_checkpoint_config

    path = getattr(info, "path", None)
    if not isinstance(path, str) or getattr(info, "partial", False):
        return None
    if not (any_host or _host_has_a_non_gguf_backend()):
        return None
    try:
        p = Path(path)
        if not p.is_dir():
            return None
        load_dir = _resolve_load_dir(p, loader_id)
        if _native_audio_pipeline_is_servable_here(load_dir):
            return _LocalGgufEntry(loader_id, str(load_dir), (), is_gguf = False)
        if not _weights_are_servable(load_dir):
            return None
        config = read_checkpoint_config(load_dir)
        # Listing passes the raw id, the index the alias: both must see a path-keyed approval.
        approval_ids = (loader_id, getattr(info, "id", None), path, str(load_dir))
        if not isinstance(config, dict) or not _config_is_servable_here(
            approval_ids, load_dir, config
        ):
            return None
        return _LocalGgufEntry(loader_id, str(load_dir), (), is_gguf = False)
    except Exception:
        return None


def _local_servable_entry(loader_id: str, info) -> Optional[_LocalGgufEntry]:
    from hub.services.models.ollama import is_ollama_manifest_ref, ollama_model_ref_files

    raw_id = getattr(info, "id", None)
    if isinstance(raw_id, str) and is_ollama_manifest_ref(raw_id):
        if getattr(info, "source", None) != "ollama":
            return None
        try:
            ollama_model_ref_files(raw_id)
        except (OSError, ValueError):
            return None
        return _LocalGgufEntry(loader_id, raw_id, ())
    if (getattr(info, "source", None), getattr(info, "model_format", None)) == (
        "ollama",
        "safetensors",
    ):
        from pathlib import Path

        from hub.services.models.ollama import ollama_mlx_json_reader, ollama_mlx_ref_for_path

        try:
            ref = isinstance(raw_id, str) and ollama_mlx_ref_for_path(raw_id)
            read = ref and ollama_mlx_json_reader(ref)
        except (OSError, ValueError):
            ref = None
        config = read("config.json") if ref else None
        if not isinstance(config, dict) or not _remote_code_is_servable(
            (loader_id, raw_id, getattr(info, "path", None)), Path(raw_id), config, read
        ):
            return None
        return _LocalGgufEntry(loader_id, raw_id, (), is_gguf = False)
    # An HF repo marked partial still serves its complete quants.
    if getattr(info, "partial", False) and getattr(info, "source", None) != "hf_cache":
        # A torn safetensors set can sit beside a whole quant folder; a partial GGUF file is itself torn.
        path = getattr(info, "path", None)
        if not isinstance(path, str) or not os.path.isdir(path):
            return None
        return _local_gguf_entry(loader_id, info)
    return _local_gguf_entry(loader_id, info) or _local_weights_entry(loader_id, info)


def local_servable_model(info) -> Optional[tuple[bool, tuple[str, ...]]]:
    """Reads the files, not info.model_format: an HF row the scanner cannot classify says "unknown"."""
    from pathlib import Path

    path = getattr(info, "path", None)
    # Links an earlier load materialized duplicate the manifest row.
    if isinstance(path, str) and any(
        seg in (".studio_links", "ollama_links") for seg in Path(path).parts
    ):
        return None
    entry = _local_servable_entry(getattr(info, "id", "") or "", info)
    if entry is None:
        return None
    if not _advertises_this_ollama_row(info):
        return None
    if entry.is_gguf and hasattr(info, "_scan_native_context_length"):
        from utils.models.gguf_metadata import read_gguf_context_length
        from utils.paths.path_utils import file_contents_available_locally

        selected = entry.preferred_file
        info._scan_native_context_length = (
            read_gguf_context_length(selected)
            if selected and file_contents_available_locally(selected)
            else None
        )
        info._scan_chat_capabilities = _scan_chat_capabilities(info, entry)
    return (entry.is_gguf, entry.variants)


def _scan_chat_capabilities(info, entry: _LocalGgufEntry) -> dict[Optional[str], dict]:
    from core.inference.model_capabilities import unloaded_gguf_capabilities

    files = entry.variant_files or ((None, entry.preferred_file),)
    roots = local_gguf_companion_roots(entry.load_path, repo_level = entry.repo_level_companions)
    model = getattr(info, "model_id", None) or getattr(info, "id", None)
    found = {}
    for variant, path in files:
        if not path:
            continue
        try:
            capabilities = unloaded_gguf_capabilities(
                path, model, load_path = entry.load_path, companion_roots = roots
            )
        except Exception as exc:  # noqa: BLE001 - a listing never fails for one model's details
            logger.debug("Could not read the capabilities of %s: %s", entry.loader_id, exc)
            continue
        if capabilities is not None:
            found[variant] = capabilities
    return found


def _advertises_this_ollama_row(info) -> bool:
    from hub.services.models.ollama import is_ollama_manifest_ref

    raw_id = getattr(info, "id", None)
    if not isinstance(raw_id, str) or not is_ollama_manifest_ref(raw_id):
        return True
    model_id = getattr(info, "model_id", None)
    if not model_id:
        return False
    # /v1/models asks this per request, so rebuild only for a row the index does not hold.
    entry = _snapshot()[1].get(model_id.strip().lower()) if index_is_built() else None
    if entry is not None and entry.load_path == raw_id:
        warm_index_soon()
        return True
    resolved = resolve_local_gguf(model_id)
    return bool(resolved and resolved[0] == raw_id)


def local_load_dir(path: Optional[str]) -> Optional[str]:
    """Must match the string the orchestrator records as active."""
    from pathlib import Path

    if not isinstance(path, str) or not path:
        return None
    try:
        return str(_resolve_load_dir(Path(path)))
    except Exception:
        return path


_STORE_SOURCES = ("hf_cache", "lmstudio", "omlx")


def _is_symlink_alias(info) -> bool:
    from pathlib import Path

    from hub.services.models.local_inventory import _is_link_component

    path = Path(info.id)
    root = getattr(info, "_scan_root", None)
    below_root = [p for p in (path, *path.parents) if root is None or Path(root) in p.parents]
    return any(_is_link_component(p) for p in below_root)


@in_scan_memo
def _build_index() -> dict[str, _LocalGgufEntry]:
    """Never materializes an Ollama .gguf; the load does that."""
    # Lazy import: routes.models imports core.inference.
    from pathlib import Path
    from routes.models import collect_local_models
    from core.inference.model_ids import public_model_id

    index: dict[str, _LocalGgufEntry] = {}
    folded: list = []
    try:
        found = collect_local_models(
            Path("./models").resolve(), materialize_ollama_links = False, folded = folded
        )
    except Exception as exc:
        logger.debug("auto-switch: local model scan failed: %s", exc)
        return index
    # Folded copies are indexed after the listed rows so none takes a listed key.
    exact_only = {id(info) for info in folded if info.source == "ollama" and info.id}
    from hub.utils.gguf import local_path_physical_identity

    listed_paths = {
        local_path_physical_identity(info.path) for info in found if getattr(info, "path", None)
    }

    def same_path_custom(info) -> bool:
        path = getattr(info, "path", None)
        return bool(path) and local_path_physical_identity(path) in listed_paths

    copies = {
        id(info): info
        for info in folded
        if id(info) in exact_only
        or _is_abs_path_id(info.id)
        and (
            info.source in _STORE_SOURCES
            or (info.source == "custom" and (_is_symlink_alias(info) or same_path_custom(info)))
        )
    }
    for info in (*found, *copies.values()):
        raw_id = getattr(info, "id", None)
        if not raw_id:
            continue
        loader_id = _advertised_loader_id(info)
        entry = _local_servable_entry(loader_id, info)
        if entry is None:
            continue
        # Path-shaped ids name one exact revision, so index them only if that revision has complete weights.
        path_alias_entry = entry
        if entry.repo_level_companions and _is_abs_path_id(raw_id):
            from types import SimpleNamespace
            path_alias_entry = _local_gguf_entry(
                loader_id, SimpleNamespace(path = raw_id), exact_snapshot = True
            )
        snapshot_name = (
            Path(raw_id).name if entry.repo_level_companions and _is_abs_path_id(raw_id) else None
        )
        aliases = (
            (raw_id, path_alias_entry),
            (snapshot_name, path_alias_entry),
            (getattr(info, "model_id", None), entry),
            (getattr(info, "display_name", None), entry),
            (public_model_id(raw_id), path_alias_entry),
        )
        # Only the active cache loads by repo id, so another cache's copy answers to its snapshot path alone.
        hf_copy = id(info) in copies and info.source == "hf_cache"
        if id(info) in exact_only:
            aliases = aliases[:1]
        for key, alias_entry in aliases[:2] if hf_copy else aliases:
            if key and alias_entry is not None:
                index.setdefault(key.strip().lower(), alias_entry)
        if id(info) in copies and not hf_copy and id(info) not in exact_only:
            for key, _ in aliases[2:4]:
                listed = key and index.get(key.strip().lower())
                if not listed or listed is entry:
                    continue
                have = {v.lower() for v in listed.variants}
                for v in entry.variants:
                    if v.lower() not in have:
                        index.setdefault(
                            f"{key}:{v}".strip().lower(), replace(entry, variants = (v,))
                        )
        if entry.is_gguf:
            for name, sibling_entry in _sibling_revision_entries(raw_id, loader_id):
                index.setdefault(name.strip().lower(), sibling_entry)
    return index


def _sibling_revision_entries(raw_id: str, loader_id: str):
    """Separate entries, not aliases, so an old pin never lands on a newer partial."""
    from pathlib import Path
    from types import SimpleNamespace

    snapshots = Path(raw_id).parent
    if snapshots.name != "snapshots" or not snapshots.parent.name.startswith("models--"):
        return
    from routes.models import snapshot_variants_all_complete

    try:
        siblings = [p for p in snapshots.iterdir() if p.is_dir() and p.name != Path(raw_id).name]
    except OSError:
        return
    for sibling in siblings:
        if not snapshot_variants_all_complete(str(sibling)):
            continue
        entry = _local_gguf_entry(loader_id, SimpleNamespace(path = str(sibling)))
        if entry is not None:
            yield sibling.name, entry


def snapshot_holding_quant(snapshots, quant: str) -> Optional[tuple[str, str]]:
    from types import SimpleNamespace

    wanted = quant.casefold()
    for snapshot in snapshots:
        entry = _local_gguf_entry(snapshot, SimpleNamespace(path = snapshot), exact_snapshot = True)
        if entry is None:
            continue
        for variant in entry.variants:
            if variant.casefold() == wanted:
                return entry.load_path, variant
    return None


def note_downloaded(repo_id: Optional[str]) -> None:
    if not repo_id:
        return
    with _lock:
        _just_downloaded.add(repo_id.strip().lower())


def recently_downloaded(repo_id: str) -> bool:
    if not isinstance(repo_id, str) or not repo_id.strip():
        return False
    return repo_id.strip().lower() in _just_downloaded


def local_gguf_torn_only(repo_id: str) -> bool:
    if not isinstance(repo_id, str) or repo_id.strip().count("/") != 1:
        return False
    try:
        from hub.utils.gguf import list_local_gguf_variants
        from hub.utils.hf_cache_state import iter_repo_cache_dirs
        for repo_dir in iter_repo_cache_dirs("model", repo_id.strip()):
            snapshots = repo_dir / "snapshots"
            if not snapshots.is_dir():
                continue
            for snapshot in snapshots.iterdir():
                variants, _ = list_local_gguf_variants(str(snapshot))
                if any(getattr(v, "quant", None) for v in variants):
                    return True
    except Exception:
        return False
    return False


def _snapshot_is_trusted(
    timestamp: float,
    now: float,
    *,
    duty_window: Optional[float] = None,
) -> bool:
    """Negative stamps are trusted only while a rebuild may run."""
    if timestamp > 0.0:
        return now - timestamp < _CACHE_TTL_S
    if timestamp < 0.0:
        return now + timestamp < (duty_window if duty_window is not None else _duty_window())
    return False


_generation = 0


_misses: dict[tuple[Optional[str], str], int] = {}
_MAX_MISSES = 256
_MAX_MISS_NAME = 4096


def index_generation() -> int:
    return _generation


def invalidate_index(*, additions_only: bool = False) -> None:
    """additions_only keeps known hits served during a rebuild; otherwise trust is revoked."""
    global _scan, _warm_pending, _generation
    if not additions_only:
        from hub.utils import partial_verdict_cache
        partial_verdict_cache.invalidate()
    with _lock:
        now = time.monotonic()
        _generation += 1

        def _invalidated(snapshot, account_id):
            timestamp, retained = snapshot
            # Entries and trust state publish together for lock-free readers.
            stamp = (
                -now
                if additions_only
                and _snapshot_is_trusted(
                    timestamp,
                    now,
                    duty_window = _account_duty_window(account_id),
                )
                else 0.0
            )
            return (stamp, retained)

        _scan = _invalidated(_scan, None)
        for account_id, snapshot in list(_managed_scans.items()):
            _managed_scans[account_id] = _invalidated(snapshot, account_id)
    # The running warmer's snapshot may be stale again, so queue a retry.
    with _warm_lock:
        if _warm_active_account is not None:
            _warm_retry_scopes.add(_scope_for_account(_warm_active_account))
            _warm_pending = True


def _index() -> dict[str, _LocalGgufEntry]:
    with _lock:
        now = time.monotonic()
        ts, cached = _snapshot()
        # `ts > 0`: within uptime < TTL an invalidated stamp would read as recent
        if ts > 0.0 and now - ts < _CACHE_TTL_S:
            return cached
        try:
            fresh = _build_index()
        finally:
            _record_scan_duration(time.monotonic() - now)
        # Stamp AFTER the scan: a slow scan could exceed the TTL and store an expired cache.
        _publish((time.monotonic(), fresh))
        _just_downloaded.clear()
        return fresh


def index_is_built() -> bool:
    """Lock-free: _lock is held for the whole scan, and _scan is rebound, never mutated."""
    return _snapshot()[0] > 0.0


def resolve_trusted_cached_local_gguf(
    requested: str, *, include_companion_scope: bool = False
) -> Optional[tuple]:
    """A hit from an untrusted snapshot must be rebuilt before it can switch models."""
    snapshot = _snapshot()
    resolved = _resolve_from_index(
        requested,
        snapshot[1],
        include_companion_scope = include_companion_scope,
    )
    if resolved is None or _snapshot() is not snapshot:
        return None
    trusted = _snapshot_is_trusted(snapshot[0], time.monotonic())
    return resolved if trusted and _snapshot() is snapshot else None


def warm_index_soon() -> None:
    """Never takes _lock; new downloads have no invalidation hook, so a stale index is rebuilt too."""
    global _warming, _warm_pending
    stamp = _snapshot()[0]
    if stamp > 0.0 and time.monotonic() - stamp < _duty_window():
        return
    account = current_account()
    scope = _scope_for_account(account)
    with _warm_lock:
        if (
            _warm_active_account is not None and scope == _scope_for_account(_warm_active_account)
        ) or scope in _warm_accounts:
            return
        _warm_accounts[scope] = account
        if _warming:
            return
        _warming = True
        _warm_pending = False

    def _run() -> None:
        global _warm_active_account, _warming, _warm_pending
        released = False
        try:
            while True:
                with _warm_lock:
                    if not _warm_accounts:
                        _warming, _warm_pending, released = False, False, True
                        return
                    scope, account = next(iter(_warm_accounts.items()))
                    del _warm_accounts[scope]
                    _warm_active_account = account
                try:
                    run_as(account, _index)
                except Exception:
                    pass
                with _warm_lock:
                    _warm_active_account = None
                    if scope in _warm_retry_scopes:
                        _warm_retry_scopes.discard(scope)
                        _warm_accounts[scope] = account
                    _warm_pending = bool(_warm_retry_scopes)
        finally:
            # Reached unreleased only on BaseException; queued scopes without a worker would kill background warming.
            if not released:
                with _warm_lock:
                    _warm_accounts.clear()
                    _warm_retry_scopes.clear()
                    _warm_active_account = None
                    _warming = _warm_pending = False

    account_thread(target = _run, name = "local-model-index-warm", daemon = True).start()


def _miss_scope() -> Optional[str]:
    return _account_scope()


def _scope_is_warming(scope: Optional[str]) -> bool:
    with _warm_lock:
        return scope in _warm_accounts or (
            _warm_active_account is not None and _scope_for_account(_warm_active_account) == scope
        )


def resolve_local_gguf_for_switch(
    requested: str, *, include_companion_scope: bool = False
) -> Optional[tuple]:
    if not isinstance(requested, str) or not requested.strip():
        return None
    requested = requested.strip()
    key = (_miss_scope(), requested)
    generation = _generation
    started = time.monotonic()
    ts, index = _snapshot()
    if (
        _misses.get(key) == generation
        and ts > 0.0
        and (started - ts < 2 * _duty_window() or _scope_is_warming(key[0]))
        and _resolve_from_index(requested, index) is None
    ):
        warm_index_soon()
        return None
    resolved = resolve_local_gguf(requested, include_companion_scope = include_companion_scope)
    if resolved is None:
        ts, index = _snapshot()
        # A failed rebuild leaves an older snapshot that cannot prove a miss.
        if (
            len(requested) <= _MAX_MISS_NAME
            and ts > 0.0
            and started - ts < _CACHE_TTL_S
            and generation == _generation
            and _resolve_from_index(requested, index) is None
        ):
            if len(_misses) >= _MAX_MISSES:
                _misses.clear()
            _misses[key] = generation
    return resolved


def resolve_local_gguf(
    requested: str,
    *,
    allow_scan: bool = True,
    include_companion_scope: bool = False,
) -> Optional[tuple]:
    if not isinstance(requested, str) or not requested.strip():
        return None
    requested = requested.strip()
    try:
        index = _index() if allow_scan else _snapshot()[1]
        return _resolve_from_index(
            requested,
            index,
            include_companion_scope = include_companion_scope,
        )
    except Exception:
        return None


def _resolve_from_index(
    requested: str,
    index: dict[str, _LocalGgufEntry],
    *,
    include_companion_scope: bool = False,
) -> Optional[tuple]:
    try:

        def _result(entry: _LocalGgufEntry, variant: Optional[str]) -> tuple:
            result = (entry.load_path, variant, entry.loader_id)
            return (*result, entry.repo_level_companions) if include_companion_scope else result

        entry = index.get(requested.lower())
        if entry is not None:
            variant = entry.variants[0] if entry.variants else None
            return _result(entry, variant)

        base, sep, variant = requested.rpartition(":")
        if not sep:
            return None
        entry = index.get(base.strip().lower())
        if entry is None:
            return None
        wanted = variant.strip().lower()
        for v in entry.variants:
            if v.lower() == wanted:
                return _result(entry, v)
        if wanted in entry.withheld:
            return None
        # Must precede both branches, or a withheld build gets an alias or another quant.
        for legacy, current in (*entry.aliases, *entry.build_aliases):
            if legacy == wanted:
                return _result(entry, current)
        from core.inference.openai_auto_download import looks_like_quant

        if looks_like_quant(variant) or _names_missing_build(entry, wanted):
            return None
        return _result(entry, entry.variants[0] if entry.variants else None)
    except Exception:
        return None


def local_gguf_variants(base: str, load_path: str) -> tuple[str, ...]:
    """Reads the built index, never a scan."""
    entry = _snapshot()[1].get(base.strip().lower())
    return entry.variants if entry is not None and entry.load_path == load_path else ()


def local_gguf_files(repo_id: str) -> list[tuple[str, str, str]]:
    from pathlib import Path

    if index_is_built():
        index = _snapshot()[1]
        warm_index_soon()
    else:
        index = _index()
    entry = index.get(repo_id.lower())
    if entry is None:
        return []
    root = Path(entry.load_path)
    return [
        (variant, Path(path).relative_to(root).as_posix(), path)
        for variant, path in entry.variant_files
        if Path(path).is_relative_to(root)
    ]


def local_gguf_pinned_variant(requested: str, allow_scan: bool = True) -> Optional[str]:
    """The on-disk quant repo:VARIANT pins, else None, no preferred-quant fallback; allow_scan=False never rebuilds."""
    base, sep, wanted = requested.rpartition(":")
    if not sep:
        return None
    try:
        index = _index() if allow_scan else _snapshot()[1]
    except Exception:
        return None
    wanted = wanted.strip().lower()
    # A folded copy's quant is indexed under its exact "<name>:<quant>" key.
    exact = index.get(requested.strip().lower())
    if exact is not None and len(exact.variants) == 1 and exact.variants[0].lower() == wanted:
        return exact.variants[0]
    entry = index.get(base.strip().lower())
    if entry is None:
        return None
    for variant in entry.variants:
        if variant.lower() == wanted:
            return variant
    if wanted in entry.withheld:
        return None
    for legacy, current in (*entry.aliases, *entry.build_aliases):
        if legacy == wanted:
            return current
    return None


def _names_missing_build(entry: _LocalGgufEntry, wanted: str) -> bool:
    from core.inference.openai_auto_download import looks_like_quant
    from hub.utils.gguf import extract_quant_token
    return (
        entry.exact_builds
        and ("/" in wanted or not looks_like_quant(wanted))
        and extract_quant_token(wanted) is not None
        and all(v.lower() != wanted for v in entry.variants)
        and all(legacy != wanted for legacy, _ in (*entry.aliases, *entry.build_aliases))
    )


def local_gguf_same_build(base: Optional[str], resident: str, wanted: str) -> bool:
    """A build loaded by its stem (alpha-Q4_K_M) can be the one the bare quant key names."""
    resident = (resident or "").strip().lower()
    wanted = (wanted or "").strip().lower()
    if resident == wanted:
        return True
    if not base or not resident:
        return False
    canonical = local_gguf_pinned_variant(f"{base}:{resident}", allow_scan = False)
    return canonical is not None and canonical.lower() == wanted


def local_gguf_withheld(requested: str) -> bool:
    base, sep, wanted = requested.rpartition(":")
    if not sep:
        return False
    try:
        entry = _snapshot()[1].get(base.strip().lower())
    except Exception:
        return False
    if entry is None:
        return False
    wanted = wanted.strip().lower()
    return wanted in entry.withheld or _names_missing_build(entry, wanted)


def local_target_is_gguf(load_path: Optional[str], loader_id: Optional[str] = None) -> bool:
    """Reads the load's weights so a rebuild cannot flip it, else the index, else True; call off event loop."""
    from pathlib import Path
    from types import SimpleNamespace

    if isinstance(load_path, str) and load_path:
        try:
            if Path(load_path).exists():
                return _local_gguf_entry("", SimpleNamespace(path = load_path)) is not None
        except OSError:
            pass
    if not isinstance(loader_id, str) or not loader_id.strip():
        return True
    entry = _snapshot()[1].get(loader_id.strip().lower())
    return entry.is_gguf if entry is not None else True


MISS_MODEL_NOT_FOUND = "model_not_found"
MISS_VARIANT_NOT_FOUND = "variant_not_found"


def describe_local_miss(requested: str) -> tuple[str, tuple[str, ...]]:
    """Reports a wrong quant when the repo is downloaded."""
    if not isinstance(requested, str) or not requested.strip():
        return MISS_MODEL_NOT_FOUND, ()
    base, sep, variant = requested.strip().rpartition(":")
    from core.inference.openai_auto_download import looks_like_quant

    if not sep or not looks_like_quant(variant):
        return MISS_MODEL_NOT_FOUND, ()
    try:
        entry = _index().get(base.strip().lower())
    except Exception:
        return MISS_MODEL_NOT_FOUND, ()
    if entry is None or not entry.variants:
        return MISS_MODEL_NOT_FOUND, ()
    return MISS_VARIANT_NOT_FOUND, entry.variants
