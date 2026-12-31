# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import os
import threading
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Iterable, NamedTuple, Optional

from loggers import get_logger

from hub.utils.state_dir import state_root
from utils.paths.path_utils import is_appledouble_metadata
from utils.scan_memo import memoized

logger = get_logger(__name__)


_LINKS_FILENAME = "companion-assets.json"
_LINKS_VERSION = 1
_MAX_LINKS = 512
_FOLDERS_FILENAME = "companion-local-folders.json"
_MAX_LOCAL_FOLDERS = 32
_MAX_BASES_PER_CHECKPOINT = 16
# Serialises read-modify-write: a lost link can make a needed base look orphaned and be offered for removal.
_WRITE_LOCK = threading.Lock()


class OwnFile(NamedTuple):
    name: str
    folder: str
    file: Optional[str]
    kind: str
    family: object


def _links_path(*, create: bool = False, name: str = _LINKS_FILENAME) -> Optional[Path]:
    root = state_root(create = create)
    if root is None:
        return None
    return root / name


def _normalise(repo_id: Optional[str]) -> str:
    return (repo_id or "").strip().lower()


def read_companion_links() -> dict[str, list[str]]:
    path = _links_path()
    if path is None:
        return {}
    try:
        payload = json.loads(path.read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(payload, dict) or payload.get("version") != _LINKS_VERSION:
        return {}
    raw = payload.get("links")
    if not isinstance(raw, dict):
        return {}
    retired = _retired_link_ids()
    links: dict[str, list[str]] = {}
    for checkpoint, bases in raw.items():
        if not isinstance(checkpoint, str) or not isinstance(bases, list):
            continue
        # Drop links to unused repos, else a retired sd-cli repack stays pinned by its GGUF.
        clean = [
            b.strip()
            for b in bases
            if isinstance(b, str) and b.strip() and _normalise(b) not in retired
        ]
        if clean:
            links[_normalise(checkpoint)] = clean
    return links


def _retired_link_ids() -> frozenset[str]:
    try:
        from core.inference.diffusion_families import retired_companion_link_ids
        return retired_companion_link_ids()
    except Exception:  # noqa: BLE001 -- no table means nothing is known to be retired
        return frozenset()


def _write_companion_links(links: dict[str, list[str]]) -> bool:
    if len(links) > _MAX_LINKS:
        links = dict(list(links.items())[-_MAX_LINKS:])
    return _write_state(_links_path(create = True), {"version": _LINKS_VERSION, "links": links})


def read_local_folders() -> list[str]:
    path = _links_path(name = _FOLDERS_FILENAME)
    try:
        folders = json.loads(path.read_text(encoding = "utf-8")) if path else []
    except (OSError, ValueError):
        return []
    return [f for f in folders if isinstance(f, str) and f] if isinstance(folders, list) else []


def _record_local_folder(checkpoint: Path) -> None:
    folder = str((checkpoint.parent if checkpoint.is_file() else checkpoint).absolute())
    with _WRITE_LOCK:
        folders = read_local_folders()
        if folder not in folders[-1:]:
            kept = [f for f in folders if f != folder]
            _write_state(
                _links_path(create = True, name = _FOLDERS_FILENAME),
                [*kept, folder][-_MAX_LOCAL_FOLDERS:],
            )


def forget_local_folders(removed: str) -> None:
    from hub.utils.paths import path_is_same_or_child
    with _WRITE_LOCK:
        folders = read_local_folders()
        kept = [f for f in folders if not path_is_same_or_child(Path(f), Path(removed))]
        if kept != folders:
            _write_state(_links_path(create = True, name = _FOLDERS_FILENAME), kept)


def _write_state(path: Optional[Path], payload) -> bool:
    if path is None:
        return False
    tmp = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex[:8]}")
    try:
        # NOT sort_keys: document order is the recency record the trim reads.
        tmp.write_text(json.dumps(payload, indent = 2), encoding = "utf-8")
        os.replace(tmp, path)
        return True
    except OSError as exc:
        logger.debug("Could not record %s: %s", path, exc)
        try:
            tmp.unlink()
        except OSError:
            pass
        return False


def record_companion_link(checkpoint_repo_id: str, base_repo_id: str) -> bool:
    checkpoint = (checkpoint_repo_id or "").strip()
    base = (base_repo_id or "").strip()
    if not checkpoint or not base or _normalise(checkpoint) == _normalise(base):
        return False
    local = Path(checkpoint).expanduser()
    if local.exists():
        _record_local_folder(local)
        return False
    if "/" not in checkpoint.replace("\\", "/").strip("/"):
        return False
    if Path(base).expanduser().exists():
        return False
    with _WRITE_LOCK:
        links = read_companion_links()
        key = _normalise(checkpoint)
        existing = links.get(key, [])
        known = any(_normalise(b) == _normalise(base) for b in existing)
        # Re-insert even on a repeat resolution: order is the trim's only recency signal.
        links.pop(key, None)
        fresh = [b for b in existing if _normalise(b) != _normalise(base)]
        links[key] = [*fresh, base][-_MAX_BASES_PER_CHECKPOINT:]
        wrote = _write_companion_links(links)
        return wrote and not known


def _snapshot_relative_names(repo) -> Iterable[str]:
    from hub.services.models.cache_inventory import cached_repo_files
    for revision in getattr(repo, "revisions", ()) or ():
        snapshot = getattr(revision, "snapshot_path", None)
        for file in cached_repo_files(revision):
            name = str(getattr(file, "file_name", "") or "")
            path = getattr(file, "file_path", None)
            if path and snapshot:
                try:
                    name = Path(path).relative_to(Path(snapshot)).as_posix()
                except ValueError:
                    pass
            if name:
                yield name


def holds_denoiser(name: str) -> bool:
    lowered = name.lower()
    if lowered.endswith(".gguf"):
        return True
    return lowered.startswith(_DENOISER_DIRS) and lowered.endswith(_WEIGHT_SUFFIXES)


_DENOISER_DIRS = ("transformer/", "unet/")
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".ckpt", ".pt", ".pth", ".gguf")


_HOSTED_DENOISER = "denoiser"
_HOSTED_PIPELINE_ENCODER = "pipeline_encoder"
# Read by a GGUF, and by the others while the released VAE is not on disk.
_HOSTED_SPARE_VAE = "spare_vae"
_HOSTED_GGUF_VAE = "gguf_vae"
# Parts that lie in the repository of a GGUF, or in one that only GGUFs of the family read.
_NATIVE_PART = "native_part"
_LTX23_PART = "ltx23_part"
# One family with LTX-2.0, which brings its own parts.
_LTX23 = ("video", "ltx-2.3")


def _hosted_component_table() -> dict[str, dict[str, set[tuple[str, str, str]]]]:
    return memoized("hosted_component_table", _build_hosted_component_table)


def _build_hosted_component_table() -> dict[str, dict[str, set[tuple[str, str, str]]]]:
    table: dict[str, dict[str, set[tuple[str, str, str]]]] = {}

    def add(repo_id, names, owner, kind) -> None:
        key = _normalise(repo_id)
        if not key:
            return
        files = table.setdefault(key, {})
        for name in names:
            if name:
                files.setdefault(str(name).lower(), set()).add((*owner, kind))

    families = _family_tables()
    by_name: dict[str, list[tuple[str, str]]] = {}
    for registry, fam in families:
        by_name.setdefault(str(fam.name), []).append((registry, str(fam.name)))

    try:
        from core.inference.diffusion_prequant import (
            declared_safetensors_twin,
            derived_prequant_filenames,
            hosted_convrot_filename,
            with_comfy_twins,
        )
        from core.inference.video_denoiser_prequant import denoiser_components
        for registry, fam in families:
            owner = (registry, str(fam.name))
            rows = [*getattr(fam, "prequant_repos", ())]
            rows += [
                (scheme, repo) for _b, scheme, repo in getattr(fam, "prequant_variant_repos", ())
            ]
            for scheme, repo in rows:
                names = [
                    n
                    for component in denoiser_components(fam)
                    for n in derived_prequant_filenames(repo, scheme, component = component)
                ]
                declared = [
                    row[-1] for row in getattr(fam, "prequant_filenames", ()) if row[0] == scheme
                ]
                names += declared
                names += [declared_safetensors_twin(name) for name in declared]
                names.append(hosted_convrot_filename(fam, scheme, repo))
                add(repo, with_comfy_twins(names), owner, _HOSTED_DENOISER)
    except Exception as exc:  # noqa: BLE001 -- no table: those repos keep the pre-table handling
        logger.debug("Hosted denoiser table unavailable: %s", exc)

    try:
        from core.inference.diffusion_te_prequant import (
            TE_INT8_CONVROT_FILES,
            TE_INT8_CONVROT_VARIANT_FILES,
            te_prequant_repo_filenames,
        )

        for registry, fam in families:
            owner = (registry, str(fam.name))
            rows = [
                (str(r[2]), str(r[3] if len(r) > 3 else r[1]), str(r[1]))
                for r in getattr(fam, "te_prequant_repos", ()) or ()
                if len(r) >= 3
            ]
            rows += [
                (str(r[3]), str(r[2]), str(r[2]))
                for r in getattr(fam, "te_prequant_variant_repos", ()) or ()
                if len(r) >= 4
            ]
            for repo, component, slot in rows:
                for scheme in ("fp8", "int8"):
                    add(repo, te_prequant_repo_filenames(repo, component, scheme), owner, slot)
            for row in getattr(fam, "hosted_bf16_vae", ()) or ():
                if len(row) == 3:
                    add(row[1], [row[2]], owner, "vae")
        entries = [
            (f, c, e) for f, comps in TE_INT8_CONVROT_FILES.items() for c, e in comps.items()
        ]
        entries += [
            (f, c, e)
            for f, bases in TE_INT8_CONVROT_VARIANT_FILES.items()
            for comps in bases.values()
            for c, e in comps.items()
        ]
        for fam_name, slot, entry in entries:
            for owner in by_name.get(str(fam_name), ()):
                if len(entry) >= 2:
                    add(entry[0], [entry[1]], owner, str(slot))
    except Exception as exc:  # noqa: BLE001
        logger.debug("Hosted text-encoder table unavailable: %s", exc)

    try:
        from core.inference.video_minimax_h3_te import (
            H3_TE_QUANT_FILES,
            H3_TE_QUANT_REPO,
            h3_te_quant_source,
        )
        names = [
            n
            for scheme, name in H3_TE_QUANT_FILES.items()
            if h3_te_quant_source(scheme) == H3_TE_QUANT_REPO
            for n in (name, name.replace("/official/", "/"))
        ]
        for family, kind in (
            ("minimax-h3", "text_encoder"),
            ("minimax-h3-image", _HOSTED_PIPELINE_ENCODER),
        ):
            for owner in by_name.get(family, ()):
                add(H3_TE_QUANT_REPO, names, owner, kind)
    except Exception as exc:  # noqa: BLE001
        logger.debug("H3 conditioner table unavailable: %s", exc)
    try:
        from core.inference.video_minimax_h3 import (
            H3_AUDIO_VAE,
            H3_GGUF_REPO,
            H3_QWEN_Q2,
            H3_QWEN_Q4,
            H3_VIDEO_VAE,
            h3_component_source,
        )
        from core.inference.video_minimax_h3_te import H3_TE_Q4_K_M, h3_te_auto_scheme

        pipeline_reads_it = h3_te_auto_scheme() == H3_TE_Q4_K_M
        for owner in by_name.get("minimax-h3", ()):
            kind = "text_encoder" if pipeline_reads_it else _NATIVE_PART
            add(H3_GGUF_REPO, [H3_QWEN_Q2, H3_QWEN_Q4], owner, kind)
        for name, kind in ((H3_VIDEO_VAE, _HOSTED_SPARE_VAE), (H3_AUDIO_VAE, _HOSTED_GGUF_VAE)):
            repo = h3_component_source(name)
            for owner in by_name.get("minimax-h3", ()):
                add(repo, [name], owner, kind)
            add(repo, [name.replace("/official/", "/")], ("video", ""), kind)
    except Exception as exc:  # noqa: BLE001
        logger.debug("H3 VAE table unavailable: %s", exc)
    try:
        from core.inference.video_ltx25 import LTX25_TE_HOSTED_FILE, LTX25_TE_HOSTED_REPO
        for owner in by_name.get("ltx-2.5", ()):
            add(LTX25_TE_HOSTED_REPO, [LTX25_TE_HOSTED_FILE], owner, "text_encoder")
    except Exception as exc:  # noqa: BLE001
        logger.debug("LTX-2.5 encoder table unavailable: %s", exc)
    try:
        for registry, fam in families:
            if registry == "video":
                owner, kind = (registry, str(fam.name)), _NATIVE_PART
                if fam.name == "ltx-2":
                    # A .safetensors file of LTX-2.3 reads these too.
                    owner, kind = _LTX23, _LTX23_PART
                for repo, name in _native_video_parts(fam):
                    add(repo, [name], owner, kind)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Native video part table unavailable: %s", exc)

    image_bases = {_normalise(b) for b in _with_mirrors(_curated_base_ids())}
    return {repo: files for repo, files in table.items() if repo not in image_bases}


def _native_video_parts(fam) -> set[tuple[str, str]]:
    from core.inference.video_sd_cpp import native_files

    if not fam.name.startswith(("ltx", "wan")):
        return set()
    own = fam.gguf_repo or fam.base_repo
    return {
        (item.repo, item.filename)
        for pick in ("dev-Q8_0", "distilled-Q8_0", "dev-Q2_K")
        for item in native_files(fam, own, f"high_noise-{pick}.gguf")
        if not item.role.endswith("diffusion_model")
        # The encoder of LTX-2.3 is a chat model.
        and (item.role != "llm" or item.repo == own)
        and not Path(item.repo).is_absolute()
    }


@lru_cache(maxsize = None)
def hosted_supporting_names(repo_id: str) -> frozenset[str]:
    files = _hosted_component_table().get(_normalise(repo_id)) or {}
    return frozenset(
        name
        for name, owners in files.items()
        if not any(owner[2] == _HOSTED_DENOISER for owner in owners)
    )


def _hosted_names(table, repo_id: str) -> Optional[set[str]]:
    files = table.get(_normalise(repo_id))
    return None if files is None else set(files)


def _family_tables() -> list[tuple[str, object]]:
    families: list[tuple[str, object]] = []
    try:
        from core.inference.diffusion_families import _FAMILIES as image_families
        families += [("image", fam) for fam in image_families]
    except Exception as exc:  # noqa: BLE001
        logger.debug("image family table unavailable: %s", exc)
    try:
        from core.inference.video_families import _FAMILIES as video_families
        families += [("video", fam) for fam in video_families]
    except Exception as exc:  # noqa: BLE001
        logger.debug("video family table unavailable: %s", exc)
    return families


def _base_families() -> dict[str, set[tuple[str, str]]]:
    """Only curated base ids pin a hosted denoiser; an arbitrary VAE repo never does."""
    out: dict[str, set[tuple[str, str]]] = {}
    for registry, fam in _family_tables():
        bases = {
            getattr(fam, "base_repo", None),
            *(getattr(fam, "named_variant_bases", ()) or ()),
        }
        bases |= {row[0] for row in getattr(fam, "prequant_variant_repos", ()) or ()}
        bases |= {row[0] for row in getattr(fam, "te_prequant_variant_repos", ()) or ()}
        for base in _with_mirrors(b for b in bases if b):
            out.setdefault(_normalise(base), set()).add((registry, str(fam.name)))
    return out


def _checkpoint_families(repo_id: str, names: Iterable[Optional[str]]) -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    try:
        from core.inference.video_families import detect_video_family
    except Exception:  # noqa: BLE001
        detect_video_family = None
    for name in dict.fromkeys([None, *(names or ())]):
        fam = _detect_family(repo_id, name)
        if fam is not None:
            found.add(("image", str(fam.name)))
        if detect_video_family is not None:
            for probe in (repo_id, name):
                try:
                    vfam = detect_video_family(probe) if probe else None
                except Exception:  # noqa: BLE001
                    vfam = None
                if vfam is not None:
                    found.add(("video", str(vfam.name)))
    return found


def _hosted_repo_owners(table, repo) -> set[tuple[str, str, str]]:
    files = table.get(_normalise(str(getattr(repo, "repo_id", "") or ""))) or {}
    owners: set[tuple[str, str, str]] = set()
    for name in _snapshot_relative_names(repo):
        owners |= files.get(name.lower(), set())
    return owners


def _hosted_holds_unknown(table, repo) -> bool:
    """An unnamed weight may be a user install, so keep it."""
    key = _normalise(str(getattr(repo, "repo_id", "") or ""))
    names = _hosted_names(table, key) or set()
    try:
        from core.inference.diffusion_families import canonical_base, mirror_repo
        dual_role = canonical_base(key).lower() != key or mirror_repo(key) is not None
    except Exception:  # noqa: BLE001
        dual_role = True
    for name in _snapshot_relative_names(repo):
        lowered = name.lower()
        if lowered in names:
            continue
        if lowered.endswith(_WEIGHT_SUFFIXES) or (
            dual_role and ("/" in lowered or lowered in _PIPELINE_INDEXES)
        ):
            return True
    return False


_PIPELINE_INDEXES = ("model_index.json", "modular_model_index.json")


def _staged_pipeline(repo) -> bool:
    names = [n.lower() for n in _snapshot_relative_names(repo)]
    if any(n.endswith(_WEIGHT_SUFFIXES) for n in names):
        return True
    return any(n in _PIPELINE_INDEXES for n in names) and any(
        n.count("/") == 1 and n.endswith("/config.json") for n in names
    )


def repo_holds_denoiser(repo, *, folders: bool = True) -> bool:
    names = list(_snapshot_relative_names(repo))
    repo_id = str(getattr(repo, "repo_id", "") or "")
    supporting = hosted_supporting_names(repo_id)
    # folders=False is for artifact mirrors, whose transformer/ shards are no install.
    if folders and any(holds_denoiser(name) and name.lower() not in supporting for name in names):
        return True
    hosted = _hosted_component_table()
    if _normalise(repo_id) in hosted:
        return _hosted_holds_unknown(hosted, repo)
    if _normalise(repo_id) in _component_only_repo_ids():
        return False
    encoder_casts = _te_prequant_names(repo_id)
    vaes = _native_vae_names(repo_id)
    for name in names:
        if "/" in name or not name.lower().endswith(_WEIGHT_SUFFIXES):
            continue
        # A pre-cast text encoder or a VAE at the repo root is a companion, not a checkpoint.
        if name.lower() in encoder_casts or name.lower() in vaes:
            continue
        if _detect_family(repo_id, name) is not None:
            return True
    return bool(_video_pick_names(repo_id, [n for n in names if n.lower() not in encoder_casts]))


def leftover_is_needed(repo, copies: Iterable) -> bool:
    """Whether a copy without a model still serves its own repository."""
    from hub.utils.hf_cache_state import repo_cache_dir_has_incomplete_blobs

    copies = list(copies)
    repo_id = str(getattr(repo, "repo_id", "") or "")
    supporting = hosted_supporting_names(repo_id)

    def parts(copy) -> set[str]:
        return {name.lower() for name in _snapshot_relative_names(copy)} & supporting

    own = parts(repo)
    if not own:
        return False
    # The unfinished file is the model itself.
    if _normalise(repo_id) in _video_gguf_repos() and any(
        repo_cache_dir_has_incomplete_blobs(Path(copy.repo_path)) for copy in copies
    ):
        return True
    return any(
        copy.repo_path != repo.repo_path and repo_holds_denoiser(copy) and own - parts(copy)
        for copy in copies
    )


def _video_gguf_repos() -> set[str]:
    return {
        _normalise(fam.gguf_repo)
        for registry, fam in _family_tables()
        if registry == "video" and fam.gguf_repo
    }


_VIDEO_COMPONENT_DIRS = frozenset(
    {
        "vae",
        "audio_vae",
        "vocoder",
        "connectors",
        "scheduler",
        "tokenizer",
        "tokenizer_2",
        "text_encoder",
        "text_encoder_2",
        "text_encoders",
        "image_encoder",
        "feature_extractor",
        "latent_upsampler",
        "latent_upscale_models",
        "transformer",
        "transformer_2",
    }
)


def _video_pick_names(repo_id: str, names: Iterable[str]) -> list[str]:
    """Cached .safetensors a video single_file pick can name; must match video._resolve_load_family_with_source."""
    try:
        from core.inference.video_families import detect_video_family
    except Exception:  # noqa: BLE001
        return []
    picks = []
    for name in names:
        lowered = name.lower()
        if (
            not lowered.endswith(".safetensors")
            or lowered.split("/", 1)[0] in _VIDEO_COMPONENT_DIRS
        ):
            continue
        try:
            if detect_video_family(f"{repo_id}/{name}") is not None:
                picks.append(name)
        except Exception:  # noqa: BLE001
            continue
    return picks


def _te_prequant_names(repo_id: str) -> set[str]:
    try:
        from core.inference.diffusion_families import _FAMILIES
        from core.inference.diffusion_te_prequant import te_prequant_companion_names
        return te_prequant_companion_names(repo_id, _FAMILIES)
    except Exception as exc:  # noqa: BLE001 -- no table means no exclusions, as before
        logger.debug("te prequant names unavailable: %s", exc)
        return set()


def _native_vae_names(repo_id: str) -> set[str]:
    key = _normalise(repo_id)
    vaes = [getattr(fam, "sd_cpp_vae", None) for _registry, fam in _family_tables()]
    return {
        str(vae[1]).lower()
        for vae in vaes
        if vae and vae[0] and key in {_normalise(rid) for rid in _with_mirrors([vae[0]])}
    }


def _component_only_repo_ids() -> set[str]:
    try:
        from core.inference.diffusion_families import sd_cpp_companion_only_repo_ids
        return {_normalise(r) for r in _with_mirrors(sd_cpp_companion_only_repo_ids())}
    except Exception as exc:  # noqa: BLE001 -- no table means no exclusions, as before
        logger.debug("sd.cpp companion table unavailable: %s", exc)
        return set()


def _is_checkpoint_pick_name(name: str) -> bool:
    """.safetensors count only at top level: companion shards live in subfolders."""
    lowered = name.lower()
    if lowered.endswith(".gguf"):
        return "mmproj" not in lowered
    return "/" not in name and lowered.endswith(".safetensors")


def _cached_checkpoint_pick_names(cache_scans) -> dict[str, list[str]]:
    names: dict[str, list[str]] = {}
    for scan in cache_scans or ():
        for repo in getattr(scan, "repos", ()) or ():
            try:
                if str(getattr(repo, "repo_type", "")) != "model":
                    continue
                key = _normalise(str(getattr(repo, "repo_id", "") or ""))
                if not key:
                    continue
                found = names.setdefault(key, [])
                for name in _snapshot_relative_names(repo):
                    if _is_checkpoint_pick_name(name) and name not in found:
                        found.append(name)
            except Exception:  # noqa: BLE001 -- one unreadable row never hides the rest
                continue
    return {key: found for key, found in names.items() if found}


def _cached_checkpoint_repo_ids(cache_scans) -> set[str]:
    held: set[str] = set()
    for scan in cache_scans or ():
        for repo in getattr(scan, "repos", ()) or ():
            try:
                if str(getattr(repo, "repo_type", "")) != "model":
                    continue
                key = _normalise(str(getattr(repo, "repo_id", "") or ""))
                if not key or key in held:
                    continue
                if repo_holds_denoiser(repo):
                    held.add(key)
                elif "modular_model_index.json" in _snapshot_relative_names(repo):
                    from core.inference.diffusion_families import retired_full_copy_base
                    if retired_full_copy_base(key) is not None:
                        held.add(key)
            except Exception:  # noqa: BLE001 -- one unreadable row never hides the rest
                continue
    return held


def _family_bases_for_names(repo_id: str, gguf_filenames: Iterable[Optional[str]]) -> set[str]:
    bases: set[str] = set()
    for name in dict.fromkeys([None, *(gguf_filenames or ())]):
        bases |= _family_bases(repo_id, name)
    return bases


def _family_bases(repo_id: str, gguf_filename: Optional[str] = None) -> set[str]:
    fam = _detect_family(repo_id, gguf_filename)
    return set() if fam is None else _bases_of(fam, repo_id, gguf_filename)


def _bases_of(fam, repo_id: str, gguf_filename: Optional[str]) -> set[str]:
    """Returns both upstream and mirror ids, as either may be what is on disk."""
    from core.inference.diffusion_families import resolve_base_repo

    bases = {resolve_base_repo(fam, None)}
    bases |= _curated_variant_bases(fam, repo_id, gguf_filename)
    # The native engine fetches VAE and encoder from their own repos; links miss older installs.
    bases |= {repo for repo, _file in _sd_cpp_component_specs(fam, repo_id, gguf_filename)}
    return _with_mirrors(bases)


def _curated_variant_bases(fam, repo_id: str, gguf_filename: Optional[str]) -> set[str]:
    """Curated bases named by the repo id or GGUF file; offline, resolve_base_repo gives only the family default."""
    family = _fold(getattr(fam, "name", "") or "")
    if not family:
        return set()
    identity = f"{_fold(repo_id)} {_fold(gguf_filename or '')}"
    hits: list[tuple[str, str]] = []
    for candidate in _curated_base_ids():
        name = _fold(candidate.rsplit("/", 1)[-1])
        if name and name.startswith(family) and name in identity:
            hits.append((candidate, name))
    # Most specific name only: "zimage" is inside "zimageturbo" and would pin the wrong base.
    names = {name for _c, name in hits}
    return {c for c, name in hits if not any(name != other and name in other for other in names)}


def _fold(text: str) -> str:
    return "".join(c for c in (text or "").lower() if c.isalnum())


def _curated_base_ids() -> set[str]:
    ids: set[str] = set()
    try:
        from core.inference.diffusion_families import _FAMILIES
        ids |= {fam.base_repo for fam in _FAMILIES if getattr(fam, "base_repo", None)}
        ids |= {b for fam in _FAMILIES for b in (getattr(fam, "named_variant_bases", ()) or ())}
    except Exception as exc:  # noqa: BLE001 -- no table means no extra candidates, as before
        logger.debug("Companion base table unavailable: %s", exc)
    ids |= _mirror_pair_ids()
    return ids


def _sd_cpp_component_specs(
    fam, repo_id: str, gguf_filename: Optional[str]
) -> set[tuple[str, str]]:
    """The filename matters: a sibling quant in the same repo is no substitute."""
    specs: set[tuple[str, str]] = set()
    try:
        from core.inference.diffusion_families import sd_cpp_text_encoder_candidates

        vae = getattr(fam, "sd_cpp_vae", None)
        if vae and vae[0]:
            specs.add((vae[0], vae[1]))
        tokenizer = getattr(fam, "sd_cpp_tokenizer", None)
        if tokenizer and tokenizer[0]:
            specs.add((tokenizer[0], tokenizer[1]))
        # Every encoder set: a renamed FLUX.2-klein 9B file has no size token, so guessing picks 4B.
        for encoder in sd_cpp_text_encoder_candidates(fam) or ():
            if encoder and encoder[0]:
                specs.add((encoder[0], encoder[1]))
    except Exception as exc:  # noqa: BLE001 -- one missing table never hides the rest
        logger.debug("sd.cpp component derivation unavailable for %s: %s", repo_id, exc)
    return specs


def required_companion_asset_files(
    cache_scans, own_files: Iterable[OwnFile] = ()
) -> dict[str, set[str]]:
    pick_names = _cached_checkpoint_pick_names(cache_scans)
    files: dict[str, set[str]] = {}
    for repo_id in _cached_model_repo_ids(cache_scans):
        for name in dict.fromkeys([None, *pick_names.get(_normalise(repo_id), [])]):
            fam = _detect_family(repo_id, name)
            if fam is None:
                continue
            for repo, filename in _sd_cpp_component_specs(fam, repo_id, name):
                if filename:
                    files.setdefault(_normalise(repo), set()).add(filename)
    for own in own_files:
        for repo, filename in _own_native_files(own):
            # A delete can only name top-level files.
            if filename and "/" not in filename:
                files.setdefault(_normalise(repo), set()).add(filename)
    return files


def _own_native_files(own: OwnFile) -> set[tuple[str, str]]:
    if own.file is None:
        return set()
    if own.kind == "image":
        return _sd_cpp_component_specs(own.family, own.folder, own.file)
    if not own.file.lower().endswith(".gguf") or not own.family.name.startswith(("ltx", "wan")):
        return set()
    try:
        from core.inference.video_sd_cpp import native_files
        return {
            (item.repo, item.filename)
            for item in native_files(own.family, own.folder, own.file)
            if not Path(item.repo).is_absolute()
        }
    except Exception as exc:  # noqa: BLE001
        logger.debug("Native files unavailable for %s: %s", own.name, exc)
        return set()


def _own_file_bases(own: OwnFile) -> set[str]:
    if own.file is None:
        return set()
    if own.kind == "video":
        from core.inference.video_families import resolve_video_base_repo
        bases = {resolve_video_base_repo(own.family, None, own.folder)}
        return _with_mirrors(bases | {repo for repo, _file in _own_native_files(own)})
    from core.inference.diffusion_compat import klein_base_for_pick
    from core.inference.diffusion_families import named_variant_base

    named = named_variant_base(own.family, own.folder, own.file) or own.family.base_repo
    try:
        by_width = klein_base_for_pick(own.family, named, own.folder, own.file, allow_network = False)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Could not read the width of %s: %s", own.name, exc)
        by_width = named
    return _bases_of(own.family, own.folder, own.file) | _with_mirrors({named, by_width})


def _own_pipeline_reads_hosted(own: OwnFile) -> bool:
    if own.file is not None:
        return False
    from core.inference.model_ids import hf_cache_repo_id

    fam = own.family
    releases = _with_mirrors({fam.base_repo, *(getattr(fam, "named_variant_bases", ()) or ())})
    return _fold(Path(hf_cache_repo_id(own.folder) or own.folder).name) in {
        _fold(r.rsplit("/", 1)[-1]) for r in releases
    }


@lru_cache(maxsize = 1)
def _video_companion_ids() -> frozenset[str]:
    ids: set[str] = set()
    for kind, fam in _family_tables():
        if kind == "video":
            pick = OwnFile("", "", "a-high_noise-Q8_0.gguf", kind, fam)
            ids |= {fam.base_repo} | {repo for repo, _file in _own_native_files(pick) if repo}
    return frozenset(_normalise(i) for i in _with_mirrors(ids))


def _detect_family(repo_id: str, gguf_filename: Optional[str]):
    try:
        from core.inference.diffusion_families import detect_family_for_pick
        return detect_family_for_pick(repo_id, gguf_filename)
    except Exception:  # noqa: BLE001
        return None


def _with_mirrors(bases: Iterable[str]) -> set[str]:
    """Includes the community repack, which upgraded installs may still load from."""
    try:
        from core.inference.diffusion_families import (
            canonical_base,
            legacy_source_repo,
            mirror_repo,
        )
    except Exception:  # noqa: BLE001
        return {b for b in bases if b}
    out: set[str] = set()
    for base in bases:
        if not base:
            continue
        out.add(base)
        upstream = canonical_base(base)
        if upstream:
            out.add(upstream)
        mirror = mirror_repo(upstream or base)
        if mirror:
            out.add(mirror)
        for candidate in (base, upstream, mirror):
            legacy = legacy_source_repo(candidate) if candidate else None
            if legacy:
                out.add(legacy)
    return out


def known_companion_base_ids() -> set[str]:
    """Not every linked id: a mis-recorded link must never make an unrelated repo deletable."""
    bases = _curated_base_ids()
    try:
        from core.inference.diffusion_families import sd_cpp_companion_only_repo_ids
        bases |= set(sd_cpp_companion_only_repo_ids())
    except Exception as exc:  # noqa: BLE001 -- one missing table never hides the rest
        logger.debug("sd.cpp companion table unavailable: %s", exc)
    # Own id only: expanding a video -FP8 repo's mirrors would make the upstream base offerable.
    return {_normalise(b) for b in _with_mirrors(bases)} | set(_hosted_component_table())


def _mirror_pair_ids() -> set[str]:
    # The whole table: an ungated pair can strand an installed checkpoint's companions too.
    try:
        from core.inference.diffusion_families import _MIRROR_PAIRS
    except Exception:  # noqa: BLE001
        return set()
    return {rid for pair in _MIRROR_PAIRS for rid in pair}


def is_companion_base(repo_id: str) -> bool:
    key = _normalise(repo_id)
    if key in known_companion_base_ids() or key in _video_companion_ids():
        return True
    # Expand identities as required_companion_bases does, or a repack copy stays deletable.
    return any(
        key in {_normalise(rid) for rid in _with_mirrors([base])}
        for bases in read_companion_links().values()
        for base in bases
    )


def _cached_model_repo_ids(cache_scans) -> list[str]:
    ids: list[str] = []
    seen: set[str] = set()
    for scan in cache_scans or ():
        for repo in getattr(scan, "repos", ()) or ():
            try:
                if str(getattr(repo, "repo_type", "")) != "model":
                    continue
                repo_id = str(getattr(repo, "repo_id", "") or "")
            except Exception:  # noqa: BLE001 -- one unreadable row never hides the rest
                continue
            key = _normalise(repo_id)
            if not repo_id or key in seen:
                continue
            seen.add(key)
            ids.append(repo_id)
    return ids


# The other released single files are a VAE and unsupported BFL packs.
_RETIRED_NON_PICK_FILES = frozenset(
    {
        "model.safetensors",
        "ae.safetensors",
        "variants/fp8r/model.safetensors",
        "variants/nvfp4/model.safetensors",
    }
)


def _retired_copy_is_self_contained(repo_id: str, cache_scans) -> bool:
    try:
        from core.inference.diffusion_families import (
            retired_copy_loads_from_disk,
            retired_full_copy_base,
        )

        if retired_full_copy_base(repo_id) is None or not retired_copy_loads_from_disk(repo_id):
            return False

        from core.inference.diffusion_content import offer_as_dit
        from core.inference.diffusion_flux3 import FLUX3_COMPONENTS
        from hub.services.models.common import _is_main_gguf_filename

        key = _normalise(repo_id)
        for scan in cache_scans or ():
            for repo in getattr(scan, "repos", ()) or ():
                if (
                    getattr(repo, "repo_type", "") != "model"
                    or _normalise(getattr(repo, "repo_id", "")) != key
                ):
                    continue
                for snapshot in (Path(repo.repo_path) / "snapshots").iterdir():
                    if not snapshot.is_dir():
                        continue
                    if not retired_copy_loads_from_disk(str(snapshot)):
                        return False
                    for path in snapshot.rglob("*"):
                        if not path.is_file() or is_appledouble_metadata(path):
                            continue
                        relative = path.relative_to(snapshot)
                        name = relative.as_posix()
                        pick = _is_main_gguf_filename(name) or (
                            path.suffix.lower() == ".safetensors"
                            and name not in _RETIRED_NON_PICK_FILES
                            and relative.parts[0] not in FLUX3_COMPONENTS
                        )
                        if pick and offer_as_dit(str(path)):
                            return False
        return True
    except Exception:  # noqa: BLE001 -- an unreadable cache keeps the dependency
        return False


def required_companion_bases(
    cache_scans,
    *,
    ignore_repo_ids: Iterable[str] = (),
    own_files: Iterable[OwnFile] = (),
) -> dict[str, set[str]]:
    ignored = {_normalise(r) for r in ignore_repo_ids}
    links = read_companion_links()
    pick_names = _cached_checkpoint_pick_names(cache_scans)
    # Denoiser-gated: a VAE-only fetch from a prequant repo cannot load, so pins nothing (#11825).
    checkpoints = _cached_checkpoint_repo_ids(cache_scans)
    required: dict[str, set[str]] = {}
    for repo_id in _cached_model_repo_ids(cache_scans):
        key = _normalise(repo_id)
        if key in ignored or key not in checkpoints:
            continue
        bases = _with_mirrors(links.get(key, ()))
        if not _retired_copy_is_self_contained(repo_id, cache_scans):
            bases |= _family_bases_for_names(repo_id, pick_names.get(key, []))
        # Compare canonical ids, or a mirror and its upstream pin each other; artifact mirrors stay separate.
        self_keys = {key} if _hosts_artifacts(repo_id) else {key, _normalise(_canonical(repo_id))}
        for base in bases:
            base_key = _normalise(base)
            if not base_key or base_key in self_keys or _normalise(_canonical(base)) in self_keys:
                continue
            required.setdefault(base_key, set()).add(repo_id)
    own_files = tuple(own_files)
    for own in own_files:
        for base in _own_file_bases(own):
            required.setdefault(_normalise(base), set()).add(own.name)
    _add_hosted_dependents(required, cache_scans, checkpoints, pick_names, ignored, own_files)
    return required


def _cached_hosted_owners(table, cache_scans) -> dict[str, set[tuple[str, str, str]]]:
    cached: dict[str, set[tuple[str, str, str]]] = {}
    for scan in cache_scans or ():
        for repo in getattr(scan, "repos", ()) or ():
            try:
                key = _normalise(str(getattr(repo, "repo_id", "") or ""))
                if str(getattr(repo, "repo_type", "")) != "model" or key not in table:
                    continue
                cached.setdefault(key, set()).update(_hosted_repo_owners(table, repo))
            except Exception:  # noqa: BLE001 -- one unreadable row never hides the rest
                continue
    return cached


def repo_is_install(repo, cache_scans) -> bool:
    if repo_holds_denoiser(repo):
        return True
    try:
        table = _hosted_component_table()
        key = _normalise(str(getattr(repo, "repo_id", "") or ""))
        families = _base_families().get(key) if key not in table else None
        if not families:
            return False
        cached = _cached_hosted_owners(table, cache_scans)
        if not _staged_pipeline(repo):
            return False
        return any(
            (r, f) in families and k == _HOSTED_DENOISER
            for owners in cached.values()
            for r, f, k in owners
        )
    except Exception:  # noqa: BLE001 -- fail closed: an unreadable cache counts as an install
        return True


def _has_whole_vae(repo) -> bool:
    """The loader's own check, or a VAE it rejects would free the hosted one."""
    from core.inference.media_locality import _component_present
    return any(
        _component_present(Path(revision.snapshot_path) / "vae")
        for revision in getattr(repo, "revisions", ()) or ()
        if getattr(revision, "snapshot_path", None)
    )


def _may_be_ltx23(repo_id: str, names: Iterable[str]) -> bool:
    from core.inference.video_families import ltx_named_version
    return any(ltx_named_version(name, repo_id) in (None, "2.3") for name in list(names) or [None])


def _add_hosted_dependents(
    required,
    cache_scans,
    checkpoints,
    pick_names,
    ignored,
    own_files = (),
) -> None:
    table = _hosted_component_table()
    if not table:
        return
    cached = _cached_hosted_owners(table, cache_scans)
    listed = {repo_key: set().union(*files.values()) for repo_key, files in table.items()}
    in_view = {(r, f) for repo_key in cached for r, f, _k in listed[repo_key]}
    denoisers = {
        (r, f) for owners in cached.values() for r, f, k in owners if k == _HOSTED_DENOISER
    }
    bases = _base_families()
    dependents: dict[str, tuple[str, set[tuple[str, str]], bool]] = {}
    whole_vaes: set[tuple[str, str]] = set()

    def depend(
        key: str,
        repo_id: str,
        families: set,
        reads_denoisers: bool,
        names: Iterable[str] = (),
    ) -> None:
        if ("video", "ltx-2") in families and _may_be_ltx23(repo_id, names):
            families = families | {_LTX23}
        shown, known, reads = dependents.get(key, (repo_id, set(), False))
        dependents[key] = (shown, known | families, reads or reads_denoisers)

    for scan in cache_scans or ():
        for repo in getattr(scan, "repos", ()) or ():
            try:
                if str(getattr(repo, "repo_type", "")) != "model":
                    continue
                repo_id = str(getattr(repo, "repo_id", "") or "")
                key = _normalise(repo_id)
                if not key or key in ignored:
                    continue
                families = bases.get(key) if key not in table else None
                if families and _has_whole_vae(repo):
                    whole_vaes |= families
                if key in checkpoints:
                    names = [
                        *pick_names.get(key, []),
                        *_video_pick_names(repo_id, _snapshot_relative_names(repo)),
                    ]
                    found = _checkpoint_families(repo_id, names)
                    depend(key, repo_id, found | (families or set()), bool(families), names)
                    continue
                if not families:
                    continue
                if not _staged_pipeline(repo):
                    continue
                if families & in_view and not families & denoisers:
                    continue
                depend(key, repo_id, families, True)
                if families & denoisers:
                    required.setdefault(key, set()).add(dependents[key][0])
            except Exception:  # noqa: BLE001
                continue
    ggufs = {
        key for key, names in pick_names.items() if any(n.lower().endswith(".gguf") for n in names)
    }
    for file in own_files:
        whole = _own_pipeline_reads_hosted(file)
        if file.file is None and not whole:
            continue
        key = os.path.join(file.folder, file.file or "")
        depend(key, key, {(file.kind, str(file.family.name))}, whole)
        dependents[key] = (file.name, *dependents[key][1:])
        if key.lower().endswith(".gguf"):
            ggufs.add(key)
    for own, (repo_id, families, reads_denoisers) in dependents.items():
        gguf = own in ggufs
        unread = set() if gguf else {_HOSTED_GGUF_VAE, _NATIVE_PART}
        if not reads_denoisers:
            unread |= {_HOSTED_DENOISER, _HOSTED_PIPELINE_ENCODER}
        mirrors = {_normalise(name) for name in _with_mirrors([own])}
        for repo_key, owners in listed.items():
            if repo_key == own:
                continue
            # Lightricks/LTX-2.5 is gated: its .safetensors file reads the parts of the mirror.
            skip = unread - {_NATIVE_PART} if repo_key in mirrors else unread
            if any(
                (r, f) in families
                and k not in skip
                and (gguf or k != _HOSTED_SPARE_VAE or (r, f) not in whole_vaes)
                for r, f, k in (cached[repo_key] if repo_key in cached else owners)
            ):
                required.setdefault(repo_key, set()).add(repo_id)


def _hosts_artifacts(repo_id: str) -> bool:
    try:
        from core.inference.diffusion_families import mirror_hosts_artifacts
        return mirror_hosts_artifacts(repo_id)
    except Exception:  # noqa: BLE001 -- no table means no artifact mirrors
        return False


def _canonical(repo_id: str) -> str:
    try:
        from core.inference.diffusion_families import canonical_base
        return canonical_base(repo_id)
    except Exception:  # noqa: BLE001
        return repo_id
