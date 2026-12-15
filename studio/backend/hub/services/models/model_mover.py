# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Move local and HF-cached models between registered custom folders."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Iterable
from dataclasses import dataclass
import errno
import filecmp
import os
from pathlib import Path
import secrets
import shutil
import stat
import tempfile
import threading
from typing import Literal, Optional

from fastapi import HTTPException
from loggers import get_logger

from hub.schemas.inventory import LocalModelInfo, MoveLocalModelResponse
from hub.services.models import (
    account_access,
    cache_inventory,
    deletion,
    downloads,
    local_inventory,
    local_model_actions,
)
from hub.storage import scan_folders
from hub.utils.host_paths import scrub_paths
from hub.utils.paths import normalize_path, resolve_cached_repo_id_case
from utils.models.model_config import (
    _detect_split_quant_root_mmproj,
    _is_mmproj,
    _local_gguf_companion_search_root,
    colocated_split_shards,
    detect_gguf_model,
    detect_mmproj_file,
)
from utils.paths.path_utils import MOVE_STAGING_PREFIX

logger = get_logger(__name__)

MOVABLE_LOCAL_SOURCES = frozenset({"hf_cache", "custom", "models_dir", "lmstudio"})
_HUB_PREFIXES = ("models--", "datasets--", "spaces--")

_move_paths_lock = threading.Lock()
_active_move_paths: set[str] = set()
_move_publish_lock = threading.Lock()
_NO_HARDLINK_ERRNOS = frozenset(
    {
        errno.EPERM,
        errno.EACCES,
        errno.EOPNOTSUPP,
        errno.ENOSYS,
        errno.EMLINK,
        getattr(errno, "ENOTSUP", errno.EOPNOTSUPP),
    }
)


@dataclass(frozen = True)
class _MovePlan:
    kind: Literal["hf_cache", "dir", "files"]
    sources: tuple[Path, ...]
    destinations: tuple[Path, ...]
    primary_destination: Path
    same_device: bool
    companion_copies: tuple[tuple[Path, Path], ...] = ()
    companion_unlinks: tuple[Path, ...] = ()


def _identity(raw: str | os.PathLike) -> str:
    return os.path.normcase(os.path.realpath(os.path.expanduser(str(raw))))


def _reserved_path_key(path: Path) -> str:
    return os.path.normcase(os.path.join(os.path.realpath(path.parent), path.name))


@contextlib.contextmanager
def _reserve_move_paths(paths: Iterable[Path]):
    keys = {_reserved_path_key(path) for path in paths}
    with _move_paths_lock:
        if keys & _active_move_paths:
            raise HTTPException(
                status_code = 409,
                detail = "A move is already in progress for this model or destination",
            )
        _active_move_paths.update(keys)
    try:
        yield
    finally:
        with _move_paths_lock:
            _active_move_paths.difference_update(keys)


@contextlib.asynccontextmanager
async def _poll_thread_lock(lock: threading.Lock):
    acquired = False
    try:
        while not lock.acquire(blocking = False):
            await asyncio.sleep(0.02)
        acquired = True
        yield
    finally:
        if acquired:
            lock.release()


@contextlib.asynccontextmanager
async def _hold_model_load_gates():
    """Hold chat/LLM, image/video, and STT load gates across the final check and commit.

    Strict lock order matches chat_media_swap and inference routes:
      1. llama_keepwarm.model_load_gate() (_load_lock)
      2. account_access.media_load_lock
      3. stt_registry._load_lock
    """
    from core.inference import stt_registry
    from core.inference.llama_keepwarm import model_load_gate

    async with (
        model_load_gate(),
        _poll_thread_lock(account_access.media_load_lock),
        _poll_thread_lock(stt_registry._load_lock),
    ):
        yield


def _hf_repo_dir_for_path(path: Path) -> Optional[Path]:
    for candidate in (path, *path.parents):
        if candidate.name.startswith("models--"):
            return candidate
    return None


async def _listed_row_for_move(
    path: str, row_id: Optional[str] = None
) -> tuple[LocalModelInfo, Path]:
    if not path or not path.strip():
        raise HTTPException(status_code = 400, detail = "path is required")
    wanted = _identity(path)
    requested_repo = _hf_repo_dir_for_path(Path(os.path.expanduser(normalize_path(path.strip()))))
    wanted_repo = _identity(requested_repo) if requested_repo is not None else None

    listing = await local_inventory.list_local_models_response()

    def _matches_row(row: LocalModelInfo) -> bool:
        if not row.path:
            return False
        if row_id is not None and row_id not in (row.id, row.load_id):
            return False
        if _identity(row.path) == wanted:
            return True
        if row.source == "hf_cache":
            row_repo = _hf_repo_dir_for_path(Path(row.path))
            if row_repo is not None:
                row_repo_id = _identity(row_repo)
                if row_repo_id == wanted or (
                    wanted_repo is not None and row_repo_id == wanted_repo
                ):
                    return True
        return False

    matches = [row for row in listing.models if _matches_row(row)]
    # Management-only cache rows are intentionally absent from the local model list.
    if not matches and requested_repo is not None and wanted_repo == wanted:
        for list_cached in (
            cache_inventory.list_cached_models_response,
            cache_inventory.list_cached_gguf_response,
        ):
            for cached in (await list_cached())["cached"]:
                cache_path = cached.get("cache_path")
                repo_id = cached.get("repo_id")
                if not cache_path or not repo_id or _identity(cache_path) != wanted:
                    continue
                if row_id is not None and row_id not in (repo_id, cached.get("load_id")):
                    continue
                return LocalModelInfo(
                    id = repo_id,
                    model_id = repo_id,
                    load_id = cached.get("load_id") or repo_id,
                    display_name = repo_id,
                    path = cache_path,
                    source = "hf_cache",
                ), Path(cache_path)
    if not matches:
        raise HTTPException(status_code = 404, detail = "Model not found on device")

    movable = [row for row in matches if row.source in MOVABLE_LOCAL_SOURCES]
    if not movable:
        source_name = matches[0].source
        raise HTTPException(
            status_code = 400,
            detail = f"Models from '{source_name}' cannot be moved between folders",
        )

    chosen = movable[0]
    if chosen.source == "hf_cache":
        repo_dir = requested_repo or _hf_repo_dir_for_path(Path(chosen.path))
        if repo_dir is None:
            raise HTTPException(
                status_code = 400,
                detail = "Could not locate Hugging Face repository folder to move",
            )
        return chosen, repo_dir
    return chosen, Path(chosen.path)


def _hf_cache_destination_roots() -> list[Path]:
    sources = local_inventory._local_inventory_sources()
    roots: list[Path] = []
    for hf_root in (sources.hf_cache_dir, *sources.known_hf_caches):
        if hf_root is not None and str(hf_root):
            roots.append(Path(hf_root).expanduser())
    return roots


def _allowed_destination_roots(
    custom_folders: list[dict], *, allow_hf_cache: bool = True
) -> list[Path]:
    roots: list[Path] = []
    for folder in custom_folders:
        raw = str(folder.get("path") or "").strip()
        if raw:
            roots.append(Path(normalize_path(raw)).expanduser())
    if allow_hf_cache:
        roots.extend(_hf_cache_destination_roots())
    return roots


def _validate_destination_dir(
    destination_dir: str,
    custom_folders: list[dict],
    *,
    allow_hf_cache: bool = True,
) -> Path:
    if not destination_dir or not destination_dir.strip():
        raise HTTPException(status_code = 400, detail = "destination_dir is required")
    normalized = os.path.realpath(os.path.expanduser(normalize_path(destination_dir.strip())))
    if scan_folders.is_denied_system_path(normalized):
        raise HTTPException(
            status_code = 400, detail = "Destination folder is inside a protected system path"
        )
    if scan_folders.contains_sensitive_path_component(normalized):
        raise HTTPException(
            status_code = 400, detail = "Credential or configuration directories are not allowed"
        )
    allowed_ids = {
        _identity(root)
        for root in _allowed_destination_roots(custom_folders, allow_hf_cache = allow_hf_cache)
    }
    dst = Path(normalized)
    dst_id = _identity(dst)
    if dst_id not in allowed_ids:
        if not allow_hf_cache:
            hf_ids = {_identity(root) for root in _hf_cache_destination_roots()}
            if dst_id in hf_ids:
                raise HTTPException(
                    status_code = 400,
                    detail = "Only Hugging Face cache models can be moved into the Hugging Face cache folder; choose a custom model folder instead",
                )
            raise HTTPException(
                status_code = 400,
                detail = "Destination must be a registered custom folder",
            )
        raise HTTPException(
            status_code = 400,
            detail = "Destination must be a registered custom folder or Hugging Face cache folder",
        )
    if not dst.exists() or not dst.is_dir():
        raise HTTPException(
            status_code = 400, detail = "Destination folder does not exist or is not a directory"
        )
    if local_inventory._is_model_directory_for_scan(
        dst, entry_limit = local_inventory._MAX_CUSTOM_FOLDER_ENTRIES
    ):
        raise HTTPException(
            status_code = 400, detail = "Choose a destination folder that is not itself a model."
        )
    if not os.access(dst, os.W_OK):
        raise HTTPException(status_code = 400, detail = "Destination folder is not writable")
    return dst


def _stt_blocks_move(path: str) -> bool:
    try:
        from core.inference import stt_registry
        resident = stt_registry.resident()
    except Exception:  # noqa: BLE001 -- unavailable STT registry is not resident
        return False
    model = resident.get("model") if isinstance(resident, dict) else None
    if not model:
        return False
    if deletion._loaded_id_matches_repo(str(model), path):
        return True
    engine = resident.get("engine")
    if engine == "mtmd":
        from core.inference.stt_mtmd_sidecar import MTMD_STT_MODELS
        spec = MTMD_STT_MODELS.get(model)
        repo = spec.repo if spec else None
    elif engine == "gguf":
        from core.inference.stt_ggml_sidecar import GGML_STT_REPOS
        repo = GGML_STT_REPOS.get(model)
    elif engine == "transformers":
        from core.inference.stt_sidecar import resolve_model_repo
        repo = resolve_model_repo(model)
    else:
        return False
    return bool(repo and deletion._loaded_id_matches_repo(repo, path))


def _check_load_guards(spellings: tuple[str, ...]) -> Optional[str]:
    blocked = local_model_actions._load_state_blocks_delete(spellings)
    if blocked:
        return blocked.replace("deleting", "moving")
    for path in spellings:
        if deletion._audio_cpp_blocks_delete(path) or _stt_blocks_move(path):
            return "Unload the audio model before moving"
    return None


async def _recheck_load_guards(spellings: tuple[str, ...], *, context: str) -> None:
    try:
        blocks = await asyncio.to_thread(_check_load_guards, spellings)
    except Exception as e:
        logger.warning("Load-state %s failed for model move: %s", context, scrub_paths(e))
        raise HTTPException(status_code = 503, detail = deletion._LOAD_STATE_UNVERIFIABLE_DETAIL)
    if blocks:
        raise HTTPException(status_code = 409, detail = blocks)


def _invalidate_model_indexes() -> None:
    cache_inventory.invalidate_hf_cache_scans()
    try:
        from core.inference.local_model_resolver import invalidate_index
        invalidate_index()
    except Exception:  # noqa: BLE001 -- best-effort resolver invalidation
        pass
    try:
        from core.inference.media_model_index import invalidate_index as invalidate_media_index
        invalidate_media_index()
    except Exception:  # noqa: BLE001 -- best-effort media index invalidation
        pass


def _reject_protected_or_invalid_target(
    src_target: Path, dst_parent: Path, protected: set[str]
) -> None:
    if src_target.is_symlink():
        raise HTTPException(
            status_code = 400,
            detail = "Cannot move a symbolic link alias; move the target model folder instead",
        )
    resolved = _identity(src_target)
    for root in protected:
        if resolved == root or root.startswith(resolved.rstrip(os.sep) + os.sep):
            raise HTTPException(
                status_code = 400,
                detail = "This model is a scanned folder itself and cannot be moved",
            )
    if _identity(src_target.parent) == _identity(dst_parent):
        raise HTTPException(status_code = 400, detail = "Model is already in that folder")
    if src_target.is_dir():
        dst_id = _identity(dst_parent)
        if dst_id == resolved or dst_id.startswith(resolved.rstrip(os.sep) + os.sep):
            raise HTTPException(status_code = 400, detail = "Cannot move a model into itself")


def _prune_empty_parents(start_parent: Path, protected: set[str]) -> None:
    try:
        parent = Path(os.path.realpath(start_parent))
    except OSError:
        return
    while _identity(parent) not in protected and parent != parent.parent:
        try:
            parent.rmdir()
        except OSError:
            break
        parent = parent.parent


def _is_dir_if_present(path: Path) -> bool:
    # Path.is_dir() suppresses even permission and I/O errors on Python 3.14.
    try:
        return stat.S_ISDIR(path.stat().st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return False


def _raise_walk_error(exc: OSError) -> None:
    raise exc


def _collect_other_hub_inodes(src_repo_real: Path) -> Optional[set[tuple[int, int]]]:
    hub_dir = src_repo_real.parent
    referenced: set[tuple[int, int]] = set()
    try:
        siblings = list(hub_dir.iterdir())
    except OSError:
        return None
    walk_failed = False

    def _on_walk_error(_exc: OSError) -> None:
        nonlocal walk_failed
        walk_failed = True

    for sibling in siblings:
        if sibling.name == src_repo_real.name or not sibling.name.startswith(_HUB_PREFIXES):
            continue
        try:
            if not _is_dir_if_present(sibling):
                continue
        except OSError:
            return None
        for sub_name in ("blobs", "snapshots"):
            sub_dir = sibling / sub_name
            try:
                if not _is_dir_if_present(sub_dir):
                    continue
            except OSError:
                return None
            for root, _dirs, files in os.walk(sub_dir, onerror = _on_walk_error):
                if walk_failed:
                    return None
                for fname in files:
                    fpath = Path(root) / fname
                    try:
                        st = os.stat(fpath)
                    except OSError as exc:
                        if exc.errno in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
                            continue
                        return None
                    if stat.S_ISREG(st.st_mode):
                        referenced.add((st.st_dev, st.st_ino))
            if walk_failed:
                return None
    return referenced


def _publish_file_no_replace(src_file: Path, dst_file: Path) -> None:
    conflict_detail = f"A file named '{dst_file.name}' already exists in the destination"
    if src_file.is_symlink():
        with _move_publish_lock:
            if dst_file.exists() or dst_file.is_symlink():
                raise HTTPException(status_code = 409, detail = conflict_detail)
            os.rename(src_file, dst_file)
        return
    try:
        os.link(src_file, dst_file)
    except FileExistsError:
        raise HTTPException(status_code = 409, detail = conflict_detail)
    except OSError as exc:
        if exc.errno == errno.EXDEV:
            raise
        if exc.errno in _NO_HARDLINK_ERRNOS:
            with _move_publish_lock:
                if dst_file.exists() or dst_file.is_symlink():
                    raise HTTPException(status_code = 409, detail = conflict_detail)
                os.rename(src_file, dst_file)
            return
        raise
    try:
        src_file.unlink()
    except OSError:
        dst_file.unlink(missing_ok = True)
        raise


def _publish_dir_no_replace(src_dir: Path, dst_dir: Path) -> None:
    conflict_detail = f"A model folder named '{dst_dir.name}' already exists in the destination"
    with _move_publish_lock:
        if dst_dir.exists() or dst_dir.is_symlink():
            raise HTTPException(status_code = 409, detail = conflict_detail)
        try:
            os.rename(src_dir, dst_dir)
        except FileExistsError:
            raise HTTPException(status_code = 409, detail = conflict_detail)
        except OSError as exc:
            if exc.errno in (errno.EEXIST, errno.ENOTEMPTY, errno.ENOTDIR, errno.EISDIR):
                raise HTTPException(status_code = 409, detail = conflict_detail)
            raise


def _move_same_device_files_no_replace(pairs: list[tuple[Path, Path]]) -> None:
    linked: list[tuple[Path, Path]] = []
    use_rename_fallback = False
    try:
        for src_file, dst_file in pairs:
            if src_file.is_symlink():
                use_rename_fallback = True
                break
            try:
                os.link(src_file, dst_file)
            except FileExistsError:
                raise HTTPException(
                    status_code = 409,
                    detail = f"A file named '{dst_file.name}' already exists in the destination",
                )
            except OSError as exc:
                if exc.errno in _NO_HARDLINK_ERRNOS:
                    use_rename_fallback = True
                    break
                raise
            linked.append((src_file, dst_file))
    except BaseException:
        for _src, dst in linked:
            dst.unlink(missing_ok = True)
        raise

    if use_rename_fallback:
        for _src, dst in linked:
            dst.unlink(missing_ok = True)
        with _move_publish_lock:
            for _src_file, dst_file in pairs:
                if dst_file.exists() or dst_file.is_symlink():
                    raise HTTPException(
                        status_code = 409,
                        detail = f"A file named '{dst_file.name}' already exists in the destination",
                    )
            moved: list[tuple[Path, Path]] = []
            try:
                for src_file, dst_file in pairs:
                    os.rename(src_file, dst_file)
                    moved.append((src_file, dst_file))
            except BaseException:
                for orig_file, new_file in reversed(moved):
                    try:
                        if (new_file.exists() or new_file.is_symlink()) and not (
                            orig_file.exists() or orig_file.is_symlink()
                        ):
                            os.rename(new_file, orig_file)
                    except OSError:
                        pass
                raise
        return

    unlinked: list[tuple[Path, Path]] = []
    try:
        for src_file, dst_file in pairs:
            src_file.unlink()
            unlinked.append((src_file, dst_file))
    except OSError:
        for orig_file, new_file in reversed(unlinked):
            try:
                if not (orig_file.exists() or orig_file.is_symlink()):
                    os.link(new_file, orig_file)
            except OSError:
                pass
        for _src_file, dst_file in pairs:
            try:
                dst_file.unlink(missing_ok = True)
            except OSError:
                pass
        raise


def _files_identical(path_a: Path, path_b: Path) -> bool:
    try:
        if path_a.is_symlink() or path_b.is_symlink():
            return False
        st_a = path_a.stat()
        st_b = path_b.stat()
    except OSError:
        return False
    if not stat.S_ISREG(st_a.st_mode) or not stat.S_ISREG(st_b.st_mode):
        return False
    if st_a.st_dev == st_b.st_dev and st_a.st_ino == st_b.st_ino:
        return True
    if st_a.st_size != st_b.st_size:
        return False
    try:
        return filecmp.cmp(str(path_a), str(path_b), shallow = False)
    except OSError:
        return False


def _companion_used_by_sibling_gguf(companion: Path, moving_sources: tuple[Path, ...]) -> bool:
    moving_ids = {_identity(src) for src in moving_sources}
    comp_id = _identity(companion)
    try:
        entries = list(companion.parent.iterdir())
    except OSError:
        return True
    for entry in entries:
        try:
            if _is_dir_if_present(entry):
                weight = detect_gguf_model(str(entry))
                if weight:
                    detected = _projector_entry(entry, weight)
                    if detected and _identity(detected) == comp_id:
                        return True
                continue
            if entry.suffix.lower() != ".gguf":
                continue
        except OSError:
            return True
        if _identity(entry) in moving_ids or _is_mmproj(entry.name):
            continue
        try:
            detected = detect_mmproj_file(str(entry))
        except Exception:  # noqa: BLE001 -- fail closed when sibling inspection errors
            return True
        if detected and _identity(detected) == comp_id:
            return True
    return False


def _projector_entry(selected: Path, weight: str) -> Optional[str]:
    root = _local_gguf_companion_search_root(str(selected), weight)
    return detect_mmproj_file(
        weight, search_root = root, preserve_entry = True
    ) or _detect_split_quant_root_mmproj(weight, preserve_entry = True)


def _discover_gguf_companions(
    source_target: Path, moving_shards: tuple[Path, ...], dst_parent: Path
) -> tuple[list[Path], list[tuple[Path, Path]], list[Path]]:
    extra_move_sources: list[Path] = []
    companion_copies: list[tuple[Path, Path]] = []
    companion_unlinks: list[Path] = []
    if source_target.suffix.lower() != ".gguf" or _is_mmproj(source_target.name):
        return extra_move_sources, companion_copies, companion_unlinks

    try:
        found = _projector_entry(source_target, str(source_target))
    except Exception:  # noqa: BLE001 -- do not fail weight move if optional companion probe errors
        found = None
    if not found:
        return extra_move_sources, companion_copies, companion_unlinks

    comp = Path(found)
    if not comp.is_file():
        return extra_move_sources, companion_copies, companion_unlinks
    moving_ids = {_identity(src) for src in moving_shards}
    if _identity(comp) in moving_ids:
        return extra_move_sources, companion_copies, companion_unlinks

    dst_comp = dst_parent / comp.name
    same_parent = (
        _identity(comp.parent) == _identity(source_target.parent) and not comp.is_symlink()
    )
    shared = (not same_parent) or _companion_used_by_sibling_gguf(comp, moving_shards)

    if dst_comp.exists() or dst_comp.is_symlink():
        if _files_identical(comp, dst_comp):
            if not shared:
                companion_unlinks.append(comp)
        else:
            raise HTTPException(
                status_code = 409,
                detail = f"A file named '{dst_comp.name}' already exists in the destination",
            )
    else:
        if shared:
            companion_copies.append((comp, dst_comp))
        else:
            extra_move_sources.append(comp)
    return extra_move_sources, companion_copies, companion_unlinks


def _shared_companion_copies(
    selected: Path, weight: str, dst_parent: Path, *, directory: bool
) -> list[tuple[Path, Path]]:
    from utils.models.model_config import detect_dflash_file, detect_dspark_file, detect_mtp_file

    # A sibling quant can use the same drafter. Keep the original and publish a copy.
    root = _local_gguf_companion_search_root(str(selected), weight)
    companions: list[Path] = []
    if directory:
        projector = _projector_entry(selected, weight)
        if projector and Path(projector).parent == selected.parent.resolve():
            companions.append(Path(projector))
    if not directory:
        from core.export.drafter_export import (
            DRAFTER_MANIFEST,
            eagle3_sidecar_path,
            gguf_drafter_sidecar,
        )
        if gguf_drafter_sidecar(weight):
            companions.append(Path(weight).parent / DRAFTER_MANIFEST)
            eagle = eagle3_sidecar_path(weight)
            if eagle:
                companions.extend(colocated_split_shards(Path(eagle))[0])
    for detect in (detect_mtp_file, detect_dspark_file, detect_dflash_file):
        found = detect(weight, search_root = root)
        if not found:
            continue
        drafter = Path(found)
        if directory and drafter.is_relative_to(selected.resolve()):
            continue
        shards, complete = colocated_split_shards(drafter)
        if (
            not complete
            or drafter.suffix.lower() != ".gguf"
            or (drafter.parent.name.lower() == "mtp" and drafter.stem.lower().endswith("-mtp"))
        ):
            raise HTTPException(
                status_code = 409,
                detail = "Move the model folder together with its speculative drafter.",
            )
        companions.extend(shards)

    copies = []
    for companion in dict.fromkeys(companions):
        dst = dst_parent / companion.name
        if dst.exists() or dst.is_symlink():
            if _files_identical(companion, dst):
                continue
            raise HTTPException(
                status_code = 409,
                detail = f"A file named '{dst.name}' already exists in the destination",
            )
        copies.append((companion, dst))
    return copies


def _directory_companion_copies(src: Path, dst_parent: Path) -> tuple[tuple[Path, Path], ...]:
    weight = detect_gguf_model(str(src))
    if not weight:
        return ()
    return tuple(_shared_companion_copies(src, weight, dst_parent, directory = True))


def _rebased_symlink_target(
    src_link: Path, src_real: Path, dst_link: Path, dst_root: Path
) -> tuple[str, Path]:
    raw_target = os.readlink(src_link)
    link_parent_real = Path(os.path.realpath(src_link.parent))
    resolved = Path(
        os.path.normpath(
            raw_target
            if os.path.isabs(raw_target)
            else os.path.join(str(link_parent_real), raw_target)
        )
    )
    if resolved == src_real or resolved.is_relative_to(src_real):
        rel_inside = resolved.relative_to(src_real)
        new_dst_target = dst_root / rel_inside
        return os.path.relpath(new_dst_target, dst_link.parent), resolved
    if os.path.isabs(raw_target):
        return raw_target, resolved
    return str(resolved), resolved


def _copy_dir_rebasing_symlinks(
    src_dir: Path,
    dst_dir: Path,
    *,
    src_root: Optional[Path] = None,
    dst_root: Optional[Path] = None,
) -> None:
    src_real = src_root or src_dir.resolve()
    target_root = dst_root or dst_dir
    dst_dir.mkdir(mode = 0o700, parents = True, exist_ok = False)
    directory_metadata = []

    def _copy_symlink(src_entry: Path, dst_entry: Path) -> None:
        rebased_target, resolved = _rebased_symlink_target(
            src_entry, src_real, dst_entry, target_root
        )
        is_dir = False
        try:
            is_dir = resolved.is_dir() or src_entry.is_dir()
        except OSError:
            is_dir = False
        try:
            os.symlink(rebased_target, dst_entry, target_is_directory = is_dir)
        except OSError:
            if resolved.is_file():
                shutil.copy2(resolved, dst_entry)
            else:
                raise HTTPException(
                    status_code = 400,
                    detail = "Destination folder does not support symbolic links required by this model directory",
                )

    for root, dirs, files in os.walk(src_dir, onerror = _raise_walk_error, followlinks = False):
        root_path = Path(root)
        rel_root = root_path.relative_to(src_dir)
        dst_root_dir = dst_dir / rel_root
        directory_metadata.append((root_path, dst_root_dir))

        next_dirs: list[str] = []
        for dname in dirs:
            src_sub = root_path / dname
            dst_sub = dst_root_dir / dname
            if src_sub.is_symlink():
                _copy_symlink(src_sub, dst_sub)
            else:
                dst_sub.mkdir(parents = True, exist_ok = True)
                next_dirs.append(dname)
        dirs[:] = next_dirs

        for fname in files:
            src_file = root_path / fname
            dst_file = dst_root_dir / fname
            if src_file.is_symlink():
                _copy_symlink(src_file, dst_file)
            else:
                shutil.copy2(src_file, dst_file)

    for source, dest in reversed(directory_metadata):
        shutil.copystat(source, dest)


def _collect_dir_symlink_rewrites(
    src_dir: Path, dst_dir: Path
) -> list[tuple[Path, str, str, bool]]:
    src_real = src_dir.resolve()
    rewrites: list[tuple[Path, str, str, bool]] = []
    for root, dirs, files in os.walk(src_dir, onerror = _raise_walk_error, followlinks = False):
        root_path = Path(root)
        rel_root = root_path.relative_to(src_dir)
        dst_root_dir = dst_dir / rel_root
        next_dirs: list[str] = []
        for dname in dirs:
            src_sub = root_path / dname
            if src_sub.is_symlink():
                original_target = os.readlink(src_sub)
                rebased, resolved = _rebased_symlink_target(
                    src_sub, src_real, dst_root_dir / dname, dst_dir
                )
                if rebased != original_target:
                    is_dir = False
                    try:
                        is_dir = resolved.is_dir() or src_sub.is_dir()
                    except OSError:
                        is_dir = False
                    rewrites.append((dst_root_dir / dname, original_target, rebased, is_dir))
            else:
                next_dirs.append(dname)
        dirs[:] = next_dirs
        for fname in files:
            src_file = root_path / fname
            if src_file.is_symlink():
                original_target = os.readlink(src_file)
                rebased, resolved = _rebased_symlink_target(
                    src_file, src_real, dst_root_dir / fname, dst_dir
                )
                if rebased != original_target:
                    is_dir = False
                    try:
                        is_dir = resolved.is_dir() or src_file.is_dir()
                    except OSError:
                        is_dir = False
                    rewrites.append((dst_root_dir / fname, original_target, rebased, is_dir))
    return rewrites


def _preflight_dir_symlink_rewrites(
    probe_parent: Path, rewrites: list[tuple[Path, str, str, bool]]
) -> None:
    if not rewrites:
        return
    seen_kinds: dict[bool, str] = {}
    for _dst_link, _orig_target, rebased_target, is_dir in rewrites:
        seen_kinds.setdefault(is_dir, rebased_target)
    for is_dir, target_hint in seen_kinds.items():
        probe = probe_parent / f"{MOVE_STAGING_PREFIX}symlink-probe-{secrets.token_hex(6)}"
        try:
            os.symlink(target_hint, probe, target_is_directory = is_dir)
        except OSError:
            raise HTTPException(
                status_code = 400,
                detail = "Destination folder does not support symbolic links required by this model directory",
            )
        finally:
            probe.unlink(missing_ok = True)


def _replace_symlink(link_path: Path, target: str, is_dir: bool) -> None:
    tmp_link = link_path.parent / f"{MOVE_STAGING_PREFIX}link-{secrets.token_hex(6)}"
    try:
        os.symlink(target, tmp_link, target_is_directory = is_dir)
    except BaseException:
        tmp_link.unlink(missing_ok = True)
        raise
    try:
        os.replace(tmp_link, link_path)
    except OSError:
        if is_dir:
            try:
                link_path.unlink()
                os.rename(tmp_link, link_path)
                return
            except BaseException:
                tmp_link.unlink(missing_ok = True)
                raise
        tmp_link.unlink(missing_ok = True)
        raise


def _apply_dir_symlink_rewrites(rewrites: list[tuple[Path, str, str, bool]]) -> None:
    applied: list[tuple[Path, str, bool]] = []
    try:
        for dst_link, original_target, rebased_target, is_dir in rewrites:
            _replace_symlink(dst_link, rebased_target, is_dir)
            applied.append((dst_link, original_target, is_dir))
    except BaseException:
        for dst_link, original_target, is_dir in reversed(applied):
            try:
                _replace_symlink(dst_link, original_target, is_dir)
            except OSError as exc:
                logger.warning(
                    "Failed to restore original symlink target after rewrite rollback (%s): %s",
                    scrub_paths(dst_link),
                    scrub_paths(exc),
                )
        raise


def _preflight_leave_symlink(source_parent: Path, target_hint: Path, *, is_dir: bool) -> None:
    probe = source_parent / f".unsloth-symlink-probe-{secrets.token_hex(6)}"
    try:
        os.symlink(target_hint, probe, target_is_directory = is_dir)
    except OSError:
        raise HTTPException(
            status_code = 400,
            detail = "Cannot create compatibility symlinks in the original folder on this system or filesystem; disable 'Leave a symlink' to move the model",
        )
    finally:
        probe.unlink(missing_ok = True)


def _create_compatibility_symlinks(links: Iterable[tuple[Path, Path, bool]]) -> bool:
    created: list[Path] = []
    try:
        for dst_target, src_link, is_dir in links:
            os.symlink(dst_target.resolve(), src_link, target_is_directory = is_dir)
            created.append(src_link)
        return True
    except OSError as exc:
        for link in reversed(created):
            link.unlink(missing_ok = True)
        logger.warning(
            "Moved model successfully but failed to create compatibility symlink: %s",
            scrub_paths(exc),
        )
        return False


def _has_engram_tables(repo: Path) -> bool:
    from core.inference.engram_tables import cached_engram_tables
    snapshots = repo / "snapshots"
    return _is_dir_if_present(snapshots) and any(
        cached_engram_tables(snapshot) for snapshot in snapshots.iterdir()
    )


def _check_cache_destination(row: LocalModelInfo, src: Path, dst_parent: Path) -> None:
    from utils.hidden_models import is_decision_api_model, is_selected_embedder
    from utils.hf_cache_settings import active_hf_hub_cache
    from utils.utils import _hf_cache_roots

    from hub.utils.hf_cache_state import hf_cache_roots

    repo_id = row.model_id
    if _identity(dst_parent) == _identity(active_hf_hub_cache()):
        return
    if deletion._companion_share_blocks_delete(repo_id):
        raise HTTPException(
            status_code = 409,
            detail = "Other installed models need these shared files. Select 'Leave a symlink in the original folder' to keep them available.",
        )
    if is_decision_api_model(repo_id):
        roots = [active_hf_hub_cache()]
    elif is_selected_embedder(repo_id):
        roots = _hf_cache_roots()
    elif not local_inventory._filter_hidden_models([row]) or _has_engram_tables(src):
        roots = hf_cache_roots()
    else:
        return
    if not any(_identity(dst_parent) == _identity(root) for root in roots):
        raise HTTPException(
            status_code = 409,
            detail = "This model loads from the cache. Select 'Leave a symlink in the original folder' to keep it available.",
        )


def _check_download_state(repo: Path, repo_id: str) -> None:
    from hub.utils import download_manifest, hf_cache_state, inventory_scan

    # Resume state is keyed by cache root. Even a single interrupted quant matters.
    if (
        hf_cache_state.repo_cache_dir_has_incomplete_blobs(repo)
        or download_manifest.has_cancel_marker("model", repo_id, hub_cache = repo.parent)
        or any(download_manifest.iter_variant_markers("model", repo_id, hub_cache = repo.parent))
        or inventory_scan._manifest_partial("model", repo_id, repo_cache_dir = repo)
        or any(
            inventory_scan._manifest_partial("model", repo_id, variant, repo_cache_dir = repo)
            for variant, _ in download_manifest.iter_variant_manifests(
                "model", repo_id, hub_cache = repo.parent
            )
        )
    ):
        raise HTTPException(
            status_code = 409,
            detail = "Finish or remove the incomplete download before moving this model.",
        )


def _check_audio_package(weight: Path) -> None:
    from core.inference import audio_cpp_models, audio_cpp_spec_packages

    header = audio_cpp_models.read_local_header(weight)
    specs = list(audio_cpp_models.runtime_specs().values())
    if header and header.spec:
        specs.append(header.spec)
    for spec in specs:
        for package in audio_cpp_spec_packages.spec_packages(spec):
            if len(package.files) < 2:
                continue
            paths = [
                Path(audio_cpp_spec_packages._local(package.strip_prefix, name))
                for name in package.files
            ]
            for member in paths:
                if member.name.lower() != weight.name.lower() or len(member.parts) > len(
                    weight.parents
                ):
                    continue
                root = weight.parents[len(member.parts) - 1]
                if root / member == weight and all((root / part).is_file() for part in paths):
                    raise HTTPException(
                        status_code = 409,
                        detail = "Move the complete audio model folder to keep its package files together.",
                    )


def _check_local_adapter_paths(src: Path) -> None:
    from utils.models.model_config import get_base_model_from_lora
    for root, _, files in os.walk(src, onerror = _raise_walk_error):
        if "adapter_config.json" not in files:
            continue
        base = get_base_model_from_lora(root)
        if isinstance(base, str) and os.path.isabs(base) and Path(base).is_relative_to(src):
            raise HTTPException(
                status_code = 409,
                detail = "An adapter refers to a base model inside this folder. Leave a symlink in the original folder to preserve the reference.",
            )


def _check_dependent_adapters(sources: tuple[Path, ...]) -> None:
    from utils.models.gguf_lora import is_adapter_gguf, resolve_gguf_lora
    moving = {_identity(path) for path in sources}
    for sibling in sources[0].parent.iterdir():
        if sibling.suffix.lower() != ".gguf" or sibling in sources or not is_adapter_gguf(sibling):
            continue
        adapter = resolve_gguf_lora(sibling)
        if adapter and adapter.base_gguf and _identity(adapter.base_gguf) in moving:
            raise HTTPException(
                status_code = 409,
                detail = "A LoRA adapter in this folder needs this base model. Move the folder together or leave a symbolic link.",
            )


def _prepare_move_plan(
    row: LocalModelInfo, source_target: Path, dst_parent: Path, protected: set[str]
) -> _MovePlan:
    if not source_target.exists() and not source_target.is_symlink():
        raise HTTPException(status_code = 404, detail = "Model not found on device")
    _reject_protected_or_invalid_target(source_target, dst_parent, protected)

    if row.source == "hf_cache":
        if not source_target.is_dir():
            raise HTTPException(
                status_code = 400, detail = "Hugging Face model path is not a directory"
            )
        dst_repo = dst_parent / source_target.name
        if dst_repo.exists() or dst_repo.is_symlink():
            raise HTTPException(
                status_code = 409,
                detail = f"A model folder named '{source_target.name}' already exists in the destination",
            )
        return _MovePlan(
            kind = "hf_cache",
            sources = (source_target,),
            destinations = (dst_repo,),
            primary_destination = dst_repo,
            same_device = False,
        )

    if source_target.is_dir():
        dst_dir = dst_parent / source_target.name
        if dst_dir.exists() or dst_dir.is_symlink():
            raise HTTPException(
                status_code = 409,
                detail = f"A model folder named '{source_target.name}' already exists in the destination",
            )
        try:
            same_device = os.stat(source_target).st_dev == os.stat(dst_parent).st_dev
        except OSError:
            same_device = False
        return _MovePlan(
            kind = "dir",
            sources = (source_target,),
            destinations = (dst_dir,),
            primary_destination = dst_dir,
            companion_copies = _directory_companion_copies(source_target, dst_parent),
            same_device = same_device,
        )

    if source_target.is_file():
        if source_target.suffix.lower() == ".gguf":
            from utils.models.gguf_lora import (
                _base_from_stamp,
                read_gguf_lora_keys,
                resolve_gguf_lora,
            )

            _check_audio_package(source_target)
            adapter = resolve_gguf_lora(source_target)
            if adapter and adapter.base_gguf:
                destination_base = _base_from_stamp(
                    dst_parent / source_target.name, read_gguf_lora_keys(source_target)
                )
                if not destination_base or _identity(destination_base) != _identity(
                    adapter.base_gguf
                ):
                    raise HTTPException(
                        status_code = 409,
                        detail = "Moving this LoRA adapter alone would disconnect it from its base model. Move the folder containing both files instead.",
                    )
        shards, _complete = colocated_split_shards(source_target)
        moving_shards = tuple(shards or [source_target])
        if source_target.suffix.lower() == ".gguf":
            from core.inference.video_moe_pair import moe_partner_filename
            partner_name = moe_partner_filename(source_target.name)
            if partner_name and (partner := source_target.with_name(partner_name)).is_file():
                partner_shards, _ = colocated_split_shards(partner)
                moving_shards += tuple(partner_shards or [partner])
        extra_move_sources, companion_copies, companion_unlinks = _discover_gguf_companions(
            source_target, moving_shards, dst_parent
        )
        if source_target.suffix.lower() == ".gguf":
            companion_copies.extend(
                _shared_companion_copies(
                    source_target, str(moving_shards[0]), dst_parent, directory = False
                )
            )
        sources = (*moving_shards, *extra_move_sources)
        destinations = tuple(dst_parent / shard.name for shard in sources)
        for dst_file in destinations:
            if dst_file.exists() or dst_file.is_symlink():
                raise HTTPException(
                    status_code = 409,
                    detail = f"A file named '{dst_file.name}' already exists in the destination",
                )
        try:
            # Staging materializes linked shards whose relative targets would break on rename.
            same_device = os.stat(source_target.parent).st_dev == os.stat(
                dst_parent
            ).st_dev and not any(shard.is_symlink() for shard in moving_shards)
        except OSError:
            same_device = False
        return _MovePlan(
            kind = "files",
            sources = sources,
            destinations = destinations,
            primary_destination = dst_parent / source_target.name,
            same_device = same_device,
            companion_copies = tuple(companion_copies),
            companion_unlinks = tuple(companion_unlinks),
        )

    raise HTTPException(status_code = 404, detail = "Model not found on device")


def _publish_snapshot_blob(blob: Path, entry: Path, active_cache: bool) -> None:
    # Local media loaders require GGUF files to resolve inside the snapshot.
    if not active_cache and entry.suffix.lower() == ".gguf":
        try:
            os.link(blob, entry)
        except OSError as exc:
            if exc.errno not in _NO_HARDLINK_ERRNOS:
                raise
            shutil.copy2(blob, entry)
    else:
        os.symlink(os.path.relpath(blob, entry.parent), entry)


def _stage_hf_repo_blocking(
    src_repo: Path, dst_parent: Path
) -> tuple[Path, Path, Path, list[tuple[Path, tuple[int, int]]]]:
    if not src_repo.exists() and not src_repo.is_symlink():
        raise HTTPException(status_code = 404, detail = "Model not found on device")
    if not src_repo.is_dir():
        raise HTTPException(status_code = 400, detail = "Hugging Face model path is not a directory")

    dst_repo = dst_parent / src_repo.name
    active_cache = _identity(dst_parent) == _identity(
        local_inventory._local_inventory_sources().hf_cache_dir
    )
    src_repo_real = src_repo.resolve()
    staging = dst_parent / f"{MOVE_STAGING_PREFIX}{src_repo.name}-{secrets.token_hex(6)}"
    staged_blob_by_inode: dict[tuple[int, int], str] = {}
    used_blob_names: set[str] = set()
    external_blobs_to_check: list[tuple[Path, tuple[int, int]]] = []

    try:
        staging.mkdir(mode = 0o700, parents = True, exist_ok = False)
        directory_metadata = [(src_repo, staging)]
        src_blobs = src_repo / "blobs"
        dst_blobs = staging / "blobs"
        if _is_dir_if_present(src_blobs):
            dst_blobs.mkdir(parents = True, exist_ok = True)
            directory_metadata.append((src_blobs, dst_blobs))
            for entry in src_blobs.iterdir():
                dst_blob = dst_blobs / entry.name
                if entry.is_dir() and not entry.is_symlink():
                    shutil.copytree(entry, dst_blob, symlinks = True)
                    continue
                if entry.is_symlink():
                    try:
                        target = entry.resolve(strict = True)
                        st = os.stat(target)
                    except OSError:
                        os.symlink(os.readlink(entry), dst_blob)
                        continue
                    if stat.S_ISREG(st.st_mode):
                        shutil.copy2(target, dst_blob)
                        inode_key = (st.st_dev, st.st_ino)
                        staged_blob_by_inode.setdefault(inode_key, entry.name)
                        used_blob_names.add(entry.name)
                        if deletion.shared_blob_target is not None:
                            shared = deletion.shared_blob_target(entry, src_repo.parent)
                            if shared is not None and shared == target:
                                external_blobs_to_check.append((target, inode_key))
                    else:
                        os.symlink(os.readlink(entry), dst_blob)
                elif entry.is_file():
                    shutil.copy2(entry, dst_blob)
                    st = os.stat(entry)
                    staged_blob_by_inode.setdefault((st.st_dev, st.st_ino), entry.name)
                    used_blob_names.add(entry.name)

        src_snapshots = src_repo / "snapshots"
        dst_snapshots = staging / "snapshots"
        if _is_dir_if_present(src_snapshots):
            for root, dirs, files in os.walk(src_snapshots, onerror = _raise_walk_error):
                root_path = Path(root)
                rel_root = root_path.relative_to(src_snapshots)
                dst_root = dst_snapshots / rel_root
                dst_root.mkdir(parents = True, exist_ok = True)
                directory_metadata.append((root_path, dst_root))
                for dname in dirs:
                    src_sub = root_path / dname
                    if src_sub.is_symlink():
                        link = dst_root / dname
                        rebased, _ = _rebased_symlink_target(src_sub, src_repo_real, link, staging)
                        os.symlink(rebased, link, target_is_directory = True)
                for fname in files:
                    src_file = root_path / fname
                    dst_file = dst_root / fname
                    if src_file.is_symlink():
                        try:
                            target = src_file.resolve(strict = True)
                            st = os.stat(target)
                        except OSError:
                            os.symlink(os.readlink(src_file), dst_file)
                            continue
                        if stat.S_ISREG(st.st_mode):
                            inode_key = (st.st_dev, st.st_ino)
                            blob_name = staged_blob_by_inode.get(inode_key)
                            if blob_name is None:
                                candidate = target.name or "blob"
                                blob_name = candidate
                                idx = 1
                                while blob_name in used_blob_names:
                                    blob_name = f"{candidate}-{idx}"
                                    idx += 1
                                dst_blobs.mkdir(parents = True, exist_ok = True)
                                shutil.copy2(target, dst_blobs / blob_name)
                                staged_blob_by_inode[inode_key] = blob_name
                                used_blob_names.add(blob_name)
                            _publish_snapshot_blob(dst_blobs / blob_name, dst_file, active_cache)
                        else:
                            os.symlink(os.readlink(src_file), dst_file)
                    else:
                        st = src_file.stat()
                        blob_name = staged_blob_by_inode.get((st.st_dev, st.st_ino))
                        if blob_name is not None:
                            _publish_snapshot_blob(dst_blobs / blob_name, dst_file, active_cache)
                        else:
                            shutil.copy2(src_file, dst_file)

        for entry in src_repo.iterdir():
            if entry.name in ("blobs", "snapshots"):
                continue
            dst_entry = staging / entry.name
            if entry.is_symlink():
                rebased_target, resolved = _rebased_symlink_target(
                    entry, src_repo_real, dst_entry, staging
                )
                is_dir = False
                try:
                    is_dir = resolved.is_dir() or entry.is_dir()
                except OSError:
                    is_dir = False
                os.symlink(rebased_target, dst_entry, target_is_directory = is_dir)
            elif entry.is_dir():
                _copy_dir_rebasing_symlinks(
                    entry, dst_entry, src_root = src_repo_real, dst_root = staging
                )
            elif entry.is_file():
                shutil.copy2(entry, dst_entry)
        for source, dest in reversed(directory_metadata):
            shutil.copystat(source, dest)
    except BaseException:
        shutil.rmtree(staging, ignore_errors = True)
        raise

    return staging, dst_repo, src_repo_real, external_blobs_to_check


def _commit_hf_repo_blocking(
    src_repo: Path,
    staging: Path,
    dst_repo: Path,
    src_repo_real: Path,
    external_blobs_to_check: list[tuple[Path, tuple[int, int]]],
    protected: set[str],
    leave_symlink: bool,
) -> tuple[Path, bool]:
    if not src_repo.exists() and not src_repo.is_symlink():
        raise HTTPException(status_code = 404, detail = "Model not found on device")
    _reject_protected_or_invalid_target(src_repo, dst_repo.parent, protected)
    if not src_repo.is_dir():
        raise HTTPException(status_code = 400, detail = "Hugging Face model path is not a directory")

    _publish_dir_no_replace(staging, dst_repo)
    shutil.rmtree(src_repo)

    if external_blobs_to_check:
        still_referenced = _collect_other_hub_inodes(src_repo_real)
        if still_referenced is None:
            logger.warning(
                "Preserving external blobs referenced while moving %s because sibling cache discovery was incomplete",
                scrub_paths(src_repo_real),
            )
        else:
            for ext_path, ext_inode in external_blobs_to_check:
                if ext_inode not in still_referenced:
                    try:
                        # The Hub checks ownership, the reference manifest and the store lock.
                        st = ext_path.stat()
                        if (st.st_dev, st.st_ino) == ext_inode and deletion.sweep_shared_blob:
                            deletion.sweep_shared_blob(ext_path, cache_dir = src_repo_real.parent)
                    except OSError:
                        pass

    symlink_created = (
        _create_compatibility_symlinks([(dst_repo, src_repo, True)]) if leave_symlink else False
    )
    return dst_repo, symlink_created


def _stage_dir_blocking(src_target: Path, dst_parent: Path) -> Path:
    if not src_target.exists() and not src_target.is_symlink():
        raise HTTPException(status_code = 404, detail = "Model not found on device")
    staging = dst_parent / f"{MOVE_STAGING_PREFIX}{src_target.name}-{secrets.token_hex(6)}"
    try:
        _copy_dir_rebasing_symlinks(src_target, staging)
    except BaseException:
        shutil.rmtree(staging, ignore_errors = True)
        raise
    return staging


def _commit_same_device_dir_blocking(
    src_target: Path, dst_dir: Path, protected: set[str], leave_symlink: bool
) -> tuple[Path, bool]:
    if not src_target.exists() and not src_target.is_symlink():
        raise HTTPException(status_code = 404, detail = "Model not found on device")
    _reject_protected_or_invalid_target(src_target, dst_dir.parent, protected)
    rewrites = _collect_dir_symlink_rewrites(src_target, dst_dir)
    _preflight_dir_symlink_rewrites(dst_dir.parent, rewrites)
    _publish_dir_no_replace(src_target, dst_dir)
    try:
        _apply_dir_symlink_rewrites(rewrites)
    except OSError as exc:
        try:
            os.rename(dst_dir, src_target)
        except OSError as rollback_exc:
            logger.error(
                "Failed to restore moved model folder after symlink rewrite failure (%s -> %s): %s",
                scrub_paths(dst_dir),
                scrub_paths(src_target),
                scrub_paths(rollback_exc),
            )
            raise exc
        raise HTTPException(
            status_code = 400,
            detail = "Destination folder does not support symbolic links required by this model directory",
        ) from exc

    if leave_symlink:
        symlink_created = _create_compatibility_symlinks([(dst_dir, src_target, True)])
    else:
        symlink_created = False
        _prune_empty_parents(src_target.parent, protected)
    return dst_dir, symlink_created


def _commit_staged_dir_blocking(
    src_target: Path, staging: Path, dst_dir: Path, protected: set[str], leave_symlink: bool
) -> tuple[Path, bool]:
    if not src_target.exists() and not src_target.is_symlink():
        raise HTTPException(status_code = 404, detail = "Model not found on device")
    _reject_protected_or_invalid_target(src_target, dst_dir.parent, protected)
    _publish_dir_no_replace(staging, dst_dir)
    shutil.rmtree(src_target)

    if leave_symlink:
        symlink_created = _create_compatibility_symlinks([(dst_dir, src_target, True)])
    else:
        symlink_created = False
        _prune_empty_parents(src_target.parent, protected)
    return dst_dir, symlink_created


def _stage_files_blocking(
    pairs: tuple[tuple[Path, Path], ...], dst_parent: Path
) -> list[tuple[Path, Path, Path]]:
    staged: list[tuple[Path, Path, Path]] = []
    try:
        for src_file, dst_file in pairs:
            if not src_file.exists() and not src_file.is_symlink():
                raise HTTPException(status_code = 404, detail = "Model not found on device")
            # copy2 applies the source mode only after writing the payload.
            fd, temp_path = tempfile.mkstemp(prefix = MOVE_STAGING_PREFIX, dir = dst_parent)
            staging_file = Path(temp_path)
            staged.append((src_file, staging_file, dst_file))
            os.close(fd)
            shutil.copy2(src_file, staging_file)
    except BaseException:
        for _src_file, staging_file, _dst_file in staged:
            staging_file.unlink(missing_ok = True)
        raise
    return staged


def _publish_companion_copies_blocking(staged_copies: list[tuple[Path, Path, Path]]) -> list[Path]:
    for src_file, _staging_file, _dst_file in staged_copies:
        if not src_file.exists() and not src_file.is_symlink():
            raise HTTPException(status_code = 404, detail = "Model not found on device")
    published: list[Path] = []
    try:
        for _src_file, staging_file, dst_file in staged_copies:
            _publish_file_no_replace(staging_file, dst_file)
            published.append(dst_file)
    except BaseException:
        for dst_file in reversed(published):
            dst_file.unlink(missing_ok = True)
        raise
    return published


def _commit_directory_blocking(
    src: Path,
    dst: Path,
    protected: set[str],
    leave_symlink: bool,
    staging: Optional[Path],
    copies: Optional[list[tuple[Path, Path, Path]]],
) -> tuple[Path, bool]:
    published = _publish_companion_copies_blocking(copies) if copies else []
    try:
        if staging is None:
            return _commit_same_device_dir_blocking(src, dst, protected, leave_symlink)
        return _commit_staged_dir_blocking(src, staging, dst, protected, leave_symlink)
    except BaseException:
        # Source cleanup can fail after publication. Keep the destination usable.
        if not dst.exists():
            for path in published:
                path.unlink(missing_ok = True)
        raise


def _commit_same_device_files_blocking(
    pairs: tuple[tuple[Path, Path], ...],
    primary_destination: Path,
    protected: set[str],
    leave_symlink: bool,
    *,
    staged_companion_copies: Optional[list[tuple[Path, Path, Path]]] = None,
    companion_unlinks: tuple[Path, ...] = (),
) -> tuple[Path, bool]:
    for src_file, _dst_file in pairs:
        if not src_file.exists() and not src_file.is_symlink():
            raise HTTPException(status_code = 404, detail = "Model not found on device")
    for comp in companion_unlinks:
        if not comp.exists() and not comp.is_symlink():
            raise HTTPException(status_code = 404, detail = "Model not found on device")
    dst_parent = primary_destination.parent
    _reject_protected_or_invalid_target(pairs[0][0], dst_parent, protected)

    published_copies = (
        _publish_companion_copies_blocking(staged_companion_copies)
        if staged_companion_copies
        else []
    )
    try:
        _move_same_device_files_no_replace(list(pairs))
    except BaseException:
        for dst_file in reversed(published_copies):
            dst_file.unlink(missing_ok = True)
        raise

    for comp in companion_unlinks:
        comp.unlink(missing_ok = True)

    if leave_symlink:
        links = [(dst_file, src_file, False) for src_file, dst_file in pairs]
        links.extend((dst_parent / comp.name, comp, False) for comp in companion_unlinks)
        symlink_created = _create_compatibility_symlinks(links)
    else:
        symlink_created = False
        _prune_empty_parents(pairs[0][0].parent, protected)
    return primary_destination, symlink_created


def _commit_staged_files_blocking(
    staged: list[tuple[Path, Path, Path]],
    primary_destination: Path,
    protected: set[str],
    leave_symlink: bool,
    *,
    staged_companion_copies: Optional[list[tuple[Path, Path, Path]]] = None,
    companion_unlinks: tuple[Path, ...] = (),
) -> tuple[Path, bool]:
    for src_file, _staging_file, _dst_file in staged:
        if not src_file.exists() and not src_file.is_symlink():
            raise HTTPException(status_code = 404, detail = "Model not found on device")
    for comp in companion_unlinks:
        if not comp.exists() and not comp.is_symlink():
            raise HTTPException(status_code = 404, detail = "Model not found on device")
    dst_parent = primary_destination.parent
    _reject_protected_or_invalid_target(staged[0][0], dst_parent, protected)

    published_copies = (
        _publish_companion_copies_blocking(staged_companion_copies)
        if staged_companion_copies
        else []
    )
    published: list[Path] = []
    try:
        for _src_file, staging_file, dst_file in staged:
            _publish_file_no_replace(staging_file, dst_file)
            published.append(dst_file)
    except BaseException:
        for dst_file in reversed(published):
            dst_file.unlink(missing_ok = True)
        for dst_file in reversed(published_copies):
            dst_file.unlink(missing_ok = True)
        raise

    for src_file, _staging_file, _dst_file in staged:
        src_file.unlink()
    for comp in companion_unlinks:
        comp.unlink(missing_ok = True)

    if leave_symlink:
        links = [(new_file, orig_file, False) for orig_file, _staging_file, new_file in staged]
        links.extend((dst_parent / comp.name, comp, False) for comp in companion_unlinks)
        symlink_created = _create_compatibility_symlinks(links)
    else:
        symlink_created = False
        _prune_empty_parents(staged[0][0].parent, protected)
    return primary_destination, symlink_created


async def _move_io(operation, *args, **kwargs):
    # Cancelling to_thread does not stop the worker. Keep reservations and load
    # gates until it finishes, even if the request is cancelled repeatedly.
    worker = asyncio.create_task(asyncio.to_thread(operation, *args, **kwargs))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        while not worker.done():
            try:
                await asyncio.shield(worker)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not worker.cancelled() and worker.exception() is None:
            # A cancelled await never assigns these paths to the caller's cleanup.
            result = worker.result()
            if operation is _stage_files_blocking:
                for _src, staging_file, _dst in result:
                    staging_file.unlink(missing_ok = True)
            elif operation is _stage_hf_repo_blocking:
                shutil.rmtree(result[0], ignore_errors = True)
            elif operation is _stage_dir_blocking:
                shutil.rmtree(result, ignore_errors = True)
        raise


async def move_local_model_response(
    path: str,
    destination_dir: str,
    row_id: Optional[str] = None,
    leave_symlink: bool = False,
) -> MoveLocalModelResponse:
    account_access.require_installation_owner()
    row, source_target = await _listed_row_for_move(path, row_id)

    try:
        custom_folders = await asyncio.to_thread(local_inventory.list_scan_folders)
    except Exception as e:  # noqa: BLE001 -- fail closed on unreadable scan folders
        logger.warning("Could not read scan folders for model move: %s", scrub_paths(e))
        raise HTTPException(status_code = 503, detail = "Could not read the scanned folders; try again")

    dst_parent = await asyncio.to_thread(
        _validate_destination_dir,
        destination_dir,
        custom_folders,
        allow_hf_cache = row.source == "hf_cache",
    )
    protected = await asyncio.to_thread(local_model_actions._protected_roots, custom_folders)
    plan = await asyncio.to_thread(_prepare_move_plan, row, source_target, dst_parent, protected)

    if plan.kind == "dir" and not leave_symlink:
        await asyncio.to_thread(_check_local_adapter_paths, source_target)
    if plan.kind == "hf_cache" and row.model_id and not leave_symlink:
        await asyncio.to_thread(_check_cache_destination, row, source_target, dst_parent)
    if plan.kind == "files" and source_target.suffix.lower() == ".gguf" and not leave_symlink:
        await asyncio.to_thread(_check_dependent_adapters, plan.sources)

    spellings_list = [
        row.path,
        os.path.realpath(row.path),
        str(source_target),
        os.path.realpath(str(source_target)),
    ]
    for src in (*plan.sources, *plan.companion_unlinks):
        spellings_list.extend([str(src), os.path.realpath(str(src))])
    if row.load_id:
        spellings_list.append(row.load_id)
    if row.model_id:
        spellings_list.append(row.model_id)
    spellings = tuple(dict.fromkeys(spellings_list))

    repo_owner = object()
    reserved_repo_key: Optional[str] = None
    staged_hf: Optional[tuple[Path, Path, Path, list[tuple[Path, tuple[int, int]]]]] = None
    staged_dir: Optional[Path] = None
    staged_files: Optional[list[tuple[Path, Path, Path]]] = None
    staged_companion_copies: Optional[list[tuple[Path, Path, Path]]] = None
    invalidated = False
    use_same_device = plan.same_device
    pairs = tuple(zip(plan.sources, plan.destinations))
    reserved_paths = (
        *plan.sources,
        *plan.destinations,
        *(dst for _src, dst in plan.companion_copies),
        *plan.companion_unlinks,
    )

    with _reserve_move_paths(reserved_paths):
        await _recheck_load_guards(spellings, context = "verification")
        if leave_symlink:
            await asyncio.to_thread(
                _preflight_leave_symlink,
                source_target.parent,
                plan.primary_destination,
                is_dir = plan.kind in ("hf_cache", "dir"),
            )

        if plan.kind == "hf_cache":
            repo_id = row.model_id or source_target.name.removeprefix("models--").replace("--", "/")
            candidate_key = await asyncio.to_thread(
                resolve_cached_repo_id_case, repo_id, repo_type = "model"
            )
            claimed, _ = downloads.registry.claim_repository_owner(candidate_key, repo_owner)
            if not claimed:
                raise HTTPException(
                    status_code = 409,
                    detail = "Wait for active downloads or other operations on this repository to finish.",
                )
            reserved_repo_key = candidate_key

        try:
            if plan.kind == "hf_cache":
                await asyncio.to_thread(
                    _check_download_state,
                    source_target,
                    repo_id,
                )
            while True:
                if plan.kind == "hf_cache":
                    staged_hf = await _move_io(_stage_hf_repo_blocking, source_target, dst_parent)
                elif plan.kind == "dir" and not use_same_device:
                    staged_dir = await _move_io(_stage_dir_blocking, source_target, dst_parent)
                elif plan.kind == "files" and not use_same_device:
                    staged_files = await _move_io(_stage_files_blocking, pairs, dst_parent)
                if plan.companion_copies:
                    staged_companion_copies = await _move_io(
                        _stage_files_blocking, plan.companion_copies, dst_parent
                    )

                try:
                    # Hold inference load gates across the final check, atomic commit, and index invalidation
                    # so no loader can open source paths that are about to be renamed or removed.
                    async with _hold_model_load_gates():
                        await _recheck_load_guards(spellings, context = "recheck")

                        if plan.kind == "hf_cache":
                            assert staged_hf is not None
                            staging, dst_repo, src_repo_real, external_blobs = staged_hf
                            dst_path, symlink_created = await _move_io(
                                _commit_hf_repo_blocking,
                                source_target,
                                staging,
                                dst_repo,
                                src_repo_real,
                                external_blobs,
                                protected,
                                leave_symlink,
                            )
                        elif plan.kind == "dir":
                            dst_path, symlink_created = await _move_io(
                                _commit_directory_blocking,
                                source_target,
                                plan.primary_destination,
                                protected,
                                leave_symlink,
                                staged_dir,
                                staged_companion_copies,
                            )
                        else:
                            if use_same_device:
                                dst_path, symlink_created = await _move_io(
                                    _commit_same_device_files_blocking,
                                    pairs,
                                    plan.primary_destination,
                                    protected,
                                    leave_symlink,
                                    staged_companion_copies = staged_companion_copies,
                                    companion_unlinks = plan.companion_unlinks,
                                )
                            else:
                                assert staged_files is not None
                                dst_path, symlink_created = await _move_io(
                                    _commit_staged_files_blocking,
                                    staged_files,
                                    plan.primary_destination,
                                    protected,
                                    leave_symlink,
                                    staged_companion_copies = staged_companion_copies,
                                    companion_unlinks = plan.companion_unlinks,
                                )
                        _invalidate_model_indexes()
                        invalidated = True
                        break
                except OSError as exc:
                    if exc.errno == errno.EXDEV and use_same_device:
                        if staged_companion_copies is not None:
                            for _src, staging_file, _dst in staged_companion_copies:
                                staging_file.unlink(missing_ok = True)
                            staged_companion_copies = None
                        use_same_device = False
                        continue
                    raise
        except HTTPException:
            raise
        except OSError as e:
            logger.error("Failed to move %s: %s", scrub_paths(str(source_target)), scrub_paths(e))
            raise HTTPException(status_code = 500, detail = "Failed to move the model files")
        finally:
            if staged_hf is not None:
                staging_path = staged_hf[0]
                if staging_path.exists() or staging_path.is_symlink():
                    shutil.rmtree(staging_path, ignore_errors = True)
            if staged_dir is not None and (staged_dir.exists() or staged_dir.is_symlink()):
                shutil.rmtree(staged_dir, ignore_errors = True)
            if staged_files is not None:
                for _src, staging_file, _dst in staged_files:
                    staging_file.unlink(missing_ok = True)
            if staged_companion_copies is not None:
                for _src, staging_file, _dst in staged_companion_copies:
                    staging_file.unlink(missing_ok = True)
            if reserved_repo_key is not None:
                downloads.registry.release_repository_owner(reserved_repo_key, repo_owner)
            if not invalidated:
                _invalidate_model_indexes()

    return MoveLocalModelResponse(
        status = "moved",
        source_path = str(source_target),
        destination_path = str(dst_path),
        symlink_created = symlink_created,
    )
