# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Picture and video models outside the Hugging Face caches, which share the text encoders and VAEs in them."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import threading
import time
from typing import Iterable, NamedTuple, Optional

from hub.storage.scan_folders import list_scan_folders
from hub.utils.companion_assets import OwnFile, read_local_folders
from hub.utils.inventory_scan import hf_cache_scans_epoch
from loggers import get_logger
from utils.paths.scan_folder_health import unread_scan_path

logger = get_logger(__name__)

# Only what is shown may be this old: a delete always looks at the folders again.
_REUSE_SECONDS = 120.0


class OwnFiles(NamedTuple):
    files: tuple[OwnFile, ...] = ()
    # Registered folders that could not be read at all, and folders below a readable one.
    unread: tuple[str, ...] = ()
    unread_parts: tuple[str, ...] = ()


class _Listing(NamedTuple):
    key: tuple
    at: float
    rows: list


_last: Optional[_Listing] = None
_lock = threading.Lock()


def _key(folders: Iterable[dict]) -> tuple:
    listed = sorted((str(f.get("path", "")), bool(f.get("recursive"))) for f in folders)
    return hf_cache_scans_epoch(), tuple(listed)


def remember(rows: list, folders: Iterable[dict], started: float) -> None:
    """The On Device listing hands its rows over, so opening Free up space reads no folder twice."""
    global _last
    with _lock:
        if _last is not None and _last.at > started:
            return
        _last = _Listing(_key(folders), started, rows)


def _listed_rows(folders: list[dict], fresh: bool) -> list:
    from hub.services.models import local_inventory

    asked = time.monotonic()
    key = _key(folders)
    last = _last
    if fresh or last is None or last.key != key or asked - last.at > _REUSE_SECONDS:
        asyncio.run(local_inventory.list_local_models_response())
        last = _last
        if last is None or last.key[1] != key[1] or last.at < asked:
            raise RuntimeError("the model folders changed while they were read")
    return last.rows


def _rows_of_typed_paths(rows: list) -> list:
    """A path typed into the picker need not lie in a registered folder, so the loader records its folder."""
    from hub.services.models import catalog_classification, local_inventory
    from hub.services.models.catalog_classification import _LOADABLE_MEDIA_GGUF_TASKS

    listed = {os.path.realpath(row.path) for row in rows if row.task in _LOADABLE_MEDIA_GGUF_TASKS}
    listed |= {os.path.dirname(path) for path in listed}
    found = []
    for raw in read_local_folders():
        folder = Path(raw)
        if os.path.realpath(raw) in listed or not folder.is_dir():
            continue
        try:
            here = local_inventory.run_custom_folder_bounded_sync(
                raw, lambda folder = folder: local_inventory._scan_custom_folder(folder)
            )
            for row in here or ():
                row.task = catalog_classification._local_model_task(row)
                found.append(row)
        except Exception as exc:  # noqa: BLE001 -- this folder was never registered
            logger.debug("Could not read a folder a model was loaded from: %s", exc)
    return found


def _picks(path: Path, model_format: str) -> list[Optional[str]]:
    from core.inference.diffusion_content import offer_as_dit
    from core.inference.diffusion_flux3 import FLUX3_INDEX
    from core.inference.diffusion_local_files import resolve_local_single_file
    from hub.services.models.common import _is_main_gguf_filename, _iter_gguf_paths

    if model_format != "gguf":
        name = resolve_local_single_file(str(path))
        if name or any((path / index).is_file() for index in ("model_index.json", FLUX3_INDEX)):
            return [name]
        several = [file.name for file in path.glob("*.safetensors") if offer_as_dit(str(file))]
        return several or [None]
    names = [file.relative_to(path).as_posix() for file in _iter_gguf_paths(path)]
    return [name for name in names if _is_main_gguf_filename(name)]


def _own_files(row) -> list[OwnFile]:
    from hub.services.models.catalog_classification import _VIDEO_GEN_TASK, local_pick_family

    path = Path(row.path)
    is_file = path.is_file()
    folder = path.parent if is_file else path
    names = [path.name] if is_file else _picks(path, row.model_format)
    # A copy of a Hub cache in the folder is named by its repository, not by a revision.
    shown = getattr(row, "_scan_model_id", None) or (path.name if is_file else None)
    found = []
    for name in names:
        try:
            family = local_pick_family(folder, name, video = row.task == _VIDEO_GEN_TASK)
        except Exception as exc:  # noqa: BLE001 -- the loader asks the same question, so it cannot run
            logger.warning("Could not tell the family of a local model file: %s", exc)
            continue
        if family is not None:
            label = shown or (name if name and len(names) == 1 else path.name)
            found.append(OwnFile(label, str(folder), name, *family))
    return found


def _and_parents(path: str) -> list[str]:
    real = Path(os.path.normcase(os.path.realpath(path)))
    return [str(real), *map(str, real.parents)]


def own_model_files(cache_scans, *, fresh: bool = False) -> OwnFiles:
    """Blocks, so call it off the event loop. ``fresh`` is for a delete."""
    from hub.services.models import account_access
    from hub.services.models.catalog_classification import _LOADABLE_MEDIA_GGUF_TASKS

    folders = list_scan_folders()
    rows = _listed_rows(folders, fresh)
    rows = [*rows, *_rows_of_typed_paths(rows)]
    cached = {
        os.path.normcase(os.path.realpath(repo.repo_path))
        for scan in cache_scans or ()
        for repo in getattr(scan, "repos", ()) or ()
        if getattr(repo, "repo_path", None)
    }
    media = [
        row
        for row in rows
        if row.task in _LOADABLE_MEDIA_GGUF_TASKS
        # cache_scans holds Studio's own caches, not one inside a registered folder.
        and (row.source != "hf_cache" or getattr(row, "_scan_root", None))
        and cached.isdisjoint(_and_parents(row.path))
    ]
    managed = account_access.managed_account()
    if managed:
        media = account_access.filter_model_rows(media)
    unread, parts = [], []
    for path in () if managed else (str(folder.get("path", "")) for folder in folders):
        where = unread_scan_path(path)
        if where is not None:
            (unread if where == path else parts).append(where)
    files = {file[:3]: file for row in media for file in _own_files(row)}
    return OwnFiles(tuple(files.values()), tuple(unread), tuple(parts))
