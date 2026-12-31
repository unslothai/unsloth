# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Which model folder a picture or video load reads: the Models folder, or another one Unsloth downloads to.

Only for a request that names a folder: every other one keeps to the Models folder."""

from __future__ import annotations

import contextlib
import os
import threading
from pathlib import Path
from typing import Any, Callable, NamedTuple, Optional

from fastapi import HTTPException
from utils.hf_cache_settings import (
    known_hf_hub_cache_candidates,
    media_hub_cache,
    models_folder_paths,
)
from utils.paths.path_utils import is_share_outside

from .model_cache_search import _bounded as in_time
from .model_cache_search import folder_answers, known_caches_holding

UNKNOWN_FOLDER_HEADERS = {"X-Unsloth-Refusal": "unknown-download-folder"}
_REMEMBERED_KEY = "media_model_folders"
_MAX_REMEMBERED = 64
_remember_lock = threading.Lock()


class ModelFolder(NamedTuple):
    home: Path
    hub: Path


def _key(path: Path | str) -> str:
    return os.path.normcase(os.path.normpath(str(path)))


def _managed() -> bool:
    from hub.services.models.account_access import managed_account
    return managed_account()


def known_folder(download_dir: str) -> Optional[ModelFolder]:
    """Unsloth's own entry for the folder, compared by resolved path; None for the Models folder. Never a free path."""
    known = known_hf_hub_cache_candidates()

    def match() -> ModelFolder | bool:
        asked = Path(download_dir.strip()).expanduser()
        if not asked.is_absolute() or ".." in asked.parts:
            return False
        asked /= "hub"
        wanted = _key(asked.resolve(strict = False))
        # Its own entry first: the drive of another one may not answer.
        for hub in sorted(known, key = lambda hub: _key(hub) != _key(asked)):
            if _key(hub.resolve(strict = False)) == wanted:
                return ModelFolder(hub.parent, hub)
        return False

    # Never probed: Windows would sign in to the host.
    outside = is_share_outside(download_dir.strip(), *(hub.parent for hub in known))
    found = False if outside else in_time(download_dir, match)
    if not found:
        raise HTTPException(
            status_code = 400,
            detail = f"{download_dir} does not answer. Check the drive and try again."
            if found is None
            else f"Unsloth does not keep models in {download_dir}.",
            headers = None if found is None else UNKNOWN_FOLDER_HEADERS,
        )
    return None if _key(found.hub) == _key(models_folder_paths().hub_cache) else found


def _model_key(request: Any) -> str:
    return f"{request.model_path.strip().lower()}|{request.gguf_filename or ''}"


def _remembered() -> dict[str, str]:
    from storage.studio_db import get_app_setting
    from utils.account_context import OWNER, run_as

    try:
        folders = run_as(OWNER, get_app_setting, _REMEMBERED_KEY, {})
    except Exception:  # noqa: BLE001 - only a hint where the files were
        return {}
    if not isinstance(folders, dict):
        return {}
    return {key: home for key, home in folders.items() if isinstance(home, str)}


def _last_folder(request: Any) -> Optional[str]:
    home = _remembered().get(_model_key(request))
    if home is None:
        return None
    known = {_key(hub) for hub in known_hf_hub_cache_candidates()}
    return home if _key(Path(home) / "hub") in known else None


def _remember(request: Any, home: Optional[Path]) -> None:
    from storage.studio_db import upsert_app_settings
    from utils.account_context import OWNER, run_as
    with _remember_lock:
        folders, key = _remembered(), _model_key(request)
        if folders.get(key) == (str(home) if home else None):
            return
        folders.pop(key, None)
        if home is not None:
            folders[key] = str(home)
        kept = dict(list(folders.items())[-_MAX_REMEMBERED:])
        with contextlib.suppress(Exception):
            run_as(OWNER, upsert_app_settings, {_REMEMBERED_KEY: kept})


def _placed(plan: dict[str, Any], folder: ModelFolder) -> dict[str, Any]:
    home = str(folder.home)
    entries = [{**entry, "download_dir": home} for entry in plan.get("entries") or ()]
    return {**plan, "entries": entries, "download_dir": home}


def plan_in_best_folder(
    plan: Callable[[], dict[str, Any]],
    request: Any,
    via_api_key: bool = False,
) -> dict[str, Any]:
    """The plan for the folder that lacks the least, which it names in "download_dir" (None: the Models folder).

    The request's folder is where downloads go: it wins a tie, so a fresh download lands there."""
    if request.download_dir is None or via_api_key or _managed():
        return plan()
    chosen = known_folder(request.download_dir) if request.download_dir.strip() else None
    best = plan()
    if best.get("incompatible_reason") or not (best.get("entries") or best.get("plan_failed")):
        return best

    def lacks(found: dict[str, Any]) -> tuple[bool, int]:
        return bool(found.get("plan_failed")), int(found.get("total_bytes") or 0)

    was_in = _last_folder(request)
    if was_in and not folder_answers(Path(was_in) / "hub"):
        best = {**best, "folder_notice": _was_in(was_in)}
        was_in = None
    notice = {k: v for k, v in best.items() if k == "folder_notice"}
    repos = [request.model_path, *(entry["repo_id"] for entry in best["entries"])]
    hubs = [*([Path(was_in) / "hub"] if was_in else []), *known_caches_holding(repos)]
    others = {_key(hub): ModelFolder(hub.parent, hub) for hub in hubs}
    if chosen is not None:
        others.pop(_key(chosen.hub), None)
    for folder in (*([chosen] if chosen else []), *others.values()):
        if folder is chosen and not folder_answers(folder.home):
            # The download then says what is wrong with the folder.
            best = _placed(best, folder)
            continue
        with media_hub_cache(folder.hub):
            found = plan()
        if lacks(found) < lacks(best) or (folder is chosen and lacks(found) == lacks(best)):
            best = _placed({**found, **(notice if found.get("entries") else {})}, folder)
    return best


def _was_in(home: Path | str) -> str:
    return (
        f"The model was not found. It was in {home}, which Unsloth cannot read now. "
        "Connect the drive and select the model again to use it without a new download."
    )


def load_folder(request: Any, via_api_key: bool = False) -> contextlib.AbstractContextManager[None]:
    """The folder a load names, or with same_folder the one this model was last loaded from."""
    named = request.download_dir
    if named is None and request.same_folder and not via_api_key and not _managed():
        named = _last_folder(request)
    if named is None:
        return contextlib.nullcontext()
    if named.strip() and _managed():
        raise HTTPException(status_code = 403, detail = "Only the owner can choose a model folder.")
    folder = known_folder(named) if named.strip() else None
    if folder is None:
        if not _managed():
            _remember(request, None)
        return contextlib.nullcontext()
    if not folder_answers(folder.hub):
        raise HTTPException(status_code = 400, detail = _was_in(folder.home))
    _remember(request, folder.home)
    return media_hub_cache(folder.hub)
