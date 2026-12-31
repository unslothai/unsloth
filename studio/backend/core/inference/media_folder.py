# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Which model folder a picture or video load reads: the Models folder, or another one Unsloth downloads to."""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import Any, Callable, Optional

from fastapi import HTTPException
from utils.hf_cache_settings import (
    known_hf_hub_cache_candidates,
    media_hub_cache,
    models_folder_paths,
)

from .model_cache_search import folder_answers, known_caches_holding


def _key(path: Path | str) -> str:
    return os.path.normcase(os.path.normpath(str(path)))


def _hub_of(download_dir: Optional[str]) -> Optional[Path]:
    """None: the Models folder, or a session that may not choose one."""
    from hub.services.models.account_access import managed_account

    if not (download_dir or "").strip() or managed_account():
        return None
    home = Path(download_dir.strip()).expanduser()
    hub = home / "hub"
    if not home.is_absolute() or _key(hub) == _key(models_folder_paths().hub_cache):
        return None
    return hub


def _placed(plan: dict[str, Any], hub: Path) -> dict[str, Any]:
    folder = str(hub.parent)
    entries = [{**entry, "download_dir": folder} for entry in plan.get("entries") or ()]
    return {**plan, "entries": entries, "download_dir": folder}


def plan_in_best_folder(
    plan: Callable[[], dict[str, Any]], repo_id: str, download_dir: Optional[str]
) -> dict[str, Any]:
    """The plan for the folder that lacks the least, which it names in "download_dir" (None: the Models folder).

    download_dir is where the person's downloads go: it wins a tie, so a fresh download lands there."""
    from hub.services.models.account_access import managed_account

    best = plan()
    if best.get("incompatible_reason") or not (best.get("entries") or best.get("plan_failed")):
        return best
    if managed_account():
        return best
    chosen = _hub_of(download_dir)
    if chosen is not None and not folder_answers(chosen.parent):
        # The download then says what is wrong with the folder.
        return _placed(best, chosen)

    def lacks(found: dict[str, Any]) -> tuple[bool, int]:
        return bool(found.get("plan_failed")), int(found.get("total_bytes") or 0)

    folders = [chosen] if chosen is not None else []
    folders += [
        hub
        for hub in known_caches_holding([repo_id, *(e["repo_id"] for e in best["entries"])])
        if chosen is None or _key(hub) != _key(chosen)
    ]
    for hub in folders:
        with media_hub_cache(hub):
            found = plan()
        if lacks(found) < lacks(best) or (hub is chosen and lacks(found) == lacks(best)):
            best = _placed(found, hub)
    return best


# The last load of each page from another folder, for a reload that does not name one: {kind: (model, hub_cache)}.
_last: dict[str, tuple[tuple[str, str], Path]] = {}


def load_folder(kind: str, request: Any) -> contextlib.AbstractContextManager[None]:
    """Refuses a folder that is not one Unsloth downloads to, or whose drive is gone."""
    model = (request.model_path.strip().lower(), request.gguf_filename or "")
    hub = _hub_of(request.download_dir)
    if hub is None:
        last = _last.get(kind)
        if request.download_dir is None and last is not None and last[0] == model:
            if folder_answers(last[1]):
                return media_hub_cache(last[1])
        _last.pop(kind, None)
        return contextlib.nullcontext()
    if _key(hub) not in map(_key, known_hf_hub_cache_candidates()):
        raise HTTPException(
            status_code = 400,
            detail = f"Unsloth does not keep models in {hub.parent}. Select the model again.",
        )
    if not folder_answers(hub):
        raise HTTPException(
            status_code = 400,
            detail = f"Unsloth cannot read {hub.parent} now. Connect the drive, then load the model again.",
        )
    _last[kind] = (model, hub)
    return media_hub_cache(hub)
