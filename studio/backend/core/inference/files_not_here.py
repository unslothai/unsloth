# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from loggers import get_logger

from . import hub_reachability

logger = get_logger(__name__)

REFUSAL_HEADERS = {"X-Unsloth-Refusal": "files-not-here"}
_WEIGHT = re.compile(r"\.(safetensors|bin)$")


class FilesNotHereError(RuntimeError):
    def __init__(
        self,
        kind: str,
        model: str,
        missing_bytes: Optional[int],
        unreachable: bool = False,
    ) -> None:
        self.kind, self.missing_bytes = kind, missing_bytes
        name = model.rstrip("/").rsplit("/", 1)[-1]
        gb, mb = (missing_bytes or 0) / 1000**3, (missing_bytes or 0) / 1000**2
        size = f"{gb:.1f} GB of " if gb >= 0.1 else f"{mb:.1f} MB of " if mb else ""
        then = (
            "Hugging Face does not answer now, so try again later, or choose other settings."
            if unreachable
            else "Download them first, or choose other settings."
        )
        super().__init__(
            f"{name} needs {size}files that are not on this computer for these settings. "
            f"Nothing was unloaded. {then}"
        )

    def as_http_exception(self) -> Any:
        from fastapi import HTTPException
        from utils.api_errors import problem_headers

        headers = {**REFUSAL_HEADERS, **problem_headers("needs_download", kind = self.kind)}
        return HTTPException(status_code = 409, detail = str(self), headers = headers)


def weights_missing(repos: Iterable[Optional[str]], components: Iterable[str]) -> bool:
    from .diffusion import DiffusionBackend, _transformer_folder_complete

    snapshots = []
    for repo in dict.fromkeys(repo for repo in repos if repo):
        for root in DiffusionBackend._hub_cache_repo_dirs(repo):
            snapshot = DiffusionBackend._live_snapshot_dir(root)
            if snapshot is not None:
                snapshots.append(snapshot)
            elif (root / "snapshots").is_dir():
                return False  # A copy without a main ref: only the load knows which one it opens.
    return bool(snapshots) and not any(
        all(_has_weights(snapshot / name, _transformer_folder_complete) for name in components)
        for snapshot in snapshots
    )


def _has_weights(folder: Path, complete: Callable[[Path], bool]) -> bool:
    if not folder.is_dir():
        return False
    if complete(folder):
        return True
    names = [entry.name for entry in folder.iterdir()]
    # A sharded model with a shard missing is incomplete; another file name may be a variant the load opens.
    return not any(name.endswith(".index.json") for name in names) and any(
        _WEIGHT.search(name) for name in names
    )


def refuse(
    kind: str,
    model: str,
    lacks: Callable[[], bool],
    plan: Callable[[], dict],
    ask: Optional[Callable[[], Any]] = None,
) -> None:
    """An empty plan overrules ``lacks``; with no size, refuse a load that may download only if the Hub is unanswered."""
    try:
        if not lacks():
            return
    except Exception as exc:  # noqa: BLE001
        logger.debug("media.files_not_here: skipped (%r)", exc)
        return
    size: Optional[int] = None
    try:
        planned = plan()
        if not planned.get("plan_failed"):
            entries = planned.get("entries") or []
            size = sum(int(entry.get("bytes") or 0) for entry in entries)
            if not entries:
                return
    except Exception as exc:  # noqa: BLE001
        logger.info("media.files_not_here: no size for %s (%s)", model, type(exc).__name__)
    if ask is not None and (size is not None or not _unanswered(ask)):
        return
    logger.info("media.files_not_here: %s is refused before anything is unloaded", model)
    raise FilesNotHereError(kind, model, size, unreachable = ask is not None)


def refuse_too_large(reason_of: Callable[[], Optional[str]]) -> None:
    """The load's own refusal of settings this PC cannot hold, while the loaded model is still there."""
    try:
        reason = reason_of()
    except Exception as exc:  # noqa: BLE001 -- unanswerable: the load itself decides, as before
        logger.debug("media.too_large: skipped (%r)", exc)
        return
    if reason:
        raise RuntimeError(reason)


def _unanswered(ask: Callable[[], Any]) -> bool:
    try:
        ask()
        return False
    except Exception as exc:  # noqa: BLE001 -- 401, 403 and 404 are answers
        return hub_reachability.hub_unanswered(exc)


def hub_question(repo_id: str, hf_token: Optional[str]) -> Callable[[], Any]:
    def ask() -> Any:
        from huggingface_hub import HfApi
        return hub_reachability.model_info(HfApi(token = hf_token or None), repo_id)

    return ask
