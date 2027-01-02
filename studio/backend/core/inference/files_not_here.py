# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import re
import threading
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


def weights_here(repos: Iterable[Optional[str]], components: Iterable[str]) -> bool:
    from .diffusion import _transformer_folder_complete
    return any(
        all(_has_weights(copy / name, _transformer_folder_complete) for name in components)
        for copy in _copies(repos)
    )


def only_config_here(repo: Optional[str], component: str) -> bool:
    """Every copy of the model on this computer has the component's config and none has its weights."""
    from .diffusion import _transformer_folder_complete

    folders = [copy / component for copy in _copies((repo,))]
    folders = [folder for folder in folders if (folder / "config.json").is_file()]
    return bool(folders) and not any(
        _has_weights(folder, _transformer_folder_complete) for folder in folders
    )


def _copies(repos: Iterable[Optional[str]]) -> list[Path]:
    from .diffusion import DiffusionBackend

    copies = []
    for repo in dict.fromkeys(repo for repo in repos if repo):
        local = Path(repo).expanduser()
        if local.is_dir():
            copies.append(local)
            continue
        for root in DiffusionBackend._hub_cache_repo_dirs(repo):
            copies.extend((root / "snapshots").glob("*"))
    return copies


def refused(exc: BaseException) -> bool:
    return hub_reachability._status(exc) in (401, 403, 404)


def copy_is_whole(
    repos: Iterable[Optional[str]],
    skip: Iterable[str],
    revision: Optional[str] = None,
) -> Optional[bool]:
    from .diffusion_families import local_pipeline_components_are_complete

    copies = [copy for copy in _copies(repos) if revision in (None, copy.name)]
    indexes = ("model_index.json", "modular_model_index.json")
    if any(
        local_pipeline_components_are_complete(copy, index, excluded_components = tuple(skip))
        for copy in copies
        for index in indexes
    ):
        return True
    judged = all(any((copy / index).is_file() for index in indexes) for copy in copies)
    return False if judged else None


def full_encoders_here(repos: Iterable[Optional[str]]) -> bool:
    from .diffusion_families import _json_dict, _local_pipeline_component_is_complete, mirror_repo

    def whole(copy: Path, name: str, spec: list) -> bool:
        source = spec[2] if len(spec) > 2 and isinstance(spec[2], dict) else {}
        folders = [copy / name]
        if source.get("pretrained_model_name_or_path"):
            repo = source["pretrained_model_name_or_path"]
            other = _copies((repo, mirror_repo(repo)))
            folders += [folder / (source.get("subfolder") or "") for folder in other]
        return any(_local_pipeline_component_is_complete(f, *spec[:2], False) for f in folders)

    for copy in _copies(repos):
        for index in ("model_index.json", "modular_model_index.json"):
            encoders = {
                name: spec
                for name, spec in (_json_dict(copy / index) or {}).items()
                if name.startswith("text_encoder") and isinstance(spec, list) and all(spec[:2])
            }
            if encoders and all(whole(copy, name, spec) for name, spec in encoders.items()):
                return True
    return False


def fetch_denoiser_or_stop(
    fetch: Callable[[], Optional[Exception]],
    loaded: Callable[[], bool],
    repos: Iterable[Optional[str]],
    components: Iterable[str],
    repo_id: str,
    cancel: threading.Event,
) -> None:
    """Without the full weights here: ask a silent Hub again, then raise. Retry another failure once while a model is
    loaded: a load unloads it first."""
    failed = fetch()
    if failed is None or refused(failed) or weights_here(repos, components):
        return

    def again() -> None:
        failure = fetch()
        if failure is not None:
            raise failure

    if hub_reachability.asks_again() and hub_reachability.download_unanswered(failed):
        try:
            return hub_reachability.until_answered(
                again, cancel, hub_reachability.download_unanswered
            )
        except Exception as exc:
            if cancel.is_set():
                raise
            if hub_reachability.download_unanswered(exc):
                raise hub_reachability.HubSilentError(repo_id) from exc
            if refused(exc):
                return
    if loaded():
        again()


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
    try:
        reason = reason_of()
    except Exception as exc:  # noqa: BLE001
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
