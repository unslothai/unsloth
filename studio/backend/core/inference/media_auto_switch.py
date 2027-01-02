# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import contextlib
import functools
import os
import time
from typing import Any, Callable, Optional

from core.inference.gpu_arbiter import DIFFUSION, MULTI_MODEL_REFUSAL_HEADERS, VIDEO
from core.inference import media_locality
from core.inference.media_locality import cached_build, is_edit_only
from core.inference.media_model_index import (
    IMAGE_TASK,
    VIDEO_TASK,
    MediaModelPick,
    available_media_model_ids,
    expected_partition,
    invalidate_index,
    partition_matches,
    resident_is_gguf,
    resident_is_pick,
    resolve_local_media_model,
    same_identity,
    satisfied_by,
)
from core.inference.media_switch_backends import (
    POLL_S,
    backend_for,
    drain,
    load_takes_the_gpu,
)
from core.inference.media_switch_errors import (
    EDIT_ONLY_MSG,
    LOADING_MSG,
    RETRY_AFTER_S,
    UNVERIFIED_MSG,
    bounded,
    busy,
    format_available,
    incomplete_message,
    refuse,
)
from core.inference.media_switch_locks import (
    gpu_switch_lock,
    note_switcher,
    note_waiter,
    switch_lock,
)
from loggers import get_logger
from utils.hf_cache_settings import media_hub_cache

logger = get_logger(__name__)

# one end-to-end budget for the whole switch, under the ~100s tunnel window
_SWITCH_BUDGET_S = 90.0

_DRAIN_WAIT_S = 30.0

# How long the gates are held for a load that has not reached begin_load.
_SETUP_GRACE_S = 120.0


def _resident_answers_exactly(resident: dict[str, Any], name: str) -> bool:
    """Never true for a resident GGUF: a bare repo id means the preferred quant, which this cannot see."""
    return (
        bool(resident.get("loaded"))
        and not resident_is_gguf(resident)
        and partition_matches(resident)
        and same_identity(name, str(resident.get("repo_id") or ""))
    )


def _loading_matches_resident(
    loading_state: Any, status: dict[str, Any], loading: tuple[str, ...]
) -> bool:
    if not loading:
        return True
    resident = str(status.get("repo_id") or "")
    # loading_repo_ids() includes companion/base/asset repos for the delete guard; index 0 is the target.
    target = str(loading[0] or "")
    if not resident or not target:
        return False
    resident_file = str(status.get("gguf_filename") or "").strip()
    if loading_state is not None and getattr(loading_state, "error", None) is None:
        if hasattr(loading_state, "gguf_filename"):
            loading_file = str(getattr(loading_state, "gguf_filename") or "").strip()
            if os.path.normcase(loading_file) != os.path.normcase(resident_file):
                return False
        elif resident_file or resident_is_gguf(status):
            return False
    if same_identity(resident, target):
        return True
    if (
        not resident_is_gguf(status)
        and status.get("model_kind") != "single_file"
        and not resident_file
    ):
        from core.inference.diffusion_families import canonical_base
        return same_identity(canonical_base(resident), canonical_base(target))
    return False


def _resident_serves(owner: str, answers: Callable[[dict[str, Any]], bool]) -> bool:
    backend = backend_for(owner)
    # Read loading before status() so a load finishing in between shows in status().
    loading = tuple(backend.loading_repo_ids() or ()) if owner == DIFFUSION else ()
    loading_state = getattr(backend, "_loading", None) if loading else None
    status = backend.status()
    return answers(status) and _loading_matches_resident(loading_state, status, loading)


def resident_answers_media_request(
    resident: dict[str, Any], requested_model: Optional[str], *, owner: str
) -> bool:
    if not isinstance(requested_model, str) or not requested_model.strip():
        return False
    name = requested_model.strip()
    full = _full_model_name(owner, name)
    if _resident_answers_exactly(resident, name) or (
        full != name and _resident_answers_exactly(resident, full)
    ):
        return True
    task = IMAGE_TASK if owner == DIFFUSION else VIDEO_TASK
    pick = _resolve_pick(owner, name, task)
    if pick is not None and owner == DIFFUSION:
        pick = _retired_copy_as_base(pick)
    return pick is not None and satisfied_by(resident, name, pick)


def _full_model_name(owner: str, name: str) -> str:
    if owner == DIFFUSION:
        from core.inference.diffusion_families import fp8_repo_model
        return fp8_repo_model(name) or name
    from core.inference.video_families import fp8_repo_model
    return (fp8_repo_model(name) or (name,))[0]


def _resolve_pick(owner: str, name: str, task: str) -> Optional[MediaModelPick]:
    """Also answers for a name whose files are downloaded from its mirror, as a page's own load does."""
    name = _full_model_name(owner, name)
    pick = resolve_local_media_model(name, task = task)
    if pick is not None:
        return _prequant_base_as_repo(pick) if owner == DIFFUSION else pick
    from core.inference.diffusion_families import (
        canonical_base,
        mirror_repo,
        retired_full_copy_base,
    )

    retired = retired_full_copy_base(name) if owner == DIFFUSION else None
    mirror = mirror_repo(retired or name)
    if mirror and os.environ.get("UNSLOTH_DIFFUSION_NO_MIRROR", "").strip():
        mirror = None
    for source in (retired, mirror):
        if not source:
            continue
        found = resolve_local_media_model(source, task = task)
        if (
            found is not None
            and found.model_id.lower() == source.lower()
            and not media_locality.normalized_pick(found).gguf_filename
        ):
            base = canonical_base(source)
            return MediaModelPick(base, base, None, "pipeline")
    return _single_file_row(name.strip()) if owner == VIDEO else None


def _single_file_row(name: str) -> Optional[MediaModelPick]:
    from core.inference.diffusion_families import mirror_repo
    from core.inference.gpu_residency import _cached_pick
    from core.inference.video_ltx2 import LTX23_PREQUANT_BASE, LTX23_PREQUANT_SOURCE_FILES
    from core.inference.video_ltx25 import LTX25_SINGLE_DIT, LTX25_SINGLE_FILE_REPO

    (ltx23,) = LTX23_PREQUANT_SOURCE_FILES
    for repo, filename in (
        (LTX23_PREQUANT_BASE, ltx23),
        (LTX25_SINGLE_FILE_REPO, LTX25_SINGLE_DIT),
    ):
        sources = [source for source in (repo, mirror_repo(repo)) if source]
        # The mirror keeps its own name: that of the FP8 repo asks for the FP8 denoiser.
        asked = next((source for source in sources if same_identity(name, source)), None)
        if asked and any(_cached_pick(source, filename) for source in sources):
            return MediaModelPick(asked, asked, filename, "single_file")
    return None


def _prequant_base_as_repo(pick: MediaModelPick) -> MediaModelPick:
    """A Fast FP8/INT8 base has no denoiser and fails a local-path load, so load it by the repo id of its model."""
    if pick.gguf_filename or pick.model_kind not in (None, "pipeline"):
        return pick
    try:
        from pathlib import Path

        from core.inference.diffusion_prequant import (
            cached_hosted_files_are_the_model,
            cached_prequant_stands_in,
        )
        from hub.utils.inventory_scan import snapshot_pipeline_missing_denoiser

        if not snapshot_pipeline_missing_denoiser(Path(pick.model_path)):
            return pick
        model = _full_model_name(DIFFUSION, pick.model_id)
        hosted = model != pick.model_id
        if hosted and os.environ.get("UNSLOTH_DIFFUSION_NO_MIRROR", "").strip():
            hosted, model = False, pick.model_id
        for hub_cache in dict.fromkeys((None, pick.hub_cache)):
            with media_hub_cache(hub_cache):
                if (
                    cached_hosted_files_are_the_model(pick.model_id, pick.model_path)
                    if hosted
                    else cached_prequant_stands_in(pick.model_id)
                ):
                    return MediaModelPick(model, model, None, "pipeline", hub_cache = hub_cache)
    except Exception as exc:  # noqa: BLE001 -- a failed probe keeps the pick as resolved
        logger.debug("media auto-switch: prequant probe for %s failed: %s", pick.model_id, exc)
    return pick


def _retired_copy_as_base(pick: MediaModelPick) -> MediaModelPick:
    """A retired FLUX.3 copy loads as its base unless complete on disk; locality is proven for the files fetched."""
    from core.inference.diffusion_families import (
        retired_copy_loads_from_disk,
        retired_full_copy_base,
    )

    base = retired_full_copy_base(pick.model_id)
    if base is None:
        return pick
    single = (pick.gguf_filename or "").replace("\\", "/")
    if single and single != "model.safetensors":
        return pick
    if retired_copy_loads_from_disk(pick.model_path):
        return pick
    return MediaModelPick(base, base, None, "pipeline")


async def _require_local(
    owner: str,
    pick: MediaModelPick,
    deadline: float,
    *,
    kind: str,
    openai_errors: bool,
    hf_token: Optional[str],
) -> dict:
    """Refuses unless fully downloaded; returns the cached build's load overrides ({} = auto)."""
    missing, overrides = await bounded(
        asyncio.to_thread(cached_build, owner, pick, hf_token),
        deadline,
        kind = kind,
        openai_errors = openai_errors,
    )
    if missing is None:
        raise refuse(
            UNVERIFIED_MSG.format(model = pick.model_id, kind = kind),
            status_code = 409,
            openai_errors = openai_errors,
            code = "model_not_downloaded",
        )
    if missing:
        raise refuse(
            incomplete_message(pick.model_id, missing, kind),
            status_code = 409,
            openai_errors = openai_errors,
            code = "model_not_downloaded",
        )
    return overrides


async def _acquire_all(locks: list, deadline: float, *, kind: str, openai_errors: bool) -> None:
    acquired: list = []
    try:
        for held in locks:
            await bounded(held.acquire(), deadline, kind = kind, openai_errors = openai_errors)
            acquired.append(held)
    except BaseException:
        for held in reversed(acquired):
            held.release()
        raise


def _consume_detached_error(task: "asyncio.Task") -> None:
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        logger.debug("Media auto-switch: setup finished after the caller stopped waiting: %s", exc)


async def _await_loaded(
    backend: Any,
    name: str,
    pick: MediaModelPick,
    deadline: float,
    *,
    kind: str,
    openai_errors: bool,
) -> bool:
    probe = functools.partial(bounded, deadline = deadline, kind = kind, openai_errors = openai_errors)
    while True:
        progress = await probe(asyncio.to_thread(backend.load_progress)) or {}
        phase = progress.get("phase")
        if phase == "error":
            raise RuntimeError(progress.get("error") or "The model failed to load.")
        if phase in (None, "ready"):
            status = await probe(asyncio.to_thread(backend.status))
            # The landed check, not satisfied_by: this load is ours, so ambiguity is settled.
            if resident_is_pick(status, name, pick):
                return True
            raise RuntimeError(f"'{pick.model_id}' was replaced by another load before it served.")
        if time.monotonic() >= deadline:
            return False
        await asyncio.sleep(POLL_S)


def _reads_the_picks_folder(start: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(start)
    async def wrapper(owner: str, pick: MediaModelPick, *args: Any, **kwargs: Any) -> None:
        with media_hub_cache(pick.reads_from):
            await start(owner, pick, *args, **kwargs)

    return wrapper


@_reads_the_picks_folder
async def _start_load(
    owner: str,
    pick: MediaModelPick,
    current_subject: str,
    hf_token: Optional[str] = None,
    transformer_quant: Optional[str] = None,
    text_encoder_quant: Optional[str] = None,
    loras: Optional[list[dict]] = None,
    picked: Optional[dict] = None,
    engine: Optional[str] = None,
) -> None:
    """``picked``: a person chose this image model; takes load_token and refuse_if_busy."""
    from core.inference.diffusion_families import retired_copy_loads_from_disk
    from core.inference.media_locality import seeded_family_override, snapshot_load_repo

    partition = expected_partition(pick)
    model_path = pick.model_path
    seeded_repo = None if pick.gguf_filename else snapshot_load_repo(owner, pick)
    # By id only the active cache is searched: a complete retired copy in an earlier Models folder keeps its path.
    if seeded_repo and owner == DIFFUSION and retired_copy_loads_from_disk(pick.model_path):
        seeded_repo = None
    if seeded_repo:
        model_path = seeded_repo
    if owner == DIFFUSION:
        from models.inference import DiffusionLoadRequest
        from routes.inference import load_diffusion_model_gated
        await load_diffusion_model_gated(
            DiffusionLoadRequest(
                model_path = model_path,
                display_repo_id = pick.model_id,
                gguf_filename = pick.gguf_filename,
                model_kind = pick.model_kind,
                # An opaquely named repo id carries no family evidence; the snapshot's manifest does.
                family_override = (
                    seeded_family_override(pick.model_path, seeded_repo) if seeded_repo else None
                ),
                transformer_quant = transformer_quant,
                text_encoder_quant = text_encoder_quant,
                hf_token = hf_token,
                loras = loras,
                engine = engine,
                **(
                    {"load_token": picked["load_token"], "local_files_only": True} if picked else {}
                ),
            ),
            current_subject,
            user_initiated = picked is not None,
            **({"refuse_if_busy": picked["refuse_if_busy"]} if picked else {}),
        )
    else:
        from models.inference import VideoLoadRequest
        from routes.video import load_video_model_gated
        await load_video_model_gated(
            VideoLoadRequest(
                model_path = model_path,
                display_repo_id = pick.model_id,
                gguf_filename = pick.gguf_filename,
                model_kind = pick.model_kind,
                h3_task = partition,
                transformer_quant = transformer_quant,
                text_encoder_quant = text_encoder_quant,
                hf_token = hf_token,
            ),
            current_subject,
            user_initiated = False,
        )
    logger.info("Media auto-switch: loading %s on the %s backend", pick.model_id, owner)


async def _gated_start_load(
    owner: str,
    name: str,
    pick: MediaModelPick,
    current_subject: str,
    locks: list,
    deadline: float,
    *,
    kind: str,
    openai_errors: bool,
    hf_token: Optional[str],
    takes_the_gpu: bool,
) -> bool:
    """Chat gate first, then media gates in fixed order; the load must not be interruptible."""
    from fastapi import HTTPException
    from core.inference import gpu_arbiter, gpu_residency
    from core.inference.media_keepwarm import admission_gate
    from core.inference.llama_keepwarm import inference_lifecycle_gate

    try:
        # Under Always, a chat load's GPUs are unknown: refuse now rather than queue behind it.
        if (
            takes_the_gpu
            and gpu_residency.chat_load_in_flight()
            and gpu_arbiter.residents().get(gpu_arbiter.CHAT, ...) is None
            and await asyncio.to_thread(gpu_residency.current_policy) == "always"
        ):
            raise gpu_residency.chat_loading_http_exception(openai_errors = openai_errors)
        needed = (
            (inference_lifecycle_gate(), admission_gate(DIFFUSION), admission_gate(VIDEO))
            if takes_the_gpu
            else (admission_gate(owner),)
        )
        async with contextlib.AsyncExitStack() as gates:
            for gate in needed:
                await bounded(
                    gates.enter_async_context(gate),
                    deadline,
                    kind = kind,
                    openai_errors = openai_errors,
                )
            backend = backend_for(owner)
            if await asyncio.to_thread(
                _resident_serves, owner, lambda resident: satisfied_by(resident, name, pick)
            ):
                return True
            if not await drain(
                owner,
                backend,
                time.monotonic(),
                count_pending = False,
                probe_deadline = deadline,
                kind = kind,
                openai_errors = openai_errors,
            ):
                raise busy(kind, openai_errors)
            from core.inference.ensure_model import ensure_media_load

            await asyncio.to_thread(
                functools.partial(ensure_media_load, owner, kind, name, openai_errors = openai_errors)
            )
            planned = media_locality.pin_planned_gpu_ordinal(
                await bounded(
                    asyncio.to_thread(media_locality.plan_gpu_ordinal, owner, pick),
                    deadline,
                    kind = kind,
                    openai_errors = openai_errors,
                )
            )
            overrides = await _require_local(
                owner,
                pick,
                deadline,
                kind = kind,
                openai_errors = openai_errors,
                hf_token = hf_token,
            )
            # Own task with a cap: a first-run native install can hold the gates for minutes
            setup = asyncio.ensure_future(
                _start_load(
                    owner,
                    pick,
                    current_subject,
                    hf_token,
                    **(overrides or {}),
                )
            )
            media_locality._PLANNED_ORDINAL.reset(planned)  # the task copied the context
            setup.add_done_callback(_consume_detached_error)
            with contextlib.suppress(asyncio.TimeoutError):
                try:
                    await asyncio.wait_for(asyncio.shield(setup), _SETUP_GRACE_S)
                except HTTPException as exc:
                    # The arbiter also catches a generation registered while load preparation was off the loop.
                    if isinstance(exc.detail, dict) and exc.detail.get("error") == "gpu_busy":
                        raise busy(
                            kind,
                            openai_errors,
                            retry_after = int(exc.detail["retry_after"]),
                        ) from exc
                    headers = {k.lower(): v for k, v in (exc.headers or {}).items()}
                    if (
                        headers.get("x-unsloth-refusal")
                        == MULTI_MODEL_REFUSAL_HEADERS["X-Unsloth-Refusal"]
                    ):
                        # Keep multiple models loaded is set to Always: waiting does not help, so no Retry-After.
                        refusal = refuse(
                            exc.detail if isinstance(exc.detail, str) else str(exc.detail),
                            status_code = 409,
                            openai_errors = openai_errors,
                            code = "multi_model_always",
                        )
                        refusal.headers = dict(exc.headers or MULTI_MODEL_REFUSAL_HEADERS)
                        raise refusal from exc
                    raise
            return False
    finally:
        for held in reversed(locks):
            held.release()


async def maybe_auto_switch_media_model(
    requested_model: Optional[str],
    *,
    owner: str,
    current_subject: str,
    openai_errors: bool,
    hf_token: Optional[str] = None,
    before_switch: Optional[Callable[[MediaModelPick], None]] = None,
    edit: Any = None,
) -> None:
    from utils.openai_auto_switch_settings import get_media_auto_switch_enabled

    if not isinstance(requested_model, str) or not requested_model.strip():
        return
    if not get_media_auto_switch_enabled():
        return

    deadline = time.monotonic() + _SWITCH_BUDGET_S
    name = requested_model.strip()
    task = IMAGE_TASK if owner == DIFFUSION else VIDEO_TASK
    kind = "image" if owner == DIFFUSION else "video"

    if await asyncio.to_thread(
        _resident_serves, owner, lambda resident: _resident_answers_exactly(resident, name)
    ):
        return

    pick = await bounded(
        asyncio.to_thread(_resolve_pick, owner, name, task),
        deadline,
        kind = kind,
        openai_errors = openai_errors,
    )
    if pick is None:
        available = format_available(
            await bounded(
                asyncio.to_thread(available_media_model_ids, task),
                deadline,
                kind = kind,
                openai_errors = openai_errors,
            )
        )
        raise refuse(
            f"No downloaded {kind} model matches '{name}'."
            + (f" Downloaded {kind} models: {available}." if available else ""),
            status_code = 404,
            openai_errors = openai_errors,
            code = "model_not_found",
        )

    if owner == DIFFUSION:
        pick = _retired_copy_as_base(pick)

    def satisfied(resident: dict[str, Any]) -> bool:
        return satisfied_by(resident, name, pick)

    if edit is not None and await asyncio.to_thread(_resident_serves, owner, satisfied):
        # Its own status says what it can do; the check below is about the engine a new load would get.
        return
    if edit is not None and (why := await asyncio.to_thread(edit.refusal, pick)):
        raise refuse(
            why,
            status_code = 400,
            openai_errors = openai_errors,
            code = "invalid_value",
        )
    # Before anything is evicted: the load would finish and then be refused for lacking txt2img.
    if owner == DIFFUSION and edit is None and await asyncio.to_thread(is_edit_only, pick):
        raise refuse(
            EDIT_ONLY_MSG.format(model = pick.model_id),
            status_code = 400,
            openai_errors = openai_errors,
            code = "invalid_value",
        )

    # Re-read: an idle unload can land during the index build.
    if await asyncio.to_thread(_resident_serves, owner, satisfied):
        return

    from core.inference.ensure_model import ensure_media_load

    # Before before_switch and the locks: a refused switch must not touch anything.
    await asyncio.to_thread(
        functools.partial(ensure_media_load, owner, kind, name, openai_errors = openai_errors)
    )

    if before_switch is not None:
        await bounded(
            asyncio.to_thread(before_switch, pick),
            deadline,
            kind = kind,
            openai_errors = openai_errors,
        )

    lock = switch_lock(owner)
    takes_the_gpu = await asyncio.to_thread(load_takes_the_gpu)
    gpu_lock = gpu_switch_lock() if takes_the_gpu else None
    locks = [held for held in (gpu_lock, lock) if held is not None]
    with note_switcher(owner):
        with note_waiter(owner):
            await _acquire_all(locks, deadline, kind = kind, openai_errors = openai_errors)
        handed_over = False
        try:
            backend = backend_for(owner)
            if await asyncio.to_thread(_resident_serves, owner, satisfied):
                return
            await _require_local(
                owner,
                pick,
                deadline,
                kind = kind,
                openai_errors = openai_errors,
                hf_token = hf_token,
            )
            if not await drain(
                owner,
                backend,
                min(deadline, time.monotonic() + _DRAIN_WAIT_S),
                # probes answer to the switch budget: only a spent budget is the slow-switch 503
                probe_deadline = deadline,
                kind = kind,
                openai_errors = openai_errors,
            ):
                raise busy(kind, openai_errors)
            # its own task, so a timeout below frees the caller without unwinding gate or lock
            setup = asyncio.ensure_future(
                _gated_start_load(
                    owner,
                    name,
                    pick,
                    current_subject,
                    locks,
                    deadline,
                    kind = kind,
                    openai_errors = openai_errors,
                    hf_token = hf_token,
                    takes_the_gpu = takes_the_gpu,
                )
            )
            setup.add_done_callback(_consume_detached_error)
            handed_over = True
            if await bounded(
                asyncio.shield(setup), deadline, kind = kind, openai_errors = openai_errors
            ):
                return
        finally:
            if not handed_over:
                for held in reversed(locks):
                    held.release()

    try:
        # re-resolved: an engine switch (diffusers <-> sd.cpp) replaces the object
        ready = await _await_loaded(
            backend_for(owner), name, pick, deadline, kind = kind, openai_errors = openai_errors
        )
    except RuntimeError as exc:
        raise refuse(
            f"'{pick.model_id}' could not be loaded: {exc}",
            status_code = 503,
            openai_errors = openai_errors,
            code = "model_load_failed",
        )
    if not ready:
        raise refuse(
            LOADING_MSG.format(model = pick.model_id),
            status_code = 503,
            openai_errors = openai_errors,
            code = "model_loading",
            retry_after = RETRY_AFTER_S,
        )


__all__ = [
    "IMAGE_TASK",
    "VIDEO_TASK",
    "MediaModelPick",
    "available_media_model_ids",
    "invalidate_index",
    "maybe_auto_switch_media_model",
    "resident_answers_media_request",
    "resolve_local_media_model",
]
