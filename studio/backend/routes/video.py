# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""API routes for local text-to-video inference.

The video backend is a deliberate sibling of the diffusion (image) backend, so these routes mirror the
/images/* routes one-for-one: the same validate-before-evict load ordering, the same GPU arbiter handoff (VIDEO
owner in place of DIFFUSION), the same error boundary mapping backend exceptions to HTTP, and the same gallery
CRUD shape. The backend runs in-process and is synchronous, so the blocking calls are offloaded with
asyncio.to_thread to keep the event loop free; the slow operations (load AND generate) run as background jobs
whose begin_* calls return at once, with progress + terminal outcome polled from their *-progress routes. This
module is the single error boundary: backend methods raise, we map to HTTP here.
"""

from __future__ import annotations

import asyncio
import base64
import functools
import hashlib as _hashlib
import inspect
import itertools
import json
import os
import hmac as _hmac
import re as _re
import secrets as _secrets
import threading
import time as _time
import uuid
import weakref
from concurrent.futures import Future
from dataclasses import asdict, dataclass
from dataclasses import field as _dc_field
from datetime import datetime, timezone
from typing import Annotated, Any, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.encoders import jsonable_encoder
from pydantic import ConfigDict, Field, ValidationError, model_validator
from starlette.datastructures import UploadFile
from starlette.responses import StreamingResponse

from auth.authentication import (
    authenticated_via_api_key,
    get_current_subject,
    request_admitted_without_credential,
)
from core.inference import hub_replay
from core.inference.media_folder import load_folder as media_load_folder, plan_in_best_folder
from core.inference.media_plan import media_plan_route, media_plan_scope
from core.inference.model_ids import model_changed_msg, public_model_id
from hub.dependencies import get_hf_token
from hub.services.models import account_access
from hub.services.models.account_access import media_link_account, media_link_target
from utils.account_context import AccountContext, arun_as, current_account, run_as
from utils.lazy_model import BaseModel
from utils.temporary_file_response import TemporaryFileResponse
from loggers import get_logger
from loggers.media_progress import (
    byte_fraction,
    log_media_generation_progress,
    log_media_load_progress,
    reset_media_generation_progress,
    reset_media_load_progress,
)
from models.inference import (
    AudioInputRecord,
    ConnectedVideoModel,
    ConnectedVideoModelsResponse,
    DiffusionDownloadPlanResponse,
    GalleryFlagsPatch,
    GalleryMoveRequest,
    GalleryProjectRequest,
    GalleryProjectResponse,
    GalleryVideo,
    HostedVideoRunning,
    MediaUnloadOutcome,
    MediaUnloadRequest,
    VideoFileSettings,
    VideoGalleryListResponse,
    VideoGenerateProgressResponse,
    VideoGenerateRequest,
    VideoGenerateResponse,
    VideoJob,
    VideoJobCreateRequest,
    VideoJobDeleteResponse,
    VideoJobError,
    VideoJobListResponse,
    VideoLoadProgressResponse,
    VideoLoadRequest,
    VideoLoadUnloadedResponse,
    VideoQueueJob,
    VideoQueueResponse,
    VideoStatusResponse,
    VideoUnloadResponse,
)
from utils.account_context import current_account_id, is_owner_context
from utils.api_errors import openai_error_body, problem_headers
from utils.upload_limits import LIBRARY_UPLOAD_MAX_BYTES, VIDEO_INPUT_REFERENCE_MAX_BYTES

logger = get_logger(__name__)

router = APIRouter()
openai_router = APIRouter()


def _selected_gpu_ordinal(gpu_ids, **kwargs):
    """The images route's resolver, shared so both media routes apply one rule."""
    from routes.inference import _selected_gpu_ordinal as _resolve
    return _resolve(gpu_ids, **kwargs)


def _training_is_active() -> bool:
    from routes.inference import _training_is_active as _images_training_is_active
    return _images_training_is_active()


def _video_backend():
    from core.inference.video import get_video_backend
    return get_video_backend()


async def _fill_default_gguf(request, kind: str, *, local_files_only: bool) -> str:
    if request.gguf_filename or kind not in ("pipeline", "gguf"):
        return kind
    if request.model_kind and request.model_kind != "gguf":
        return kind
    from core.inference.video import resolve_video_model_kind
    from core.inference.video_gguf_default import fill_default_video_gguf

    picked, _kind = await asyncio.to_thread(
        fill_default_video_gguf,
        request.model_path,
        None,
        None,
        hf_token = request.hf_token,
        local_files_only = local_files_only,
        h3_task = request.h3_task,
    )
    if not picked:
        return kind
    request.gguf_filename = picked
    return resolve_video_model_kind(picked, None)


def _derived_h3_task(gguf_filename: Optional[str], kind: str) -> Optional[str]:
    if kind != "gguf" or not gguf_filename:
        return None
    try:
        from core.inference.video_minimax_h3 import h3_transformer_task
        from pathlib import Path as _Path

        from utils.gguf_names import is_h3_gguf

        name = _Path(gguf_filename).name.lower()
        return (
            h3_transformer_task(name)
            if is_h3_gguf(name) or name.startswith("minimax_h3_")
            else None
        )
    except Exception:  # noqa: BLE001 -- a probe failure must not fail the load
        return None


def _h3_task_is_open(fam, kind: str, request: VideoLoadRequest) -> bool:
    """A MiniMax-H3 file whose name names no mode: both modes have the same layers, so the user has to say."""
    if getattr(fam, "name", None) != "minimax-h3" or request.h3_task:
        return False
    if kind == "gguf":
        from utils.gguf_names import h3_named_task
        return h3_named_task(request.gguf_filename) is None
    if kind != "single_file":
        return False
    from core.inference.video_minimax_h3_comfy import h3_comfy_fixed_task

    return h3_comfy_fixed_task(request.gguf_filename) is None


async def _read_hub_header_for_pick(request, allow_network: bool = True) -> None:
    """Validation reads no network, so the header of a GGUF from the Hub is read before it."""
    from core.inference.diffusion_hub_evidence import prefetch_video_pick
    await asyncio.to_thread(
        prefetch_video_pick,
        request.model_path,
        request.gguf_filename,
        request.family_override,
        request.hf_token,
        allow_network,
    )


def _guard_video_load_against_training() -> None:
    """Video VRAM cannot be estimated up front: an active training run refuses the load with 409."""
    from core.training import get_training_backend

    try:
        llm_active = get_training_backend().is_training_active()
    except Exception as e:  # noqa: BLE001
        # An unreadable LLM backend must not disable the diffusion interlock below.
        logger.warning("Could not check training state for video-load guard: %s", e)
        llm_active = False
    diffusion_active = False
    try:
        from core.training.diffusion_training_service import get_diffusion_training_service
        diffusion_active = get_diffusion_training_service().is_active()
    except Exception:  # noqa: BLE001
        diffusion_active = False
    # An SDXL LoRA trainer runs in its own subprocess on the same GPU.
    if not llm_active and not diffusion_active:
        return
    raise HTTPException(
        status_code = 409,
        detail = (
            "Can't load a video model while training is running: the video "
            "pipeline would compete with the training run for GPU memory. Training "
            "was left untouched. Try again after training finishes."
        ),
    )


def _loras_active(loras: Any) -> bool:
    from core.inference import video_lora
    return video_lora.has_active(loras)


def _plan_video_files(
    request: VideoLoadRequest,
    backend: Any,
    kind: str,
    gpu_ordinal: Optional[int],
    allow_device_probe: bool = True,
) -> dict:
    from core.inference.diffusion_memory import unified_oversize_scoped
    plan = unified_oversize_scoped(request.allow_oversized_load, backend.download_plan)
    return plan(
        request.model_path,
        gpu_ordinal = gpu_ordinal,
        gguf_filename = request.gguf_filename,
        base_repo = request.base_repo,
        family_override = request.family_override,
        display_repo_id = request.display_repo_id,
        **({"pinned_path": request.pinned_path} if request.pinned_path else {}),
        model_kind = kind,
        hf_token = request.hf_token,
        text_encoder_quant = request.text_encoder_quant,
        transformer_quant = request.transformer_quant,
        h3_task = request.h3_task,
        # An fp8 LTX-2.3 pick under balanced / low_vram loads bf16 and must not stage the FP8 DiT.
        memory_mode = request.memory_mode,
        speed_mode = request.speed_mode,
        allow_device_probe = allow_device_probe,
        # A LoRA load bakes into the dense denoiser, so no hosted quantized one may be staged.
        loras = request.loras,
    )


@router.post("/video/download-plan", response_model = DiffusionDownloadPlanResponse)
@hub_replay.replays_plan("video")
@media_plan_route
async def video_download_plan(
    request: VideoLoadRequest,
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """The repos + files this pick needs, so the frontend stages them through the Hub
    download manager instead of the load downloading inline. Mirrors /images/download-plan."""
    from routes.inference import (
        _refuse_disabled_nvfp4_checkpoint,
        _refuse_disabled_nvfp4_request,
        _route_nvfp4_request,
    )

    _refuse_disabled_nvfp4_request(request)
    if account_access.managed_account():
        await asyncio.to_thread(account_access.require_media_references, request)
    if account_access.managed_account():
        await asyncio.to_thread(account_access.require_media_model_access, request)
    if account_access.managed_account():
        request = request.model_copy(
            update = {"hf_token": account_access.account_hf_token(request.hf_token)}
        )
    await _refuse_disabled_nvfp4_checkpoint(request)
    request, _ = await _route_nvfp4_request(request, "video")
    from core.inference.diffusion import split_local_checkpoint_path
    from core.inference.diffusion_local_files import resolve_local_single_file
    from core.inference.video import (
        assert_video_precision_available,
        get_video_backend,
        resolve_video_model_kind,
    )
    from core.inference.torch_free import TorchRequiredError, incompatible_plan
    from utils.native_path_leases import redact_native_paths

    backend = get_video_backend()
    try:
        kind = resolve_video_model_kind(request.gguf_filename, request.model_kind)
        if kind == "pipeline" and not request.gguf_filename:
            split = await asyncio.to_thread(split_local_checkpoint_path, request.model_path)
            if split is not None:
                request.model_path, request.gguf_filename = split
                kind = resolve_video_model_kind(split[1], None)
            sole = (
                None
                if split is not None
                else await asyncio.to_thread(resolve_local_single_file, request.model_path)
            )
            if sole is not None:
                request.gguf_filename = sole
                kind = resolve_video_model_kind(sole, None)
        kind = await _fill_default_gguf(request, kind, local_files_only = False)
        await _read_hub_header_for_pick(request)
        fam = await asyncio.to_thread(
            backend.validate_load_request,
            request.model_path,
            gguf_filename = request.gguf_filename,
            family_override = request.family_override,
            display_repo_id = request.display_repo_id,
            model_kind = kind,
            base_repo = request.base_repo,
            transformer_quant = request.transformer_quant,
            text_encoder_quant = request.text_encoder_quant,
            # Some quant refusals are task-keyed: hosted H3 pre-quants are fl2va, so quantized ref2va is rejected.
            h3_task = request.h3_task,
            planning = True,
        )
        # Precision preflight before staging; skipped while training holds the GPU, as the probe initialises CUDA.
        gpu_ordinal = None
        training = fam is not None and await asyncio.to_thread(_training_is_active)
        if fam is not None:
            gpu_ordinal = await _selected_gpu_ordinal(
                request.gpu_ids, allow_ranking = not training, request = request, fam = fam
            )
        if fam is not None and not training:
            from core.inference.video_ltx2 import ltx23_identity_without_hashing
            def _plan_precision_check(*args, **kwargs):
                with ltx23_identity_without_hashing():
                    assert_video_precision_available(*args, **kwargs)

            await asyncio.to_thread(
                _plan_precision_check,
                fam,
                model_kind = kind,
                transformer_quant = request.transformer_quant,
                text_encoder_quant = request.text_encoder_quant,
                memory_mode = request.memory_mode,
                gpu_ordinal = gpu_ordinal,
                checkpoint_filename = request.gguf_filename,
                checkpoint_repo = request.model_path,
                # The LTX-2.5 low-RAM price depends on both: speed decides the encoder, a LoRA the dense DiT.
                speed_mode = request.speed_mode,
                loras_active = _loras_active(request.loras),
                base_repo = request.base_repo,
            )
        elif fam is not None:
            from core.inference.video import refuse_video_cpu_host_ram
            await asyncio.to_thread(
                refuse_video_cpu_host_ram,
                fam,
                model_kind = kind,
                text_encoder_quant = request.text_encoder_quant,
                transformer_quant = request.transformer_quant,
                speed_mode = request.speed_mode,
                base_repo = request.base_repo,
                checkpoint_filename = request.gguf_filename,
                checkpoint_repo = request.model_path,
            )
        if fam is not None:
            from core.inference.video import refuse_without_guardrail_access

            # The picker stages this plan before /video/load, so refuse missing guardrail access before the download.
            await asyncio.to_thread(
                refuse_without_guardrail_access,
                fam,
                kind,
                request.model_path,
                request.hf_token,
                False,
            )
        plan = await asyncio.to_thread(
            plan_in_best_folder,
            functools.partial(
                _plan_video_files,
                request,
                backend,
                kind,
                gpu_ordinal,
                allow_device_probe = not training,
            ),
            request,
            via_api_key,
        )
        if fam is not None:
            from core.inference.video_minimax_h3 import is_h3_native
            from utils.torch_warmup import warm_media_imports_on_page_open

            if not training and not is_h3_native(fam, kind):  # the native engine needs no diffusers
                with media_plan_scope(False):  # as in routes.inference
                    warm_media_imports_on_page_open(to_download = plan["total_bytes"])
            from core.inference.diffusion_precision_offers import (
                text_encoder_options_on_card,
                transformer_refusal,
            )
            from core.inference.diffusion_transformer_quant import plan_precision_options

            from core.inference.video_families import video_family_limits

            plan_target = None
            if not training and gpu_ordinal is not None:
                try:
                    from core.inference.diffusion_device import resolve_diffusion_device_target
                    plan_target = await asyncio.to_thread(
                        resolve_diffusion_device_target, ordinal = gpu_ordinal
                    )
                except Exception:  # noqa: BLE001 -- no target, no probe verdicts
                    plan_target = None

            plan_base = request.model_path if kind == "pipeline" else request.base_repo
            plan = {
                **plan,
                "video_limits": video_family_limits(fam),
                "h3_task_open": _h3_task_is_open(fam, kind, request),
                "precision_options": await asyncio.to_thread(
                    plan_precision_options,
                    getattr(fam, "name", None),
                    model_kind = kind,
                    repo_id = request.model_path,
                    base_repo = request.base_repo,
                    gpu_ordinal = gpu_ordinal,
                    target = plan_target,
                    # Video's native INT8 offload follows the memory request too; unknown here, so counted as possible.
                    offload = None,
                    modular = bool(getattr(fam, "modular_workflow", None)),
                    refusal = lambda scheme: transformer_refusal(
                        fam,
                        scheme,
                        model_kind = kind,
                        base = plan_base,
                        task = request.h3_task,
                        target = plan_target,
                    ),
                ),
                "text_encoder_options": await asyncio.to_thread(
                    text_encoder_options_on_card,
                    fam,
                    gpu_ordinal,
                    model_kind = kind,
                    base = plan_base,
                    target = plan_target,
                ),
            }
        return DiffusionDownloadPlanResponse(**plan)
    except TorchRequiredError as exc:
        return DiffusionDownloadPlanResponse(**incompatible_plan(exc))
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code = 400, detail = redact_native_paths(str(exc)))
    except RuntimeError as exc:
        # A precision-gate RuntimeError is a 409, as in /video/load.
        raise HTTPException(status_code = 409, detail = redact_native_paths(str(exc)))


_VIDEO_LOAD_CANCELLED = "Video load was cancelled."


@router.post("/video/load", response_model = VideoStatusResponse)
@account_access.gpu_busy_route
async def load_video_model(
    request: VideoLoadRequest,
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    from hub.utils.host_paths import (
        raised_inventory_detail,
        redact_host_paths,
        restore_inventory_handles,
    )
    from core.inference.chat_swap_kv import preparing_load

    try:
        with preparing_load("video", request.load_token):
            folder = await asyncio.to_thread(media_load_folder, request, via_api_key)
            with folder, hub_replay.load_request("video", request):
                loaded = await load_video_model_gated(request, current_subject, user_initiated = True)
    except HTTPException as exc:
        # Raising loads skip the wrappers; the inner loader redacts native paths, not inventory handles.
        exc.detail = raised_inventory_detail(exc.detail, via_api_key = via_api_key)
        raise
    hidden = account_access.hidden_load_response(loaded)
    if hidden is not None:
        return hidden
    return redact_host_paths(
        restore_inventory_handles(loaded),
        via_api_key = via_api_key,
    )


async def load_video_model_gated(
    request: VideoLoadRequest,
    current_subject: str,
    *,
    user_initiated: bool = False,
):
    """Media auto-switch awaits this, not the route, so idle unload can tell API loads from user picks."""
    from routes.inference import (
        _nvfp4_route_kwarg,
        _refuse_disabled_nvfp4_checkpoint,
        _refuse_disabled_nvfp4_request,
        _route_nvfp4_request,
    )

    allow_network = user_initiated and not request.local_files_only
    _refuse_disabled_nvfp4_request(request)
    if account_access.managed_account():
        await asyncio.to_thread(account_access.require_media_references, request)
    account_access.require_idle_other_accounts()
    if account_access.managed_account():
        await asyncio.to_thread(account_access.require_media_model_access, request)
    if account_access.managed_account():
        request = request.model_copy(
            update = {"hf_token": account_access.account_hf_token(request.hf_token)}
        )
    await _refuse_disabled_nvfp4_checkpoint(request, allow_network)
    asked = request.model_copy()
    request, nvfp4_route = await _route_nvfp4_request(
        request, "video", user_initiated = user_initiated
    )
    # Tested at entry (begin_load returns early), written at launch (validation may 400 first).
    from routes.inference import (
        _note_load_fetched_with_a_request_token,
        _repo_is_in_the_hub_cache,
    )

    _media_repos_to_record = [
        ref
        for ref in (request.model_path, request.base_repo)
        if ref and _repo_is_in_the_hub_cache(ref) is not True
    ]
    from core.inference.diffusion import split_local_checkpoint_path
    from core.inference.diffusion_local_files import resolve_local_single_file
    from core.inference.diffusion_device import (
        resolve_diffusion_device_target,
        resolve_selected_cuda_ordinal,
    )
    from core.inference.gpu_arbiter import (
        DIFFUSION,
        VIDEO,
        MultiModelAlwaysRefusal,
        acquire_for_request,
        eviction_sink,
        note_evictions,
        begin_media_load,
        guarded_media_begin,
        refusal_for,
        refuse_replacing_media,
        release,
        require_no_foreign_generations,
        resident_slots,
    )
    from core.inference.media_keepwarm import note_load_origin
    from hub.utils.gguf import extract_quant_token
    from core.inference.video import (
        assert_video_precision_available,
        get_video_backend,
        h3_gguf_engine,
        h3_gguf_host_shortfall,
        refuse_without_guardrail_access,
        resolve_video_model_kind,
    )
    from core.inference import video_sd_cpp
    from core.inference.video_minimax_h3 import is_h3_native
    from utils.native_path_leases import redact_native_paths

    from core.inference import files_not_here, hub_reachability, media_load_ids

    backend = get_video_backend()
    try:
        media_load_ids.refuse_cancelled("video", request.load_token)
        kind = resolve_video_model_kind(request.gguf_filename, request.model_kind)
        if kind == "pipeline" and not request.gguf_filename:
            split = await asyncio.to_thread(split_local_checkpoint_path, request.model_path)
            if split is not None:
                request.model_path, request.gguf_filename = split
                kind = resolve_video_model_kind(split[1], None)
            sole = (
                None
                if split is not None
                else await asyncio.to_thread(resolve_local_single_file, request.model_path)
            )
            if sole is not None:
                request.gguf_filename = sole
                kind = resolve_video_model_kind(sole, None)
        kind = await _fill_default_gguf(request, kind, local_files_only = not allow_network)
        await _read_hub_header_for_pick(request, allow_network)
        # Validate cheaply BEFORE touching the GPU so an unloadable pick can't evict chat then 400.
        fam = await asyncio.to_thread(
            backend.validate_load_request,
            request.model_path,
            gguf_filename = request.gguf_filename,
            base_repo = request.base_repo,
            family_override = request.family_override,
            display_repo_id = request.display_repo_id,
            model_kind = kind,
            transformer_quant = request.transformer_quant,
            text_encoder_quant = request.text_encoder_quant,
            h3_task = request.h3_task,
        )
        if request.loras:
            from core.inference import video_lora

            # Before the GPU is touched: a LoRA this load cannot bake, or one for another family, is a 400.
            lora_refusal = video_lora.load_refusal(
                fam, kind, request.transformer_quant, request.loras
            )
            if lora_refusal and video_lora.has_active(request.loras):
                raise ValueError(lora_refusal)
            await asyncio.to_thread(
                video_lora.check_families,
                video_lora.normalize_specs(request.loras),
                getattr(fam, "name", None),
            )
        # Refuse during training before the precision check, whose GPU probe opens a CUDA context.
        _guard_video_load_against_training()
        # begin_load repeats this check, but only after chat is evicted.
        gpu_ordinal = await _selected_gpu_ordinal(request.gpu_ids, request = request, fam = fam)
        await asyncio.to_thread(
            assert_video_precision_available,
            fam,
            model_kind = kind,
            transformer_quant = request.transformer_quant,
            text_encoder_quant = request.text_encoder_quant,
            memory_mode = request.memory_mode,
            gpu_ordinal = gpu_ordinal,
            checkpoint_filename = request.gguf_filename,
            checkpoint_repo = request.model_path,
            speed_mode = request.speed_mode,
            loras_active = _loras_active(request.loras),
            base_repo = request.base_repo,
        )
        if is_h3_native(fam, kind):
            # The loader also refuses low host RAM, but only after eviction, install and download.
            shortfall = await asyncio.to_thread(
                h3_gguf_host_shortfall,
                request.model_path,
                request.gguf_filename,
                h3_task = request.h3_task,
                memory_mode = request.memory_mode,
                gpu_ordinal = gpu_ordinal,
                hf_token = request.hf_token,
                local_files_only = not allow_network,
            )
            if shortfall:
                raise RuntimeError(shortfall)
        # Speech GGUF check here, since the backend's runs after acquire_for evicts chat.
        from core.inference.diffusion_compat import assert_pick_is_not_speech

        await asyncio.to_thread(
            assert_pick_is_not_speech,
            request.model_path,
            request.gguf_filename,
            request.hf_token,
            allow_network,
        )
        # Before chat is evicted: a Nano load without guardrail access would otherwise download ~33 GB first.
        await asyncio.to_thread(
            refuse_without_guardrail_access,
            fam,
            kind,
            request.model_path,
            request.hf_token,
            not allow_network,
        )
        may_download = allow_network and not hub_reachability.offline_mode()
        await asyncio.to_thread(
            files_not_here.refuse_too_large,
            lambda: backend.memory_refusal_before_unload(
                fam,
                request.model_path,
                kind = kind,
                base_repo = request.base_repo,
                gguf_filename = request.gguf_filename,
                transformer_quant = request.transformer_quant,
                text_encoder_quant = request.text_encoder_quant,
                speed_mode = request.speed_mode,
                memory_mode = request.memory_mode,
                loras = request.loras,
                gpu_ordinal = gpu_ordinal,
                hf_token = request.hf_token,
                plan = lambda: _plan_video_files(request, backend, kind, gpu_ordinal)
                if may_download
                else {},
            ),
        )
        from core.inference.same_media_load import load_key, same_load

        def _lacks_files() -> bool:
            if not backend.lacks_denoiser_files(
                fam,
                request.model_path,
                kind = kind,
                transformer_quant = request.transformer_quant,
                text_encoder_quant = request.text_encoder_quant,
                speed_mode = request.speed_mode,
                memory_mode = request.memory_mode,
                loras = request.loras,
                gpu_ordinal = gpu_ordinal,
                hf_token = request.hf_token,
            ):
                return False
            key = load_key(asked, gpu_ordinal, backend, fam) if user_initiated else None
            return key is None or not media_load_ids.keeps_loaded(
                "video", backend, lambda then, state: same_load(then, key, state)
            )

        await asyncio.to_thread(
            files_not_here.refuse,
            "video",
            request.display_repo_id or request.model_path,
            _lacks_files,
            lambda: _plan_video_files(request, backend, kind, gpu_ordinal),
            ask = files_not_here.hub_question(request.model_path, request.hf_token)
            if may_download
            else None,
        )
        # CPU loads take no GPU from chat; they only release stale VIDEO ownership, owner-guarded.
        device = await asyncio.to_thread(
            lambda: video_sd_cpp.host_device()
            if video_sd_cpp.runs_natively(fam, kind)
            else (video_sd_cpp.h3_target if is_h3_native(fam, kind) else lambda target: target)(
                resolve_diffusion_device_target()
            ).device
        )

        if device == "cpu" and video_sd_cpp.runs_natively(fam, kind):
            from core.inference.diffusion_engine_router import native_engine_on_gpu_beside_cpu_torch
            if await asyncio.to_thread(native_engine_on_gpu_beside_cpu_torch):
                device = "gpu"

        same_key = (
            await asyncio.to_thread(load_key, asked, gpu_ordinal, backend, fam)
            if user_initiated
            else None
        )

        def _start_load():
            if same_key is not None and media_load_ids.rejoin(
                "video",
                backend,
                request.load_token,
                lambda key, state: same_load(key, same_key, state),
            ):
                logger.info("video.load: %s is loaded with these settings", request.model_path)
                return backend.status()
            # Record only after every cheap refusal, before the worker gets the credential.
            for _ref in _media_repos_to_record:
                _note_load_fetched_with_a_request_token(_ref, request.hf_token)
            prior = media_load_ids.admitting("video", backend, request.load_token)
            started = backend.begin_load(
                request.model_path,
                display_repo_id = request.display_repo_id,
                # A load nobody asked for may not reach the hub.
                local_files_only = not allow_network,
                gguf_filename = request.gguf_filename,
                base_repo = request.base_repo,
                family_override = request.family_override,
                hf_token = request.hf_token,
                memory_mode = request.memory_mode,
                speed_mode = request.speed_mode,
                attention_backend = request.attention_backend,
                # Only when set: older engines and test doubles take no such argument.
                **({"int8_attention": request.int8_attention} if request.int8_attention else {}),
                transformer_cache = request.transformer_cache,
                transformer_cache_threshold = request.transformer_cache_threshold,
                transformer_quant = request.transformer_quant,
                text_encoder_quant = request.text_encoder_quant,
                model_kind = kind,
                h3_task = request.h3_task,
                gpu_ids = request.gpu_ids,
                # The already-ranked card, so free VRAM drift cannot change the pick.
                gpu_ordinal = gpu_ordinal,
                allow_oversized_load = request.allow_oversized_load,
                **({"loras": request.loras} if request.loras else {}),
                **_nvfp4_route_kwarg(backend.begin_load, nvfp4_route),
            )
            media_load_ids.admitted("video", backend, request.load_token, prior, same_key)
            if media_load_ids.replaces_anothers_model("video", backend):
                return dict(account_access.HIDDEN_RESIDENT)
            return started

        from core.inference.chat_swap_kv import (
            preparing_load_token,
            raise_if_load_cancelled,
            run_unless_load_cancelled,
        )

        preflight = preparing_load_token()

        def _begin_load():
            # Checked under the preflight lock through admission, so a cancel lands before or after it.
            return run_unless_load_cancelled(
                _VIDEO_LOAD_CANCELLED,
                account_access.admit_media_load,
                "video",
                _start_load,
                request.model_path,
            )

        # begin_load signals whatever generation is running, so guard on every device.
        require_no_foreign_generations()
        from core.inference.sd_cpp_args import forces_cpu_backend
        from utils.multi_model_settings import get_multi_model_mode

        multi_model_mode = await asyncio.to_thread(get_multi_model_mode)
        media_names = (request.model_path,)
        # On any device: the load replaces the loaded video model, which no acquire evicts.
        replaced_media = await asyncio.to_thread(
            refuse_replacing_media, VIDEO, multi_model_mode, media_names
        )
        evicted: list = []
        note_evictions(replaced_media, evicted)

        def begin():
            return begin_media_load(VIDEO, multi_model_mode, media_names, _begin_load)

        if is_h3_native(fam, kind):
            from core.inference.diffusion_engine_router import get_active_diffusion_engine
            images = get_active_diffusion_engine()
            if getattr(images, "runs_off_torch_device", False) is True:
                # No arbiter owner evicts it, yet it holds the one managed sd.cpp tree H3 installs into.
                image_slots = resident_slots(DIFFUSION) or [{"kind": "image", "model": ""}]
                if multi_model_mode == "always":
                    raise refusal_for(image_slots, "image")
                note_evictions(image_slots, evicted)
                # A load an unload cancelled never unloads the image model.
                await asyncio.to_thread(
                    run_unless_load_cancelled, _VIDEO_LOAD_CANCELLED, images.unload
                )
        # sd.cpp runs a paravirtual Mac GPU on CPU: take no VIDEO claim; the worker releases any old one.
        forced_cpu = (
            is_h3_native(fam, kind)
            and device == "mps"
            and await asyncio.to_thread(forces_cpu_backend, device)
        )
        if device == "cpu" and is_h3_native(fam, kind):
            device, _engine = await asyncio.to_thread(
                h3_gguf_engine, request.model_path, request.gguf_filename, new_load = True
            )
        if forced_cpu:
            status_dict = await asyncio.to_thread(begin)
        elif device != "cpu":
            # Register the load under the arbiter lock, else a racing acquire evicts VIDEO and both allocate.
            from core.inference.gpu_residency import media_fit_kwargs
            from routes.inference import _diffusion_training_admission

            fit_kwargs = await asyncio.to_thread(
                media_fit_kwargs, VIDEO, request, gpu_ordinal, multi_model_mode
            )
            from core.inference.ensure_model import chat_kept_refusal, media_load_spares_chat
            from core.inference.gpu_arbiter import GpuOwnerBusyError

            spare_chat = await asyncio.to_thread(
                media_load_spares_chat, VIDEO, "video", request.model_path, multi_model_mode
            )

            def _acquire_and_begin():
                raise_if_load_cancelled(_VIDEO_LOAD_CANCELLED)
                admitted = []

                def _admit():
                    # Preflight lock is held until the load registers, so a cancel never lands in between.
                    if preflight is None:
                        return
                    preflight.lock.acquire()
                    admitted.append(True)
                    raise_if_load_cancelled(_VIDEO_LOAD_CANCELLED)

                token = eviction_sink.set(evicted)
                try:
                    with _diffusion_training_admission():
                        return acquire_for_request(
                            VIDEO,
                            guarded_media_begin(VIDEO, multi_model_mode, media_names, _begin_load),
                            admit = _admit,
                            **({"spare_chat": True} if spare_chat else {}),
                            **fit_kwargs,
                        )
                except GpuOwnerBusyError as exc:
                    if not spare_chat:
                        raise
                    raise chat_kept_refusal(
                        "video",
                        request.model_path,
                        multi_model_mode,
                        priced = fit_kwargs.get("need_mib") is not None,
                    ) from exc
                finally:
                    if admitted:
                        preflight.lock.release()
                    eviction_sink.reset(token)

            from core.inference.chat_swap_kv import acquire_then_close, save_chat_kv_before_swap

            swap = await save_chat_kv_before_swap(VIDEO, "video", **fit_kwargs)
            try:
                raise_if_load_cancelled(_VIDEO_LOAD_CANCELLED)
            except BaseException:
                swap.close()
                raise
            status_dict = await acquire_then_close(swap, _acquire_and_begin)
        else:
            await asyncio.to_thread(release, VIDEO)
            status_dict = await asyncio.to_thread(begin)
        # Keyed to the target: this load can still fail with the previous model resident
        note_load_origin(
            VIDEO,
            request.model_path,
            extract_quant_token(request.gguf_filename) if kind == "gguf" else None,
            request.h3_task or _derived_h3_task(request.gguf_filename, kind),
            user_action = user_initiated,
        )
        account_access.note_resident_components(
            "video",
            request.model_path,
            request.base_repo,
            *account_access.media_adapter_references(request),
        )
        reset_media_load_progress("video")
        status_dict = {
            **status_dict,
            "evicted": [slot["model"] for slot in evicted if slot.get("model")],
            "evicted_slots": evicted,
        }
        return VideoStatusResponse(**status_dict)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code = 400, detail = redact_native_paths(str(exc)))
    except account_access.GpuBusyForAnotherAccountError as exc:
        raise account_access.gpu_busy_error() from exc
    except files_not_here.FilesNotHereError as exc:
        raise exc.as_http_exception() from exc
    except MultiModelAlwaysRefusal as exc:
        raise exc.as_http_exception() from exc
    except RuntimeError as exc:
        # A video load is already in progress.
        raise HTTPException(status_code = 409, detail = str(exc))


@router.get("/video/load-progress", response_model = VideoLoadProgressResponse)
async def video_load_progress(
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    # Off the loop: load_progress() walks the Hub cache and may build the backend, taking seconds.
    answer = await asyncio.to_thread(_video_load_progress_answer)
    if not isinstance(answer, dict):
        return answer
    from hub.utils.host_paths import redact_load_progress

    return VideoLoadProgressResponse(**redact_load_progress(answer, via_api_key = via_api_key))


def _video_load_progress_answer():
    from core.inference.chat_swap_kv import saving_progress

    saving = saving_progress("video")
    if saving is not None:
        return VideoLoadProgressResponse(**saving)
    if account_access.resident_hidden("video"):
        return account_access.hidden_resident_response()
    from core.inference.video import get_video_backend

    if account_access.managed_account() and account_access.resident_hidden(
        "video", get_video_backend().status().get("repo_id")
    ):
        return account_access.hidden_resident_response()
    progress = get_video_backend().load_progress()
    fraction = byte_fraction(progress.get("downloaded_bytes"), progress.get("expected_bytes"))
    log_media_load_progress("video", progress.get("phase"), fraction)
    return progress


_generation_account: Optional[str] = None
_generation_lock = threading.Lock()


def _note_generation_account() -> None:
    global _generation_account
    from utils.account_context import current_account
    with _generation_lock:
        _generation_account = current_account().account_id


def _reserved_generation_account(backend) -> Optional[str]:
    reserved = getattr(backend, "generate_job_account", None)
    return reserved() if callable(reserved) else None


def _generation_started_by(backend) -> Optional[str]:
    """The backend's reservation wins: it is taken before begin_generate returns."""
    reserved = _reserved_generation_account(backend)
    if reserved is not None:
        return reserved
    with _generation_lock:
        return _generation_account


def _read_generate_progress(backend, expected_account):
    if expected_account is None:
        return backend.generate_progress()
    try:
        params = inspect.signature(backend.generate_progress).parameters
    except (TypeError, ValueError):
        params = {}
    accepts = "expected_account" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    if not accepts:
        return backend.generate_progress()
    return backend.generate_progress(expected_account = expected_account)


_UNREAD = object()


def _generation_hidden(backend, started_by = _UNREAD) -> bool:
    """A caller that acts on the reservation passes the read it will act on."""
    if started_by is _UNREAD:
        started_by = _generation_started_by(backend)
    if started_by is not None:
        # Owner included: administering the machine covers a resident model, not a clip's prompt.
        from utils.account_context import current_account
        return started_by != current_account().account_id
    return account_access.resident_hidden("video") or (
        account_access.managed_account()
        and account_access.resident_hidden("video", backend.status().get("repo_id"))
    )


def _refuse_page_request_for(request: VideoGenerateRequest, fam, h3_task, engine) -> None:
    from core.inference.video import assert_first_frame_pipeline_available
    from core.inference.video_families import (
        snap_num_frames,
        validate_video_continuation,
        validate_video_flow_controls,
        validate_video_keyframe_conditioning,
        validate_video_reference_conditioning,
        validate_video_request_shape,
    )

    validate_video_request_shape(
        fam, request.width, request.height, request.num_frames, fps = request.fps
    )
    validate_video_keyframe_conditioning(
        fam,
        h3_task,
        has_keyframes = bool(request.first_frame or request.last_frame),
        has_last_frame = bool(request.last_frame),
    )
    if request.first_frame:
        assert_first_frame_pipeline_available(fam)
        _check_ltx25_switch_frame(fam, request.first_frame, request.width is None)
    validate_video_reference_conditioning(
        fam,
        h3_task,
        has_references = bool(
            request.reference_images or request.reference_videos or request.reference_audios
        ),
        reference_image_size = request.reference_image_size,
        engine = engine,
    )
    validate_video_flow_controls(
        fam,
        request.flow_shift,
        request.audio_flow_shift,
        engine = _flow_shift_check_engine(engine, request.audio_flow_shift),
    )
    validate_video_continuation(
        fam,
        has_video = bool(request.continuation_video),
        keep = request.continuation_keep,
        num_frames = snap_num_frames(fam, request.num_frames or fam.default_num_frames),
    )


def _connected_video_models() -> list[ConnectedVideoModel]:
    from core.inference import hosted_videos
    from core.inference.providers import get_base_url
    from storage import credential_secrets, providers_db

    out = []
    for row in providers_db.list_providers():
        if not row.get("is_enabled") or not credential_secrets.provider_api_key_saved(row["id"]):
            continue
        base_url = row.get("base_url") or get_base_url(row["provider_type"])
        for spec in hosted_videos.provider_models(row["provider_type"], base_url):
            if row.get("shared_by_owner") and spec.id not in (row.get("models") or []):
                continue
            out.append(
                ConnectedVideoModel(
                    provider_id = row["id"],
                    provider_name = row.get("display_name") or row["provider_type"],
                    provider_type = row["provider_type"],
                    **spec.describe(),
                )
            )
    return out


@router.get("/video/connected-models", response_model = ConnectedVideoModelsResponse)
async def connected_video_models(
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """Video models the saved connections can run, each with the settings it takes."""
    from core.inference import hosted_videos

    if via_api_key:
        return ConnectedVideoModelsResponse()
    # An account that was turned on again left its paid clips on record.
    _follow_cloud_videos(current_account())
    models = await asyncio.to_thread(_connected_video_models)
    if any(model.provider_type == "openrouter" for model in models):
        await hosted_videos.refresh_prices()
        for model in models:
            spec = hosted_videos.known_model(model.provider_type, model.id)
            model.second_prices = hosted_videos.second_prices(spec) if spec else {}
    return ConnectedVideoModelsResponse(models = models)


async def _video_connection(provider_id: str, model: str) -> tuple[Any, str, Any]:
    from core.inference import hosted_videos
    from core.inference.external_provider import ExternalProviderClient
    from core.inference.providers import get_base_url, validate_provider_base_url
    from routes.provider_credentials import provider_config_guard, resolve_provider_api_key_or_400
    from storage import providers_db

    config = await asyncio.to_thread(providers_db.get_provider, provider_id)
    if config is None:
        raise HTTPException(
            status_code = 404, detail = "This provider is no longer connected. Choose another model."
        )
    async with provider_config_guard(
        provider_id, shared_by_owner = bool(config.get("shared_by_owner"))
    ):
        # Re-read under the guard: an edit must not pair a new address with the old key.
        config = await asyncio.to_thread(providers_db.get_provider, provider_id)
        if config is None or not config["is_enabled"]:
            raise HTTPException(status_code = 400, detail = "This provider is turned off.")
        account_access.require_connection_model_allowed(config, model)
        try:
            base_url = validate_provider_base_url(
                config["base_url"] or get_base_url(config["provider_type"]) or ""
            )
        except ValueError as exc:
            raise HTTPException(status_code = 400, detail = str(exc)) from None
        spec = hosted_videos.find(config["provider_type"], base_url, model)
        if spec is None:
            raise HTTPException(
                status_code = 400, detail = f"'{model}' cannot make videos on this connection."
            )
        account_access.require_connection_model_allowed(config, spec.id)
        api_key = await asyncio.to_thread(resolve_provider_api_key_or_400, provider_id, None)
    if not api_key:
        raise HTTPException(status_code = 400, detail = "This provider has no saved API key.")
    client = ExternalProviderClient(
        provider_type = config["provider_type"],
        base_url = base_url,
        api_key = api_key,
        **({"extra_headers": config["extra_headers"]} if config.get("extra_headers") else {}),
    )
    return spec, config.get("display_name") or config["provider_type"], client


def _cloud_connect(account: AccountContext, generator: str):
    from core.inference import hosted_videos
    from core.inference.hosted_images import parse_generator

    picked = parse_generator(generator)

    async def connect():
        if picked is None:
            raise hosted_videos.HostedVideoError("This clip's provider is not known any more.")
        if not await asyncio.to_thread(_queued_account_active, account):
            raise hosted_videos.HostedVideoError("This account is no longer active.")
        try:
            return (await _video_connection(*picked))[2]
        except HTTPException as exc:
            raise hosted_videos.HostedVideoError(_refusal_error(exc)["message"]) from None

    return connect


def _follow_cloud_videos(account: AccountContext, again: bool = False) -> None:
    from core.inference import hosted_video_jobs
    from utils.paths import storage_roots

    if not again and account.account_id in hosted_video_jobs._read:
        return
    try:
        hosted_video_jobs.resume(
            account.account_id,
            storage_roots.workspace_root(),
            functools.partial(_cloud_connect, account),
        )
    except Exception as exc:  # noqa: BLE001 -- one account's clips must not hold up another's
        logger.warning("video.cloud_resume_failed: %s", type(exc).__name__)


async def resume_cloud_videos() -> None:
    from auth import storage
    from utils.account_context import OWNER, bind_account, reset_account

    def accounts() -> list:
        listed = [storage.get_account_by_id(row["account_id"]) for row in storage.list_accounts()]
        return [OWNER, *(a for a in listed if a is not None and not a.is_owner)]

    for account in await asyncio.to_thread(accounts):
        token = bind_account(account)
        try:
            _follow_cloud_videos(account, again = True)
        finally:
            reset_account(token)


def _cloud_answer(job) -> VideoGenerateResponse:
    from core.inference import hosted_video_jobs

    waiting = hosted_video_jobs.waiting(job.account_id)
    if job in waiting:
        return VideoGenerateResponse(
            status = "queued", video_id = job.id, queue_position = waiting.index(job) + 1
        )
    return VideoGenerateResponse(video_id = job.id)


_named_answers: dict[tuple[str, str], asyncio.Future] = {}
_NAMED_ANSWERS_KEPT = 256


async def _answered_once(
    request_id: str,
    start,
    *,
    hosted: bool = False,
) -> VideoGenerateResponse:
    from core.inference import hosted_video_jobs

    key = (current_account_id(), request_id)
    if (earlier := _named_answers.get(key)) is not None:
        return await asyncio.shield(earlier)
    if hosted:
        _follow_cloud_videos(current_account())
        if (job := hosted_video_jobs.by_request(*key)) is not None:
            return _cloud_answer(job)
    answer = _named_answers[key] = asyncio.get_running_loop().create_future()
    done = [k for k, future in _named_answers.items() if future.done()]
    for old in done[: max(0, len(_named_answers) - _NAMED_ANSWERS_KEPT)]:
        _named_answers.pop(old, None)
    try:
        result = await start()
    except BaseException as exc:
        # A refusal ordered nothing, so the same request may be tried again.
        _named_answers.pop(key, None)
        refusal = exc if isinstance(exc, HTTPException) else HTTPException(status_code = 500)
        answer.set_exception(refusal)
        answer.exception()
        raise
    answer.set_result(result)
    return result


async def _generate_with_connection(
    request: VideoGenerateRequest, video_id: str
) -> VideoGenerateResponse:
    from core.inference import hosted_video_jobs, hosted_videos
    from core.inference.hosted_images import parse_generator
    from routes.gallery_write import require_gallery_available
    from utils.paths import storage_roots

    picked = parse_generator(request.generator)
    if picked is None:
        raise HTTPException(status_code = 400, detail = "Choose a video model of a connected provider.")
    if (
        request.reference_images
        or request.reference_videos
        or request.reference_audios
        or request.continuation_video
    ):
        raise HTTPException(
            status_code = 400,
            detail = "A provider's video model takes a prompt and start or end frames, not references "
            "or a clip to continue.",
        )
    try:
        # Reads the finished clip; found missing after the provider was paid, it would cost the clip.
        await asyncio.to_thread(__import__, "av")
    except ImportError:
        raise HTTPException(
            status_code = 501, detail = "Cloud video needs the 'av' package (PyAV)."
        ) from None
    spec, provider, _ = await _video_connection(*picked)
    seed = request.seed
    if seed is None and spec.supports_seed:
        seed = _secrets.randbelow(hosted_videos.SEED_MAX)
    try:
        order = await asyncio.to_thread(
            hosted_videos.checked_order,
            spec,
            prompt = request.prompt,
            duration = request.duration_s,
            ratio = request.aspect_ratio,
            choices = request.connection_options,
            negative_prompt = request.negative_prompt,
            seed = seed,
            first_frame = request.first_frame,
            last_frame = request.last_frame,
        )
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from None

    await require_gallery_available("videos")
    account = current_account()
    job = hosted_video_jobs.HostedVideoJob(
        id = video_id,
        account_id = account.account_id,
        spec = spec,
        order = order,
        provider = provider,
        generator = request.generator,
        connect = _cloud_connect(account, request.generator),
        folder = storage_roots.workspace_root(),
        request_id = request.request_id,
        continued_from = request.continued_from,
    )
    if request.request_id:
        from core.inference import video_gallery
        if (saved := await asyncio.to_thread(video_gallery.get_record, video_id)) is not None:
            hosted_video_jobs.add_saved(job, saved)
            return _cloud_answer(job)
    try:
        hosted_video_jobs.add(job)
    except hosted_video_jobs.TrackFull as exc:
        raise HTTPException(status_code = 429, detail = str(exc)) from None
    return _cloud_answer(job)


@router.post("/video/generate", response_model = VideoGenerateResponse)
@account_access.gpu_busy_route
async def generate_video(
    request: VideoGenerateRequest,
    current_subject: str = Depends(get_current_subject),
    hf_token: Optional[str] = Depends(get_hf_token),
    *,
    http_request: Request = None,
    expect_model: Annotated[Optional[str], Query(max_length = 1024)] = None,
):
    """Start a generation job and return at once (the begin_load pattern): a clip
    takes minutes, and secure mode's tunnel caps the origin response window near
    100 seconds, so the response must not span the generation. The worker runs the
    generate + gallery-persist pipeline; the terminal outcome (completed with the
    saved record / failed with a client-safe error) arrives via generate-progress.

    While another video renders or waits, the clip joins the one video queue (as /v1/videos
    and the chat tool do) and the answer is ``queued`` with its place and ETA; GET /video/queue
    follows it until it starts.

    With media auto-switch on, ``model`` names the video model to generate on and is loaded
    when it is not the resident one.

    ``generator`` names a saved connection's model instead: its provider makes the clip beside any
    local render, and the same routes follow and stop it by its ``video_id``.

    ``expect_model`` (``model_ref`` of GET /video/status) refuses the clip when another model is loaded."""
    from core.inference import hosted_video_jobs, video_gallery

    if request.generator:
        from auth.authentication import security
        from core.inference.llama_keepwarm import (
            untrack_current_media_request,
            untrack_current_request,
        )

        if http_request is not None:
            untrack_current_request(http_request.scope)
            untrack_current_media_request(http_request.scope)
        if http_request is None or await authenticated_via_api_key(await security(http_request)):
            raise HTTPException(
                status_code = 403,
                detail = "A connected provider's video models can only be used from the Unsloth UI.",
            )

    async def start() -> VideoGenerateResponse:
        if request.generator:
            video_id = (
                hosted_video_jobs.clip_id(current_account_id(), request.request_id)
                if request.request_id
                else uuid.uuid4().hex
            )
            return await _generate_with_connection(request, video_id)
        pinned = None
        if expect_model is not None:
            pinned = await asyncio.to_thread(_require_expected_video_model, expect_model)
        video_id = uuid.uuid4().hex
        video_gallery.note_continued(video_id, request.continued_from)
        return await _generate_here(request, current_subject, hf_token, video_id, pinned)

    if request.request_id:
        return await _answered_once(request.request_id, start, hosted = bool(request.generator))
    return await start()


def _model_ref(status: dict) -> str:
    """One MiniMax-H3 repo holds a model for start and end pictures and one for references."""
    from core.inference.remote_unsloth_images import model_id

    name = ":".join(filter(None, (model_id(status), status.get("h3_task"))))
    specs = status.get("baked_lora_specs")
    if not specs:
        return name
    # Another device can change only the LoRA or its strength. Hashed: the reference travels in the URL.
    build = json.dumps((name, specs, status.get("baked_lora_files") or {}), sort_keys = True)
    return "video-lora:" + _hashlib.sha256(build.encode()).hexdigest()


def _require_expected_video_model(expect_model: str) -> Optional[tuple]:
    """The checked model, for the start or the queue to pin; None when nothing is loaded."""
    backend = _video_backend()
    snapshot, state = backend.generation_snapshot()
    status = backend.status()
    # While another model loads nothing is resident, and the clip would wait for that one.
    changed = (
        _model_ref(status) != expect_model if status.get("loaded") else backend.loading_repo_ids()
    )
    if changed:
        raise HTTPException(status_code = 409, detail = model_changed_msg("video"))
    return _resident_identity(snapshot, state) if state is not None else None


async def _generate_here(
    request: VideoGenerateRequest,
    current_subject: str,
    hf_token: Optional[str],
    video_id: str,
    pinned_model: Optional[tuple] = None,
) -> VideoGenerateResponse:
    arrival = next(_arrivals)
    started, _ = await _start_now(
        lambda: _start_page_video(
            request, current_subject, hf_token, video_id, pinned_model = pinned_model
        ),
        arrival,
    )
    if started:
        return VideoGenerateResponse(video_id = video_id)
    try:
        return await _queue_page_video(
            request, current_subject, hf_token, video_id, arrival, pinned_model
        )
    finally:
        _end_admission(arrival)


async def _queue_page_video(
    request: VideoGenerateRequest,
    current_subject: str,
    hf_token: Optional[str],
    video_id: str,
    arrival: int,
    pinned_model: Optional[tuple] = None,
) -> VideoGenerateResponse:
    display = await asyncio.to_thread(_page_queue_display, request)
    entry = _QueuedVideo(
        id = video_id,
        account = current_account(),
        subject = current_subject,
        hf_token = hf_token,
        body = None,
        reference = None,
        inputs = None,
        seed = request.seed,
        created_at = int(_time.time()),
        model = display.model,
        size = display.size,
        seconds = display.seconds,
        kind = "page",
        page = request,
        prompt = request.prompt,
        clip_key = display.clip_key,
        steps = display.steps,
        batch_guidance = display.batch_guidance,
        batch_fps = display.batch_fps,
        arrival = arrival,
        pinned_model = pinned_model or display.pinned_model,
        batch_shifts = display.batch_shifts,
        payload_bytes = _payload_bytes(request.model_dump()),
    )
    try:
        _enqueue_video(entry)
    except _VideoQueueFull as exc:
        raise HTTPException(status_code = 429, detail = str(exc))
    position, eta = await asyncio.to_thread(_queue_place, entry)
    return VideoGenerateResponse(
        status = "queued", video_id = video_id, queue_position = position, eta_seconds = eta
    )


def _queued_model_change(pinned_model: Optional[tuple], status: dict, state) -> Optional[str]:
    """Why a clip queued for pinned_model may not run now; None when it may, or when nothing is loaded."""
    if pinned_model is None or state is None:
        return None
    loaded = _resident_identity(status, state)
    if loaded == pinned_model:
        return None
    was, now = _build_labels(pinned_model, loaded)
    hidden = account_access.managed_account() and account_access.resident_hidden(
        "video", status.get("repo_id")
    )
    named = (
        f" It was queued for {was}, and {now} is loaded now." if was != now and not hidden else ""
    )
    return (
        "The video model changed while this clip was queued, so it was not rendered on the new one."
        f"{named} Generate it again."
    )


def _build_labels(first: tuple, second: tuple) -> tuple[str, str]:
    """Names two builds from _resident_identity; two builds of one model by what differs."""
    from core.inference.video_minimax_h3 import H3_TASK_REFERENCES

    names = [public_model_id(build[0]) or "another model" for build in (first, second)]
    if names[0] != names[1]:
        return names[0], names[1]

    def details(build: tuple) -> dict:
        _repo, _kind, _variant, h3_task, _family, adapters, file, _base, *precisions = build
        return {
            "file": public_model_id(file and os.path.basename(file)),
            "mode": h3_task
            and (
                "reference to video" if h3_task == H3_TASK_REFERENCES else "text / frames to video"
            ),
            "adapters": " + ".join(f"LoRA {public_model_id(i)} at {w:g}" for i, w in adapters)
            or "no LoRA",
            "precision": " / ".join(p for p in precisions if p) or "standard precision",
        }

    seen = [details(build) for build in (first, second)]
    differs = [key for key in seen[0] if seen[0][key] != seen[1][key]]
    labels = [", ".join([names[0], *(row[key] for key in differs if row[key])]) for row in seen]
    return labels[0], labels[1]


def _resident_identity(status: dict, state) -> tuple:
    """A queued clip is judged on the resident build: family, baked adapters, checkpoint, base and precisions."""
    from core.inference.video_lora import baked_lora_specs

    try:
        adapters = tuple(
            (str(spec.get("id")), float(spec.get("weight") or 0.0))
            for spec in baked_lora_specs(getattr(state, "pipe", None))
        )
    except Exception:  # noqa: BLE001 -- an unreadable pipe never blocks a start
        adapters = ()
    return (
        status.get("repo_id"),
        status.get("model_kind"),
        status.get("gguf_variant"),
        status.get("h3_task"),
        getattr(getattr(state, "family", None), "name", None),
        adapters,
        # The checkpoint itself: one repo can hold several at one quant (LTX-2.5 dev at the root,
        # distilled under distilled/), and the companion base and precisions are part of the build.
        *(
            str(value) if value is not None else None
            for value in (
                getattr(state, name, None)
                for name in (
                    "gguf_filename",
                    "base_repo",
                    "transformer_quant",
                    "text_encoder_quant",
                )
            )
        ),
    )


def _check_ltx25_switch_frame(
    fam,
    source: Optional[str],
    match_source: bool,
    decoded_images = None,
) -> None:
    if fam.name != "ltx-2.5" or not source:
        return
    from core.inference.video_ltx25 import ltx25_canvas_for_aspect
    from core.inference.video_minimax_h3 import take_decoded_image

    pool = decoded_images.pool() if decoded_images is not None else None
    first = take_decoded_image(pool, source, max_side = 4096, max_pixels = None)
    if match_source:
        ltx25_canvas_for_aspect(*first.size)


async def _start_page_video(
    request: VideoGenerateRequest,
    current_subject: str,
    hf_token: Optional[str],
    video_id: str,
    queued_account: Optional[AccountContext] = None,
    pinned_model: Optional[tuple] = None,
    batch: Optional[str] = None,
) -> None:
    """Busy raises VIDEO_GENERATION_BUSY_MSG (queue waits); pinned_model refuses another model, even if swapped in."""
    from core.inference.gpu_arbiter import VIDEO
    from core.inference.media_auto_switch import maybe_auto_switch_media_model
    from core.inference.video import get_video_backend, video_failure_detail
    from core.inference.video_families import (
        VIDEO_GENERATION_BUSY_MSG,
        VIDEO_MODEL_CHANGED_MSG,
        VIDEO_NOT_LOADED_MSG,
        VideoShapeError,
    )
    from routes.gallery_write import require_gallery_available

    def _refuse_unservable_request(pick) -> None:
        from core.inference.media_model_index import expected_partition
        from core.inference.video import _detect_load_family, resolve_video_model_kind
        from core.inference.video_minimax_h3 import is_h3_native

        fam = _detect_load_family(pick.model_path, pick.gguf_filename, None)
        if fam is None:
            return
        # the engine is only knowable up front where the pick decides it, as an h3 gguf does
        kind = resolve_video_model_kind(pick.gguf_filename, pick.model_kind)
        engine = "sd_cpp" if is_h3_native(fam, kind) else None
        _refuse_page_request_for(request, fam, expected_partition(pick), engine)

    await require_gallery_available("videos")
    # Before the backend is resolved: the requested model may be the one this brings up.
    try:
        await maybe_auto_switch_media_model(
            request.model,
            owner = VIDEO,
            current_subject = current_subject,
            openai_errors = False,
            hf_token = hf_token,
            before_switch = _refuse_unservable_request,
        )
    except VideoShapeError as exc:
        raise HTTPException(status_code = 422, detail = str(exc))
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc))

    backend = get_video_backend()
    generate_kwargs = dict(
        prompt = request.prompt,
        negative_prompt = request.negative_prompt,
        width = request.width,
        height = request.height,
        num_frames = request.num_frames,
        fps = request.fps,
        steps = request.steps,
        guidance = request.guidance,
        guidance_2 = request.guidance_2,
        seed = request.seed,
        first_frame = request.first_frame,
        last_frame = request.last_frame,
        reference_images = request.reference_images,
        reference_videos = [r.model_dump() for r in request.reference_videos or []] or None,
        reference_audios = request.reference_audios,
        reference_image_size = request.reference_image_size,
        flow_shift = request.flow_shift,
        audio_flow_shift = request.audio_flow_shift,
        sampler = request.sampler,
        continuation_video = request.continuation_video,
        continuation_keep = request.continuation_keep,
        live_preview = request.live_preview,
        draft_decode = request.draft_decode,
        video_id = video_id,
        record_outcome = False,
        **_batch_kwargs(batch),
    )
    # Authorize the reservation-pinned token: a gap load must not render another account's weights.
    for attempt in range(2):
        expected_state = None
        if account_access.managed_account() or pinned_model is not None:
            status, expected_state = await asyncio.to_thread(backend.generation_snapshot)
            # Nothing resident is the not-loaded refusal below, not a changed model.
            changed = _queued_model_change(pinned_model, status, expected_state)
            if changed:
                raise HTTPException(status_code = 409, detail = changed)
        if account_access.managed_account():
            await asyncio.to_thread(account_access.require_media_generation_access, status, "video")
        try:
            await _reserve_page_video(
                backend,
                queued_account,
                {
                    **generate_kwargs,
                    **({"expected_state": expected_state} if expected_state is not None else {}),
                },
            )
        except VideoShapeError as exc:
            # Must stay before the 400 below: VideoShapeError IS a ValueError.
            raise HTTPException(status_code = 422, detail = str(exc))
        except ValueError as exc:
            raise HTTPException(status_code = 400, detail = str(exc))
        except RuntimeError as exc:
            # Match the sentinels exactly so an unrelated failure cannot leak its message.
            msg = str(exc)
            if msg == VIDEO_MODEL_CHANGED_MSG and attempt == 0:
                continue
            if msg == VIDEO_NOT_LOADED_MSG:
                raise HTTPException(
                    status_code = 409,
                    detail = msg,
                    headers = problem_headers("not_loaded", kind = "video"),
                )
            if msg in (VIDEO_GENERATION_BUSY_MSG, VIDEO_MODEL_CHANGED_MSG):
                raise HTTPException(status_code = 409, detail = msg)
            logger.error("video.generate_failed: %s", exc, exc_info = True)
            raise HTTPException(status_code = 500, detail = video_failure_detail(exc))
        break

    if batch != "join":
        # A batch rider is not the running job: keep the job's owner and progress log.
        _note_generation_account()
        reset_media_generation_progress("video")


def _generate_progress_response(progress: dict) -> VideoGenerateProgressResponse:
    from core.inference import video_gallery

    video = progress.get("video")
    if video and video_gallery.is_held(video["id"]):
        progress = {**progress, "video": None}
    return VideoGenerateProgressResponse(**progress)


@router.get("/video/generate-progress", response_model = VideoGenerateProgressResponse)
async def video_generate_progress(
    current_subject: str = Depends(get_current_subject),
    video_id: Optional[str] = Query(None, max_length = 128),
    preview: bool = Query(False),
):
    """``video_id`` names the caller's clip: once it has ended its own outcome answers, even after
    a successor's progress replaced it (the queue starts the next clip at once). Without it, a clip a
    connection is making answers while nothing renders here. ``preview``: a visible page keeps the
    denoise loop producing live previews."""
    from core.inference import hosted_video_jobs

    account_id = current_account_id()
    if video_id and (cloud := hosted_video_jobs.get(account_id, video_id)) is not None:
        cloud.told = cloud.told or cloud.ended
        return VideoGenerateProgressResponse(**cloud.progress())
    answer = await _local_generate_progress(video_id, preview)
    if video_id or getattr(answer, "active", False):
        return answer
    cloud = hosted_video_jobs.followed(account_id)
    return VideoGenerateProgressResponse(**cloud.progress()) if cloud else answer


async def _local_generate_progress(video_id: Optional[str], preview: bool):
    # Keep off the loop: this is usually the first import of the video stack.
    backend = await asyncio.to_thread(_video_backend)
    outcome_of = getattr(backend, "generate_outcome", None)
    if video_id and callable(outcome_of):
        outcome = outcome_of(video_id, current_account_id())
        if outcome is not None:
            return _generate_progress_response(outcome)
    # A clip riding the running batch answers its own account, never the job owner's view.
    member_of = getattr(backend, "member_progress", None)
    if callable(member_of):
        member = member_of(video_id, current_account_id())
        if member is not None:
            log_media_generation_progress("video", member)
            return _generate_progress_response(member)
    # The backend rechecks the owner under its lock; a successor can reserve mid-poll.
    reserved = _reserved_generation_account(backend)
    if reserved is not None:
        started_by = reserved
    else:
        with _generation_lock:
            started_by = _generation_account
    if _generation_hidden(backend, started_by):
        return account_access.hidden_generate_progress_response(VideoGenerateProgressResponse)
    progress = _read_generate_progress(backend, reserved)
    if progress is None:
        # The reservation changed hands mid-poll; the successor's progress is hidden.
        return account_access.hidden_generate_progress_response(VideoGenerateProgressResponse)
    if preview is True:  # a direct call gets the Query default object
        from core.inference.diffusion_preview import note_preview_watch
        note_preview_watch("video")
    log_media_generation_progress("video", progress)
    return _generate_progress_response(progress)


@router.get("/video/queue", response_model = VideoQueueResponse)
async def video_queue_jobs(current_subject: str = Depends(get_current_subject)):
    """The caller's waiting videos, each with its place and ETA, and the connection clips running for the caller."""
    return await asyncio.to_thread(_own_video_queue)


_CANCEL_BODY_MSG = 'Send a JSON object such as {"video_id": "..."}, or no body.'


async def _cancel_video_id(request: Request) -> Optional[str]:
    import json

    raw = await request.body()
    if not raw.strip():
        return None
    try:
        body = json.loads(raw)
    except ValueError:
        raise HTTPException(status_code = 422, detail = _CANCEL_BODY_MSG)
    if not isinstance(body, dict):
        raise HTTPException(status_code = 422, detail = _CANCEL_BODY_MSG)
    video_id = body.get("video_id")
    if video_id is not None and not isinstance(video_id, str):
        raise HTTPException(status_code = 422, detail = _CANCEL_BODY_MSG)
    if video_id is not None and not video_id.strip():
        # An empty id must not widen into a cancel of whatever is rendering.
        raise HTTPException(
            status_code = 422, detail = "video_id is empty; leave it out to stop the running render."
        )
    return video_id


@router.post("/video/generate/cancel")
async def cancel_video_generation(
    request: Request, current_subject: str = Depends(get_current_subject)
):
    from core.inference import hosted_video_jobs

    video_id = await _cancel_video_id(request)
    account_id = current_account_id()
    cancelled = hosted_video_jobs.cancel(account_id, video_id) if video_id is not None else None
    if cancelled is None:
        cancelled = await _cancel_queued_or_running(video_id)
        if video_id is None and not cancelled:
            cancelled = bool(hosted_video_jobs.cancel(account_id))
    if video_id is not None and not cancelled:
        # Hidden and foreign renders answer the same, so this reveals nothing about them.
        raise HTTPException(status_code = 409, detail = "That video is not rendering.")
    return {"cancelled": cancelled}


class VideoFetchAgainRequest(BaseModel):
    video_id: str = Field(..., max_length = 128)


@router.post("/video/generate/fetch-again")
async def fetch_paid_video_again(
    body: VideoFetchAgainRequest, current_subject: str = Depends(get_current_subject)
):
    """Follows a connection's clip again that was made but could not be fetched. It orders nothing."""
    from core.inference import hosted_video_jobs

    if not hosted_video_jobs.fetch_again(current_account_id(), body.video_id):
        raise HTTPException(
            status_code = 409,
            detail = "Studio cannot ask for this clip now. Restart Studio, then look again.",
        )
    return {"video_id": body.video_id}


class VideoFusedGuidanceRaceRequest(BaseModel):
    width: Optional[int] = None
    height: Optional[int] = None
    num_frames: Optional[int] = None
    steps: Optional[int] = None
    guidance: Optional[float] = None
    repeats: int = 3


@router.post("/video/fused-guidance/race")
async def video_fused_guidance_race(
    body: Optional[VideoFusedGuidanceRaceRequest] = None,
    current_subject: str = Depends(get_current_subject),
):
    """Owner only: race LTX-2.5 dev unfused vs fused guidance on an idle engine and persist the verdict Auto reads.
    409 when the load cannot be raced or the engine is busy."""
    from core.inference.diffusion_batch_race import RaceRefused

    if account_access.managed_account():
        raise HTTPException(
            status_code = 403, detail = "Only the owner can run the fused-guidance race."
        )
    body = body or VideoFusedGuidanceRaceRequest()
    backend = await asyncio.to_thread(_video_backend)
    race = getattr(backend, "fused_guidance_race", None)
    if race is None:
        raise HTTPException(status_code = 409, detail = "The video engine has no fused-guidance race.")
    try:
        report = await asyncio.to_thread(
            functools.partial(
                race,
                width = body.width,
                height = body.height,
                num_frames = body.num_frames,
                steps = body.steps,
                guidance = body.guidance,
                repeats = max(3, min(int(body.repeats), 10)),
            )
        )
    except RaceRefused as exc:
        raise HTTPException(status_code = 409, detail = str(exc))
    status = await asyncio.to_thread(backend.status)
    return {"race": report, "ltx25_fused_guidance": (status or {}).get("ltx25_fused_guidance")}


@router.get("/video/status", response_model = VideoStatusResponse)
async def video_status(
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    if account_access.resident_hidden("video"):
        return account_access.hidden_resident_response()
    from hub.utils.host_paths import redact_host_paths

    from core.inference import media_load_ids
    from core.inference.gpu_arbiter import VIDEO
    from core.inference.media_keepwarm import engine_if_imported
    from core.inference.video_families import unloaded_video_status

    # A never-used backend is not imported; off the loop, as a first import can block.
    backend = await asyncio.to_thread(engine_if_imported, VIDEO)
    hidden = media_load_ids.holds_anothers_model("video", backend)
    status_dict, load_id, resident_load_id = await asyncio.to_thread(
        media_load_ids.snapshot_ids,
        "video",
        backend,
        unloaded_video_status if backend is None else backend.status,
    )
    # Asked before and after the read: a load can begin or end in between.
    if (
        hidden
        or media_load_ids.holds_anothers_model("video", backend)
        or account_access.resident_hidden("video", status_dict.get("repo_id"))
    ):
        return account_access.hidden_resident_response(media_load_ids.own_load_id("video", backend))
    # Step-skip counters are shown only to the clip's own account.
    if (
        status_dict.get("transformer_cache_stats") is not None
        and account_access.account_scope() is not None
    ):
        view = getattr(backend, "static_skip_view", None)
        owner, stats = view() if callable(view) else (None, status_dict["transformer_cache_stats"])
        visible = owner is None or owner == current_account_id()
        status_dict = {**status_dict, "transformer_cache_stats": stats if visible else None}
    if status_dict.get("loaded") and status_dict.get("resident_mib") is None:
        from core.inference.gpu_residency import media_owner_held_mib
        status_dict = {**status_dict, "resident_mib": media_owner_held_mib("video")}
    status_dict = {
        **status_dict,
        "load_id": load_id,
        "resident_load_id": resident_load_id,
        "model_ref": _model_ref(status_dict) if status_dict.get("loaded") else None,
    }
    # This route answers after the resolving request ended, so there is no handle to restore.
    return redact_host_paths(VideoStatusResponse(**status_dict), via_api_key = via_api_key)


@router.post("/video/unload", response_model = VideoUnloadResponse)
@account_access.gpu_busy_route
async def unload_video_model(
    request: Optional[MediaUnloadRequest] = None,
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    from core.inference.gpu_arbiter import VIDEO, release_if
    from core.inference.video import get_video_backend

    expected_load_id = request.expected_load_id if request is not None else None
    if not expected_load_id:
        account_access.require_resident_control("video")
    backend = get_video_backend()
    if not expected_load_id and account_access.managed_account():
        account_access.require_resident_control("video", backend.status().get("repo_id"))
    unload_kwargs = {}
    if account_access.account_scope() is not None:
        unload_kwargs["expected_account"] = current_account_id()
    if expected_load_id:
        from core.inference import media_load_ids
        from core.inference.chat_swap_kv import cancel_preparing_loads

        # Stop this token's preflight POST before it evicts anything, or let it register first.
        await asyncio.to_thread(
            cancel_preparing_loads,
            "video",
            current_account_id(),
            load_token = expected_load_id,
        )

        def unload(only_if):
            account_access.require_resident_control("video")
            if account_access.managed_account():
                account_access.require_resident_control("video", backend.status().get("repo_id"))
            return backend.unload(**unload_kwargs, only_if = only_if)

        # Unload only the load this token started; leave any other alone and undescribed.
        outcome, status_dict = await asyncio.to_thread(
            media_load_ids.unload_if_current, "video", backend, expected_load_id, unload
        )
        if outcome != "unloaded":
            return MediaUnloadOutcome(unloaded = False, outcome = outcome)
    else:
        status_dict = await asyncio.to_thread(backend.unload, **unload_kwargs)
    # Wait for the stopped load to free memory; bounded, as a read cannot be interrupted.
    from core.inference.video import VIDEO_STOP_WAIT_S

    stopped_load_running = getattr(backend, "stopped_load_running", None)
    deadline = _time.monotonic() + VIDEO_STOP_WAIT_S
    while stopped_load_running is not None and stopped_load_running():
        if _time.monotonic() >= deadline:
            logger.warning("video.load_stopped: still reading after %.0f s", VIDEO_STOP_WAIT_S)
            break
        await asyncio.sleep(0.1)
    # Release VIDEO only if nothing is resident or loading; release_if keeps the check atomic.
    await asyncio.to_thread(
        release_if,
        VIDEO,
        lambda: not backend.loading_repo_ids() and not backend.status()["loaded"],
    )
    # An unload answers with the state it left behind, which still names the model it dropped.
    from hub.utils.host_paths import redact_host_paths, restore_inventory_handles

    answer = redact_host_paths(
        restore_inventory_handles(VideoStatusResponse(**status_dict)),
        via_api_key = via_api_key,
    )
    if expected_load_id:
        return VideoLoadUnloadedResponse(
            **jsonable_encoder(answer), unloaded = True, outcome = "unloaded"
        )
    return answer


@router.get("/video/gallery", response_model = VideoGalleryListResponse)
async def list_gallery_videos(
    limit: int = 50,
    offset: int = 0,
    archived: bool = False,
    current_subject: str = Depends(get_current_subject),
):
    from core.inference import video_gallery

    limit = max(1, min(limit, 200))
    offset = max(0, offset)
    if not archived and offset == 0:
        from utils.torch_warmup import (
            read_last_model_on_page_open,
            warm_media_imports_on_page_open,
        )
        warm_media_imports_on_page_open()
        read_last_model_on_page_open("video")

    # Validate inside the pager so offset / limit / has_more count over valid records.
    def _valid_gallery_video(record: dict) -> bool:
        try:
            GalleryVideo(**record)
        except ValidationError:
            return False
        return True

    records = await asyncio.to_thread(
        video_gallery.list_videos,
        limit + 1,
        offset,
        valid = _valid_gallery_video,
        archived = archived,
    )
    has_more = len(records) > limit
    videos = [GalleryVideo(**r) for r in records[:limit]]
    return VideoGalleryListResponse(videos = videos, has_more = has_more)


@router.get("/video/gallery/{video_id}/file")
async def get_gallery_video_file(
    video_id: str, current_subject: str = Depends(get_current_subject)
):
    from core.inference import video_gallery

    # Resolve only an Unsloth-owned MP4 so a guessed stem cannot stream a foreign clip.
    path = await asyncio.to_thread(video_gallery.owned_video_path, video_id)
    if path is None:
        raise HTTPException(status_code = 404, detail = "Video not found.")
    from fastapi.responses import FileResponse

    return FileResponse(
        path,
        media_type = "video/mp4",
        headers = {"Cache-Control": "private, max-age=31536000, immutable"},
    )


# Clips are too large for blob fetch; /file is bearer-gated, so mint a 12-hour HMAC link.
_VIDEO_LINK_TTL = 12 * 3600
_VIDEO_LINK_SECRET = _secrets.token_bytes(32)


def _sign_video_id(video_id: str, ttl_s: Optional[int] = None) -> str:
    exp = int(_time.time()) + (_VIDEO_LINK_TTL if ttl_s is None else ttl_s)
    payload = f"{media_link_target(video_id)}.{exp}"
    sig = _hmac.new(_VIDEO_LINK_SECRET, payload.encode(), _hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def _verify_video_link_token(token: str) -> Optional[str]:
    """Uses a separate secret from image links, so one media type's token never serves the other."""
    try:
        video_id, exp_s, sig = token.rsplit(".", 2)
    except ValueError:
        return None
    expected = _hmac.new(
        _VIDEO_LINK_SECRET, f"{video_id}.{exp_s}".encode(), _hashlib.sha256
    ).hexdigest()
    if not _hmac.compare_digest(sig, expected):
        return None
    try:
        if int(exp_s) < int(_time.time()):
            return None
    except ValueError:
        return None
    return video_id


@router.get("/video/gallery/{video_id}/signed-url")
async def get_gallery_video_signed_url(
    video_id: str,
    current_subject: str = Depends(get_current_subject),
    no_credential: Annotated[bool, Depends(request_admitted_without_credential)] = False,
    ttl_s: Optional[int] = Query(None, ge = 60, le = 12 * 3600),
):
    """A directly playable, range-capable link for one clip (bearer-gated to mint, HMAC to use).

    Returned as a relative URL so it works behind any proxy the page itself is served through.
    ``ttl_s`` shortens the life (MCP asks for 1 h); omitted, the UI's 12 h applies."""
    if no_credential:
        raise HTTPException(
            status_code = 403,
            detail = "Video links can only be created from the Unsloth UI or with an API key.",
        )

    from core.inference import video_gallery

    path = await asyncio.to_thread(video_gallery.owned_video_path, video_id)
    if path is None:
        raise HTTPException(status_code = 404, detail = "Video not found.")
    token = _sign_video_id(video_id, ttl_s)
    return {"url": f"/api/inference/video/gallery/{video_id}/file-signed?token={token}"}


@router.get("/video/gallery/{video_id}/file-signed")
async def get_gallery_video_file_signed(video_id: str, token: str = Query(...)):
    """Stream one gallery MP4 gated by the HMAC token instead of the bearer, so it can be a plain
    <video src> and the browser can range-request it. Same ownership gate as the bearer route, and
    the token names the single clip it may serve."""
    from core.inference import video_gallery

    account = media_link_account(_verify_video_link_token(token), video_id)
    if account is None:
        raise HTTPException(status_code = 401, detail = "Invalid or expired video link.")
    path = await asyncio.to_thread(run_as, account, video_gallery.owned_video_path, video_id)
    if path is None:
        raise HTTPException(status_code = 404, detail = "Video not found.")
    from fastapi.responses import FileResponse

    return FileResponse(
        path,
        media_type = "video/mp4",
        headers = {"Cache-Control": "private, max-age=31536000, immutable"},
    )


@router.get("/video/gallery/{video_id}/frame")
async def get_gallery_video_frame(
    video_id: str,
    at: str = Query("first", max_length = 32),
    max_px: Optional[int] = Query(None, ge = 32, le = 4096),
    current_subject: str = Depends(get_current_subject),
):
    """One frame of an owned clip as PNG: ``at`` is ``first``, ``last`` or a time in seconds.
    Nothing is saved to the Images gallery."""
    from core.inference import video_gallery

    path = await asyncio.to_thread(video_gallery.owned_video_path, video_id)
    if path is None:
        raise HTTPException(status_code = 404, detail = "Video not found.")
    try:
        data = await asyncio.to_thread(video_gallery.frame_png, path, at, max_px)
    except FileNotFoundError:
        raise HTTPException(status_code = 404, detail = "Video not found.") from None
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from None
    except RuntimeError as exc:
        raise HTTPException(status_code = 501, detail = str(exc)) from None
    return Response(
        content = data,
        media_type = "image/png",
        headers = {"Cache-Control": "private, max-age=31536000, immutable"},
    )


class _VideoAudioInput(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    start_s: float = Field(0.0, ge = 0, le = 3600)
    end_s: Optional[float] = Field(None, gt = 0, le = 3600)

    @model_validator(mode = "after")
    def _ordered(self):
        if self.end_s is not None and self.end_s <= self.start_s:
            raise ValueError("end_s must be after start_s.")
        return self


@router.post(
    "/video/gallery/{video_id}/audio-input", status_code = 201, response_model = AudioInputRecord
)
async def extract_gallery_video_audio(
    video_id: str,
    body: _VideoAudioInput,
    response: Response,
    current_subject: str = Depends(get_current_subject),
):
    """Register an owned clip's audio track (optionally trimmed) as an audio input; the same
    extract again returns the existing record with 200."""
    from core.inference import audio_inputs, video_gallery

    record = await asyncio.to_thread(video_gallery.get_record, video_id)
    path = await asyncio.to_thread(video_gallery.owned_video_path, video_id)
    if record is None or path is None:
        raise HTTPException(status_code = 404, detail = "Video not found.")
    prompt = " ".join(str(record.get("prompt") or "").replace("/", " ").replace("\\", " ").split())
    name = f"{(prompt or 'Video')[:60]} (audio).wav"
    try:
        saved, created = await asyncio.to_thread(
            audio_inputs.save_from_media, path, name, body.start_s, body.end_s
        )
    except audio_inputs.AudioInputError as exc:
        raise HTTPException(status_code = exc.status, detail = exc.detail) from None
    if not created:
        response.status_code = 200
    return AudioInputRecord(**saved)


@router.get("/video/gallery/{video_id}/export")
async def export_gallery_video(
    video_id: str,
    format: str = "webm",
    current_subject: str = Depends(get_current_subject),
):
    """Download-menu transcodes: WebM (VP9) or GIF, re-encoded on demand from the
    stored MP4 (which the /file route serves verbatim). 501 with a clear message
    when the codec/deps for the requested format are missing."""
    from core.inference import video_gallery

    fmt = format.strip().lower()
    if fmt not in ("webm", "gif"):
        raise HTTPException(status_code = 400, detail = "Unsupported format. Use webm or gif.")
    try:
        path = await asyncio.to_thread(video_gallery.transcode_to_file, video_id, fmt)
    except RuntimeError as exc:
        raise HTTPException(status_code = 501, detail = str(exc)) from exc
    if path is None:
        raise HTTPException(status_code = 404, detail = "Video not found.")
    return TemporaryFileResponse(
        path,
        media_type = "video/webm" if fmt == "webm" else "image/gif",
        filename = f"{video_id}.{fmt}",
        # Transcodes are deterministic per id+format; let the browser cache them.
        headers = {"Cache-Control": "private, max-age=31536000, immutable"},
    )


@router.post(
    "/video/read-settings", response_model = VideoFileSettings, response_model_exclude_unset = True
)
async def read_video_settings(
    request: Request, current_subject: str = Depends(get_current_subject)
):
    from core.inference.video_metadata import read_settings

    try:
        form = await request.form(max_files = 1, max_fields = 4)
    except Exception:  # noqa: BLE001 -- starlette's own error names its parser
        raise HTTPException(
            status_code = 400, detail = "Send one video file as multipart/form-data."
        ) from None
    try:
        upload = form.get("file")
        if not isinstance(upload, UploadFile):
            raise HTTPException(
                status_code = 400, detail = "Send one video file as multipart/form-data."
            )
        if (upload.size or 0) > LIBRARY_UPLOAD_MAX_BYTES:
            raise HTTPException(status_code = 413, detail = "The video file is too large.")
        settings, source, notes = await asyncio.to_thread(read_settings, upload.file)
    finally:
        await form.close()
    found = VideoFileSettings(settings = settings, source = source)
    if notes:
        found.notes = notes
    return found


class VideoJoinRequest(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    clip_ids: list[Annotated[str, Field(pattern = r"^[A-Za-z0-9_-]{1,128}$")]] = Field(
        ..., min_length = 1, max_length = 200, description = "Saved clips in the order they play"
    )
    with_previous: bool = Field(
        False,
        description = "Put the clips that the first one was continued from in front of it",
    )
    check: bool = Field(
        False, description = "Only say what the joined clip would be; nothing is written"
    )
    progress: bool = Field(
        False,
        description = "Answer with one JSON object per line: progress from 0 to 1, then the video or "
        "an error. Closing the connection stops the join.",
    )


@router.post("/video/gallery/join")
async def join_gallery_videos(
    body: VideoJoinRequest, current_subject: str = Depends(get_current_subject)
):
    """One new clip from many, in order; the parts stay. Clips that differ are fitted to the first."""
    try:
        from core.inference import video_join
        await asyncio.to_thread(__import__, "av")
    except ImportError:
        raise HTTPException(
            status_code = 501, detail = "Joining clips needs the 'av' package (PyAV)."
        ) from None

    def _clips() -> list:
        ids = body.clip_ids
        return video_join.read_clips(
            [*video_join.chain(ids[0]), *ids[1:]] if body.with_previous else ids
        )

    try:
        clips = await asyncio.to_thread(_clips)
        if body.check:
            return await asyncio.to_thread(video_join.plan, clips)
        if not body.progress:
            return GalleryVideo(**await asyncio.to_thread(video_join.join, clips))
    except video_join.JoinError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from None

    stop, done = threading.Event(), [0.0]
    # Started here: the answer's body runs after this request's account is gone.
    task = asyncio.create_task(
        asyncio.to_thread(
            video_join.join, clips, lambda part: done.__setitem__(0, part), stop.is_set
        )
    )

    # A stopped join ends with an error that nobody reads.
    task.add_done_callback(lambda ended: ended.cancelled() or ended.exception())

    async def _lines():
        try:
            while not task.done():
                yield json.dumps({"progress": round(done[0], 3)}) + "\n"
                await asyncio.wait({task}, timeout = 0.5)
            record = GalleryVideo(**task.result())
            yield json.dumps({"video": jsonable_encoder(record)}) + "\n"
        except video_join.JoinError as exc:
            yield json.dumps({"error": str(exc)}) + "\n"
        except Exception as exc:  # noqa: BLE001 -- the answer has begun, so no status is left
            logger.error("video_gallery.join_failed: %s", exc)
            yield json.dumps({"error": "The clips could not be joined."}) + "\n"
        finally:
            stop.set()

    return StreamingResponse(
        _lines(), media_type = "application/x-ndjson", headers = {"X-Accel-Buffering": "no"}
    )


def _forget_terminal_video(video_id: Optional[str]) -> None:
    """Stops a reload showing a card for a deleted file; best-effort."""
    from core.inference import hosted_video_jobs

    hosted_video_jobs.forget(current_account_id(), video_id)
    try:
        from core.inference.video import get_video_backend
        get_video_backend().forget_terminal_video(video_id)
    except Exception as e:  # noqa: BLE001 -- never fail a delete over progress bookkeeping
        logger.debug(f"Could not clear the terminal video record for {video_id!r}: {e}")


@router.post("/video/gallery/{video_id}/move", response_model = GalleryVideo)
async def move_gallery_video(
    video_id: str,
    body: GalleryMoveRequest,
    current_subject: str = Depends(get_current_subject),
):
    """Move one video to just after ``after_id``."""
    from core.inference import video_gallery

    try:
        record = await asyncio.to_thread(video_gallery.move, video_id, body.after_id)
    except KeyError:
        raise HTTPException(status_code = 409, detail = "The gallery changed; try the move again.")
    except OSError as exc:
        logger.warning("video_gallery.move_failed: %s", exc)
        raise HTTPException(status_code = 500, detail = "Could not save the new order.")
    if record is None:
        raise HTTPException(status_code = 404, detail = "Video not found.")
    return GalleryVideo(**record)


@router.post("/video/gallery/{video_id}/project", response_model = GalleryProjectResponse)
async def add_gallery_video_to_project(
    video_id: str,
    body: GalleryProjectRequest,
    current_subject: str = Depends(get_current_subject),
):
    """Copy one video into a chat project's folder."""
    from core.inference import video_gallery
    from core.inference.gallery_projects import ProjectNotFound, copy_into_project
    from storage.studio_db import ProjectWorkspaceUnavailableError

    path = await asyncio.to_thread(video_gallery.owned_video_path, video_id)
    if path is None:
        raise HTTPException(status_code = 404, detail = "Video not found.")
    try:
        result = await asyncio.to_thread(copy_into_project, path, body.project_id, "videos")
    except ProjectNotFound:
        raise HTTPException(status_code = 404, detail = "Project not found.")
    except ProjectWorkspaceUnavailableError as exc:
        raise HTTPException(status_code = 503, detail = str(exc)) from exc
    except OSError as exc:
        logger.warning("video_gallery.add_to_project_failed: %s", exc)
        raise HTTPException(status_code = 500, detail = "Could not copy the video into the project.")
    return GalleryProjectResponse(**result)


@router.patch("/video/gallery/{video_id}", response_model = GalleryVideo)
async def update_gallery_video_flags(
    video_id: str,
    patch: GalleryFlagsPatch,
    current_subject: str = Depends(get_current_subject),
):
    """Archive or restore one clip. Omitted fields are left alone."""
    from core.inference import video_gallery

    try:
        record = await asyncio.to_thread(video_gallery.set_flags, video_id, archived = patch.archived)
    except OSError as exc:
        logger.warning("video_gallery.set_flags_failed: %s", exc)
        raise HTTPException(status_code = 500, detail = "Could not save the change to this video.")
    if record is None:
        raise HTTPException(status_code = 404, detail = "Video not found.")
    if patch.archived:
        _forget_terminal_video(video_id)
    return GalleryVideo(**record)


@router.delete("/video/gallery/{video_id}")
async def delete_gallery_video(
    video_id: str,
    current_subject: str = Depends(get_current_subject),
    archived_only: bool = False,
):
    from core.inference import video_gallery
    from routes.gallery_delete import delete_gallery_item

    deleted = await asyncio.to_thread(
        delete_gallery_item, video_gallery, video_id, archived_only, "Video not found."
    )
    if deleted:
        _forget_terminal_video(video_id)
        if not await asyncio.to_thread(_forget_openai_job, video_id):
            raise HTTPException(status_code = 500, detail = "Could not delete the video job.")
    return {"deleted": deleted}


@router.delete("/video/gallery")
async def clear_gallery_videos(current_subject: str = Depends(get_current_subject)):
    from core.inference import video_gallery
    from core.inference.gallery_flags import FlagsUnavailable

    try:
        cleared = await asyncio.to_thread(video_gallery.clear, return_ids = True)
    except FlagsUnavailable as exc:
        # Refuse rather than delete the archive we cannot prove is archived.
        logger.warning("video_gallery.clear_blocked: %s", exc)
        raise HTTPException(
            status_code = 503,
            detail = "Could not read the gallery's archive data, so clearing was stopped to "
            "avoid deleting archived videos.",
        )
    _forget_terminal_video(None)
    failed = await asyncio.to_thread(_forget_openai_jobs, cleared)
    if failed:
        raise HTTPException(status_code = 500, detail = "Could not delete every video job.")
    return {"removed": len(cleared)}


_VIDEO_SIZE_RE = _re.compile(r"^(\d{1,5})\s*x\s*(\d{1,5})$")
_VIDEO_SECONDS_MAX = 120.0
_VIDEO_JOB_ID_PREFIX = "video_"
_MAX_REMEMBERED_JOBS = 256
_VIDEO_POLL_AFTER_MS = "2000"
_NO_VIDEO_MODEL_MSG = "No video model loaded. Load a video model first."
_VIDEO_FAILED_CODE = "video_generation_failed"
_VIDEO_CREATE_FIELDS = (
    "prompt",
    "model",
    "seconds",
    "size",
    "seed",
    "negative_prompt",
    "steps",
    "guidance",
    "num_frames",
    "fps",
    "input_reference_is_first_frame",
    "last_frame",
)
_VIDEO_CREATE_LISTS = ("reference_images", "reference_audios")
# VideoJobCreateRequest's list limits, checked before multipart files are encoded.
_VIDEO_CREATE_LIST_MAX = {"reference_images": 9, "reference_audios": 3}
_VIDEO_IMAGE_DECODE_CACHE_MAX_BYTES = 64 * 1024 * 1024
# The OpenAI SDK flattens a list of objects to key[][field]; each such part is one item.
_OBJECT_PART = {
    "reference_images": _re.compile(r"reference_images(?:\[\d*\])?\[(image_url|file_id)\]"),
    "reference_audios": _re.compile(r"reference_audios(?:\[\d*\])?\[(input_id|clip_id|voice_id)\]"),
}
# A reference audio rides as base64 in a field capped at 32 MiB, which is 24 MiB of audio.
_VIDEO_REFERENCE_AUDIO_MAX_BYTES = 24 * 1024 * 1024
_DELETE_SETTLE_TIMEOUT_S = 10.0


@dataclass
class _VideoJob:
    id: str
    created_at: int
    prompt: str
    model: str
    size: str
    seconds: str
    seed: Optional[int] = None
    status: str = "queued"
    progress: int = 0
    completed_at: Optional[int] = None
    error: Optional[dict] = None

    @property
    def terminal(self) -> bool:
        return self.status in ("completed", "failed")


_jobs: dict[str, _VideoJob] = {}
_jobs_lock = threading.Lock()
_managed_jobs: dict[str, dict[str, _VideoJob]] = {}


def _account_jobs() -> dict[str, _VideoJob]:
    """Called under _jobs_lock."""
    if is_owner_context():
        return _jobs
    return _managed_jobs.setdefault(current_account_id(), {})


def _forget_openai_job(video_id: str) -> bool:
    """Forget disk and memory state without letting a stale poll save between them."""
    from core.inference import video_gallery

    with _jobs_lock:
        if not video_gallery.forget_job(video_id):
            return False
        _account_jobs().pop(video_id, None)
    return True


def _forget_openai_jobs(video_ids: list[str]) -> list[str]:
    failed = []
    for video_id in video_ids:
        if not _forget_openai_job(video_id):
            failed.append(video_id)
    return failed


def _openai_video_error(
    status: int,
    message: str,
    *,
    code: Optional[str] = None,
    param: Optional[str] = None,
) -> HTTPException:
    return HTTPException(
        status_code = status,
        detail = openai_error_body(message, status = status, code = code, param = param),
    )


def _not_found(video_id: str) -> HTTPException:
    return _openai_video_error(
        404, f"No video found with id '{video_id[:128]}'.", code = "video_not_found", param = "video_id"
    )


def _parse_openai_video_size(size: Optional[str]) -> Optional[tuple[int, int]]:
    text = (size or "").strip().lower()
    if text in ("", "auto"):
        return None
    match = _VIDEO_SIZE_RE.match(text)
    if not match:
        raise ValueError("size must be '<width>x<height>', e.g. '768x512'.")
    width, height = int(match.group(1)), int(match.group(2))
    for label, value in (("width", width), ("height", height)):
        if not 32 <= value <= 2048:
            raise ValueError(f"size {label} must be between 32 and 2048.")
    return width, height


def _parse_openai_video_seconds(seconds: Optional[str]) -> Optional[float]:
    text = (seconds or "").strip().lower()
    if text in ("", "auto"):
        return None
    try:
        value = float(text)
    except ValueError:
        raise ValueError("seconds must be a number of seconds, e.g. '4'.") from None
    if value != value or not 0 < value <= _VIDEO_SECONDS_MAX:
        raise ValueError(f"seconds must be between 0 and {_VIDEO_SECONDS_MAX:g}.")
    return value


def _frames_for_seconds(seconds: float, defaults: dict) -> int:
    fps = int(defaults.get("fps") or 24)
    step = max(1, int(defaults.get("frame_step") or 1))
    offset = max(1, int(defaults.get("frame_offset") or 1))
    wanted = max(offset, int(round(seconds * fps)))
    k = max(1, int(round((wanted - offset) / step)))
    return k * step + offset


def _refuse_fixed_fps(
    family: Optional[str], default_fps: Optional[int], fps: Optional[int]
) -> None:
    if family == "minimax-h3" and fps is not None and default_fps and fps != int(default_fps):
        raise _openai_video_error(
            400,
            f"MiniMax-H3 renders at a fixed {int(default_fps)} fps; leave fps out.",
            param = "fps",
        )


def _format_seconds(value: float) -> str:
    return f"{round(float(value), 2):g}"


def _record_epoch(record: dict) -> int:
    raw = record.get("created_at")
    if isinstance(raw, (int, float)):
        return int(raw)
    if isinstance(raw, str):
        try:
            parsed = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
        except ValueError:
            return 0
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo = timezone.utc)
        return int(parsed.timestamp())
    return 0


_IMAGE_MAGIC = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
    (b"BM", "image/bmp"),
)


def _sniff_image_type(data: bytes) -> Optional[str]:
    for magic, mime in _IMAGE_MAGIC:
        if data.startswith(magic):
            return mime
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def _valid_gallery_video_record(record: dict) -> bool:
    try:
        GalleryVideo(**record)
    except ValidationError:
        return False
    return True


def _record_to_job(record: dict, job: Optional[_VideoJob] = None) -> VideoJob:
    saved_at = _record_epoch(record)
    created = job.created_at if job is not None else saved_at
    completed = (job.completed_at if job is not None else None) or saved_at or created
    return VideoJob(
        id = record["id"],
        model = public_model_id(
            str(record.get("model") or (job.model if job is not None else "") or "video")
        ),
        status = "completed",
        progress = 100,
        created_at = created,
        completed_at = completed,
        prompt = record.get("prompt"),
        size = f"{record.get('width')}x{record.get('height')}",
        seconds = _format_seconds(record.get("duration_s") or 0.0),
        seed = _record_seed(record, job),
    )


def _record_seed(record: dict, job: Optional[_VideoJob]) -> Optional[int]:
    seed = record.get("seed")
    if isinstance(seed, int) and not isinstance(seed, bool):
        return seed
    return job.seed if job is not None else None


def _job_to_openai(job: _VideoJob) -> VideoJob:
    return VideoJob(
        id = job.id,
        model = job.model,
        status = job.status,  # type: ignore[arg-type]
        progress = job.progress,
        created_at = job.created_at,
        completed_at = job.completed_at,
        prompt = job.prompt,
        size = job.size,
        seconds = job.seconds,
        seed = job.seed,
        error = VideoJobError(**job.error) if job.error else None,
    )


def _remember_job(job: _VideoJob) -> None:
    from core.inference import video_gallery

    with _jobs_lock:
        pending = [existing for existing in _account_jobs().values() if not existing.terminal]
    for existing in pending:
        persisted = _job_from_record(video_gallery.get_job(existing.id) or {})
        if persisted is not None and persisted.terminal:
            with _jobs_lock:
                if _account_jobs().get(existing.id) is existing:
                    _account_jobs()[existing.id] = persisted
    with _jobs_lock:
        _account_jobs()[job.id] = job
        excess = len(_account_jobs()) - _MAX_REMEMBERED_JOBS
        if excess > 0:
            for stale in [j for j in _account_jobs().values() if j.terminal][:excess]:
                _account_jobs().pop(stale.id, None)
        try:
            video_gallery.save_job(job.id, asdict(job))
        except OSError as exc:
            logger.warning("openai_videos.persist_job_failed: %s", exc)


def _job_from_record(record: dict) -> Optional[_VideoJob]:
    from core.inference.video_families import VIDEO_CANCELLED_MSG
    try:
        stored = dict(record)
        outcome = stored.pop("_worker_outcome", None)
        job = _VideoJob(**stored)
        if isinstance(outcome, dict):
            message = outcome.get("error")
            job.completed_at = int(outcome.get("completed_at") or job.completed_at or 0) or None
            if message is None:
                job.status, job.progress, job.error = "completed", 100, None
            else:
                message = str(message)
                job.status, job.progress = "failed", 0
                job.error = {
                    "code": "cancelled" if message == VIDEO_CANCELLED_MSG else _VIDEO_FAILED_CODE,
                    "message": message,
                }
        if job.status not in ("queued", "in_progress", "completed", "failed"):
            return None
        _job_to_openai(job)
    except (TypeError, ValueError, OverflowError, ValidationError):
        return None
    return job


def _hydrate_job(video_id: str) -> None:
    from core.inference import video_gallery
    with _jobs_lock:
        if video_id in _account_jobs():
            return
        job = _job_from_record(video_gallery.get_job(video_id) or {})
        if job is not None:
            _account_jobs().setdefault(job.id, job)


def _hydrate_jobs() -> list[_VideoJob]:
    from core.inference import video_gallery
    with _jobs_lock:
        jobs = [
            job for raw in video_gallery.list_jobs() if (job := _job_from_record(raw)) is not None
        ]
        jobs.sort(key = lambda job: job.created_at, reverse = True)
        for job in jobs[:_MAX_REMEMBERED_JOBS]:
            _account_jobs().setdefault(job.id, job)
    return jobs


def _sync_jobs() -> None:
    from core.inference import video_gallery
    from core.inference.video import get_video_backend
    from core.inference.video_families import VIDEO_CANCELLED_MSG

    with _jobs_lock:
        open_jobs = [job for job in _account_jobs().values() if not job.terminal]
    if not open_jobs:
        return
    backend = get_video_backend()
    shared = backend.generate_progress()
    # By id: a clip riding another's batch is not the running job's record.
    by_id = getattr(backend, "progress_for_video", None)
    now = int(_time.time())
    for job in open_jobs:
        gen = shared
        if callable(by_id):
            gen = by_id(job.id) or shared
        persisted_job = _job_from_record(video_gallery.get_job(job.id) or {})
        if persisted_job is not None and persisted_job.terminal:
            with _jobs_lock:
                if _account_jobs().get(job.id) is job:
                    _account_jobs()[job.id] = persisted_job
            continue
        status: Optional[str] = None
        progress = 0
        completed_at: Optional[int] = None
        error: Optional[dict] = None
        job_gen = gen
        if job_gen.get("video_id") != job.id:
            # A clip past GPU work still encodes after handing the progress record to the next clip.
            own = _own_outcome(job.id)
            if own is not None:
                job_gen = own
        if job_gen.get("video_id") == job.id:
            phase = job_gen.get("phase")
            if phase == "queued":
                status = "queued"
            elif phase in ("denoise", "export") or job_gen.get("active"):
                fraction = float(job_gen.get("fraction") or 0.0)
                status = "in_progress"
                progress = 99 if phase == "export" else max(0, min(99, int(fraction * 100)))
            elif phase == "completed":
                status, progress, completed_at = "completed", 100, now
            elif phase == "failed":
                message = str(job_gen.get("error") or "Video generation failed.")
                status = "failed"
                error = {
                    "code": "cancelled" if message == VIDEO_CANCELLED_MSG else _VIDEO_FAILED_CODE,
                    "message": message,
                }
        if status is None:
            if video_gallery.owned_video_path(job.id) is not None:
                status, progress, completed_at = "completed", 100, now
            else:
                status = "failed"
                error = {
                    "code": _VIDEO_FAILED_CODE,
                    "message": "The generation ended before a clip was saved.",
                }
        with _jobs_lock:
            if _account_jobs().get(job.id) is not job:
                continue
            if job.terminal:
                continue
            if job.status == "in_progress" and status == "queued":
                continue
            if job.status == "in_progress" and status == "in_progress":
                progress = max(job.progress, progress)
            job.status = status
            job.progress = progress
            if completed_at is not None:
                job.completed_at = completed_at
            if error is not None:
                job.error = error
            persisted = asdict(job)
            try:
                video_gallery.save_job(job.id, persisted)
            except OSError as exc:
                logger.warning("openai_videos.persist_job_failed: %s", exc)


def _await_generate_settled(video_id: str, timeout: float = _DELETE_SETTLE_TIMEOUT_S) -> bool:
    """False if still live at timeout; never report deletion then, or the clip reappears."""
    from core.inference.video import get_video_backend

    backend = get_video_backend()
    by_id = getattr(backend, "progress_for_video", None)
    deadline = _time.monotonic() + timeout
    while _time.monotonic() < deadline:
        gen = (by_id(video_id) or {}) if callable(by_id) else backend.generate_progress()
        if (gen.get("video_id") != video_id or not gen.get("active")) and _encoding_outcome(
            video_id
        ) is None:
            return True
        _time.sleep(0.05)
    return False


def _own_outcome(video_id: str) -> Optional[dict]:
    from core.inference.video import get_video_backend

    outcome_of = getattr(get_video_backend(), "generate_outcome", None)
    if not callable(outcome_of):
        return None
    return outcome_of(video_id, current_account_id())


def _encoding_outcome(video_id: str) -> Optional[dict]:
    outcome = _own_outcome(video_id)
    if outcome is None or not outcome.get("active"):
        return None
    return outcome


def _lookup_video(video_id: str) -> Optional[VideoJob]:
    from core.inference import video_gallery

    queued = _own_queued_video(video_id)
    if queued is not None and queued.kind != "page":
        return _queued_video_job(queued)
    _hydrate_job(video_id)
    _sync_jobs()
    with _jobs_lock:
        job = _account_jobs().get(video_id)
    if job is not None and job.status != "completed":
        return _job_to_openai(job)
    record = video_gallery.get_record(video_id)
    if record is None:
        return None
    return _record_to_job(record, job)


def _all_videos() -> list[VideoJob]:
    from core.inference import video_gallery

    persisted_jobs = _hydrate_jobs()
    _sync_jobs()
    with _jobs_lock:
        jobs = {job.id: job for job in persisted_jobs}
        jobs.update(_account_jobs())
    records = video_gallery.list_videos(None, 0, valid = _valid_gallery_video_record)
    records.extend(
        video_gallery.list_videos(None, 0, valid = _valid_gallery_video_record, archived = True)
    )
    listed = [_record_to_job(record, jobs.get(record["id"])) for record in records]
    seen = {video.id for video in listed}
    listed.extend(
        _job_to_openai(job)
        for job in jobs.values()
        if job.id not in seen and job.status != "completed"
    )
    seen.update(video.id for video in listed)
    listed.extend(video for video in _own_queued_videos() if video.id not in seen)
    return listed


def _shape_error_param(exc: Exception, body) -> str:
    if "frame rate" in str(exc):
        return "fps"
    if "frame count" not in str(exc):
        return "size"
    return "num_frames" if body.num_frames is not None else "seconds"


async def _read_video_create_body(request: Request) -> tuple[dict, Any]:
    ctype = (request.headers.get("content-type") or "").lower()
    if ctype.startswith(("multipart/form-data", "application/x-www-form-urlencoded")):
        try:
            form = await request.form()
        except Exception:  # noqa: BLE001
            raise _openai_video_error(400, "Could not parse the multipart form body.")
        fields = {key: form.get(key) for key in _VIDEO_CREATE_FIELDS if key in form}
        for key in _VIDEO_CREATE_LISTS:
            # In wire order across both spellings: <Picture n> follows the order sent.
            items = []
            for name, value in form.multi_items():
                if name in (key, f"{key}[]"):
                    items.append(value)
                elif match := _OBJECT_PART[key].fullmatch(name):
                    items.append({match.group(1): value})
            if len(items) > _VIDEO_CREATE_LIST_MAX[key]:
                raise _openai_video_error(
                    400, f"{key}: send at most {_VIDEO_CREATE_LIST_MAX[key]}.", param = key
                )
            if items:
                fields[key] = items
        if "last_frame" not in fields and (nested := _nested_image_ref(form, "last_frame")):
            fields["last_frame"] = nested
        reference = form.get("input_reference")
        if reference is None:
            reference = _nested_image_ref(form, "input_reference")
        return await _media_fields(fields), reference
    try:
        data = await request.json()
    except Exception:  # noqa: BLE001
        raise _openai_video_error(400, "Request body must be JSON or multipart/form-data.")
    if not isinstance(data, dict):
        raise _openai_video_error(400, "Request body must be a JSON object.")
    fields = {
        key: data.get(key) for key in _VIDEO_CREATE_FIELDS + _VIDEO_CREATE_LISTS if key in data
    }
    return await _media_fields(fields), data.get("input_reference")


def _nested_image_ref(form, key: str) -> Optional[dict]:
    nested = {
        field: form.get(f"{key}[{field}]")
        for field in ("image_url", "file_id")
        if f"{key}[{field}]" in form
    }
    return nested or None


async def _media_fields(fields: dict) -> dict:
    if fields.get("last_frame") is not None:
        fields["last_frame"] = await _reference_to_data_url(
            fields["last_frame"], param = "last_frame"
        )
    images = fields.get("reference_images")
    if isinstance(images, list):
        fields["reference_images"] = [
            await _reference_to_data_url(item, param = f"reference_images[{index}]")
            for index, item in enumerate(images)
        ]
    audios = fields.get("reference_audios")
    if isinstance(audios, list):
        for index, item in enumerate(audios):
            if isinstance(item, UploadFile):
                audios[index] = await _audio_upload_to_data_url(item, f"reference_audios[{index}]")
            elif isinstance(item, str) and item.lstrip().startswith("{"):
                # A multipart part can only carry an id object as JSON text.
                try:
                    audios[index] = json.loads(item)
                except ValueError:
                    pass
    return fields


async def _audio_upload_to_data_url(upload: UploadFile, name: str) -> str:
    data = await upload.read(_VIDEO_REFERENCE_AUDIO_MAX_BYTES + 1)
    if not data:
        raise _openai_video_error(400, f"{name} is empty.", param = "reference_audios")
    if len(data) > _VIDEO_REFERENCE_AUDIO_MAX_BYTES:
        raise _openai_video_error(
            400, f"{name} is too large; the limit is 24 MB.", param = "reference_audios"
        )
    content_type = (upload.content_type or "").split(";")[0].strip().lower()
    if not content_type.startswith("audio/"):
        content_type = "application/octet-stream"
    return f"data:{content_type};base64,{base64.b64encode(data).decode('ascii')}"


def _audio_ref_data_url(ref) -> str:
    import mimetypes

    from core.inference import audio_inputs

    source = audio_inputs.resolve_voice(ref.model_dump(exclude_none = True))
    # Stored audio can reach 200 MB, so size it before reading it into memory.
    if source.path.stat().st_size > _VIDEO_REFERENCE_AUDIO_MAX_BYTES:
        raise audio_inputs.AudioInputError(
            400, "This audio is too large for a video reference; the limit is 24 MB."
        )
    data = source.path.read_bytes()
    suffix = source.path.suffix.lower()
    mime = "audio/wav" if suffix == ".wav" else mimetypes.guess_type(source.path.name)[0]
    return (
        f"data:{mime or 'application/octet-stream'};base64,{base64.b64encode(data).decode('ascii')}"
    )


def _refuse_unreadable_audio(audios: Optional[list[str]]):
    """Returns decoded audios for this request's render to reuse, or None."""
    if not audios:
        return None
    from core.inference.video import _decode_b64_media
    from utils.media_tracks import UnreadableTrack

    try:
        from core.inference.video_minimax_h3 import (
            DecodedReferenceAudios,
            decode_h3_reference_audio,
        )
    except ImportError:  # no media decoder here; begin_generate reports it
        return None
    decoded = []
    for index, item in enumerate(audios):
        try:
            decoded.append(decode_h3_reference_audio(_decode_b64_media(item)))
        except ImportError:
            return None
        except UnreadableTrack as exc:
            raise _openai_video_error(
                400, f"reference_audios[{index}]: {exc}", param = "reference_audios"
            )
        except Exception:  # noqa: BLE001 -- any decode failure is client input feedback
            raise _openai_video_error(
                400, f"reference_audios[{index}] is not readable audio.", param = "reference_audios"
            )
    return DecodedReferenceAudios(sources = tuple(audios), decoded = tuple(decoded))


def _conditioning_param(
    body: VideoJobCreateRequest,
    reference: Optional[str],
    default: Optional[str] = None,
) -> Optional[str]:
    """For refusal messages: returns default if no conditioning field is given, None if several."""
    given = [
        name
        for name, value in (
            ("input_reference", reference),
            ("last_frame", body.last_frame),
            ("reference_images", body.reference_images),
            ("reference_audios", body.reference_audios),
        )
        if value
    ]
    if not given:
        return default
    return given[0] if len(given) == 1 else None


def _validate_create_fields(fields: dict) -> VideoJobCreateRequest:
    try:
        return VideoJobCreateRequest(**fields)
    except ValidationError as exc:
        errors = exc.errors()
        first = errors[0] if errors else {}
        loc = first.get("loc") or ()
        param = str(loc[0]) if loc else None
        message = str(first.get("msg") or "Invalid request.")
        raise _openai_video_error(400, f"{param}: {message}" if param else message, param = param)


async def _reference_to_data_url(reference: Any, param: str = "input_reference") -> Optional[str]:
    if reference is None:
        return None
    if isinstance(reference, dict):
        if reference.get("file_id"):
            raise _openai_video_error(
                400,
                f"{param}.file_id is not supported; send the image as a file upload or a base64 data URL.",
                param = param,
            )
        reference = reference.get("image_url")
        if reference is None:
            return None
    if isinstance(reference, UploadFile):
        data = await reference.read(VIDEO_INPUT_REFERENCE_MAX_BYTES + 1)
        if not data:
            raise _openai_video_error(400, f"{param} is empty.", param = param)
        if len(data) > VIDEO_INPUT_REFERENCE_MAX_BYTES:
            raise _openai_video_error(
                400,
                f"{param} is too large; the limit is {VIDEO_INPUT_REFERENCE_MAX_BYTES // (1024 * 1024)} MB.",
                param = param,
            )
        content_type = (reference.content_type or "").split(";")[0].strip().lower()
        sniffed = _sniff_image_type(data)
        if not content_type.startswith("image/"):
            if sniffed is None:
                raise _openai_video_error(400, f"{param} must be an image.", param = param)
            content_type = sniffed
        encoded = base64.b64encode(data).decode("ascii")
        return f"data:{content_type};base64,{encoded}"
    if isinstance(reference, str):
        text = reference.strip()
        if not text:
            return None
        if text.lower().startswith(("http://", "https://")):
            raise _openai_video_error(
                400,
                f"Remote {param} URLs are not fetched; send the image as a file upload or a base64 data URL.",
                param = param,
            )
        return text
    raise _openai_video_error(
        400, f"{param} must be an image file or a base64 data URL.", param = param
    )


@openai_router.post("/videos", response_model = VideoJob)
@account_access.gpu_busy_route
async def openai_create_video(
    request: Request,
    current_subject: str = Depends(get_current_subject),
    hf_token: Optional[str] = Depends(get_hf_token),
):
    from routes.inference import _monitored_media_request

    fields, raw_reference = await _read_video_create_body(request)
    body = _validate_create_fields(fields)
    reference = await _reference_to_data_url(raw_reference)
    from core.inference.api_monitor import api_monitor

    async with _monitored_media_request(
        request,
        model = public_model_id(body.model) or body.model or "",
        prompt = body.prompt,
        subject = current_subject,
    ) as monitor_id:
        inputs = await _validated_video_inputs(body, reference)
        job = await _create_or_queue_openai_video(
            body, reference, inputs, current_subject, hf_token
        )
        api_monitor.relabel(monitor_id, job.model)
        return job


@dataclass
class _VideoCreateInputs:
    size: Optional[tuple[int, int]]
    seconds: Optional[float]
    reference_audios: Optional[list[str]]
    decoded_images: Optional[Any] = _dc_field(default = None, compare = False, repr = False)


async def _validated_video_inputs(
    body: VideoJobCreateRequest, reference: Optional[str]
) -> _VideoCreateInputs:
    try:
        size = _parse_openai_video_size(body.size)
    except ValueError as exc:
        raise _openai_video_error(400, str(exc), param = "size")
    try:
        seconds = _parse_openai_video_seconds(body.seconds)
    except ValueError as exc:
        raise _openai_video_error(400, str(exc), param = "seconds")
    if reference is not None and body.reference_images:
        raise _openai_video_error(
            400,
            "input_reference cannot be combined with reference_images; send that image as a reference_images entry.",
            param = "reference_images",
        )
    if body.reference_audios and not body.reference_images and reference is None:
        raise _openai_video_error(
            400,
            "reference audio needs at least one reference image or video to go with",
            param = "reference_audios",
        )
    reference_audios: Optional[list[str]] = None
    if body.reference_audios:
        from core.inference.audio_inputs import AudioInputError

        # Resolved while the resident model is still loaded, so a bad id costs no switch.
        try:
            reference_audios = [
                item
                if isinstance(item, str)
                else await asyncio.to_thread(_audio_ref_data_url, item)
                for item in body.reference_audios
            ]
        except AudioInputError as exc:
            raise _openai_video_error(exc.status, exc.detail, param = "reference_audios")
    images = [("input_reference", reference), ("last_frame", body.last_frame)]
    images += [("reference_images", item) for item in body.reference_images or []]
    decoded_images = []
    decoded_bytes = 0
    for param, image in images:
        if image is None:
            continue
        from core.inference.diffusion import decode_b64_image_sized
        from core.inference.video_minimax_h3 import (
            H3_REF_IMAGE_SOURCE_MAX_PIXELS,
            H3_REF_IMAGE_SOURCE_MAX_SIDE,
        )

        try:
            decoded, stored_size = await asyncio.to_thread(
                decode_b64_image_sized,
                image,
                mode = "RGB",
                max_side = H3_REF_IMAGE_SOURCE_MAX_SIDE,
                max_pixels = H3_REF_IMAGE_SOURCE_MAX_PIXELS,
            )
        except Exception:  # noqa: BLE001 -- any decode failure is client input feedback
            raise _openai_video_error(400, f"{param} is not a readable image.", param = param)
        if decoded_images is not None:
            decoded_bytes += 4 * decoded.width * decoded.height
            if decoded_bytes <= _VIDEO_IMAGE_DECODE_CACHE_MAX_BYTES:
                decoded_images.append((image, stored_size, decoded))
            else:
                decoded_images = None
        del decoded
    from core.inference.video_minimax_h3 import DecodedReferenceImages

    return _VideoCreateInputs(
        size = size,
        seconds = seconds,
        reference_audios = reference_audios,
        decoded_images = DecodedReferenceImages(tuple(decoded_images)) if decoded_images else None,
    )


def _new_video_id() -> str:
    return _VIDEO_JOB_ID_PREFIX + uuid.uuid4().hex


def _video_seed(body: VideoJobCreateRequest) -> int:
    return body.seed if body.seed is not None else _secrets.randbelow(2**53)


async def _create_openai_video(
    body: VideoJobCreateRequest,
    reference: Optional[str],
    current_subject: str,
    hf_token: Optional[str],
):
    inputs = await _validated_video_inputs(body, reference)
    return await _start_openai_video(
        body,
        reference,
        inputs,
        current_subject,
        hf_token,
        video_id = _new_video_id(),
        seed = _video_seed(body),
    )


def _refuse_family_inputs(
    fam,
    h3_task,
    body: VideoJobCreateRequest,
    reference: Optional[str],
    inputs: "_VideoCreateInputs",
) -> None:
    from core.inference.video import assert_first_frame_pipeline_available
    from core.inference.video_families import (
        validate_video_keyframe_conditioning,
        validate_video_reference_conditioning,
        validate_video_request_shape,
    )
    from core.inference.video_minimax_h3 import H3_TASK_REFERENCES

    width, height = inputs.size if inputs.size is not None else (None, None)
    seconds = inputs.seconds
    _refuse_fixed_fps(fam.name, fam.default_fps, body.fps)
    # Check seconds against the target family now, so the refusal comes before the target loads.
    want_frames = (
        body.num_frames
        if body.num_frames is not None
        else _frames_for_seconds(
            seconds,
            {
                "fps": body.fps or fam.default_fps,
                "frame_step": fam.frame_step,
                "frame_offset": fam.frame_offset,
            },
        )
        if seconds is not None
        else None
    )
    validate_video_request_shape(fam, width, height, want_frames, fps = body.fps)
    # A picture the clip must start on stays a keyframe, which this load refuses.
    ref2va = h3_task == H3_TASK_REFERENCES and not body.input_reference_is_first_frame
    validate_video_keyframe_conditioning(
        fam,
        h3_task,
        has_keyframes = (reference is not None and not ref2va) or bool(body.last_frame),
        has_last_frame = bool(body.last_frame),
    )
    if reference is not None and not ref2va:
        assert_first_frame_pipeline_available(fam)
    validate_video_reference_conditioning(
        fam,
        h3_task,
        has_references = (reference is not None and ref2va)
        or bool(body.reference_images or inputs.reference_audios),
    )


class _QueuedAccountDisabled(Exception):
    pass


async def _reserve_page_video(backend, queued_account: Optional[AccountContext], kwargs: dict):
    entry = None
    if (
        queued_account is not None
        and kwargs.get("reference_videos")
        and os.environ.get("UNSLOTH_H3_QUEUE_REF_STOP", "1") != "0"
    ):
        entry = _own_queued_video(kwargs["video_id"])
    if entry is None:
        return await asyncio.to_thread(_begin_video_generate, backend, queued_account, kwargs)

    start = entry.reference_start = Future()
    try:
        return await asyncio.to_thread(
            _begin_video_generate, backend, queued_account, kwargs, start
        )
    except Exception:
        if start.cancelled():
            raise _ReferenceStartCancelled() from None
        raise
    finally:
        entry.reference_start = None


class _ReferenceStartCancelled(Exception):
    pass


def _begin_video_generate(
    backend,
    queued_account: Optional[AccountContext],
    kwargs: dict,
    reference_start: Optional[Future] = None,
):
    if queued_account is None:
        return backend.begin_generate(**kwargs)

    def _still_active() -> None:
        if not _queued_account_active(queued_account):
            raise _QueuedAccountDisabled()

    _still_active()
    if reference_start is None:
        return backend.begin_generate(**kwargs, before_commit = _still_active)

    from core.inference.video_minimax_h3 import reference_start_check

    def check() -> None:
        if reference_start.cancelled():
            raise _ReferenceStartCancelled()

    def commit() -> None:
        _still_active()
        # Under the backend lock, so Cancel either already won or waits for the reservation.
        if not reference_start.set_running_or_notify_cancel():
            raise _ReferenceStartCancelled()

    token = reference_start_check.set(check)
    try:
        check()
        return backend.begin_generate(**kwargs, before_commit = commit)
    finally:
        reference_start_check.reset(token)


async def _start_openai_video(
    body: VideoJobCreateRequest,
    reference: Optional[str],
    inputs: _VideoCreateInputs,
    current_subject: str,
    hf_token: Optional[str],
    *,
    video_id: str,
    seed: int,
    created_at: Optional[int] = None,
    queued_account: Optional[AccountContext] = None,
    pinned_model: Optional[tuple] = None,
    batch: Optional[str] = None,
):
    from core.inference.gpu_arbiter import VIDEO
    from core.inference.media_auto_switch import (
        maybe_auto_switch_media_model,
        resident_answers_media_request,
    )
    from core.inference.video import get_video_backend, video_failure_detail
    from core.inference.video_families import (
        VIDEO_GENERATION_BUSY_MSG,
        VIDEO_MODEL_CHANGED_MSG,
        VIDEO_NOT_LOADED_MSG,
        VideoShapeError,
    )
    from routes.gallery_write import require_gallery_available
    from utils.openai_auto_switch_settings import get_media_auto_switch_enabled

    await require_gallery_available("videos")
    size, seconds, reference_audios = inputs.size, inputs.seconds, inputs.reference_audios
    width, height = size if size is not None else (None, None)
    audio_checked = [False]
    decoded_audios = [None]

    def _refuse_unservable_request(pick) -> None:
        from core.inference.media_model_index import expected_partition
        from core.inference.video import _detect_load_family

        try:
            fam = _detect_load_family(pick.model_path, pick.gguf_filename, None)
            if fam is None:
                return
            _refuse_family_inputs(fam, expected_partition(pick), body, reference, inputs)
            _check_ltx25_switch_frame(fam, reference, size is None, inputs.decoded_images)
        finally:
            inputs.decoded_images = None
        # Decoded before the model switch, so unreadable audio never costs a switch.
        decoded_audios[0] = _refuse_unreadable_audio(reference_audios)
        audio_checked[0] = True

    pin_requested_model = bool(
        isinstance(body.model, str) and body.model.strip() and get_media_auto_switch_enabled()
    )
    try:
        await maybe_auto_switch_media_model(
            body.model,
            owner = VIDEO,
            current_subject = current_subject,
            openai_errors = True,
            hf_token = hf_token,
            before_switch = _refuse_unservable_request,
        )
    except VideoShapeError as exc:
        raise _openai_video_error(400, str(exc), param = _shape_error_param(exc, body))
    except ValueError as exc:
        raise _openai_video_error(
            400, str(exc), param = _conditioning_param(body, reference, "input_reference")
        )
    if not audio_checked[0]:
        # The engine's own audio decode can fail with more than ValueError.
        decoded_audios[0] = await asyncio.to_thread(_refuse_unreadable_audio, reference_audios)

    backend = get_video_backend()
    # Pin to the resident state for queued, requested-model, managed-account or explicit-fps (family-checked) requests.
    pin_state = (
        pinned_model is not None
        or pin_requested_model
        or account_access.managed_account()
        or body.fps is not None
    )
    for attempt in range(2):
        expected_state = None
        if pin_state:
            status, expected_state = await asyncio.to_thread(backend.generation_snapshot)
            changed = _queued_model_change(pinned_model, status, expected_state)
            if changed:
                # Its own code: "model_changed" keeps a clip waiting for a switch still under way.
                raise _openai_video_error(409, changed, code = "queued_model_changed", param = "model")
            if pin_requested_model and not await asyncio.to_thread(
                resident_answers_media_request, status, body.model, owner = VIDEO
            ):
                raise _openai_video_error(
                    409,
                    VIDEO_MODEL_CHANGED_MSG,
                    code = "model_changed",
                    param = "model",
                )
        else:
            status = await asyncio.to_thread(backend.status)
        if not status.get("loaded"):
            raise HTTPException(
                status_code = 503,
                detail = _NO_VIDEO_MODEL_MSG,
                headers = problem_headers("not_loaded", kind = "video"),
            )
        if account_access.managed_account():
            await asyncio.to_thread(account_access.require_media_generation_access, status, "video")
        defaults = status.get("defaults") or {}
        family = status.get("family") or getattr(
            getattr(expected_state, "family", None), "name", None
        )
        _refuse_fixed_fps(family, defaults.get("fps"), body.fps)
        num_frames = (
            _frames_for_seconds(seconds, defaults) if seconds is not None else body.num_frames
        )
        try:
            generate_kwargs = dict(
                prompt = body.prompt,
                width = width,
                height = height,
                duration_s = seconds,
                **{
                    "first_frame"
                    if body.input_reference_is_first_frame
                    else "input_reference": reference
                },
                video_id = video_id,
                seed = seed,
                # Headless (API, chat tool, MCP): nothing shows the preview.
                live_preview = False,
                **_batch_kwargs(batch),
            )
            controls = dict(
                negative_prompt = body.negative_prompt,
                steps = body.steps,
                guidance = body.guidance,
                num_frames = body.num_frames,
                fps = body.fps,
                last_frame = body.last_frame,
                reference_images = body.reference_images,
                reference_audios = reference_audios,
            )
            generate_kwargs.update({k: v for k, v in controls.items() if v is not None})
            if decoded_audios[0] is not None:
                generate_kwargs["decoded_reference_audios"] = decoded_audios[0]
            if inputs.decoded_images is not None:
                generate_kwargs["decoded_reference_images"] = inputs.decoded_images
            if expected_state is not None:
                generate_kwargs["expected_state"] = expected_state
            # Read before the start: a clip can finish before the start call returns.
            started_at = int(_time.time())
            resolved = await asyncio.to_thread(
                _begin_video_generate, backend, queued_account, generate_kwargs
            )
        except VideoShapeError as exc:
            raise _openai_video_error(400, str(exc), param = _shape_error_param(exc, body))
        except ValueError as exc:
            raise _openai_video_error(400, str(exc), param = _conditioning_param(body, reference))
        except RuntimeError as exc:
            msg = str(exc)
            if msg == VIDEO_NOT_LOADED_MSG:
                raise HTTPException(
                    status_code = 503,
                    detail = _NO_VIDEO_MODEL_MSG,
                    headers = problem_headers("not_loaded", kind = "video"),
                )
            if msg == VIDEO_GENERATION_BUSY_MSG:
                raise _openai_video_error(409, msg)
            if msg == VIDEO_MODEL_CHANGED_MSG:
                if attempt == 0:
                    continue
                raise _openai_video_error(409, msg, code = "model_changed", param = "model")
            logger.error("openai_videos.generate_failed: %s", exc, exc_info = True)
            raise HTTPException(status_code = 500, detail = video_failure_detail(exc))
        break

    if batch != "join":
        # A rider must not replace the running job's owner or progress log.
        _note_generation_account()
        reset_media_generation_progress("video")

    if isinstance(resolved, dict) and resolved.get("width") and resolved.get("height"):
        width, height = int(resolved["width"]), int(resolved["height"])
    else:
        presets = defaults.get("resolution_presets") or []
        if size is None and presets:
            width, height = int(presets[0][0]), int(presets[0][1])
    # Prefer what begin_generate reserved: a concurrent load can swap the family under status().
    reserved = resolved if isinstance(resolved, dict) else {}
    run_frames = reserved.get("num_frames") or num_frames
    fps = reserved.get("fps") or defaults.get("fps")
    if run_frames and fps:
        seconds_text = _format_seconds(int(run_frames) / float(fps))
    elif seconds is None and defaults.get("num_frames") and fps:
        seconds_text = _format_seconds(int(defaults["num_frames"]) / float(fps))
    else:
        seconds_text = body.seconds or "auto"
    job = _VideoJob(
        id = video_id,
        created_at = created_at if created_at is not None else started_at,
        prompt = body.prompt,
        model = public_model_id(
            str(reserved.get("model") or status.get("repo_id") or body.model or "video")
        ),
        size = f"{width}x{height}" if width and height else "auto",
        seconds = seconds_text,
        seed = seed,
    )
    _remember_job(job)
    return _job_to_openai(job)


# Fallback poll only; a finished clip wakes the queue through video_queue.notify.
VIDEO_QUEUE_POLL_S = 2.0
VIDEO_QUEUE_MAX = 64
VIDEO_QUEUE_MAX_PER_ACCOUNT = 32
VIDEO_QUEUE_IDLE_CONFLICTS = 12
# Caps queued inline media in memory; an account with nothing waiting is always admitted.
VIDEO_QUEUE_MAX_BYTES = 1024 * 1024 * 1024
VIDEO_QUEUE_MAX_BYTES_PER_ACCOUNT = 384 * 1024 * 1024
_VIDEO_WAIT_CODES = ("model_busy", "model_loading", "gpu_busy")
_PAGE_OUTCOMES_MAX = 20
_PAGE_OUTCOME_TTL_S = 600


@dataclass
class _QueuedVideo:
    """One waiting video; kind is page (request in page), api or chat (both carry body)."""

    id: str
    account: AccountContext
    subject: str
    hf_token: Optional[str]
    body: Optional[VideoJobCreateRequest]
    reference: Optional[str]
    inputs: Optional[_VideoCreateInputs]
    seed: Optional[int]
    created_at: int
    model: str
    size: str
    seconds: str
    starting: bool = False
    idle_conflicts: int = 0
    kind: str = "api"
    page: Optional[VideoGenerateRequest] = None
    prompt: Optional[str] = None
    # (family, width, height, frames)
    clip_key: tuple = (None, None, None, None)
    steps: Optional[int] = None
    batch_guidance: Optional[float] = None
    batch_fps: Optional[int] = None
    # (position, eta, monotonic time) last reported.
    shown: Optional[tuple] = _dc_field(default = None, compare = False, repr = False)
    # Request arrival order, kept even when a later request is admitted first.
    arrival: int = 0
    # The resident model a clip was checked for at admission; its start refuses another.
    pinned_model: Optional[tuple] = None
    # API or chat clip's resident or switch checkpoint at admission.
    batch_target: Optional[tuple] = None
    batch_shifts: Optional[tuple] = None
    payload_bytes: int = 0
    reference_start: Optional[Future] = _dc_field(default = None, compare = False, repr = False)

    @property
    def shown_prompt(self) -> Optional[str]:
        return self.prompt if self.prompt is not None else getattr(self.body, "prompt", None)


class _VideoQueueFull(Exception):
    pass


_VIDEO_QUEUE: list[_QueuedVideo] = []
_video_drainer: Optional[asyncio.Task] = None
_video_start_locks: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock]" = (
    weakref.WeakKeyDictionary()
)


def _video_start_lock() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    lock = _video_start_locks.get(loop)
    if lock is None:
        lock = _video_start_locks[loop] = asyncio.Lock()
    return lock


def _video_engine_busy() -> bool:
    from core.inference.video import get_video_backend

    backend = get_video_backend()
    read = getattr(backend, "generate_progress", None)
    progress = (read() if callable(read) else None) or {}
    loading = getattr(backend, "loading_repo_ids", None)
    return bool(progress.get("active")) or bool(callable(loading) and loading())


def _refusal_error(exc: BaseException) -> dict:
    from core.inference.gpu_arbiter import GpuBusyForAnotherAccountError

    if isinstance(exc, GpuBusyForAnotherAccountError):
        return {"code": "gpu_busy", "message": str(exc)}
    if isinstance(exc, HTTPException):
        detail = exc.detail
        if isinstance(detail, dict) and isinstance(detail.get("error"), dict):
            return {
                "code": detail["error"].get("code"),
                "message": str(detail["error"].get("message") or "Video generation failed."),
            }
        if isinstance(detail, dict):
            return {"code": detail.get("error"), "message": str(detail.get("message") or "")}
        return {"code": None, "message": str(detail)}
    return {"code": None, "message": "Video generation failed."}


def _video_wait(exc: BaseException) -> Optional[str]:
    from core.inference.gpu_arbiter import GpuBusyForAnotherAccountError
    from core.inference.video_families import VIDEO_GENERATION_BUSY_MSG

    if isinstance(exc, GpuBusyForAnotherAccountError):
        return "busy"
    if not isinstance(exc, HTTPException) or exc.status_code not in (409, 503):
        return None
    error = _refusal_error(exc)
    if error["message"] == VIDEO_GENERATION_BUSY_MSG or error["code"] in _VIDEO_WAIT_CODES:
        return "busy"
    return "conflict" if error["code"] == "model_changed" else None


def _queued_video_job(entry: _QueuedVideo, view: Optional[dict] = None) -> VideoJob:
    if view is None:
        view = _queue_view_now()
    position, eta = view.get(id(entry), (None, None))
    return VideoJob(
        id = entry.id,
        model = entry.model,
        status = "queued",
        progress = 0,
        created_at = entry.created_at,
        prompt = entry.shown_prompt,
        size = entry.size,
        seconds = entry.seconds,
        seed = entry.seed,
        queue_position = position,
        eta_seconds = eta,
    )


def _entry_account_id(entry: _QueuedVideo) -> str:
    return entry.account.account_id


def _ordered_queue() -> list[_QueuedVideo]:
    from core.inference import video_queue
    return video_queue.order.order(list(_VIDEO_QUEUE), _entry_account_id)


def _queue_view_now() -> dict:
    """id(entry) -> (position, eta), in start order."""
    from core.inference import video_queue
    from core.inference.video import get_video_backend

    ordered = _ordered_queue()
    if not ordered:
        return {}
    remaining: Optional[float]
    try:
        backend = get_video_backend()
        loading = getattr(backend, "loading_repo_ids", None)
        remaining = (
            None
            if callable(loading) and loading()
            else video_queue.clock.remaining(backend.generate_progress())
        )
    except Exception:  # noqa: BLE001 -- an ETA is a nicety, never a failed read
        remaining = None
    view = video_queue.queue_view(
        ordered,
        remaining = remaining,
        estimate = lambda entry: video_queue.clock.estimate(entry.clip_key, entry.steps),
    )
    now = _time.monotonic()
    for entry in ordered:
        position, eta = view[id(entry)]
        shown = entry.shown
        # A shown ETA only counts down, unless a newcomer gets ahead of the entry.
        if shown is not None and position <= shown[0] and shown[1] is not None:
            counted_down = max(0.0, shown[1] - (now - shown[2]))
            eta = counted_down if eta is None else min(eta, counted_down)
            eta = round(eta, 1)
        entry.shown = (position, eta, now)
        view[id(entry)] = (position, eta)
    return view


def _queue_place(entry: _QueuedVideo) -> tuple[Optional[int], Optional[float]]:
    return _queue_view_now().get(id(entry), (None, None))


def _own_queued_video(video_id: str) -> Optional[_QueuedVideo]:
    account_id = current_account_id()
    return next(
        (
            entry
            for entry in list(_VIDEO_QUEUE)
            if entry.id == video_id and entry.account.account_id == account_id
        ),
        None,
    )


def _own_queued_videos() -> list[VideoJob]:
    account_id = current_account_id()
    view = _queue_view_now()
    return [
        _queued_video_job(entry, view)
        for entry in list(_VIDEO_QUEUE)
        if entry.account.account_id == account_id and entry.kind != "page"
    ]


def _queued_h3_prompts() -> list[str]:
    """Prompts of the waiting text-only clips for the loaded MiniMax-H3, next first; called on the render's thread."""
    from core.inference.video import get_video_backend

    status, state = get_video_backend().generation_snapshot()
    if getattr(getattr(state, "family", None), "name", None) != "minimax-h3":
        return []
    resident = _resident_identity(status, state)
    prompts = []
    for entry in _ordered_queue():
        request = entry.page or entry.body
        pictures = entry.reference or any(
            getattr(request, name, None)
            for name in (
                "first_frame",
                "last_frame",
                "reference_images",
                "reference_videos",
                "reference_audios",
                "continuation_video",
            )
        )
        if not pictures and resident in (entry.pinned_model, entry.batch_target):
            prompts.append(entry.shown_prompt)
    return prompts


def queued_video_count() -> int:
    return len(_VIDEO_QUEUE)


def _payload_bytes(value) -> int:
    if isinstance(value, (str, bytes)):
        return len(value)
    if isinstance(value, dict):
        return sum(_payload_bytes(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_payload_bytes(v) for v in value)
    return 0


def _enqueue_video(entry: _QueuedVideo) -> None:
    """No await inside, so two requests on the loop cannot pass a cap together."""
    from core.inference import video_minimax_h3_shared_encode, video_queue

    account_id = entry.account.account_id
    mine = [queued for queued in _VIDEO_QUEUE if queued.account.account_id == account_id]
    waiting = len(mine)
    if waiting >= VIDEO_QUEUE_MAX_PER_ACCOUNT or len(_VIDEO_QUEUE) >= VIDEO_QUEUE_MAX:
        full = (
            f"{VIDEO_QUEUE_MAX_PER_ACCOUNT} videos are already waiting for this account"
            if waiting >= VIDEO_QUEUE_MAX_PER_ACCOUNT
            else f"{VIDEO_QUEUE_MAX} videos are already waiting"
        )
        raise _VideoQueueFull(f"{full} in Unsloth Studio; create this one once some have started.")
    held_mine = sum(queued.payload_bytes for queued in mine)
    held_all = sum(queued.payload_bytes for queued in _VIDEO_QUEUE)
    if mine and held_mine + entry.payload_bytes > VIDEO_QUEUE_MAX_BYTES_PER_ACCOUNT:
        raise _VideoQueueFull(
            "This account's waiting videos already hold "
            f"{VIDEO_QUEUE_MAX_BYTES_PER_ACCOUNT // (1024 * 1024)} MB of prompts and reference "
            "media in Unsloth Studio; create this one once some have started."
        )
    if _VIDEO_QUEUE and held_all + entry.payload_bytes > VIDEO_QUEUE_MAX_BYTES:
        raise _VideoQueueFull(
            f"The waiting videos already hold {VIDEO_QUEUE_MAX_BYTES // (1024 * 1024)} MB of "
            "prompts and reference media in Unsloth Studio; create this one once some have started."
        )
    video_queue.order.joined(account_id, _VIDEO_QUEUE, _entry_account_id)
    later = next(
        (i for i, queued in enumerate(_VIDEO_QUEUE) if queued.arrival > entry.arrival), None
    )
    if later is None or _VIDEO_QUEUE[later].starting:
        _VIDEO_QUEUE.append(entry)
    else:
        _VIDEO_QUEUE.insert(later, entry)
    video_minimax_h3_shared_encode.read_queue(_queued_h3_prompts)
    video_queue.wake_event().set()
    _ensure_video_drainer()


_arrivals = itertools.count(1)
# Arrivals still on their way into the queue; nothing that arrived later may start first.
_admitting: set[int] = set()


def _end_admission(arrival: int) -> None:
    from core.inference import video_queue
    if arrival in _admitting:
        _admitting.discard(arrival)
        video_queue.wake_event().set()


async def _start_now(start, arrival: int) -> tuple[bool, Any]:
    """On (False, None) the caller must call _end_admission once the request is queued or refused."""
    from core.inference import video_queue

    lock = _video_start_lock()
    if _VIDEO_QUEUE or _admitting or lock.locked():
        _admitting.add(arrival)
        return False, None
    async with lock:
        if _VIDEO_QUEUE or _admitting or await asyncio.to_thread(_video_engine_busy):
            _admitting.add(arrival)
            return False, None
        try:
            result = await start()
        except Exception as exc:
            if _video_wait(exc) != "busy":
                raise
            # Taken before the lock is released, so no one passes it on its way into the queue.
            _admitting.add(arrival)
            return False, None
    video_queue.order.started(current_account_id())
    return True, result


@dataclass
class _PageQueueDisplay:
    model: str
    size: str
    seconds: str
    clip_key: tuple
    steps: Optional[int]
    pinned_model: Optional[tuple] = None
    batch_guidance: Optional[float] = None
    batch_fps: Optional[int] = None
    batch_shifts: Optional[tuple] = None


def _page_queue_display(request: VideoGenerateRequest) -> _PageQueueDisplay:
    from core.inference.gpu_arbiter import VIDEO
    from core.inference.media_auto_switch import resident_answers_media_request
    from core.inference.video import get_video_backend
    from core.inference.video_families import VIDEO_NOT_LOADED_MSG, VideoShapeError
    from utils.openai_auto_switch_settings import get_media_auto_switch_enabled

    backend = get_video_backend()
    status = backend.status()
    named = isinstance(request.model, str) and bool(request.model.strip())
    switches = named and get_media_auto_switch_enabled()
    resident_renders = not switches or resident_answers_media_request(
        status, request.model, owner = VIDEO
    )
    loading = getattr(backend, "loading_repo_ids", None)
    if not status.get("loaded") and not switches and not (callable(loading) and loading()):
        raise HTTPException(
            status_code = 409,
            detail = VIDEO_NOT_LOADED_MSG,
            headers = problem_headers("not_loaded", kind = "video"),
        )
    fam = None
    pinned = None
    h3_task = None
    if resident_renders and status.get("loaded"):
        if account_access.managed_account():
            account_access.require_media_generation_access(status, "video")
        snapshot, state = backend.generation_snapshot()
        fam = getattr(state, "family", None)
        h3_task = getattr(state, "h3_task", None)
        pinned = _resident_identity(snapshot, state) if state is not None else None
        if fam is not None:
            try:
                _refuse_page_request_for(
                    request, fam, getattr(state, "h3_task", None), getattr(state, "engine", None)
                )
            except VideoShapeError as exc:
                raise HTTPException(status_code = 422, detail = str(exc))
            except ValueError as exc:
                raise HTTPException(status_code = 400, detail = str(exc))
    defaults = (status.get("defaults") or {}) if fam is not None else {}
    resident = status.get("repo_id") if fam is not None else None
    model = public_model_id(str(resident or request.model or "video"))
    width, height = request.width, request.height
    if fam is not None and (request.first_frame or request.last_frame) and not (width and height):
        # Use the picture's resolved canvas, so queued size and batch key match the clip's own.
        try:
            canvas = _keyframe_canvas(
                fam, h3_task, request.first_frame, request.last_frame, (width, height)
            )
            width, height = int(canvas[2]), int(canvas[3])
        except Exception:  # noqa: BLE001 -- the start refuses an unreadable frame; here it keeps the preset
            pass
    presets = defaults.get("resolution_presets") or []
    if not (width and height) and presets:
        width, height = int(presets[0][0]), int(presets[0][1])
    fps = request.fps or defaults.get("fps")
    frames = request.num_frames or defaults.get("num_frames")
    seconds = _format_seconds(int(frames) / float(fps)) if frames and fps else "auto"
    steps = request.steps or defaults.get("steps") or getattr(fam, "default_steps", None)
    key_frames, key_fps = _queued_frames_fps(fam, frames, request.fps)
    return _PageQueueDisplay(
        model = model,
        size = f"{width}x{height}" if width and height else "auto",
        seconds = seconds,
        clip_key = (getattr(fam, "name", None), width, height, key_frames),
        steps = steps,
        pinned_model = pinned,
        batch_guidance = _queued_guidance(fam, defaults, request.guidance),
        batch_fps = key_fps,
        batch_shifts = _queued_batch_shifts(
            fam, request.guidance_2, request.flow_shift, request.audio_flow_shift, defaults
        ),
    )


def _queued_frames_fps(fam: Any, frames: Any, fps: Any) -> tuple:
    from core.inference import video_batch
    if fam is None:
        return frames, None
    return video_batch.resolved_frames_fps(fam, frames, fps)


def _queued_batch_shifts(
    fam: Any,
    guidance_2: Any,
    flow_shift: Any,
    audio_flow_shift: Any,
    defaults: Optional[dict] = None,
) -> Optional[tuple]:
    """A blank shift must key the same as the default of the loaded model."""
    from core.inference import video_batch

    if fam is None:
        return None

    def _f(value: Any) -> Optional[float]:
        return None if value is None else float(value)

    default_shift = (defaults or {}).get("flow_shift")
    if default_shift is None:
        default_shift = getattr(fam, "default_flow_shift", None)
    return (
        _f(video_batch.batch_guidance_2(fam, guidance_2)),
        _f(flow_shift if flow_shift is not None else default_shift),
        _f(
            audio_flow_shift
            if audio_flow_shift is not None
            else getattr(fam, "default_audio_flow_shift", None)
        ),
    )


def _queued_guidance(fam: Any, defaults: dict, guidance: Optional[float]) -> Optional[float]:
    """Resolves guidance as the engine's _resolved_steps_guidance does, so batch keys match."""
    if fam is None:
        return None
    if not getattr(fam, "supports_cfg", True):
        return float(fam.default_guidance)
    if guidance is not None:
        return float(guidance)
    default = defaults.get("guidance")
    return None if default is None else float(default)


_page_outcomes: dict[str, list[dict]] = {}


def _note_page_outcome(
    entry: _QueuedVideo,
    status: str,
    error: Optional[str] = None,
) -> None:
    # Every kind: the Video page also follows API and chat clips it resumed after a reload.
    kept = _page_outcomes.setdefault(entry.account.account_id, [])
    kept.append(
        {
            "video_id": entry.id,
            "status": status,
            "error": error,
            "prompt": entry.shown_prompt,
            "created_at": entry.created_at,
            "source": entry.kind,
            "ended_at": _time.time(),
        }
    )
    del kept[:-_PAGE_OUTCOMES_MAX]


def _own_video_queue() -> VideoQueueResponse:
    account_id = current_account_id()
    view = _queue_view_now()
    jobs = []
    for entry in _ordered_queue():
        if entry.account.account_id != account_id:
            continue
        position, eta = view.get(id(entry), (None, None))
        jobs.append(
            VideoQueueJob(
                video_id = entry.id,
                status = "starting" if entry.starting else "queued",
                queue_position = position,
                eta_seconds = eta,
                prompt = entry.shown_prompt,
                created_at = entry.created_at,
                source = entry.kind if entry.kind in ("page", "api", "chat") else "api",
            )
        )
    horizon = _time.time() - _PAGE_OUTCOME_TTL_S
    for outcome in _page_outcomes.get(account_id, []):
        if outcome["ended_at"] >= horizon:
            jobs.append(VideoQueueJob(**{k: v for k, v in outcome.items() if k != "ended_at"}))
    from core.inference import hosted_video_jobs

    jobs += [
        VideoQueueJob(
            video_id = job.id,
            status = "queued",
            queue_position = place,
            prompt = job.order.prompt,
            created_at = int(job.created_at),
            provider = job.provider,
        )
        for place, job in enumerate(hosted_video_jobs.waiting(account_id), start = 1)
    ]
    return VideoQueueResponse(
        jobs = jobs,
        running = [
            HostedVideoRunning(
                video_id = job.id,
                prompt = job.order.prompt,
                created_at = int(job.created_at),
                provider = job.provider,
                generator = job.generator,
                stopped_late = job.late,
            )
            for job in hosted_video_jobs.running(account_id)
        ],
        failed_unseen = [
            HostedVideoRunning(
                video_id = job.id,
                prompt = job.order.prompt,
                created_at = int(job.created_at),
                provider = job.provider,
                generator = job.generator,
            )
            for job in hosted_video_jobs.failed_unseen(account_id)
        ],
    )


async def _cancel_queued_or_running(video_id: Optional[str]) -> bool:
    """Another account's video answers False, the same as one that is not there."""
    from core.inference.video import get_video_backend

    queued = _own_queued_video(video_id) if video_id is not None else None
    if queued is not None and queued.starting:
        if not await _await_queued_start(queued):
            raise HTTPException(status_code = 409, detail = "The video is starting; retry shortly.")
        queued = _own_queued_video(video_id)
    if queued is not None:
        _drop_queued_video(queued)
        _note_page_outcome(queued, "cancelled")
        return True
    backend = get_video_backend()
    if video_id is not None and _encoding_outcome(video_id) is not None:
        # An encoding clip has handed the GPU on, possibly to another account's clip.
        return await asyncio.to_thread(
            backend.cancel_generate,
            expected_video_id = video_id,
            expected_account = current_account_id(),
        )
    stop_rider = getattr(backend, "cancel_rider", None)
    caller = current_account().account_id
    # With no id, the job owner's cancel must stop the render itself, riders included.
    if (
        callable(stop_rider)
        and (video_id is not None or _reserved_generation_account(backend) != caller)
        and await asyncio.to_thread(stop_rider, video_id, caller)
    ):
        return True
    # One read: a second could name a successor and hand it back as expected_account.
    reserved = _reserved_generation_account(backend)
    if reserved is not None:
        started_by = reserved
    else:
        with _generation_lock:
            started_by = _generation_account
    if _generation_hidden(backend, started_by):
        return False
    if started_by is None and account_access.foreign_work_active():
        return False
    if reserved is None:
        # No reservation yet: bind the cancel to the caller so a later reservation can't receive it.
        expected = current_account().account_id
    else:
        expected = reserved
    # The backend rechecks the id under its lock, so a finished render's successor is safe.
    return await asyncio.to_thread(
        backend.cancel_generate, expected_video_id = video_id, expected_account = expected
    )


def _keyframe_canvas(
    fam,
    h3_task,
    reference: Optional[str],
    last_frame: Optional[str],
    size = None,
):
    from core.inference.video import VideoBackend
    from core.inference.video_minimax_h3 import H3_TASK_REFERENCES

    first = None if h3_task == H3_TASK_REFERENCES else reference
    width, height = size if size is not None else (None, None)
    return VideoBackend._resolve_keyframes(fam, h3_task, first, last_frame, width, height)


def _queued_job_display(
    body: VideoJobCreateRequest, reference: Optional[str], inputs: _VideoCreateInputs
) -> tuple[str, str, str]:
    from core.inference.gpu_arbiter import VIDEO
    from core.inference.media_auto_switch import _resolve_pick, resident_answers_media_request
    from core.inference.media_model_index import VIDEO_TASK, expected_partition
    from core.inference.video import (
        _detect_load_family,
        _family_shape_defaults,
        get_video_backend,
    )
    from core.inference.video_families import VideoShapeError
    from utils.openai_auto_switch_settings import get_media_auto_switch_enabled

    backend = get_video_backend()
    status = backend.status()
    named = isinstance(body.model, str) and bool(body.model.strip())
    # Such a clip runs on the model it names, loaded again for it when needed.
    switches = named and get_media_auto_switch_enabled()
    resident_renders = not switches or resident_answers_media_request(
        status, body.model, owner = VIDEO
    )
    if resident_renders and account_access.managed_account():
        account_access.require_media_generation_access(status, "video")
    target = pinned = None
    if resident_renders:
        snapshot, state = backend.generation_snapshot()
        fam, h3_task = getattr(state, "family", None), getattr(state, "h3_task", None)
        if state is not None:
            target = _resident_identity(snapshot, state)
            loading = getattr(backend, "loading_repo_ids", None)
            # While another model loads, the clip waits for that one.
            if not switches and not (callable(loading) and loading()):
                pinned = target
    else:
        pick = _resolve_pick(VIDEO, body.model.strip(), VIDEO_TASK)
        fam = pick and _detect_load_family(pick.model_path, pick.gguf_filename, None)
        h3_task = expected_partition(pick) if fam else None
        if fam:
            target = (
                "switch",
                str(pick.model_path),
                pick.gguf_filename,
                getattr(pick, "model_kind", None),
                h3_task,
            )
    canvas = None
    if fam is not None:
        try:
            _refuse_family_inputs(fam, h3_task, body, reference, inputs)
            if reference is not None or body.last_frame:
                canvas = _keyframe_canvas(fam, h3_task, reference, body.last_frame, inputs.size)
        except VideoShapeError as exc:
            raise _openai_video_error(400, str(exc), param = _shape_error_param(exc, body))
        except ValueError as exc:
            raise _openai_video_error(
                400, str(exc), param = _conditioning_param(body, reference, "input_reference")
            )
    if resident_renders:
        defaults = status.get("defaults") or {}
    else:
        defaults = _family_shape_defaults(fam) if fam is not None else {}
    resident = status.get("repo_id") if resident_renders else None
    if resident:
        model = public_model_id(str(resident))
    elif named:
        model = public_model_id(body.model) or body.model
    else:
        model = "video"
    presets = defaults.get("resolution_presets") or []
    if inputs.size is not None:
        size = f"{inputs.size[0]}x{inputs.size[1]}"
    elif canvas is not None:
        size = f"{canvas[2]}x{canvas[3]}"
    elif presets:
        size = f"{int(presets[0][0])}x{int(presets[0][1])}"
    else:
        size = "auto"
    fps = body.fps or defaults.get("fps")
    if inputs.seconds is not None:
        frames = _frames_for_seconds(inputs.seconds, {**defaults, "fps": fps})
    else:
        frames = body.num_frames or defaults.get("num_frames")
    seconds = (
        _format_seconds(int(frames) / float(fps)) if frames and fps else body.seconds or "auto"
    )
    shape = _VIDEO_SIZE_RE.match(size)
    width, height = (int(shape.group(1)), int(shape.group(2))) if shape else (None, None)
    key_frames, key_fps = _queued_frames_fps(fam, frames, body.fps)
    clip = (
        (getattr(fam, "name", None), width, height, key_frames),
        body.steps or defaults.get("steps") or getattr(fam, "default_steps", None),
        _queued_guidance(fam, defaults, body.guidance),
        key_fps,
        target,
        _queued_batch_shifts(fam, None, None, None, defaults),
        pinned,
    )
    return model, size, seconds, clip


async def _create_or_queue_openai_video(
    body: VideoJobCreateRequest,
    reference: Optional[str],
    inputs: _VideoCreateInputs,
    current_subject: str,
    hf_token: Optional[str],
    kind: str = "api",
) -> VideoJob:
    from core.inference import temporary_media, video_gallery

    video_id = _new_video_id()
    if temporary_media.temporary_chat.get() is not None:
        await asyncio.to_thread(temporary_media.hold, video_gallery.gallery_dir(), video_id)
    seed = _video_seed(body)
    arrival = next(_arrivals)
    started, job = await _start_now(
        lambda: _start_openai_video(
            body,
            reference,
            inputs,
            current_subject,
            hf_token,
            video_id = video_id,
            seed = seed,
        ),
        arrival,
    )
    if started:
        return job
    try:
        return await _queue_openai_video(
            body, reference, inputs, current_subject, hf_token, kind, video_id, seed, arrival
        )
    finally:
        _end_admission(arrival)


async def _queue_openai_video(
    body: VideoJobCreateRequest,
    reference: Optional[str],
    inputs: _VideoCreateInputs,
    current_subject: str,
    hf_token: Optional[str],
    kind: str,
    video_id: str,
    seed: int,
    arrival: int,
) -> VideoJob:
    inputs.decoded_images = None
    await asyncio.to_thread(_refuse_unreadable_audio, inputs.reference_audios)
    model, size, seconds, clip = await asyncio.to_thread(
        _queued_job_display, body, reference, inputs
    )
    account = current_account()
    entry = _QueuedVideo(
        id = video_id,
        account = account,
        subject = current_subject,
        hf_token = hf_token,
        body = body,
        reference = reference,
        inputs = inputs,
        seed = seed,
        created_at = int(_time.time()),
        model = model,
        size = size,
        seconds = seconds,
        kind = kind,
        clip_key = clip[0],
        steps = clip[1],
        batch_guidance = clip[2],
        batch_fps = clip[3],
        batch_target = clip[4] if len(clip) > 4 else None,
        batch_shifts = clip[5] if len(clip) > 5 else None,
        pinned_model = clip[6] if len(clip) > 6 else None,
        arrival = arrival,
        payload_bytes = _payload_bytes(
            [body.model_dump(), reference, list(inputs.reference_audios or [])]
        ),
    )
    try:
        _enqueue_video(entry)
    except _VideoQueueFull as exc:
        raise _openai_video_error(429, str(exc), code = "rate_limit_exceeded")
    return await asyncio.to_thread(_queued_video_job, entry)


async def _create_or_queue_chat_video(
    body: VideoJobCreateRequest,
    current_subject: str,
    hf_token: Optional[str] = None,
    *,
    reference: Optional[str] = None,
) -> VideoJob:
    inputs = await _validated_video_inputs(body, reference)
    return await _create_or_queue_openai_video(
        body, reference, inputs, current_subject, hf_token, kind = "chat"
    )


def _fail_queued_video(entry: _QueuedVideo, exc: BaseException) -> None:
    error = _refusal_error(exc)
    _note_page_outcome(entry, "failed", error["message"] or "Video generation failed.")
    if entry.kind == "page":
        return
    job = _VideoJob(
        id = entry.id,
        created_at = entry.created_at,
        prompt = entry.shown_prompt or "",
        model = entry.model,
        size = entry.size,
        seconds = entry.seconds,
        seed = entry.seed,
        status = "failed",
        completed_at = int(_time.time()),
        error = {
            "code": error["code"] or _VIDEO_FAILED_CODE,
            "message": error["message"] or "Video generation failed.",
        },
    )
    run_as(entry.account, _remember_job, job)


def _drop_queued_video(entry: _QueuedVideo) -> None:
    if entry in _VIDEO_QUEUE:
        _VIDEO_QUEUE.remove(entry)


async def _settle_failed_queued_video(entry: _QueuedVideo, exc: BaseException) -> None:
    entry.starting = True
    try:
        await asyncio.to_thread(_fail_queued_video, entry, exc)
    except Exception:  # noqa: BLE001 -- persistence failure must not block the queue
        logger.exception("Could not record queued video %s as failed", entry.id)
    finally:
        _drop_queued_video(entry)
        entry.starting = False


async def _await_queued_start(entry: _QueuedVideo) -> bool:
    deadline = _time.monotonic() + _DELETE_SETTLE_TIMEOUT_S
    while entry.starting and _time.monotonic() < deadline:
        if entry.reference_start is not None and entry.reference_start.cancel():
            return True
        await asyncio.sleep(0.05)
    return not entry.starting


def _queued_account_active(account: AccountContext) -> bool:
    if account.is_owner:
        return True
    from auth.storage import get_account_by_id
    return get_account_by_id(account.account_id) is not None


_QUEUE_MOVED = "moved"
_QUEUE_WAIT = "wait"
_QUEUE_CONFLICT = "conflict"


async def _start_queued_video(entry: _QueuedVideo, batch: Optional[str] = None) -> str:
    """ "conflict": model changed, entry keeps its place. batch "join" skips busy reads."""
    joining = batch == "join"
    from core.inference import media_keepwarm, video_queue
    from core.inference.gpu_arbiter import VIDEO
    from core.inference.llama_keepwarm import InferenceActivityReservation

    async with _video_start_lock():
        if entry not in _VIDEO_QUEUE:
            return _QUEUE_MOVED
        if not joining and await asyncio.to_thread(_video_engine_busy):
            return _QUEUE_WAIT
        active = await asyncio.to_thread(_queued_account_active, entry.account)
        if entry not in _VIDEO_QUEUE:
            return _QUEUE_MOVED
        if not active:
            logger.info("openai_videos.queued_account_disabled: %s", entry.id)
            _drop_queued_video(entry)
            return _QUEUE_MOVED
        entry.starting = True
        entered = started = False
        # Counted like an HTTP create so idle unload or auto-switch cannot cancel the accepted clip.
        activity = InferenceActivityReservation()
        activity.reserve()
        try:
            await activity.start()
            await media_keepwarm.begin_request(VIDEO)
            entered = True
            if not joining and await asyncio.to_thread(_video_engine_busy):
                entry.starting = False
                return _QUEUE_WAIT
            if entry.kind == "page":
                start = _start_page_video(
                    entry.page,
                    entry.subject,
                    entry.hf_token,
                    entry.id,
                    queued_account = entry.account,
                    pinned_model = entry.pinned_model,
                    **({"batch": batch} if batch else {}),
                )
            else:
                start = _start_openai_video(
                    entry.body,
                    entry.reference,
                    entry.inputs,
                    entry.subject,
                    entry.hf_token,
                    video_id = entry.id,
                    seed = entry.seed,
                    created_at = entry.created_at,
                    queued_account = entry.account,
                    pinned_model = entry.pinned_model,
                    **({"batch": batch} if batch else {}),
                )
            await arun_as(entry.account, start)
            started = True
        except _ReferenceStartCancelled:
            # Cancel / DELETE already dropped the entry and recorded its outcome.
            return _QUEUE_MOVED
        except _QueuedAccountDisabled:
            logger.info("openai_videos.queued_account_disabled: %s", entry.id)
            _drop_queued_video(entry)
            entry.starting = False
            return _QUEUE_MOVED
        except Exception as exc:  # noqa: BLE001 -- settle failures and continue draining
            wait = _video_wait(exc)
            if wait is None and await asyncio.to_thread(_video_engine_busy):
                wait = "busy"
            if joining and wait is not None:
                entry.starting = False
                return _QUEUE_WAIT
            if wait == "conflict":
                entry.idle_conflicts += 1
                if entry.idle_conflicts >= VIDEO_QUEUE_IDLE_CONFLICTS:
                    wait = None
            if wait is not None:
                entry.starting = False
                return _QUEUE_CONFLICT if wait == "conflict" else _QUEUE_WAIT
            if not isinstance(exc, HTTPException):
                logger.exception("Could not start queued video %s", entry.id)
            await _settle_failed_queued_video(entry, exc)
            return _QUEUE_MOVED
        finally:
            if entered:
                media_keepwarm.end_request(VIDEO, counted = started)
            activity.finish()
            if not started:
                # Also on a cancelled task, which no except above sees.
                entry.starting = False
        _drop_queued_video(entry)
        video_queue.order.started(entry.account.account_id)
        entry.starting = False
    return _QUEUE_MOVED


def _batch_kwargs(batch: Optional[str]) -> dict:
    if batch == "open":
        return {"batch_open": True}
    if batch == "join":
        return {"join": True}
    return {}


def _batch_shape(entry: _QueuedVideo) -> Optional[tuple]:
    """None means it renders alone; the engine rechecks against the resolved request."""
    from core.inference import video_batch

    family = entry.clip_key[0] if entry.clip_key else None
    if family not in video_batch.BATCH_FAMILIES:
        return None
    first_frame_ok = video_batch.first_frame_batches(family)
    resolved = getattr(entry, "batch_guidance", None)
    resolved_fps = getattr(entry, "batch_fps", None)
    if entry.kind == "page":
        request = entry.page
        if request is None or (request.first_frame and not first_frame_ok):
            return None
        first_frame = bool(request.first_frame)
        if any(
            (
                request.last_frame,
                request.reference_images,
                request.reference_videos,
                request.reference_audios,
                request.continuation_video,
                request.draft_decode,
            )
        ):
            return None
        fps = request.fps if resolved_fps is None else resolved_fps
        guidance = request.guidance if resolved is None else resolved
        raw_shifts = (
            request.guidance_2,
            request.flow_shift,
            getattr(request, "audio_flow_shift", None),
        )
        target = entry.pinned_model
    else:
        body = entry.body
        inputs = entry.inputs
        first_frame = entry.reference is not None
        if (
            body is None
            or (first_frame and not first_frame_ok)
            or body.last_frame
            or body.reference_images
            or getattr(inputs, "reference_audios", None)
            # decoded_images is the request's own, so here only its input_reference can be one.
            or (getattr(inputs, "decoded_images", None) is not None and not first_frame)
        ):
            return None
        fps = body.fps if resolved_fps is None else resolved_fps
        guidance = body.guidance if resolved is None else resolved
        # /v1/videos and the chat tool cannot set these: the engine runs the family's own.
        raw_shifts = (None, None, None)
        target = getattr(entry, "batch_target", None)
    if target is None:
        return None
    shifts = getattr(entry, "batch_shifts", None)
    controls = (guidance, *(raw_shifts if shifts is None else shifts), fps, target)
    return (tuple(entry.clip_key), entry.steps, controls, first_frame)


def _batch_mates(head: _QueuedVideo, ordered: list) -> list:
    """Contiguous only, so no waiting clip is ever passed over."""
    from core.inference import video_batch

    if video_batch.mode() == "off":
        return []
    shape = _batch_shape(head)
    if shape is None:
        return []
    try:
        index = ordered.index(head)
    except ValueError:
        return []
    mates = []
    for entry in ordered[index + 1 :]:
        if len(mates) + 1 >= video_batch.max_rows() or entry.starting:
            break
        if _batch_shape(entry) != shape:
            break
        mates.append(entry)
    state = getattr(_video_backend(), "_state", None)
    return mates[: video_batch.admitted_rows(shape[0][0], 1 + len(mates), state) - 1]


async def _fill_video_batch(mates: list) -> None:
    from core.inference.video import get_video_backend

    backend = get_video_backend()
    forming = getattr(backend, "forming_batch", None)
    try:
        for mate in mates:
            if not callable(forming) or not await asyncio.to_thread(forming):
                break
            if _admitting and mate.arrival > min(_admitting):
                break
            outcome = await _start_queued_video(mate, batch = "join")
            if outcome != _QUEUE_MOVED:
                break
    finally:
        await _seal_video_batch()


async def _seal_video_batch() -> None:
    from core.inference.video import get_video_backend
    seal = getattr(get_video_backend(), "seal_batch", None)
    if callable(seal):
        await asyncio.to_thread(seal)


async def _drain_video_queue_once() -> bool:
    """A conflicting head is skipped for this pass and keeps its place."""
    ordered = _ordered_queue()
    for entry in ordered:
        if _admitting and entry.arrival > min(_admitting):
            # An earlier request is still on its way in; its _end_admission wakes this.
            return False
        mates = _batch_mates(entry, ordered)
        try:
            outcome = await _start_queued_video(entry, batch = "open" if mates else None)
        except Exception as exc:  # noqa: BLE001 -- the next video must still start
            logger.exception("Could not settle queued video %s", entry.id)
            if entry in _VIDEO_QUEUE:
                await _settle_failed_queued_video(entry, exc)
            entry.starting = False
            if mates:
                await _seal_video_batch()
            return True
        if mates:
            try:
                if outcome == _QUEUE_MOVED:
                    await _fill_video_batch(mates)
            except Exception:  # noqa: BLE001 -- the started clip renders, with or without riders
                logger.exception("Could not hand queued videos to the running batch")
            finally:
                await _seal_video_batch()
        if outcome == _QUEUE_CONFLICT:
            continue
        return outcome == _QUEUE_MOVED
    return False


async def _drain_video_queue() -> None:
    from core.inference import video_queue
    wake = video_queue.wake_event()
    while _VIDEO_QUEUE:
        wake.clear()
        moved = await _drain_video_queue_once()
        if _VIDEO_QUEUE and not moved:
            # The timeout covers loads and other accounts' GPU work, which send no wake-up.
            try:
                await asyncio.wait_for(wake.wait(), VIDEO_QUEUE_POLL_S)
            except asyncio.TimeoutError:
                pass


def _ensure_video_drainer() -> None:
    global _video_drainer
    if _video_drainer is None or _video_drainer.done():
        _video_drainer = asyncio.get_running_loop().create_task(_drain_video_queue())


@openai_router.get("/videos", response_model = VideoJobListResponse)
async def openai_list_videos(
    limit: int = Query(20, ge = 1, le = 100),
    after: Optional[str] = None,
    order: Literal["asc", "desc"] = "desc",
    current_subject: str = Depends(get_current_subject),
):
    videos = await asyncio.to_thread(_all_videos)
    videos.sort(key = lambda video: (video.created_at, video.id), reverse = order == "desc")
    if after:
        index = next((i for i, video in enumerate(videos) if video.id == after), None)
        if index is None:
            raise _openai_video_error(
                400, f"No video found with id '{after[:128]}'.", param = "after"
            )
        videos = videos[index + 1 :]
    page = videos[:limit]
    return VideoJobListResponse(
        data = page,
        first_id = page[0].id if page else None,
        last_id = page[-1].id if page else None,
        has_more = len(videos) > limit,
    )


@openai_router.get("/videos/{video_id}", response_model = VideoJob)
async def openai_retrieve_video(
    video_id: str,
    response: Response,
    current_subject: str = Depends(get_current_subject),
):
    video = await asyncio.to_thread(_lookup_video, video_id)
    if video is None:
        raise _not_found(video_id)
    if video.status in ("queued", "in_progress"):
        response.headers["openai-poll-after-ms"] = _VIDEO_POLL_AFTER_MS
    return video


@openai_router.get("/videos/{video_id}/content")
async def openai_download_video_content(
    video_id: str,
    variant: str = "video",
    current_subject: str = Depends(get_current_subject),
):
    from core.inference import video_gallery

    normalized_variant = (variant or "video").strip().lower()
    if normalized_variant not in ("video", "thumbnail"):
        raise _openai_video_error(
            400, "Unsupported variant. Use 'video' or 'thumbnail'.", param = "variant"
        )
    path = await asyncio.to_thread(video_gallery.owned_video_path, video_id)
    if path is None:
        video = await asyncio.to_thread(_lookup_video, video_id)
        if video is None:
            raise _not_found(video_id)
        if video.status == "failed":
            raise _openai_video_error(
                400,
                video.error.message if video.error else "Video generation failed.",
                code = video.error.code if video.error else _VIDEO_FAILED_CODE,
            )
        raise _openai_video_error(
            400,
            "Video is still generating; retrieve it until its status is 'completed'.",
            code = "video_not_ready",
        )
    if normalized_variant == "thumbnail":
        try:
            thumbnail = await asyncio.to_thread(video_gallery.thumbnail, video_id)
        except RuntimeError as exc:
            raise _openai_video_error(501, str(exc), code = "video_thumbnail_unavailable") from exc
        if thumbnail is None:
            raise _not_found(video_id)
        return Response(
            content = thumbnail,
            media_type = "image/webp",
            headers = {
                "Cache-Control": "private, max-age=31536000, immutable",
                "Content-Disposition": f'attachment; filename="{video_id}.webp"',
            },
        )
    from fastapi.responses import FileResponse

    return FileResponse(
        path,
        media_type = "video/mp4",
        filename = f"{video_id}.mp4",
        headers = {"Cache-Control": "private, max-age=31536000, immutable"},
    )


@openai_router.delete("/videos/{video_id}", response_model = VideoJobDeleteResponse)
async def openai_delete_video(video_id: str, current_subject: str = Depends(get_current_subject)):
    from core.inference import video_gallery
    from core.inference.video import get_video_backend

    queued = _own_queued_video(video_id)
    if queued is not None and queued.starting:
        if not await _await_queued_start(queued):
            raise _openai_video_error(
                409,
                "The video is starting; retry the delete shortly.",
                code = "video_not_ready",
            )
        queued = _own_queued_video(video_id)
    if queued is not None:
        _drop_queued_video(queued)
        _note_page_outcome(queued, "cancelled")
        return VideoJobDeleteResponse(id = video_id)
    video = await asyncio.to_thread(_lookup_video, video_id)
    if video is None:
        raise _not_found(video_id)
    if video.status in ("queued", "in_progress"):
        await asyncio.to_thread(get_video_backend().cancel_generate, video_id)
        if not await asyncio.to_thread(_await_generate_settled, video_id):
            raise _openai_video_error(
                409,
                "The video is still being written; retry the delete once it is no longer generating.",
                code = "video_not_ready",
            )
    deleted = await asyncio.to_thread(video_gallery.delete, video_id)
    if deleted:
        _forget_terminal_video(video_id)
    elif await asyncio.to_thread(video_gallery.get_record, video_id) is not None:
        raise _openai_video_error(500, "Could not delete the video; retry the request.")
    if not await asyncio.to_thread(_forget_openai_job, video_id):
        raise _openai_video_error(500, "Could not delete the video job; retry the request.")
    return VideoJobDeleteResponse(id = video_id)


def _flow_shift_check_engine(engine, audio_flow_shift):
    """sd.cpp with --audio-flow-shift applies any audio shift, so check it like Diffusers."""
    if engine != "sd_cpp" or audio_flow_shift is None:
        return engine
    from core.inference.sd_cpp_args import sd_cpp_supports_flag
    from core.inference.sd_cpp_engine import find_sd_cpp_binary

    return None if sd_cpp_supports_flag(find_sd_cpp_binary(), "--audio-flow-shift") else engine


async def _require_guardrail_installer(current_subject: str = Depends(get_current_subject)) -> None:
    """Installing into Studio's own environment is the installation owner's call, from the Unsloth UI (an API key
    only where full API access is enabled, as for every other full-access action)."""
    from auth import policy

    await policy.require_owner()
    if not policy.full_access_permitted() or policy.api_full_access_refused():
        raise HTTPException(
            status_code = 403,
            detail = "Install cosmos-guardrail from the Unsloth UI as the installation owner.",
        )


@router.get("/video/cosmos-guardrail", dependencies = [Depends(_require_guardrail_installer)])
async def cosmos_guardrail_status():
    from core.inference import cosmos_guardrail_install
    return await asyncio.to_thread(cosmos_guardrail_install.status)


@router.post(
    "/video/cosmos-guardrail/install", dependencies = [Depends(_require_guardrail_installer)]
)
async def cosmos_guardrail_install_start():
    from core.inference import cosmos_guardrail_install
    return await asyncio.to_thread(cosmos_guardrail_install.start_install)
