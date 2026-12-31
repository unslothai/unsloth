# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import threading
from typing import Any, Optional, Sequence

from core.inference.inference_gate import holds_inference
from loggers import get_logger
from utils.gpu_memory_events import invalidates_gpu_memory as _invalidates_gpu_memory

logger = get_logger(__name__)

STT_ENGINES = ("transformers", "gguf", "mtmd", "audiocpp", "npu")

# Serialises load-then-release so two loads on different engines cannot leave both resident.
_load_lock = threading.Lock()


def sidecar_for(engine: str) -> Any:
    if engine == "mtmd":
        from core.inference.stt_mtmd_sidecar import get_mtmd_stt_sidecar
        return get_mtmd_stt_sidecar()
    if engine == "gguf":
        from core.inference.stt_ggml_sidecar import get_ggml_stt_sidecar
        return get_ggml_stt_sidecar()
    if engine == "audiocpp":
        from core.inference.stt_audiocpp_sidecar import get_audio_cpp_stt_sidecar
        return get_audio_cpp_stt_sidecar()
    if engine == "npu":
        from core.inference.stt_npu_sidecar import get_npu_stt_sidecar
        return get_npu_stt_sidecar()
    from core.inference.stt_sidecar import get_stt_sidecar

    return get_stt_sidecar()


@_invalidates_gpu_memory("stt load")
@holds_inference
def load(
    model: Optional[str],
    engine: str,
    request_cancel_event: Optional[threading.Event] = None,
    device: Optional[str] = None,
    *,
    context_length: Optional[int] = None,
    **options,
) -> None:
    if engine == "mtmd" and context_length is not None:
        options["context_length"] = context_length
    others = [name for name in STT_ENGINES if name != engine]
    with _load_lock:
        # Unload others once the checkpoint is on disk: no OOM; a 409 keeps the current engine.
        if _model_is_downloaded(engine, model):
            unload(others, wait = False)
            sidecar_for(engine).load(
                model, request_cancel_event = request_cancel_event, device = device, **options
            )
        else:
            sidecar_for(engine).load(
                model, request_cancel_event = request_cancel_event, device = device, **options
            )
            unload(others, wait = False)


def _model_is_downloaded(engine: str, model: str) -> bool:
    """Any doubt answers False, so a resident engine is kept."""
    try:
        if engine == "mtmd":
            from core.inference import stt_mtmd_sidecar
            return bool(stt_mtmd_sidecar.is_model_downloaded(model))
        if engine == "gguf":
            from core.inference import stt_ggml_sidecar
            return stt_ggml_sidecar.is_model_downloaded(model)
        if engine == "audiocpp":
            from core.inference import stt_audiocpp_sidecar
            return stt_audiocpp_sidecar.is_available() and stt_audiocpp_sidecar.is_model_downloaded(
                model
            )
        if engine == "npu":
            from core.inference import stt_npu_sidecar
            return stt_npu_sidecar.is_model_downloaded(model)
        from core.inference import stt_sidecar

        return (
            stt_sidecar._find_complete_cached_snapshot(stt_sidecar.resolve_model_id(model))
            is not None
        )
    except Exception:  # noqa: BLE001 - a probe must never fail the load it precedes
        return False


@_invalidates_gpu_memory("stt unload")
def unload(
    engines: Optional[Sequence[str]] = None,
    *,
    wait: bool = True,
    expected_model: Optional[str] = None,
) -> list[str]:
    """wait=False skips a sidecar that is mid-request."""
    failed: list[str] = []
    for name in STT_ENGINES if engines is None else engines:
        try:
            sidecar_for(name).unload(wait = wait, expected_model = expected_model)
        except Exception as exc:  # noqa: BLE001 - report after attempting all
            logger.warning("Failed to unload STT engine '%s': %s", name, exc)
            failed.append(name)
    return failed


def resident() -> dict:
    for engine in STT_ENGINES:
        try:
            sidecar = sidecar_for(engine)
            model = sidecar.loaded_model
            if model:
                return {
                    "model": model,
                    "engine": engine,
                    "device": sidecar.device,
                    "loading": False,
                }
            if sidecar.is_loading():
                return {
                    "model": None,
                    "engine": engine,
                    "device": None,
                    "loading": True,
                }
        except Exception as exc:  # noqa: BLE001 - one engine must not hide the rest
            logger.debug("Could not inspect STT engine '%s': %s", engine, exc)
    return {"model": None, "engine": None, "device": None, "loading": False}
