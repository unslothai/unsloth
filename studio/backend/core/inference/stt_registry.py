# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import threading
from typing import Any, Callable, Optional, Sequence

from core.inference.inference_gate import holds_inference
from loggers import get_logger
from utils.gpu_memory_events import invalidates_gpu_memory as _invalidates_gpu_memory

logger = get_logger(__name__)

STT_ENGINES = ("transformers", "gguf", "mtmd", "audiocpp")

# Serialises load-then-release so two loads on different engines cannot leave both resident.
_load_lock = threading.Lock()
# Only models started for temporary requests have owners. A regular load takes over.
_temporary_users: dict[str, set[object]] = {}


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
    temporary: bool = False,
    **options,
) -> Optional[Callable[[], None]]:
    """Return a release callback only for callers sharing a temporary model."""
    if engine == "mtmd" and context_length is not None:
        options["context_length"] = context_length
    others = [name for name in STT_ENGINES if name != engine]
    with _load_lock:
        sidecar = sidecar_for(engine)
        # Unload others once the checkpoint is on disk: no OOM; a 409 keeps the current engine.
        downloaded = _model_is_downloaded(engine, model)
        if downloaded:
            unload(others, wait = False)
        if temporary and engine != "mtmd":
            temporary = not sidecar.is_loading()
            before = sidecar.loaded_model
        transition = sidecar.load(
            model, request_cancel_event = request_cancel_event, device = device, **options
        )
        if not downloaded:
            unload(others, wait = False)
        if not temporary:
            _temporary_users.pop(engine, None)
            return None

        if engine == "mtmd":
            before, loaded = transition
        else:
            loaded = sidecar.loaded_model
        if not loaded:
            return None
        if before is None or not _same_model(engine, before, loaded):
            _temporary_users[engine] = set()
        users = _temporary_users.get(engine)
        if users is None:
            return None  # Borrowed a model already in use outside this workflow.
        token = object()
        users.add(token)

    def release(wait: bool = False) -> None:
        if not _load_lock.acquire(blocking = wait):
            # A finished transcript must not wait for another model to start.
            threading.Thread(target = release, args = (True,), daemon = True).start()
            return
        try:
            if _temporary_users.get(engine) is not users or token not in users:
                return
            users.remove(token)
            if not users:
                del _temporary_users[engine]
                unload([engine], wait = False, expected_model = loaded)
        finally:
            _load_lock.release()

    return release


def _same_model(engine: str, before: str, loaded: str) -> bool:
    if engine == "audiocpp":
        # A legacy key and a catalog row can refer to the same live server.
        from core.inference.stt_audiocpp_sidecar import acm_row_id
        before, loaded = acm_row_id(before), acm_row_id(loaded)
        if not before or not loaded:
            return True  # Keep the resident if its identity is uncertain.
    return before.casefold() == loaded.casefold()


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


def set_keep_alive_seconds(seconds: float) -> None:
    """Update the idle unload timeout across all STT sidecars."""
    clamped = max(0.0, float(seconds))
    for name in STT_ENGINES:
        try:
            setter = getattr(sidecar_for(name), "set_keep_alive_seconds", None)
            if callable(setter):
                setter(clamped)
        except Exception as exc:  # noqa: BLE001 - best-effort across engines
            logger.debug("Could not update keep_alive_seconds on STT engine '%s': %s", name, exc)


def keep_alive(engine: Optional[str] = None, model: Optional[str] = None) -> dict:
    """Push the idle unload back for the dictation model that is already loaded.

    Voice typing heartbeats this while it is enabled, so a press after a pause does
    not pay for a reload. It never loads anything: an evicted model stays evicted
    and the next press owns the load, which keeps a background timer from holding
    VRAM the user is not using.
    """
    engines: Sequence[str] = (engine,) if engine is not None else STT_ENGINES
    held = False
    for name in engines:
        try:
            sidecar = sidecar_for(name)
            if model and sidecar.loaded_model != model:
                continue
            if sidecar.keep_alive():
                held = True
        except Exception as exc:  # noqa: BLE001 - a heartbeat must never fail the caller
            logger.debug("Could not keep STT engine '%s' alive: %s", name, exc)
    return {"held": held}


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
