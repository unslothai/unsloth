# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A sticky CUDA error: PyTorch ends the process when it frees page-locked memory, so nothing may be freed."""

import contextlib
import gc
import sys
import threading
import types
import weakref

import pytest

from core.inference import video as video_module
from test_diffusion_backend import _load_zimage_backend, fake_runtime  # noqa: F401
from utils import hardware as hardware_package
from utils.hardware import hardware, lost_card

STICKY = (
    "CUDA error: out of memory\nSearch for `cudaErrorMemoryAllocation' in ...\nSticky error detected\n"
    "Returning 2 (CUDA_ERROR_OUT_OF_MEMORY) from cuStreamIsCapturing"
)
CAPTURE = (
    "CUDA error: operation not permitted ... Search for `cudaErrorStreamCaptureImplicit' in ..."
)


@pytest.fixture(autouse = True)
def fresh(monkeypatch):
    monkeypatch.setattr(lost_card, "_LOST", threading.Event())
    monkeypatch.setattr(lost_card, "_KEPT", [])
    yield
    gc.unfreeze()


def _cuda(
    monkeypatch,
    errors,
    reserved = (1,),
    initialized = True,
):
    """``errors``: what each question to a card raises, the last one for all further ones."""
    options, left = [], list(errors)

    def capturing():
        error = left.pop(0) if len(left) > 1 else left[0]
        if error:
            raise RuntimeError(error)
        return False

    fake = types.SimpleNamespace(
        is_initialized = lambda: initialized,
        is_available = lambda: True,
        device_count = lambda: len(reserved),
        memory_reserved = lambda index = 0: reserved[index],
        device = lambda index: contextlib.nullcontext(),
        is_current_stream_capturing = capturing,
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        types.SimpleNamespace(
            cuda = fake, _C = types.SimpleNamespace(_accelerator_setAllocatorSettings = options.append)
        ),
    )
    return options


@pytest.mark.parametrize(
    "errors, kwargs, lost",
    [
        ([STICKY], {}, True),
        ([STICKY], {"reserved": (0, 1)}, True),
        ([None], {}, False),
        ([STICKY, None], {}, False),  # one earlier error that does not stay
        ([CAPTURE], {}, False),  # another thread records a graph
        ([CAPTURE.replace("cudaError", "hipError")], {}, False),  # the same on a Radeon card
        ([STICKY], {"reserved": (0,)}, False),
        ([STICKY], {"initialized": False}, False),
    ],
)
def test_only_an_error_that_stays_loses_the_card(monkeypatch, errors, kwargs, lost):
    options = _cuda(monkeypatch, errors, **kwargs)
    assert lost_card.card_lost() is lost
    assert options == (["pinned_free_catch_all:True"] if lost else [])
    if lost:
        _cuda(monkeypatch, [None])
        assert lost_card.card_lost()  # until Studio is started again


def test_without_cuda_nothing_is_lost(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch")
    assert not lost_card.card_lost()


@pytest.mark.parametrize("lost", [True, False])
def test_the_cache_of_a_lost_card_is_not_collected(monkeypatch, lost):
    collected = []
    monkeypatch.setattr(lost_card, "card_lost", lambda: lost)
    monkeypatch.setattr(hardware, "_collect_garbage", lambda: collected.append(1))
    monkeypatch.setattr(hardware, "get_device", lambda: None)
    hardware_package.clear_gpu_cache()
    assert bool(collected) is not lost


def _children(monkeypatch):
    """The processes beside Studio's own that an eject still has to end."""
    from core.inference import diffusion_card_replicas, diffusion_vae_prebuild

    stopped = []
    monkeypatch.setattr(diffusion_card_replicas, "stop_pool", stopped.append)
    monkeypatch.setattr(diffusion_vae_prebuild, "cancel_all", stopped.append)
    return stopped


class _Pinned:
    """Stands for page-locked memory: PyTorch would end the process here."""


@pytest.mark.parametrize("lost", [True, False])
def test_an_image_model_on_a_lost_card_is_let_go_without_freeing_it(
    fake_runtime,
    tmp_path,
    monkeypatch,
    lost,  # noqa: F811
):
    backend = _load_zimage_backend(tmp_path)
    pinned = _Pinned()
    alive = weakref.ref(pinned)
    backend._state.pipe.pinned = pinned
    del pinned
    monkeypatch.setattr(lost_card, "card_lost", lambda: lost)
    stopped = _children(monkeypatch)
    backend._card_replica_pool = "pool"
    assert backend.unload()["loaded"] is False
    assert stopped == ["pool", "image"]
    gc.collect()
    assert (alive() is not None) is lost
    if lost:
        for load in (backend.begin_load, backend.load_pipeline):
            with pytest.raises(ValueError, match = "Restart Studio"):
                load(str(tmp_path), gguf_filename = "model.gguf", family_override = "z-image")


def test_a_video_model_on_a_lost_card_is_let_go_without_freeing_it(monkeypatch):
    backend, pinned = video_module.VideoBackend(), _Pinned()
    alive = weakref.ref(pinned)
    stopped = _children(monkeypatch)
    server = types.SimpleNamespace(stop = stopped.append)
    encoder = types.SimpleNamespace(close = lambda: stopped.append("encoder"))
    backend._state = types.SimpleNamespace(
        pipe = types.SimpleNamespace(
            pinned = pinned, server_slot = server, _unsloth_ltx25_encoder = encoder
        ),
        family = types.SimpleNamespace(name = "ltx-2.5"),
    )
    del pinned
    monkeypatch.setattr(lost_card, "card_lost", lambda: True)
    with backend._generate_lock, backend._lock:
        backend._teardown_state_locked()
    gc.collect()
    assert backend._state is None and alive() is not None
    assert stopped == ["unload", "video", "encoder"]


def test_the_native_video_engine_still_loads_on_a_lost_card(tmp_path, monkeypatch):
    monkeypatch.setattr(lost_card, "card_lost", lambda: True)
    loads = []
    monkeypatch.setattr(
        video_module.VideoBackend,
        "_run_load_h3_native",
        lambda self, **kwargs: loads.append(kwargs),
    )
    (tmp_path / "minimax_h3_fl2va-Q4_K_M.gguf").write_bytes(b"GGUF")
    pick = {"gguf_filename": "minimax_h3_fl2va-Q4_K_M.gguf", "family_override": "minimax-h3"}
    backend = video_module.VideoBackend()
    backend.load_pipeline(str(tmp_path), **pick)
    assert len(loads) == 1
    monkeypatch.setattr(video_module.VideoBackend, "_run_load", lambda *a, **k: None)
    backend.begin_load(str(tmp_path), **pick)
    with pytest.raises(ValueError, match = "Restart Studio"):
        backend.load_pipeline("Lightricks/LTX-2", family_override = "ltx-2")


@pytest.mark.parametrize("lost", [True, False])
def test_a_failed_render_on_a_lost_card_keeps_what_its_frames_hold(monkeypatch, lost):
    from core.inference.diffusion_failed_load_cleanup import forget_exception_frames

    seen = []

    def render():
        pinned = _Pinned()
        seen.append(weakref.ref(pinned))
        raise RuntimeError("CUDA error")

    monkeypatch.setattr(lost_card, "card_lost", lambda: lost)
    try:
        render()
    except RuntimeError as exc:
        forget_exception_frames(exc)
    gc.collect()
    assert (seen[0]() is not None) is lost


def test_a_failed_picture_or_clip_names_the_lost_card(monkeypatch):
    from core.inference import diffusion_engine_router
    from routes import inference as routes_inference

    error = RuntimeError(
        "Triton Error [CUDA]: Failed to create tensor map descriptor: out of memory"
    )
    texts = lambda: (  # noqa: E731
        routes_inference._generate_failure_detail(error),
        video_module.video_failure_detail(error),
    )
    monkeypatch.setattr(lost_card, "card_lost", lambda: False)
    monkeypatch.setattr(routes_inference, "card_lost", lambda: False)
    assert not any("Restart Studio" in text for text in texts())
    monkeypatch.setattr(lost_card, "card_lost", lambda: True)
    monkeypatch.setattr(routes_inference, "card_lost", lambda: True)
    assert all(lost_card.CARD_LOST_DETAIL in text for text in texts())
    monkeypatch.setattr(diffusion_engine_router, "_active_engine_name", "sd_cpp")
    assert "Restart Studio" not in texts()[0]  # the native engine has its own process
