# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Unload runs one full garbage collection, however many recorded step graphs the model holds."""

import gc
import threading
import types
import weakref

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion, video  # noqa: E402
from core.inference import diffusion_cuda_graph as cg  # noqa: E402
from core.inference.diffusion_families import detect_family  # noqa: E402

REPO = "Tongyi-MAI/Z-Image-Turbo"


class _StreamedPlacement:
    """As a block-streamed load: giving the slot ring back flushes too."""

    mode = "none"
    eager = staticmethod(lambda *a, **k: None)

    def uninstall(self, handle):
        pass

    def release_slots(self):
        with cg.hold_off_capture() as safe:
            assert safe
            cg.flush_now_locked(clear_cublas = True)


class _Pipe:
    def __init__(self, streamed):
        self.transformer = torch.nn.Linear(4, 4)
        self.myself = self
        handle = cg.GraphedForward(
            self.transformer, placement = _StreamedPlacement() if streamed else None
        )
        handle.cache["a recorded step"] = object()
        self._unsloth_cuda_graphs = (handle,)


@pytest.fixture
def seen(monkeypatch):
    log, alive = [], []

    def note(what):
        log.append((what, any(ref() is not None for ref in alive)))

    card = types.SimpleNamespace(
        cuda = types.SimpleNamespace(
            is_available = lambda: True,
            synchronize = lambda *a: None,
            empty_cache = lambda: note("empty"),
            device_count = lambda: 1,
            current_device = lambda: 0,
        ),
        _C = types.SimpleNamespace(_cuda_clearCublasWorkspaces = lambda: note("cublas")),
    )
    monkeypatch.setattr(cg, "_torch", lambda: card)
    monkeypatch.setattr(cg, "_RETIRED_POOLS", [0, 0])
    monkeypatch.setattr(cg, "_CUBLAS_CLEAR_DUE", [False])
    real, here = gc.collect, threading.get_ident()

    def collect(*a):
        # Not those of a background thread that an earlier test left running.
        if threading.get_ident() == here:
            log.append(("collect", None))
        return real(*a)

    monkeypatch.setattr(gc, "collect", collect)
    return types.SimpleNamespace(log = log, alive = alive)


def _image(pipe):
    backend = diffusion.DiffusionBackend()
    backend._state = diffusion._LoadState(
        pipe, detect_family(REPO), REPO, REPO, "cpu", "float32", False, kind = "pipeline"
    )
    object.__setattr__(backend._state, "cuda_graphs", pipe._unsloth_cuda_graphs)
    return backend


def _video(pipe):
    backend = video.VideoBackend()
    backend._state = types.SimpleNamespace(pipe = pipe, family = None, backend_flags = None)
    return backend


def _count(seen, what):
    return sum(1 for name, _ in seen.log if name == what)


@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("load", [_image, _video])
def test_an_unload_collects_once_and_flushes_after_the_model_is_gone(seen, load, streamed):
    pipe = _Pipe(streamed)
    seen.alive.append(weakref.ref(pipe.transformer.weight))
    backend = load(pipe)
    del pipe
    backend.unload()
    assert _count(seen, "collect") == 1
    assert seen.log[-1] == ("empty", False)
    assert _count(seen, "cublas") == int(streamed)
    assert not cg.retired_pool_due(), "the next recording would pay for the flush"


@pytest.mark.parametrize("fault", [False, True])
@pytest.mark.parametrize("load", [_image, _video])
def test_an_unload_syncs_the_other_card_before_anything_is_unmapped(seen, load, fault):
    def synchronize(card = 0):
        seen.log.append((f"sync {card}", None))
        if fault and card:
            raise RuntimeError("the other card is lost")

    cuda = cg._torch().cuda
    cuda.device_count = lambda: 2
    cuda.is_initialized = lambda: True
    cuda.memory_reserved = lambda card: 1
    cuda.synchronize = synchronize
    load(_Pipe(False)).unload()
    names = [name for name, _ in seen.log]
    assert names.index("sync 1") < names.index("collect")
    assert _count(seen, "collect") == 1
    assert cg.retired_pool_due() is fault


def test_other_callers_still_flush_at_once(seen):
    cg.uninstall_all(_Pipe(False)._unsloth_cuda_graphs)
    assert _count(seen, "collect") == 1 and _count(seen, "empty") == 1
    assert not cg.retired_pool_due()


def test_a_flush_that_cannot_run_stays_due(seen, monkeypatch):
    cg.uninstall_all(_Pipe(True)._unsloth_cuda_graphs, flush = False)
    assert _count(seen, "collect") == 0 and cg.retired_pool_due()
    monkeypatch.setattr(cg, "_CAPTURE_DEPTH", 1)  # another thread records
    with cg.flush_after_collect():
        pass
    assert cg.retired_pool_due()
    monkeypatch.setattr(cg, "_CAPTURE_DEPTH", 0)
    with pytest.raises(RuntimeError), cg.flush_after_collect():
        raise RuntimeError("the collection failed")
    assert cg.retired_pool_due()
    with cg.flush_after_collect():
        cg.note_pool_retired()  # after the collection began: not covered by it
    assert cg.retired_pool_due() and _count(seen, "empty") == 1
