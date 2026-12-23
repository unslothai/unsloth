# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Discrete Radeon cards: every thread that renders takes its hipBLAS memory while the card still has room."""

from __future__ import annotations

import threading

import pytest
import torch

from core.inference import host_pinning
from core.inference import rocm_bf16
from core.inference import rocm_blas_handle as H

from .test_diffusion_backend import (  # noqa: F401 - fixture
    _load_zimage_backend,
    fake_runtime,
)
from .test_video_backend import _load_gguf
from .test_video_backend import fake_runtime as video_runtime  # noqa: F401 - fixture


class _Card:
    """MiB on a 32 GB card that PyTorch's cache has filled."""

    def __init__(self, monkeypatch):
        self.free, self.cached, self.taken, self.emptied = 20, 3_000, [], 0
        monkeypatch.delenv(H.HANDLE_ENV, raising = False)
        monkeypatch.setattr(H, "_THREAD", threading.local())
        monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda _torch: True)
        monkeypatch.setattr(host_pinning, "rocm_is_integrated", lambda _device = None: False)
        monkeypatch.setattr(H, "_free_mib", lambda index: self.free)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "empty_cache", self._empty)
        monkeypatch.setattr(H, "_multiply", self._multiply)

    def _empty(self):
        self.emptied += 1
        self.free, self.cached = self.free + self.cached, 0

    def _multiply(self, index):
        assert self.free >= 114, "hipBLASLt ends the process"
        self.free -= 114
        self.taken.append(threading.get_ident())


@pytest.fixture
def card(monkeypatch):
    return _Card(monkeypatch)


def _on_new_thread(fn):
    worker = threading.Thread(target = fn)
    worker.start()
    worker.join()


def test_each_thread_takes_its_memory_once_on_a_full_card(card):
    H.take_handle("cuda")
    H.take_handle("cuda:0")
    assert len(card.taken) == 1 and card.emptied == 1
    card.free, card.cached = 20, 3_000
    H.take_handle("cuda")
    assert card.emptied == 1  # a thread that has it leaves the cache alone
    _on_new_thread(lambda: H.take_handle("cuda"))
    assert len(card.taken) == 2 and card.emptied == 2


def test_the_cache_stays_when_the_card_has_room(card):
    card.free = 6_000
    H.take_handle("cuda")
    assert card.emptied == 0 and len(card.taken) == 1


def test_a_card_that_other_programs_fill_is_asked_again_later(card):
    card.cached = 100
    H.take_handle("cuda")
    assert not card.taken
    card.free = 6_000
    H.take_handle("cuda")
    assert len(card.taken) == 1


def test_a_failure_never_reaches_the_render(card, monkeypatch):
    def fail(index):
        raise RuntimeError("HIPBLAS_STATUS_ALLOC_FAILED")

    monkeypatch.setattr(H, "_multiply", fail)
    H.take_handle("cuda")


@pytest.mark.parametrize("case", ["nvidia", "integrated", "cpu", "off"])
def test_other_devices_render_as_before(card, monkeypatch, case):
    if case == "nvidia":
        monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda _torch: False)
    if case == "integrated":
        monkeypatch.setattr(host_pinning, "rocm_is_integrated", lambda _device = None: True)
    if case == "off":
        monkeypatch.setenv(H.HANDLE_ENV, "0")
    H.take_handle("cpu" if case == "cpu" else "cuda")
    assert not card.taken and not card.emptied


def test_every_picture_asks_before_it_renders(fake_runtime, tmp_path, monkeypatch):
    from core.inference import diffusion

    order = []
    monkeypatch.setattr(diffusion, "take_handle", lambda device, logger: order.append("handle"))
    backend = _load_zimage_backend(tmp_path)
    run = diffusion.render_thread.run
    monkeypatch.setattr(
        diffusion.render_thread, "run", lambda name, fn: order.append("render") or run(name, fn)
    )
    backend.generate(prompt = "p", seed = 7)
    backend.generate(prompt = "p", seeds = [1, 2])
    assert order[:2] == ["handle", "render"] and order.count("handle") == 2


def test_the_idle_compile_check_asks_on_its_own_thread(monkeypatch):
    from core.inference import diffusion_rocm_compile as C

    asked, done = [], threading.Event()
    monkeypatch.setattr(C, "_IDLE_S", 0.0)
    monkeypatch.setattr(C, "rocm_compile_setting", lambda: "auto")
    monkeypatch.setattr(
        H, "take_handle", lambda device, logger: asked.append((device, threading.get_ident()))
    )
    monkeypatch.setattr(
        C, "rocm_block_compile_probe", lambda index: asked.append("probe") or done.set()
    )
    assert C.probe_when_idle(
        97, lock = threading.Lock(), busy = lambda: False, wanted = lambda: True, mark = lambda: 0
    )
    assert done.wait(10)
    assert asked[0][0] == "cuda:97" and asked[0][1] != threading.get_ident() and asked[1] == "probe"


def test_every_clip_asks_before_it_renders(video_runtime, tmp_path, monkeypatch):
    from core.inference import video

    order = []
    monkeypatch.setattr(video, "take_handle", lambda device, logger: order.append("handle"))
    run = video.render_thread.run
    monkeypatch.setattr(
        video.render_thread, "run", lambda name, fn: order.append("render") or run(name, fn)
    )
    backend = video.VideoBackend()
    _load_gguf(backend, tmp_path)
    backend.generate(prompt = "p", width = 256, height = 256, num_frames = 9, fps = 8)
    assert order == ["handle", "render"]
