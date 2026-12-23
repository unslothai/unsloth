# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3 video on a 24 or 32 GB NVIDIA card in a Linux PC with 32 GB of RAM: denoiser blocks that stay on the card
give their host copy back, so the 40 GB host-RAM floor drops by that much. Sizes from an RTX 3090 in such a PC."""

import dataclasses
import gc
import os
import platform
import sys
import threading
import weakref

import pytest

sys.path.insert(0, os.path.dirname(__file__))

import core.inference.video as v  # noqa: E402
from core.inference import diffusion_memory  # noqa: E402
from core.inference import video_minimax_h3 as vmh3  # noqa: E402
from core.inference import video_minimax_h3_residency as residency_mod  # noqa: E402
from core.inference.diffusion_memory import DeviceMemory  # noqa: E402
from test_h3_video_carve_out_host_ram import _Admitted, _cuda_torch  # noqa: E402
from test_h3_video_preload_host_ram import GB, H3, _target, host  # noqa: E402,F401
from test_video_backend import (  # noqa: E402,F401
    _FakeComponentsManager,
    _FakeModularPipeline,
    _load_h3_modular,
    fake_runtime,
)

BLOCK, TOP = 389_000_000, 800_000_000
ENV = vmh3.H3_HOST_RELEASED_FLOOR_ENV


@pytest.fixture(autouse = True)
def _linux_nvidia(monkeypatch):
    monkeypatch.delenv(ENV, raising = False)
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(diffusion_memory, "_torch_is_rocm", lambda torch: False)


@pytest.fixture
def card(monkeypatch):
    def _set(total_mib):
        memory = DeviceMemory("cuda", "cuda", "discrete_vram", 4 * 1024, total_mib)
        monkeypatch.setattr(diffusion_memory, "snapshot_device_memory", lambda *a, **k: memory)
        monkeypatch.setattr(v, "_h3_auto_denoiser_scheme", lambda *a, **k: "int8")
        monkeypatch.setattr(
            v.VideoBackend, "_h3_te_quant_scheme", staticmethod(lambda *a, **k: "int8")
        )

    return _set


def _gate(**kwargs):
    v.assert_video_precision_available(H3, model_kind = "pipeline", **kwargs)


@pytest.mark.parametrize("total_mib", [24576, 24564, 32607])  # RTX 3090, 4090, 5090
def test_a_32_gb_pc_with_a_24_or_32_gb_card_may_load(host, card, total_mib):
    host(total_gb = 33.4, available_gb = 29.0)
    card(total_mib)
    _gate()


def test_ram_that_other_programs_hold_does_not_count(host, card):
    host(total_gb = 33.4, available_gb = 22.0)
    card(24576)
    with pytest.raises(RuntimeError, match = r"about 26 GB of free system RAM.*22\.5 GB of 33\.4"):
        _gate()


@pytest.mark.parametrize(
    "total_gb, total_mib, kwargs, system",
    [
        (33.4, 16376, {}, "Linux"),  # 16 GB card: too few blocks stay on it
        (25.2, 24576, {}, "Linux"),  # 24 GB of RAM: no such load was measured
        (33.4, 98304, {}, "Linux"),  # placed whole, not block by block
        (33.4, 24576, {"transformer_quant": "none"}, "Linux"),
        (33.4, 24576, {"loras_active": True}, "Linux"),
        (33.4, 24576, {"speed_mode": "off"}, "Linux"),
        (33.4, 24576, {}, "Windows"),
        (33.4, 24576, {}, "AMD"),
        (33.4, 24576, {}, "switch"),
    ],
)
def test_every_other_small_host_is_refused_as_before(
    host, card, monkeypatch, total_gb, total_mib, kwargs, system
):
    host(total_gb = total_gb, available_gb = total_gb - 4)
    card(total_mib)
    if system == "switch":
        monkeypatch.setenv(ENV, "0")
    monkeypatch.setattr(diffusion_memory, "_torch_is_rocm", lambda torch: system == "AMD")
    monkeypatch.setattr(platform, "system", lambda: "Windows" if system == "Windows" else "Linux")
    with pytest.raises(RuntimeError, match = "about 40 GB of system RAM.*GGUF"):
        _gate(**kwargs)


@pytest.mark.parametrize(
    "free_gb, quantised, kwargs, needs",
    [
        (24.8, True, {}, None),  # the RTX 3090's log
        # another program holds part of the card
        (14.0, True, {}, "36 GB of free system RAM with the 14 GB free"),
        (24.8, False, {}, "40 GB of free system RAM"),  # a hosted component fell back to bf16
        (None, True, {}, None),
        (14.0, True, {"total_gb": 67.4}, None),
    ],
)
def test_the_load_is_judged_again_on_the_vram_that_is_free(
    host, monkeypatch, free_gb, quantised, kwargs, needs
):
    host(**{"total_gb": 32.0, "available_gb": 27.0, **kwargs})
    monkeypatch.setattr(diffusion_memory, "cuda_reusable_cache_bytes", lambda *a, **k: 0)
    free = None if free_gb is None else int(free_gb * GB)
    if needs is None:
        v._h3_refuse_unreleased_load(_target(), quantised, free)
        return
    with pytest.raises(RuntimeError, match = needs):
        v._h3_refuse_unreleased_load(_target(), quantised, free)


class _Residency(residency_mod.H3Residency):
    """The real plan and fit over 50 blocks; ``apply`` records the moves instead of making them."""

    def __init__(
        self,
        on_card,
        releases = True,
    ):
        self.top, self.blocks = object(), [object()] * 50
        self.device = self.logger = None
        self.top_bytes, self.block_bytes = TOP, [BLOCK] * 50
        self.releases, self.moves = releases, []
        self._put(on_card)

    def _put(self, n):
        self.n, self.released_bytes = n, n * BLOCK if self.releases else 0

    def resident_bytes(self):
        return TOP + self.n * BLOCK

    def apply(self, top, n):
        self.moves.append((self.n, n))
        self._put(n)


def _on_card(
    monkeypatch,
    residency,
    usable_gb = 24.8,
):
    """A loaded H3 whose blocks stream from a card with ``usable_gb`` usable."""

    def free(*_a, **_k):
        return int(usable_gb * GB) - residency.resident_bytes()

    _cuda_torch()
    monkeypatch.setattr(v, "_request_available_bytes", free)
    monkeypatch.setattr(v, "_h3_signed_free_device_bytes", free)
    monkeypatch.setattr(diffusion_memory, "cuda_reusable_cache_bytes", lambda *a, **k: 0)
    backend = v.VideoBackend()
    _load_h3_modular(backend)
    backend._state = dataclasses.replace(
        backend._state,
        device = "cuda",
        transformer_quant = "int8",
        text_encoder_quant = "int8",
        offload_policy = "model",
        denoiser_pinned = False,
        denoiser_streamed = True,
        te_streamed = True,
        h3_residency = residency,
    )
    return backend


def _render(
    monkeypatch,
    residency,
    width = 864,
    height = 480,
    frames = 124,
    usable_gb = 24.8,
):
    """``VideoBackend.generate`` up to its host-RAM check behind the fit, with ``usable_gb`` of the card usable."""
    check = vmh3.h3_host_ram_shortfall

    def checked(*args, **kwargs):
        message = check(*args, **kwargs)
        if message is None and residency.moves:
            raise _Admitted
        return message

    monkeypatch.setattr(vmh3, "h3_host_ram_shortfall", checked)
    backend = _on_card(monkeypatch, residency, usable_gb)
    backend.generate(prompt = "a fox", steps = 2, width = width, height = height, num_frames = frames)


def _small_host(host):
    host(total_gb = 32.0, available_gb = 6.4, held_gb = 21.6)  # 28.0 GB, as in that PC's log


def test_the_default_clip_renders(host, fake_runtime, monkeypatch):
    _small_host(host)
    residency = _Residency(on_card = 32)
    with pytest.raises(_Admitted):
        _render(monkeypatch, residency)
    assert residency.moves == [(32, 39)]


@pytest.mark.parametrize("roomy", [False, True])
def test_a_clip_that_needs_blocks_back_in_ram_is_refused_before_they_move(
    host, fake_runtime, monkeypatch, roomy
):
    residency = _Residency(on_card = 39)
    if roomy:
        host(total_gb = 67.2, available_gb = 30.0, held_gb = 21.6)
        with pytest.raises(_Admitted):
            _render(monkeypatch, residency, 1344, 768, 345)
        assert residency.moves == [(39, 11)]
        return
    _small_host(host)
    with pytest.raises(RuntimeError, match = "needs about 36 GB available system RAM"):
        _render(monkeypatch, residency, 1344, 768, 345)
    assert residency.moves == []


def test_a_clip_the_card_cannot_hold_is_refused_before_blocks_move(host, fake_runtime, monkeypatch):
    _small_host(host)
    residency = _Residency(on_card = 30)
    with pytest.raises(RuntimeError, match = "available VRAM for 1344x768"):
        _render(monkeypatch, residency, 1344, 768, 345, usable_gb = 18.0)
    assert residency.moves == []


@pytest.mark.parametrize("case", ["kept copies", "switch", "Windows", "AMD"])
def test_without_released_copies_the_whole_floor_stays(host, fake_runtime, monkeypatch, case):
    _small_host(host)
    if case == "switch":
        monkeypatch.setenv(ENV, "0")
    monkeypatch.setattr(diffusion_memory, "_torch_is_rocm", lambda torch: case == "AMD")
    monkeypatch.setattr(
        vmh3.platform, "system", lambda: "Windows" if case == "Windows" else "Linux"
    )
    with pytest.raises(RuntimeError, match = "needs about 40 GB available system RAM"):
        _render(monkeypatch, _Residency(on_card = 32, releases = case != "kept copies"))


def test_the_prediction_never_promises_more_than_the_render_gives_back():
    # the RTX 3090's log: 39 of 50 blocks for the default clip
    assert 39 * 0.389 - 2.0 <= vmh3.h3_predicted_released_gb(25.77) <= 39 * 0.389
    assert vmh3.h3_predicted_released_gb(34.19) == pytest.approx(50 * 0.389, abs = 0.2)
    assert vmh3.h3_predicted_released_gb(8.6) == 0.0


def test_the_picker_offers_it_on_nvidia_only(host, monkeypatch):
    host(total_gb = 32.0, available_gb = 28.0)
    for name in ("UNSLOTH_H3_DIFFUSERS_WIDE_TIERS", "UNSLOTH_H3_TE_STREAM"):
        monkeypatch.delenv(name, raising = False)
    usual = vmh3.h3_diffusers_fit_tiers()
    (row,) = vmh3.h3_diffusers_fit_tiers(nvidia = True)[len(usual) :]
    gib = 1024**3 / GB
    floor = vmh3.H3_DIFFUSERS_HOST_RAM_STREAMED_SET_GB
    assert (
        floor - vmh3.h3_predicted_released_gb(row["gpu_gb"] * gib)
        <= row["system_ram_gb"] * gib + 0.5
    )
    host(total_gb = 30.1, available_gb = 29.0)  # the load refuses this PC
    assert vmh3.h3_diffusers_fit_tiers(nvidia = True) == usual
    host(total_gb = 32.0, available_gb = 28.0)
    for name in (ENV, residency_mod.H3_DIT_RESIDENT_ENV, residency_mod.H3_RESIDENT_UNPIN_ENV):
        with monkeypatch.context() as m:
            m.setenv(name, "0")
            assert vmh3.h3_diffusers_fit_tiers(nvidia = True) == usual
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    assert vmh3.h3_diffusers_fit_tiers(nvidia = True) == usual


class _Weights:
    """Stands for the weights of the pipeline."""


@pytest.fixture
def no_gc():
    gc.collect()
    gc.disable()
    yield
    gc.enable()


def _loaded(monkeypatch, residency, on_check):
    """A loaded H3 on the card, a weak reference to its weights, and ``clear_gpu_cache`` readings of it."""
    cleared = []

    def clear():
        gc.collect()  # as the real one does first
        cleared.append(weights() is None)

    monkeypatch.setattr(vmh3, "h3_host_ram_shortfall", on_check)
    backend = _on_card(monkeypatch, residency)
    backend._state.pipe.weights = _Weights()
    weights = weakref.ref(backend._state.pipe.weights)
    _FakeModularPipeline.instance = None
    monkeypatch.setattr(v, "clear_gpu_cache", clear)
    return backend, weights, cleared


def test_unload_after_a_refused_clip_frees_the_model(host, fake_runtime, monkeypatch, no_gc):
    _small_host(host)
    backend, weights, cleared = _loaded(
        monkeypatch, _Residency(on_card = 39), vmh3.h3_host_ram_shortfall
    )
    with pytest.raises(RuntimeError, match = "needs about 36 GB") as refused:
        backend.generate(prompt = "a fox", steps = 2, width = 1344, height = 768, num_frames = 345)
    del refused
    backend.unload()
    assert weights() is None and cleared[-1] is True


def test_unload_during_a_clip_stops_it_and_frees_the_model(host, fake_runtime, monkeypatch, no_gc):
    _small_host(host)
    running, errors = threading.Event(), []

    def on_check(*_a, **_k):
        running.set()
        assert backend._active_generate_cancel.wait(30)
        raise RuntimeError(v.VIDEO_CANCELLED_MSG)  # as the next denoise step does

    backend, weights, cleared = _loaded(monkeypatch, _Residency(on_card = 32), on_check)

    def clip():
        try:
            backend.generate(prompt = "a fox", steps = 2, width = 864, height = 480, num_frames = 124)
        except Exception as exc:  # noqa: BLE001
            errors.append(str(exc))

    thread = threading.Thread(target = clip)
    thread.start()
    assert running.wait(30)
    backend.unload()
    thread.join(30)
    assert not thread.is_alive()
    assert errors == [v.VIDEO_CANCELLED_MSG]
    assert weights() is None and cleared[-1] is True


def test_a_load_refused_at_placement_frees_the_model_and_says_why(
    host, card, fake_runtime, monkeypatch, no_gc
):
    host(total_gb = 32.0, available_gb = 27.0)
    card(24576)
    weights, cleared = [], []

    class Pipeline(_FakeModularPipeline):
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            pipe = super().from_pretrained(path, **kwargs)
            _FakeModularPipeline.instance = None
            pipe.weights = _Weights()
            weights.append(weakref.ref(pipe.weights))
            return pipe

    def clear():
        gc.collect()
        cleared.append(weights[-1]() is None if weights else None)

    _cuda_torch()
    diffusers = sys.modules["diffusers"]
    diffusers.ComponentsManager, diffusers.ModularPipeline = _FakeComponentsManager, Pipeline
    monkeypatch.setattr(v, "clear_gpu_cache", clear)
    monkeypatch.setattr(v, "_h3_free_device_bytes", lambda *a, **k: 14 * GB)
    backend = v.VideoBackend()
    backend._loading = v._VideoLoadingState(repo_id = H3.base_repo, base_repo = None)

    def load(*_a, **_k):
        backend._load_h3_modular_pipeline(
            diffusers = diffusers,
            torch = sys.modules["torch"],
            fam = H3,
            target = _target(),
            repo_id = H3.base_repo,
            base = H3.base_repo,
            kind = "pipeline",
            dtype = "bf16",
            device = "cuda",
            hf_token = None,
            memory_mode = None,
            transformer_quant = "none",
            text_encoder_quant = "none",
        )

    # The worker's first step: its failure handling without the download before the load.
    monkeypatch.setattr(v, "_detect_load_family", load)
    backend._run_load(repo_id = H3.base_repo, _load_token = backend._load_token)
    assert "with the 14 GB free on this GPU" in backend._loading.error
    assert weights and weights[-1]() is None and cleared[-1] is True
