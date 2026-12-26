# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Released-floor cases, sized from an RTX 3090 in a 32 GB Linux PC."""

import dataclasses
import gc
import os
import platform
import sys
import threading
import types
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
from utils.paths import path_utils  # noqa: E402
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
    monkeypatch.setattr(path_utils, "_is_wsl", lambda: False)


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


@pytest.mark.parametrize("total_mib", [15849, 16303, 16376])  # RTX 5060 Ti, 5080, 4060 Ti / 4080
def test_a_32_gb_pc_with_a_16_gb_card_may_load(host, card, total_mib):
    host(total_gb = 33.4, available_gb = 29.0)
    card(total_mib)
    _gate()


def test_a_lora_loads_where_the_model_does(host, card):
    host(total_gb = 33.4, available_gb = 29.0)
    card(24576)
    _gate(loras_active = True)


@pytest.mark.parametrize("ram_gb, planned", [(33.4, False), (67.4, True)])
def test_a_lora_on_the_modulation_is_refused_before_the_download(
    host, card, monkeypatch, ram_gb, planned
):
    """It runs on the released bf16 denoiser, which only its file says: the load looks again once it has read it."""
    host(total_gb = ram_gb, available_gb = ram_gb - 4)
    card(24576)
    plans = []

    def plan(self, *_a, **_k):
        plans.append(True)
        raise RuntimeError("planned")

    monkeypatch.setattr(v, "_assert_pick_is_not_speech", lambda *a, **k: None)
    monkeypatch.setattr(v.VideoBackend, "_te_prequant_sources", plan)
    monkeypatch.setattr(v.video_lora, "refuse_other_model", lambda *a, **k: None)
    monkeypatch.setattr(v.video_lora, "resolve", lambda *a, **k: (("one", "one.safetensors", 1.0),))
    monkeypatch.setattr(
        v.video_lora,
        "h3_curve_replaced_target",
        lambda paths: "norm_out.linear" if [*paths] else None,
    )
    backend = v.VideoBackend()
    backend._loading = loading = types.SimpleNamespace(error = None, repo_id = H3.base_repo)
    backend._run_load(
        repo_id = H3.base_repo,
        model_kind = "pipeline",
        loras = [{"id": "one", "weight": 1.0}],
        _load_token = backend._load_token,
    )
    assert bool(plans) is planned
    assert ("planned" if planned else "about 40 GB of system RAM") in str(loading.error)


@pytest.mark.parametrize(
    "ram_gb, target, kwargs, refused",
    [
        (33.4, "norm_out.linear", {}, True),
        (67.4, "norm_out.linear", {}, False),
        (33.4, None, {}, False),
        (33.4, "norm_out.linear", {"allow_device_probe": False}, False),
        (33.4, "norm_out.linear", {"memory_verdict": False}, False),
    ],
)
def test_the_plan_the_page_downloads_first_says_so_too(
    host, card, monkeypatch, tmp_path, ram_gb, target, kwargs, refused
):
    import test_h3_hosted_video_vae as hosted

    monkeypatch.setattr("utils.hf_cache_settings.active_hf_hub_cache", lambda: str(tmp_path))
    hosted._hub(monkeypatch)
    # This case needs the mocked header even when the test runner has HF_HUB_OFFLINE set.
    monkeypatch.setattr("core.inference.hub_reachability.offline_mode", lambda: False)
    host(total_gb = ram_gb, available_gb = ram_gb - 4)
    card(24576)
    monkeypatch.setattr(v, "_assert_pick_is_not_speech", lambda *a, **k: None)
    monkeypatch.setattr(v.video_lora, "refuse_other_model", lambda *a, **k: None)
    monkeypatch.setattr(v.video_lora, "_hub_curve_replaced_target", lambda *a, **k: target)
    plan = v.VideoBackend().download_plan(
        H3.base_repo, model_kind = "pipeline", loras = [{"id": "me/one", "weight": 1.0}], **kwargs
    )
    assert not plan.get("plan_failed")
    assert ("about 40 GB of system RAM" in plan.get("incompatible_reason", "")) is refused


@pytest.mark.parametrize("total_mib, needs", [(24576, 26), (16376, 29)])
def test_ram_that_other_programs_hold_does_not_count(host, card, total_mib, needs):
    host(total_gb = 33.4, available_gb = 22.0)
    card(total_mib)
    with pytest.raises(
        RuntimeError, match = rf"about {needs} GB of free system RAM.*22\.5 GB of 33\.4"
    ):
        _gate()


@pytest.mark.parametrize(
    "total_gb, total_mib, kwargs, system",
    [
        (33.4, 12288, {}, "Linux"),  # 12 GB card: too few blocks stay on it
        (33.4, 16376, {}, "40 GB set"),
        (33.4, 16376, {}, "WSL2"),
        (33.4, 16376, {}, "Windows"),
        (33.4, 16376, {}, "AMD"),
        (25.2, 24576, {}, "Linux"),  # 24 GB of RAM: no such load was measured
        (33.4, 98304, {}, "Linux"),  # placed whole, not block by block
        (33.4, 24576, {"transformer_quant": "none"}, "Linux"),
        (33.4, 24576, {"loras_active": True}, "merged LoRA"),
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
    if system == "40 GB set":
        monkeypatch.setenv(vmh3.H3_HOST_RELEASED_SET_ENV, "0")
    if system == "WSL2":
        monkeypatch.setattr(path_utils, "_is_wsl", lambda: True)
    if system == "merged LoRA":
        monkeypatch.setenv(v.video_lora.SIDE_BRANCH_ENV, "0")
    monkeypatch.setattr(diffusion_memory, "_torch_is_rocm", lambda torch: system == "AMD")
    monkeypatch.setattr(platform, "system", lambda: "Windows" if system == "Windows" else "Linux")
    with pytest.raises(RuntimeError, match = "about 40 GB of system RAM.*GGUF"):
        _gate(**kwargs)


@pytest.mark.parametrize(
    "free_gb, quantised, kwargs, needs",
    [
        (24.8, True, {}, None),  # the RTX 3090's log
        # another program holds part of the card
        (14.0, True, {}, "30 GB of free system RAM with the 14 GB free"),
        (11.0, True, {}, "39 GB of free system RAM with the 11 GB free"),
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


def test_the_loras_own_memory_counts(host, monkeypatch):
    host(total_gb = 32.0, available_gb = 27.0)
    monkeypatch.setattr(diffusion_memory, "cuda_reusable_cache_bytes", lambda *a, **k: 0)
    free = int(24.8 * GB)
    v._h3_refuse_unreleased_load(_target(), True, free, int(0.7 * GB))
    with pytest.raises(RuntimeError, match = "about 29 GB of free system RAM"):
        v._h3_refuse_unreleased_load(_target(), True, free, int(9.7 * GB))


def test_side_branch_bytes(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from test_video_lora_side_branch import D, _community, _net

    net = _net()
    assert v.video_lora.side_branch_bytes(net) == 0 == v.video_lora.side_branch_bytes(None)
    v.video_lora.attach_side_branch_(net, [(_community(tmp_path)[0], 1.0)], family = "minimax-h3")
    assert v.video_lora.side_branch_bytes(net) == 3 * 4 * (D + 48) * torch.bfloat16.itemsize


class _Residency(residency_mod.H3Residency):
    """The real plan and fit over 50 blocks; apply records the moves instead of making them."""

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
    """``generate`` up to its host-RAM check, which raises ``_Admitted`` once the check passes with blocks to move."""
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


@pytest.mark.parametrize("lora_gb, blocks", [(0, 39), (0.7, 37)])
def test_the_default_clip_renders(host, fake_runtime, monkeypatch, lora_gb, blocks):
    _small_host(host)
    monkeypatch.setattr(sys.modules[__name__], "BLOCK", BLOCK + int(lora_gb * GB / 50))
    residency = _Residency(on_card = 32)
    with pytest.raises(_Admitted):
        _render(monkeypatch, residency)
    assert residency.moves == [(32, blocks)]


@pytest.mark.parametrize(
    "size, blocks", [((864, 480, 124), 15), ((960, 544, 124), 14), ((1344, 768, 124), None)]
)
def test_a_16_gb_card_renders_on_a_32_gb_pc(host, fake_runtime, monkeypatch, size, blocks):
    host(total_gb = 33.3, available_gb = 8.0, held_gb = 21.6)
    residency = _Residency(on_card = 7)
    if blocks is None:  # too few blocks stay on the card for this size
        with pytest.raises(RuntimeError, match = "needs about 37 GB available system RAM"):
            _render(monkeypatch, residency, *size, usable_gb = 15.6)
        return
    with pytest.raises(_Admitted):
        _render(monkeypatch, residency, *size, usable_gb = 15.6)
    assert residency.moves == [(7, blocks)]
    monkeypatch.setenv(vmh3.H3_HOST_RELEASED_SET_ENV, "0")
    with pytest.raises(RuntimeError, match = "GB available system RAM"):
        _render(monkeypatch, _Residency(on_card = 7), *size, usable_gb = 15.6)


@pytest.mark.parametrize(
    "total_gb, env, system, size",
    [
        (33.3, {}, "Linux", (864, 480)),
        (67.4, {}, "Linux", (1024, 1024)),
        (33.3, {"UNSLOTH_H3_HOST_RELEASED_SET": "0"}, "Linux", (1024, 1024)),
        (33.3, {ENV: "0"}, "Linux", (1024, 1024)),
        (33.3, {}, "Windows", (1024, 1024)),
    ],
)
def test_a_small_host_loads_with_the_blocks_of_the_default_clip_on_the_card(
    host, monkeypatch, total_gb, env, system, size
):
    """The load gate counts on the default clip's released copies, so the load itself has to release them."""
    host(total_gb = total_gb, available_gb = 28.0)
    monkeypatch.setattr(platform, "system", lambda: system)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    asked = []

    def budget(residency, device, *, width, height, **_kwargs):
        asked.append((width, height))
        return 0

    monkeypatch.setattr(v, "_h3_residency_budget_bytes", budget)
    v._h3_resident_pin_deferral(
        H3,
        types.SimpleNamespace(parameters = list, buffers = list),
        "cuda",
        te_streamed = True,
        te_scheme = "int8",
    )
    assert asked == [size]


@pytest.mark.parametrize("total_gb, deferred", [(33.3, (15, TOP + 15 * BLOCK)), (67.4, None)])
def test_a_small_host_does_not_pin_the_blocks_a_16_gb_card_keeps(
    host, monkeypatch, total_gb, deferred
):
    host(total_gb = total_gb, available_gb = 28.0)
    monkeypatch.setattr(residency_mod, "_on_rocm", lambda: False)
    budget = int(6.8 * GB)  # what the default clip leaves of a 16 GB card
    assert residency_mod.h3_deferred_prefix(TOP, [BLOCK] * 50, budget) == deferred


def test_never_above_the_limit_of_before_and_falls_with_what_the_card_keeps(host):
    released = [n / 10 for n in range(0, 205)]
    before = [40.0 - r for r in released]
    for clip_gb in (0.0, 0.3, 0.9, 5.0):
        _small_host(host)
        now = [vmh3.h3_released_host_ram_gb(r, clip_gb) for r in released]
        assert all(a <= b for a, b in zip(now, before))
        assert now == sorted(now, reverse = True)
        host(total_gb = 67.4, available_gb = 29.0)  # its load pins every block first
        assert [vmh3.h3_released_host_ram_gb(r, clip_gb) for r in released] == before


def test_long_clips_count_their_frames(host):
    _small_host(host)
    assert vmh3.h3_clip_beyond_default_gb(864, 480, 124) == 0.0
    longest = vmh3.h3_clip_beyond_default_gb(1344, 768, 345)
    assert longest == pytest.approx(0.914, abs = 0.01)
    assert vmh3.h3_released_host_ram_gb(4.0, longest) == pytest.approx(31.8, abs = 0.1)
    assert vmh3.h3_released_host_ram_gb(4.0, 50.0) == 36.0
    assert vmh3.h3_released_host_ram_gb(0.0) == 40.0
    assert vmh3.h3_released_host_ram_gb(3.9) == pytest.approx(36.1)
    # 24 and 32 GB cards keep today's price for the default clip
    assert vmh3.h3_released_host_ram_gb(14.0) == 26.0
    assert vmh3.h3_released_host_ram_gb(19.3) == pytest.approx(20.7)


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
    with pytest.raises(RuntimeError, match = "needs about 32 GB available system RAM"):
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
    monkeypatch.setenv("UNSLOTH_H3_DIFFUSERS_12GB_TIER", "0")
    usual = vmh3.h3_diffusers_fit_tiers()
    rows = vmh3.h3_diffusers_fit_tiers(nvidia = True)[len(usual) :]
    gib = 1024**3 / GB
    # what the smallest card of each row reads as in torch: RTX 4090, RTX 5060 Ti 16 GB
    for row, card_gib in zip(rows, (24564 / 1024, 15849 / 1024), strict = True):
        assert row["gpu_gb"] < card_gib
        released = vmh3.h3_predicted_released_gb(card_gib * gib)
        assert vmh3.h3_released_host_ram_gb(released) <= row["system_ram_gb"] * gib + 0.5
    with monkeypatch.context() as m:
        m.setenv(vmh3.H3_HOST_RELEASED_SET_ENV, "0")
        assert vmh3.h3_diffusers_fit_tiers(nvidia = True)[len(usual) :] == rows[:1]
    assert vmh3.h3_diffusers_fit_tiers(nvidia = True, laptop = True)[len(usual) :] == rows[:1]
    host(total_gb = 67.4, available_gb = 29.0)
    assert vmh3.h3_diffusers_fit_tiers(nvidia = True)[len(usual) :] == rows[:1]
    host(total_gb = 33.4, available_gb = 29.0)
    with monkeypatch.context() as m:
        m.setattr(path_utils, "_is_wsl", lambda: True)
        assert vmh3.h3_diffusers_fit_tiers(nvidia = True)[len(usual) :] == rows[:1]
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
    with pytest.raises(RuntimeError, match = "needs about 32 GB") as refused:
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

    # The worker's first step without the download: its failure handling.
    monkeypatch.setattr(v, "_detect_load_family", load)
    backend._run_load(repo_id = H3.base_repo, _load_token = backend._load_token)
    assert "with the 14 GB free on this GPU" in backend._loading.error
    assert weights and weights[-1]() is None and cleared[-1] is True
