# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
from core.inference import diffusion_memory, rocm_bf16  # noqa: E402
from core.inference import video_minimax_h3 as vmh3  # noqa: E402
from core.inference import video_minimax_h3_residency as residency_mod  # noqa: E402
from core.inference import video_minimax_h3_te as te_mod  # noqa: E402
from core.inference.diffusion_memory import DeviceMemory  # noqa: E402
from test_h3_video_carve_out_host_ram import _Admitted, _cuda_torch  # noqa: E402
from test_h3_video_preload_host_ram import GB, H3, _target, host  # noqa: E402,F401
from utils.paths import path_utils  # noqa: E402
from test_video_backend import (  # noqa: E402,F401
    _FakeComponentsManager,
    _FakeModularPipe,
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


@pytest.mark.parametrize(
    "others_gib, free_gb, loads",
    [(0, 27.1, True), (1.5, 27.1, True), (13, 27.1, False), (13, 29.0, True)],
)
def test_memory_another_program_keeps_on_the_card_counts_before_the_chat_model_is_unloaded(
    host, card, monkeypatch, others_gib, free_gb, loads
):
    """RTX 3090: with 13 GiB held by another program the placement check finds 11 GiB and asks for 29 GB of RAM."""
    host(total_gb = 33.4, available_gb = free_gb, held_gb = 0.0)
    card(24564)
    monkeypatch.setattr(
        diffusion_memory, "staying_programs_mib", lambda: int(others_gib * 1024), raising = False
    )
    if loads:
        _gate()
        return
    with pytest.raises(RuntimeError, match = "about 29 GB of free system RAM"):
        _gate()


def test_a_64_gb_pc_beside_another_program_may_still_load(host, card, monkeypatch):
    """The load itself does not refuse a PC with this much RAM."""
    host(total_gb = 64.0, available_gb = 27.1, held_gb = 0.0)
    card(24564)
    monkeypatch.setattr(diffusion_memory, "staying_programs_mib", lambda: 13 * 1024)
    _gate()


@pytest.mark.parametrize("free_gb, loads", [(28.0, False), (28.6, True)])
def test_a_16_gb_card_beside_another_program_is_not_asked_for_more_than_the_load_asks(
    host, card, monkeypatch, free_gb, loads
):
    host(total_gb = 33.4, available_gb = free_gb, held_gb = 0.0)
    card(16303)
    monkeypatch.setattr(diffusion_memory, "staying_programs_mib", lambda: 3000)
    if loads:
        _gate()
        return
    with pytest.raises(RuntimeError, match = "about 29 GB of free system RAM"):
        _gate()


@pytest.mark.parametrize("total_mib", [15849, 16303, 16376])  # RTX 5060 Ti, 5080, 4060 Ti / 4080
def test_a_32_gb_pc_with_a_16_gb_card_may_load(host, card, total_mib):
    host(total_gb = 33.4, available_gb = 29.0)
    card(total_mib)
    _gate()


@pytest.mark.parametrize("total_mib", [8188, 10240, 12282])  # RTX 3070 / 4060, 3080, 3060 / 4070
@pytest.mark.parametrize("free_gb", [31.0, 28.5])
def test_a_32_gb_pc_with_an_8_to_12_gb_card_may_load(host, card, total_mib, free_gb):
    host(total_gb = 32.1, available_gb = free_gb)
    card(total_mib)
    _gate()


def _radeon(
    monkeypatch,
    arch,
    total_mib = 16304,
):
    import torch

    props = types.SimpleNamespace(total_memory = total_mib << 20)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0, raising = False)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda ordinal: props, raising = False)
    monkeypatch.setattr(diffusion_memory, "_torch_is_rocm", lambda torch: True)
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda torch, ordinal: arch)


@pytest.mark.parametrize("arch", ["gfx1200", "gfx1201"])
def test_a_32_gb_pc_with_an_rx_9000_card_may_load(host, card, monkeypatch, arch):
    host(total_gb = 32.9, available_gb = 29.0)
    card(16304)
    _radeon(monkeypatch, arch)
    _gate()
    # the load streams every block first, so what the card keeps later does not change what it needs
    host(total_gb = 32.9, available_gb = 28.6)
    _gate()
    host(total_gb = 32.9, available_gb = 29.0)
    with monkeypatch.context() as m:
        m.setattr(path_utils, "_is_wsl", lambda: True)
        with pytest.raises(RuntimeError, match = "about 40 GB of system RAM"):
            _gate()
    host(total_gb = 32.9, available_gb = 24.0, held_gb = 0.0)
    with pytest.raises(RuntimeError, match = "GB of free system RAM"):
        _gate()


@pytest.mark.parametrize(
    "arch, total_mib",
    [
        ("gfx1100", 16368),
        ("gfx1151", 98304),
        ("gfx1030", 16368),
        ("", 16304),
        ("gfx1201", 32624),
        ("gfx1200", 8176),
    ],
)
def test_other_radeons_keep_the_whole_floor(host, card, monkeypatch, arch, total_mib):
    host(total_gb = 32.9, available_gb = 29.0)
    card(total_mib)
    _radeon(monkeypatch, arch, total_mib)
    with pytest.raises(RuntimeError, match = "about 40 GB of system RAM"):
        _gate()


def test_the_radeon_of_the_load_is_asked(host, monkeypatch):
    archs = {None: "gfx1100", 0: "gfx1100", 1: "gfx1200"}
    _radeon(monkeypatch, "")
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda torch, ordinal: archs[ordinal])
    assert v._h3_released_floor_applies("cuda:1")
    assert not v._h3_released_floor_applies("cuda:0")
    assert not v._h3_released_floor_applies("cuda")


@pytest.mark.parametrize("total_mib", [8188, 12282, 14336, 15849])
def test_too_little_free_ram_is_refused_with_the_real_need(host, card, total_mib):
    host(total_gb = 32.1, available_gb = 26.0, held_gb = 0.0)
    card(total_mib)
    with pytest.raises(
        RuntimeError, match = "about 29 GB of free system RAM.* 26 GB of 32 GB is free.* GGUF"
    ):
        _gate()


@pytest.mark.parametrize("free_gb, outgoing_gb", [(28.45, 0), (20.0, 8.9)])
def test_a_refusal_never_reads_as_if_enough_were_free(
    host, card, monkeypatch, free_gb, outgoing_gb
):
    from core.inference import gpu_arbiter, gpu_residency

    host(total_gb = 32.1, available_gb = free_gb, held_gb = 0.0)
    card(12282)
    monkeypatch.setattr(gpu_residency, "outgoing_server_host_bytes", lambda: int(outgoing_gb * GB))
    monkeypatch.setattr(gpu_arbiter, "residents", lambda: {"chat": 1} if outgoing_gb else {})
    with pytest.raises(RuntimeError, match = "about 29 GB of free system RAM.* 28 GB of 32 GB"):
        _gate()


@pytest.mark.parametrize("need_gb, free_gb", [(29.4, 29.3), (29.0, 28.49), (28.5, 27.99)])
def test_the_need_is_always_above_what_is_free(need_gb, free_gb):
    need, free = vmh3.h3_whole_gb(need_gb, free_gb)
    assert free <= free_gb and free < need <= need_gb + 1


def test_a_lora_loads_where_the_model_does(host, card):
    host(total_gb = 33.4, available_gb = 29.0)
    card(24576)
    _gate(loras_active = True)


@pytest.mark.parametrize("ram_gb, planned", [(33.4, False), (67.4, True)])
def test_a_lora_on_the_modulation_is_refused_before_the_download(
    host, card, monkeypatch, ram_gb, planned
):
    """Only the file says the denoiser is bf16, so the load checks again after reading it."""
    host(total_gb = ram_gb, available_gb = ram_gb - 4)
    card(24576)
    plans = []

    def plan(self, *_a, **_k):
        plans.append(True)
        raise RuntimeError("planned")

    monkeypatch.setattr(v, "_assert_pick_is_not_speech", lambda *a, **k: None)
    monkeypatch.setattr(v.VideoBackend, "_te_prequant_sources", plan)
    monkeypatch.setattr(v.video_lora, "refuse_unusable_loras", lambda *a, **k: None)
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
    # The mocked header is needed even if the runner sets HF_HUB_OFFLINE.
    monkeypatch.setattr("core.inference.hub_reachability.offline_mode", lambda: False)
    monkeypatch.setattr(v.hub_reachability, "stop_if_silent", lambda: None)
    host(total_gb = ram_gb, available_gb = ram_gb - 4)
    card(24576)
    monkeypatch.setattr(v, "_assert_pick_is_not_speech", lambda *a, **k: None)
    monkeypatch.setattr(v.video_lora, "refuse_unusable_loras", lambda *a, **k: None)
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
        RuntimeError, match = rf"about {needs} GB of free system RAM.* 22 GB of 33 GB is free"
    ):
        _gate()


@pytest.mark.parametrize(
    "total_gb, total_mib, kwargs, system",
    [
        (33.4, 6144, {}, "Linux"),  # 6 GB card: no clip fits on it
        (25.2, 12288, {}, "Linux"),
        (33.4, 12288, {"transformer_quant": "none"}, "Linux"),
        (33.4, 12288, {"speed_mode": "off"}, "Linux"),
        (33.4, 12288, {}, "copied file"),
        (33.4, 12288, {}, "40 GB set"),
        (33.4, 12288, {}, "WSL2"),
        (33.4, 12288, {}, "Windows"),
        (33.4, 12288, {}, "AMD"),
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
    if system == "copied file":
        monkeypatch.setenv("UNSLOTH_DIFFUSION_PREQUANT_MMAP", "0")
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
        (24.8, True, {}, None),  # RTX 3090 log
        (14.0, True, {}, "30 GB of free system RAM with the 14 GB free"),
        (
            11.0,
            True,
            {},
            "29 GB of free system RAM with the 11 GB free on this GPU; 27 GB of 32 GB.* GGUF",
        ),
        (8.0, True, {"available_gb": 28.6}, None),
        (5.0, True, {"available_gb": 28.6}, "40 GB of free system RAM with the 5 GB free"),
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
    with pytest.raises(RuntimeError, match = "about 31 GB of free system RAM"):
        v._h3_refuse_unreleased_load(_target(), True, 8 * GB, 2 * GB)


def test_side_branch_bytes(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from test_video_lora_side_branch import D, _community, _net

    net = _net()
    assert v.video_lora.side_branch_bytes(net) == 0 == v.video_lora.side_branch_bytes(None)
    v.video_lora.attach_side_branch_(net, [(_community(tmp_path)[0], 1.0)], family = "minimax-h3")
    assert v.video_lora.side_branch_bytes(net) == 3 * 4 * (D + 48) * torch.bfloat16.itemsize


class _Residency(residency_mod.H3Residency):
    """apply records the moves instead of making them."""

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
    """Raises _Admitted once the host-RAM check passes with blocks to move."""
    check = vmh3.h3_host_ram_shortfall

    def checked(*args, **kwargs):
        message = check(*args, **kwargs)
        # Without ``fits`` it only asks which smaller clip a refusal can name.
        if message is None and residency.moves and kwargs.get("fits"):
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


def _render_streamed(
    monkeypatch,
    usable_gb,
    size = (864, 480, 124),
    **attrs,
):
    """A clip of a load whose blocks all streamed at first; ``_Admitted`` after every memory check."""
    residency = _Residency(on_card = 0)
    vars(residency).update({"budgeted_pins": True, **attrs})
    backend = _on_card(monkeypatch, residency, usable_gb)
    monkeypatch.setattr(v, "_h3_sink_decode_vae_gb", lambda *a, **k: 4.61)

    def started(*_a, **_k):
        raise _Admitted

    monkeypatch.setattr(v, "_skip_pipe", started)
    width, height, frames = size
    backend.generate(prompt = "a fox", steps = 2, width = width, height = height, num_frames = frames)


@pytest.mark.parametrize("usable_gb", [8.8, 12.4])
@pytest.mark.parametrize("ram", [(32.1, 5.7, 24.6), (32.1, 3.0, 24.6), (67.2, 15.1, 24.6)])
def test_an_8_to_12_gb_card_renders_what_it_loaded(host, fake_runtime, monkeypatch, usable_gb, ram):
    host(total_gb = ram[0], available_gb = ram[1], held_gb = ram[2])
    with pytest.raises(_Admitted):
        _render_streamed(monkeypatch, usable_gb)


def _load_on_cuda(backend, transformer_quant):
    backend._load_h3_modular_pipeline(
        diffusers = sys.modules["diffusers"],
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
        transformer_quant = transformer_quant,
        text_encoder_quant = "none",
    )


@pytest.mark.parametrize("deferred", [False, True])
def test_the_load_says_which_blocks_the_pins_decided(
    host, card, fake_runtime, monkeypatch, deferred
):
    """``budgeted_pins`` is set where every block streamed, not where some never got a copy."""
    from core.inference import diffusion_prequant as prequant

    host(total_gb = 67.0, available_gb = 60.0)
    card(12282)
    seen = []

    class Residency(_Residency):
        def __init__(self, *_a, **_k):
            super().__init__(on_card = 0)
            self.blocks = [types.SimpleNamespace(low_cpu_mem_usage = True)] * 50

        def fit(self, *_a, **_k):
            seen.append(self.budgeted_pins)
            raise v.VideoLoadStopped("far enough")

    _cuda_torch()
    diffusers = sys.modules["diffusers"]
    diffusers.ComponentsManager = _FakeComponentsManager
    diffusers.ModularPipeline = _FakeModularPipeline
    diffusers.MiniMaxH3Transformer3DModel = object
    monkeypatch.setattr(
        _FakeModularPipe,
        "update_components",
        lambda self, **parts: vars(self).update(parts),
        raising = False,
    )
    for module, name, value in (
        (prequant, "resolve_prequant_source", types.SimpleNamespace(location = "here")),
        (prequant, "load_prequantized_transformer", types.SimpleNamespace()),
        (prequant, "stream_prequantized_module", "stream_lazy"),
        (v, "video_family_prequant_available", True),
        (v, "_h3_free_device_bytes", 12 * GB),
        (v, "_h3_dense_denoiser_resident_bytes", (20 * GB, 36 * GB)),
        (v, "_h3_resident_pin_deferral", 3 * GB if deferred else None),
        (v, "_h3_residency_budget_bytes", 3 * GB),
        (residency_mod, "pin_streamed_top_level_group", True),
        (residency_mod, "defer_resident_block_pins", True),
        (residency_mod, "streamed_rest_pins_up_front", False),
        (residency_mod, "defer_streamed_block_pins", types.SimpleNamespace(join = lambda: None)),
        (residency_mod, "install_h3_stream_prefetch", 50),
    ):
        monkeypatch.setattr(module, name, lambda *_a, _value = value, **_k: _value)
    monkeypatch.setattr(residency_mod, "H3Residency", Residency)
    with pytest.raises(v.VideoLoadStopped):
        _load_on_cuda(v.VideoBackend(), transformer_quant = "int8")
    assert seen == [not deferred]


@pytest.mark.parametrize(
    "case, needs",
    [
        ("another program took RAM", 28),
        ("more frames", 29),
        ("larger PC", "(39|40)"),
        ("blocks never copied to RAM", 40),
        ("switch", "(39|40)"),
        ("AMD", 40),
    ],
)
def test_a_clip_without_the_ram_is_refused(host, fake_runtime, monkeypatch, case, needs):
    ram = {
        "another program took RAM": (32.1, 1.6),
        "more frames": (32.1, 3.2),
        "larger PC": (67.2, 13.0),
    }
    total, free = ram.get(case, (32.1, 4.0))
    host(total_gb = total, available_gb = free, held_gb = 24.6)
    if case == "switch":
        monkeypatch.setenv(vmh3.H3_HOST_RELEASED_SET_ENV, "0")
    monkeypatch.setattr(diffusion_memory, "_torch_is_rocm", lambda torch: case == "AMD")
    size = (864, 480, 345) if case == "more frames" else (864, 480, 124)
    attrs = {"budgeted_pins": case != "blocks never copied to RAM"}
    with pytest.raises(RuntimeError, match = f"needs about {needs} GB available system RAM"):
        _render_streamed(monkeypatch, 12.4 if case == "more frames" else 8.8, size, **attrs)


@pytest.mark.parametrize(
    "total_gb, deferred, switch, spare",
    [(32.1, 0, "", True), (32.1, 17, "", False), (67.2, 0, "", False), (32.1, 0, "0", False)],
)
def test_the_pins_of_a_small_pc_stop_earlier(host, monkeypatch, total_gb, deferred, switch, spare):
    """Blocks admitted by the real budget rule while each one takes its bytes from the free RAM."""
    host(total_gb = total_gb, available_gb = 30.0)
    monkeypatch.setenv(vmh3.H3_HOST_RELEASED_SET_ENV, switch)
    total_mib, free = int(total_gb * GB) >> 20, [int(20.4 * GB)]
    monkeypatch.setattr(diffusion_memory, "_host_ram_capacity_mib", lambda: total_mib)
    monkeypatch.setattr(diffusion_memory, "_available_system_memory_mib", lambda: free[0] >> 20)
    monkeypatch.setattr(diffusion_memory, "_cgroup_memory_limit_mib", lambda: None)
    monkeypatch.setattr(diffusion_memory, "_is_wsl2_nvidia", lambda: False)
    monkeypatch.setattr(diffusion_memory, "_windows_commit_headroom_mib", lambda: 1 << 20)
    monkeypatch.setattr(diffusion_memory, "_pinned_memory_capped", lambda: False)
    monkeypatch.setattr("core.inference.host_pinning.host_pinning_allowed", lambda device: True)
    monkeypatch.delenv(diffusion_memory.GROUP_OFFLOAD_PIN_ENV, raising = False)
    groups = [object()] * 50
    extra = residency_mod._block_pin_spare_bytes(groups, groups[deferred:])
    assert bool(extra) is spare
    while te_mod.h3_te_pin_allowed(BLOCK, "cuda", extra):
        free[0] -= BLOCK
    usual = (diffusion_memory._pin_reserve_mib(total_mib) << 20) + te_mod._PIN_ARENA_BYTES
    assert extra - BLOCK <= free[0] - usual <= extra + (1 << 20)
    if spare:
        assert free[0] / 2**30 > 7.2  # GiB: the clip's 2.1 to 3.4, twice over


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
        pins = [vmh3.h3_released_host_ram_gb(r, clip_gb, budgeted_pins = True) for r in released]
        assert all(a <= b for a, b in zip(pins, now))
        for r in (
            released
        ):  # a load that keeps blocks on the card from the start asks for what its clips do
            load = vmh3.h3_released_host_ram_gb(r, budgeted_pins = True)
            assert load == (29.0 if r < 4 else vmh3.h3_released_host_ram_gb(r, 0.0))
        host(total_gb = 67.4, available_gb = 29.0)  # its load pins every block first
        for pins in (False, True):
            need = [vmh3.h3_released_host_ram_gb(r, clip_gb, budgeted_pins = pins) for r in released]
            assert need == before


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
    if case == "AMD":
        _radeon(monkeypatch, "gfx1100")
    monkeypatch.setattr(
        vmh3.platform, "system", lambda: "Windows" if case == "Windows" else "Linux"
    )
    with pytest.raises(RuntimeError, match = "needs about 40 GB available system RAM"):
        _render(monkeypatch, _Residency(on_card = 32, releases = case != "kept copies"))


def test_the_prediction_never_promises_more_than_the_render_gives_back():
    # RTX 3090 log: 39 of 50 blocks for the default clip
    assert 39 * 0.389 - 2.0 <= vmh3.h3_predicted_released_gb(25.77) <= 39 * 0.389
    assert vmh3.h3_predicted_released_gb(34.19) == pytest.approx(50 * 0.389, abs = 0.2)
    assert vmh3.h3_predicted_released_gb(8.6) == 0.0


def test_the_picker_offers_it_on_nvidia_only(host, monkeypatch):
    host(total_gb = 32.0, available_gb = 28.0)
    for name in (
        "UNSLOTH_H3_DIFFUSERS_WIDE_TIERS",
        "UNSLOTH_H3_TE_STREAM",
        "UNSLOTH_H3_SINK_DECODE_FLOOR",
        vmh3.H3_12GB_TIER_ENV,
    ):
        monkeypatch.delenv(name, raising = False)
    usual = vmh3.h3_diffusers_fit_tiers()
    before = vmh3.h3_diffusers_fit_tiers(nvidia = True, laptop = True)
    usual_nvidia = [*usual, {**usual[0], "gpu_gb": 7.5}]
    rows = vmh3.h3_diffusers_fit_tiers(nvidia = True)[len(usual_nvidia) :]
    assert before == [*usual, rows[0]]
    gib = 1024**3 / GB
    # every card of a row loads with the row's RAM: RTX 4090 to 5090, RTX 4060 to 5080
    small = [*range(8188, 14600, 256), *range(15849, 16400, 64)]
    for row, cards in zip(rows, (range(24564, 32700, 256), small), strict = True):
        for mib in cards:
            assert row["gpu_gb"] < mib / 1024
            released = vmh3.h3_predicted_released_gb(mib / 1024 * gib)
            need = vmh3.h3_released_host_ram_gb(released, budgeted_pins = True)
            assert need <= row["system_ram_gb"] * gib + 0.5
    with monkeypatch.context() as m:
        m.setenv(vmh3.H3_HOST_RELEASED_SET_ENV, "0")
        assert vmh3.h3_diffusers_fit_tiers(nvidia = True) == [*usual_nvidia, rows[0]]
    host(total_gb = 67.4, available_gb = 29.0)
    assert vmh3.h3_diffusers_fit_tiers(nvidia = True) == [*usual_nvidia, *rows]
    host(total_gb = 33.4, available_gb = 29.0)
    for name in (vmh3.H3_12GB_TIER_ENV, "UNSLOTH_DIFFUSION_PREQUANT_MMAP"):
        with monkeypatch.context() as m:
            m.setenv(name, "0")  # only the 16 GB cards' row
            assert vmh3.h3_diffusers_fit_tiers(nvidia = True)[-1] == {**rows[1], "gpu_gb": 15.4}
    with monkeypatch.context() as m:
        m.setattr(path_utils, "_is_wsl", lambda: True)
        assert vmh3.h3_diffusers_fit_tiers(nvidia = True) == [*usual, rows[0]]
    host(total_gb = 30.1, available_gb = 29.0)  # the load refuses this PC
    assert vmh3.h3_diffusers_fit_tiers(nvidia = True) == usual_nvidia
    host(total_gb = 32.0, available_gb = 28.0)
    for name in (ENV, residency_mod.H3_DIT_RESIDENT_ENV, residency_mod.H3_RESIDENT_UNPIN_ENV):
        with monkeypatch.context() as m:
            m.setenv(name, "0")
            assert vmh3.h3_diffusers_fit_tiers(nvidia = True) == usual_nvidia
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    assert vmh3.h3_diffusers_fit_tiers(nvidia = True) == usual


class _Weights:
    """The pipeline's weights."""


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
        _load_on_cuda(backend, transformer_quant = "none")

    monkeypatch.setattr(v, "_detect_load_family", load)
    backend._run_load(repo_id = H3.base_repo, _load_token = backend._load_token)
    assert "with the 14 GB free on this GPU" in backend._loading.error
    assert weights and weights[-1]() is None and cleared[-1] is True
