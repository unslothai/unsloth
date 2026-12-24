# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3 Diffusers on a host whose RAM is below the generate-time host floor (24 GB card, 32 GB host): the floor
never reads the resolution, so the load must be refused before the ~58 GB pull instead of loading and then refusing
every render. The refusal names the GGUF quant that actually fits."""

import types

import pytest
import torch

import core.inference.video as v
from core.inference import video_minimax_h3 as vmh3
from core.inference.diffusion_device import DiffusionDeviceTarget
from core.inference.video_families import _FAMILIES as VIDEO_FAMILIES

H3 = next(f for f in VIDEO_FAMILIES if f.name == "minimax-h3")
GB = 1_000_000_000
GIB = 1024**3


def _target(device = "cuda"):
    return DiffusionDeviceTarget(
        device = device,
        dtype = torch.bfloat16,
        backend = device,
        vendor = "nvidia",
        supports_model_cpu_offload = True,
        supports_default_torch_compile = True,
        supports_pinned_transfer = True,
    )


@pytest.fixture(autouse = True)
def weights_need_ram(monkeypatch):
    """The advice of a host that cannot read the GGUF from disk, also when these tests run on a Mac."""
    monkeypatch.setattr(vmh3, "_h3_gguf_maps_from_disk", lambda *a: False)


@pytest.fixture
def host(monkeypatch):
    """A host with ``total_gb`` RAM, ``available_gb`` of it available, ``held_gb`` held by this process."""
    from utils import host_memory
    import psutil

    monkeypatch.delenv("UNSLOTH_H3_PRELOAD_HOST_RAM_CHECK", raising = False)
    monkeypatch.setattr(host_memory, "cgroup_memory_budgets", lambda *a, **k: [])
    monkeypatch.setattr(v, "resolve_diffusion_device_target", lambda *a, **k: _target())

    def _set(
        total_gb,
        available_gb,
        held_gb = 0.5,
        swap_gb = 0.0,
    ):
        monkeypatch.setattr(
            psutil,
            "virtual_memory",
            lambda: types.SimpleNamespace(
                total = int(total_gb * GB), available = int(available_gb * GB)
            ),
        )
        monkeypatch.setattr(
            vmh3,
            "_proc_status_kb",
            lambda fields: {"RssAnon": int(held_gb * GB / 1024), "RssShmem": 0},
        )
        monkeypatch.setattr(
            vmh3,
            "h3_native_host_budgets",
            lambda: (int(available_gb * GB), int(swap_gb * GB)),
        )

    return _set


def test_the_floor_is_the_smallest_generate_time_floor_and_resolution_free():
    # The int8 conditioner streamed with the hosted int8 / fp8 denoiser: the measured streamed set.
    assert vmh3.h3_diffusers_min_host_ram_gb() == vmh3.H3_DIFFUSERS_HOST_RAM_STREAMED_SET_GB
    import inspect

    # The generate-time floor takes no width / height / frames, so no render size can lower it.
    params = inspect.signature(vmh3.estimate_h3_diffusers_host_ram_gb).parameters
    assert not {"width", "height", "frames", "num_frames"} & set(params)


def test_a_32gb_host_is_refused_before_any_download(host, monkeypatch):
    # The Vast RTX 3090 / 3070 hosts: ~33.6 GB of RAM, 28 GB available at render time.
    host(total_gb = 33.6, available_gb = 30.4)
    pulls, threads = [], []
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: pulls.append(a))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: pulls.append(a))
    # The load worker's first step is the pull: it must never be started.
    monkeypatch.setattr(v.VideoBackend, "_run_load", lambda self, *a, **k: threads.append(a))
    monkeypatch.setattr(v.VideoBackend, "validate_load_request", lambda self, *a, **k: H3)
    monkeypatch.setattr(v, "refuse_without_guardrail_access", lambda *a, **k: None)
    monkeypatch.setattr(v, "auto_cuda_ordinal_for_load", lambda *a, **k: None)
    monkeypatch.setattr(v, "effective_te_quant", lambda *a, **k: None, raising = False)
    from core.inference.diffusion_nvfp4_route import ROUTE_UNCHANGED

    with pytest.raises(RuntimeError) as err:
        v.VideoBackend().begin_load(
            "MiniMaxAI/MiniMax-H3", model_kind = "pipeline", nvfp4_route = ROUTE_UNCHANGED
        )
    assert "about 40 GB of system RAM to render at any resolution" in str(err.value)
    assert "33.6 GB in total" in str(err.value)
    assert not pulls and not threads


def test_the_route_precision_gate_refuses_the_32gb_host(host):
    host(total_gb = 33.6, available_gb = 30.4)
    for kind in ("pipeline", "single_file"):
        with pytest.raises(RuntimeError, match = "not downloaded or loaded"):
            v.assert_video_precision_available(H3, model_kind = kind)


def test_a_64gb_host_loads_as_before(host):
    host(total_gb = 67.2, available_gb = 60.0)
    assert vmh3.h3_diffusers_preload_host_shortfall() is None
    v.assert_video_precision_available(H3, model_kind = "pipeline")


@pytest.mark.parametrize(
    "total_gb, available_gb, held_gb",
    [
        (39.6, 36.0, 0.5),  # just above the floor less the generate-time 0.5 GB tolerance
        (39.6, 20.0, 0.5),  # little available now: another process may be evicted before the load
        (
            33.6,
            30.0,
            10.0,
        ),  # whole RAM short but the capacity reading (held memory added back) passes
    ],
)
def test_a_host_just_above_the_threshold_loads(host, total_gb, available_gb, held_gb):
    host(total_gb = total_gb, available_gb = available_gb, held_gb = held_gb)
    assert vmh3.h3_diffusers_preload_host_shortfall() is None
    v.assert_video_precision_available(H3, model_kind = "pipeline")


def test_a_host_just_below_the_threshold_is_refused(host):
    host(total_gb = 39.4, available_gb = 36.0)
    assert vmh3.h3_diffusers_preload_host_shortfall() is not None


def test_kill_switch_restores_the_load(host, monkeypatch):
    host(total_gb = 33.6, available_gb = 30.4)
    monkeypatch.setenv(vmh3.H3_PRELOAD_HOST_RAM_ENV, "0")
    assert vmh3.h3_diffusers_preload_host_shortfall() is None
    v.assert_video_precision_available(H3, model_kind = "pipeline")


@pytest.mark.parametrize("kind", ["gguf"])
def test_gguf_and_cpu_targets_are_untouched(host, monkeypatch, kind):
    host(total_gb = 33.6, available_gb = 30.4)
    # The GGUF build runs sd.cpp, which has its own host fit.
    assert v._h3_preload_host_shortfall(_target()) is not None
    monkeypatch.setattr(v, "h3_fp16_host_shortfall", lambda *a, **k: None)
    monkeypatch.setattr(v, "refuse_video_cpu_host_ram", lambda *a, **k: None)
    v.assert_video_precision_available(H3, model_kind = kind)
    # The generate-time check skips a CPU render, so the load must too.
    assert v._h3_preload_host_shortfall(_target("cpu")) is None


def test_the_generate_time_check_still_fires_for_other_shortfalls(host):
    # A 128 GB host passes the load gate; a large engaged set (bf16 conditioner resident) is still refused at render.
    host(total_gb = 134.0, available_gb = 40.0, held_gb = 20.0)
    assert vmh3.h3_diffusers_preload_host_shortfall() is None
    message = vmh3.h3_host_ram_shortfall(
        20.0, text_encoder_gb = 66.7, transformer_gb = 20.3, transformer_streamed = False
    )
    assert message is not None and "available system RAM at this VRAM tier" in message


def test_message_names_q2_as_a_manual_pick_when_the_default_gguf_does_not_fit(host):
    host(total_gb = 33.6, available_gb = 30.4)
    message = vmh3.h3_diffusers_preload_host_shortfall()
    assert (
        "UD-Q3_K_XL" in message and "34.3 GiB" in message and "does not fit here either" in message
    )
    assert "Q2_K" in message and "26.9 GiB" in message
    assert "Auto never picks it" in message and "choose Q2_K" in message
    assert "Load the GGUF artifact instead" not in message


def test_generate_time_message_tells_the_same_truth(host):
    # A 48 GB host with 30 GB usable while the load is held (16 available + 14 held): the render is refused, and
    # the GGUF default (34.3 GiB) does not fit that room either while Q2_K (26.9 GiB) does.
    host(total_gb = 48.0, available_gb = 16.0, held_gb = 14.0)
    message = vmh3.h3_host_ram_shortfall(
        23.0, text_encoder_gb = 27.2, transformer_gb = 20.3, text_encoder_streamed = True
    )
    assert "40 GB" in message and "choose Q2_K" in message
    assert "Load the GGUF artifact instead" not in message


@pytest.mark.parametrize(
    "room_gib, expect",
    [
        (40, "Load the GGUF artifact instead."),
        (34.4, "Load the GGUF artifact instead."),
        (34.2, "choose Q2_K"),
        (27.0, "choose Q2_K"),
        (26.8, "does not fit either"),
    ],
)
def test_gguf_advice_follows_the_published_pair_sizes(room_gib, expect):
    assert expect in vmh3.h3_gguf_host_advice(int(room_gib * GIB))


def test_unreadable_host_refuses_nothing(host, monkeypatch):
    host(total_gb = 33.6, available_gb = 30.4)
    import psutil

    def boom():
        raise OSError("no reading")

    monkeypatch.setattr(psutil, "virtual_memory", boom)
    assert vmh3.h3_diffusers_preload_host_shortfall() is None
