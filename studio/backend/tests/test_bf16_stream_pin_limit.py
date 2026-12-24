# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""With the text encoders on the card, every streamed bf16 weight was page-locked, whatever RAM was free."""

from __future__ import annotations

import inspect
import sys
import types

import pytest

torch = pytest.importorskip("torch")
hooks = pytest.importorskip("diffusers.hooks")

from core.inference import diffusion_memory as dm

# (family, MiB of bf16 denoiser its plan streams, video)
FAMILIES = [
    ("z-image", 11_730, False),
    ("flux.1", 22_698, False),
    ("krea-2", 25_082, False),
    ("qwen-image", 39_005, False),
    ("wan2.1-t2v-14b", 27_275, True),
    ("ltx-2", 36_049, True),
]


class _NoMove(torch.nn.Linear):
    def to(self, *args, **kwargs):  # no card here to place it on
        return self


@pytest.fixture
def host(monkeypatch):
    state = {"available": 13_000, "total": 15_900, "platform": "linux", "capped": False}
    for name in (
        dm.GROUP_OFFLOAD_PIN_ENV,
        dm.LATE_DENOISER_PIN_ENV,
        dm.PARTIAL_ENCODER_PIN_ENV,
        dm.BACKGROUND_PIN_ENV,
    ):
        monkeypatch.delenv(name, raising = False)
    for name, value in {
        "_fast_pin_supported": lambda device = None: (
            state["platform"] == "linux" and not state["capped"]
        ),
        "_pinned_memory_capped": lambda: state["capped"],
        "_is_wsl2_nvidia": lambda: False,
        "host_pinning_allowed": lambda *a, **k: True,
        "_cgroup_memory_limit_mib": lambda: None,
        "_host_ram_capacity_mib": lambda: state["total"],
        "_available_system_memory_mib": lambda: state["available"],
        "_windows_commit_headroom_mib": lambda: state["available"] + 6_000,
        "trim_host_heap_after_load": lambda *_a: None,
        "_pin_top_level_group": lambda *a, **k: True,
        "install_group_prefetch": lambda *a, **k: 0,
        "install_group_pin_wait": lambda: True,
        "_video_exact_pins": lambda *a, **k: False,
    }.items():
        monkeypatch.setattr(dm, name, value)
    return state


def _locked_mib(
    monkeypatch,
    host,
    size_mib,
    *,
    video = False,
    torchao = False,
    streams = True,
):
    """MiB of host RAM the placement page-locks for a ``size_mib`` denoiser beside a resident text encoder."""
    locked = []

    def apply(module, **kwargs):
        assert kwargs["use_stream"] is streams
        # diffusers pins every parameter it streams unless told not to
        if kwargs["use_stream"] and not kwargs.get("low_cpu_mem_usage", False):
            locked.append(size_mib)

    def defer(
        pipe,
        module,
        device,
        logger,
        *,
        byte_cap = None,
        **_kwargs,
    ):
        cap = byte_cap() if callable(byte_cap) else byte_cap
        locked.append(size_mib if cap is None else min(size_mib, cap >> 20))
        return True

    apply.__signature__ = inspect.signature(hooks.apply_group_offloading)
    monkeypatch.setattr(hooks, "apply_group_offloading", apply)
    monkeypatch.setattr(
        dm, "_apply_group_offloading_packed", lambda apply, module, kw, _logger: apply(module, **kw)
    )
    monkeypatch.setattr(dm, "_defer_pinning", defer)
    monkeypatch.setattr(dm, "_module_pin_mib", lambda _m: size_mib)
    monkeypatch.setattr(dm, "_deferred_pin_mib", lambda _m: size_mib)
    if torchao:
        monkeypatch.setattr(dm, "_torchao_weight_classes", lambda _m: {"Int8Tensor"})
        monkeypatch.setattr(dm, "_freeze_torchao_weights", lambda _m: None)
    pipe = types.SimpleNamespace(
        transformer = torch.nn.Sequential(torch.nn.Linear(4, 4)), text_encoder = _NoMove(4, 4)
    )
    pipe.components = {"transformer": pipe.transformer, "text_encoder": pipe.text_encoder}
    if video:
        dm.request_background_pins(pipe)
    with monkeypatch.context() as patch:
        patch.setattr(dm.sys, "platform", host["platform"])
        assert dm._apply_group_offload(pipe, "cuda", None, stream_text_encoders = False)
    return sum(locked)


@pytest.mark.parametrize("platform", ["linux", "win32"])
@pytest.mark.parametrize("available, total", [(13_000, 15_900), (27_000, 31_900)])
@pytest.mark.parametrize("name, size, video", FAMILIES)
def test_a_pc_short_of_ram_locks_no_more_than_the_limit(
    host, monkeypatch, name, size, video, available, total, platform
):
    host.update(available = available, total = total, platform = platform)
    limit = dm._pin_budget_mib()
    locked = _locked_mib(monkeypatch, host, size, video = video)
    if size <= limit:
        assert locked == size
    elif platform == "linux":
        assert locked == limit  # the blocks that fit still pin, once the load is done
    else:
        assert locked == 0


@pytest.mark.parametrize("name, size, video", FAMILIES)
def test_a_pc_with_room_locks_every_streamed_weight_as_before(host, monkeypatch, name, size, video):
    host.update(available = 58_000, total = 64_000)
    assert _locked_mib(monkeypatch, host, size, video = video) == size


def test_wsl2_streams_from_pageable_ram(host, monkeypatch):
    host.update(capped = True)
    assert _locked_mib(monkeypatch, host, 22_698) == 0


def test_forced_pinning_and_int8_weights_keep_their_rule(host, monkeypatch):
    # the planner already checked the host RAM of an int8 denoiser, which streams ~35x slower unpinned
    assert _locked_mib(monkeypatch, host, 13_794, torchao = True) == 13_794
    monkeypatch.setenv(dm.GROUP_OFFLOAD_PIN_ENV, "1")
    assert _locked_mib(monkeypatch, host, 22_698) == 22_698


def test_a_shared_memory_gpu_has_nothing_to_lock(host, monkeypatch):
    monkeypatch.setattr(dm, "host_pinning_allowed", lambda *a, **k: False)
    assert _locked_mib(monkeypatch, host, 22_698, streams = False) == 0


@pytest.mark.parametrize("size, whole", [(6_300, True), (12_000, False)])
def test_a_streamed_controlnet_follows_the_same_limit(host, monkeypatch, size, whole):
    from core.inference import diffusion

    asked = {}

    def apply(module, **kwargs):
        asked.update(kwargs)

    apply.__signature__ = inspect.signature(hooks.apply_group_offloading)
    monkeypatch.setattr(hooks, "apply_group_offloading", apply)
    monkeypatch.setattr(
        dm, "_apply_group_offloading_packed", lambda apply, module, kw, _logger: apply(module, **kw)
    )
    monkeypatch.setattr(dm, "_module_pin_mib", lambda _m: size)
    assert diffusion._offload_controlnet_module(torch.nn.Linear(4, 4), "cuda", None)
    assert asked["use_stream"] and asked["low_cpu_mem_usage"] is not whole


@pytest.mark.parametrize("mapped, whole", [(True, True), (False, False)])
def test_windows_does_not_charge_a_mapped_checkpoint_twice(host, monkeypatch, mapped, whole):
    # 64 GB PC: the RAM has room for 39 GB, the commit left beside the mapped file does not
    host.update(available = 58_000, total = 64_000, platform = "win32")
    monkeypatch.setattr(dm, "_windows_commit_headroom_mib", lambda: 26_000)
    monkeypatch.setattr(dm, "_mapped_commit_mib", lambda _m: 39_005 if mapped else 0)
    assert _locked_mib(monkeypatch, host, 39_005) == (39_005 if whole else 0)
    # the credit never lifts the limit of the RAM itself
    host.update(available = 40_000)
    assert _locked_mib(monkeypatch, host, 39_005) == 0


@pytest.mark.skipif(sys.platform != "win32", reason = "file mappings are looked up on Windows only")
def test_mapped_weights_are_found_on_windows(tmp_path):
    from safetensors.torch import load_file, save_file

    save_file({"weight": torch.ones(1024, 2048)}, tmp_path / "w.safetensors")
    layer = torch.nn.Linear(2048, 1024, bias = False)
    assert dm._mapped_commit_mib([layer]) == 0
    layer.weight.data = load_file(tmp_path / "w.safetensors")["weight"]
    assert dm._mapped_commit_mib([layer]) == 8


def test_a_streamed_controlnet_waits_for_the_denoiser_lock(monkeypatch):
    import threading

    from core.inference import diffusion
    from core.inference.diffusion_controlnet import ResolvedControlNet

    order = []

    class Model(torch.nn.Module):
        from_pretrained = classmethod(lambda cls, *a, **k: cls())

    fake = types.SimpleNamespace(CN = Model, CNPipe = object)
    monkeypatch.setitem(sys.modules, "diffusers", fake)
    monkeypatch.setattr(diffusion, "_controlnet_streams", lambda _s: True)
    monkeypatch.setattr(diffusion, "finish_background_pins", lambda *_a: order.append("pinned"))
    monkeypatch.setattr(
        diffusion, "_offload_controlnet_module", lambda *_a: order.append("controlnet") or True
    )
    monkeypatch.setattr(diffusion.prompt_cache, "install", lambda *a, **k: None)
    backend = diffusion.DiffusionBackend()
    monkeypatch.setattr(backend, "_from_pipe_no_recast", lambda *a, **k: object())
    family = types.SimpleNamespace(
        name = "flux.1", controlnet_pipeline_class = "CNPipe", controlnet_model_class = "CN"
    )
    backend._state = state = types.SimpleNamespace(
        family = family, dtype = "bfloat16", device = "cuda", hf_token = None, pipe = object()
    )
    backend._controlnet_pipe(state, ResolvedControlNet("x", "y", is_local = True), threading.Event())
    assert order == ["pinned", "controlnet"]
