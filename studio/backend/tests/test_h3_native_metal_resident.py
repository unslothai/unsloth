# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Auto MiniMax-H3 native renders on an Apple Silicon Mac read the unified-memory room (host RAM capped at Metal's
recommended working set) for the resident-vs-offloaded decision, instead of a CUDA-only card reading that always
answered None there and kept every Mac render on --offload-to-cpu."""

from __future__ import annotations

import dataclasses
import importlib.util
import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

GIB = 1024**3
MAC_AUTO_FLAGS = (
    "--offload-to-cpu",
    "--diffusion-fa",
    "--max-vram",
    "-1",
    "--stream-layers",
)


def _resident_tests():
    name = "_studio_test_h3_native_resident"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, Path(__file__).with_name("test_h3_native_resident.py")
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _fake_mac(
    monkeypatch,
    *,
    ram_gib,
    working_set_gib,
    metal = True,
):
    from core.inference import sd_cpp_args
    from utils import host_memory
    from utils.hardware import hardware

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(sd_cpp_args, "_runs_on_apple_metal", lambda *a, **k: metal)
    monkeypatch.setattr(
        host_memory, "usable_host_ram_mib", lambda: None if ram_gib is None else int(ram_gib * 1024)
    )
    monkeypatch.setattr(
        hardware,
        "_metal_recommended_working_set_bytes",
        lambda *a, **k: int(working_set_gib * GIB),
    )


def _mac_backend(
    monkeypatch,
    tmp_path,
    calls,
    *,
    memory_mode = "auto",
):
    backend = _resident_tests()._backend_with_files(
        monkeypatch, tmp_path, calls, memory_mode = memory_mode, flags = MAC_AUTO_FLAGS
    )
    # The bundle is 9 + 17 + 5 + 1 GiB (see _backend_with_files); the Mac renders on "mps".
    backend._state = dataclasses.replace(backend._state, device = "mps", gpu_ordinal = None)
    return backend


def test_auto_runs_resident_on_a_mac_whose_unified_memory_holds_the_bundle(monkeypatch, tmp_path):
    _fake_mac(monkeypatch, ram_gib = 100, working_set_gib = 96)
    calls: list = []
    backend = _mac_backend(monkeypatch, tmp_path, calls)
    result = backend.generate(prompt = "a fox", width = 960, height = 544)
    assert "--offload-to-cpu" not in calls[0]["offload"]
    assert "--stream-layers" not in calls[0]["offload"]
    assert calls[0]["offload"] == ["--diffusion-fa", "--max-vram", "-1"]
    assert result["offload_policy"] == "none"


@pytest.mark.parametrize(
    "ram_gib, working_set_gib",
    [
        (34, 96),  # host RAM short once sd.cpp's own 3 GiB is set aside
        (100, 30),  # Metal's working set below the bundle
        (None, 96),  # host RAM unreadable
        (100, 0),  # working set unreadable
    ],
)
def test_auto_keeps_offload_when_the_mac_cannot_hold_it(
    monkeypatch, tmp_path, ram_gib, working_set_gib
):
    _fake_mac(monkeypatch, ram_gib = ram_gib, working_set_gib = working_set_gib)
    calls: list = []
    backend = _mac_backend(monkeypatch, tmp_path, calls)
    result = backend.generate(prompt = "a fox", width = 960, height = 544)
    assert calls[0]["offload"] == list(MAC_AUTO_FLAGS)
    assert result["offload_policy"] == "group"


def test_paravirtual_or_non_metal_mac_keeps_offload(monkeypatch, tmp_path):
    _fake_mac(monkeypatch, ram_gib = 100, working_set_gib = 96, metal = False)
    calls: list = []
    backend = _mac_backend(monkeypatch, tmp_path, calls)
    backend.generate(prompt = "a fox", width = 960, height = 544)
    assert calls[0]["offload"] == list(MAC_AUTO_FLAGS)


@pytest.mark.parametrize("value", ["0", "off"])
def test_kill_switch_keeps_the_old_offloaded_mac_render(monkeypatch, tmp_path, value):
    _fake_mac(monkeypatch, ram_gib = 100, working_set_gib = 96)
    monkeypatch.setenv("UNSLOTH_H3_NATIVE_METAL_RESIDENT", value)
    calls: list = []
    backend = _mac_backend(monkeypatch, tmp_path, calls)
    backend.generate(prompt = "a fox", width = 960, height = 544)
    assert calls[0]["offload"] == list(MAC_AUTO_FLAGS)


def test_resident_kill_switch_leaves_the_offloaded_budget(monkeypatch):
    import types

    import core.inference.video as video

    _fake_mac(monkeypatch, ram_gib = 17, working_set_gib = 24)
    monkeypatch.setenv("UNSLOTH_H3_NATIVE_METAL_RESIDENT", "0")
    assert video._h3_metal_unified_free_bytes() is None
    runtime = types.SimpleNamespace(fit_inputs = types.SimpleNamespace(accelerator = "metal"))
    out = video._h3_budgeted_launch_flags(runtime, list(MAC_AUTO_FLAGS))
    assert float(out[out.index("--max-vram") + 1]) == 12.0


def test_explicit_balanced_on_a_mac_is_left_as_asked(monkeypatch, tmp_path):
    _fake_mac(monkeypatch, ram_gib = 100, working_set_gib = 96)
    calls: list = []
    backend = _mac_backend(monkeypatch, tmp_path, calls, memory_mode = "balanced")
    backend.generate(prompt = "a fox", width = 960, height = 544)
    assert calls[0]["offload"] == list(MAC_AUTO_FLAGS)


def test_cuda_still_reads_the_card(monkeypatch):
    import core.inference.video as video

    seen = []
    monkeypatch.setattr(
        video, "_h3_card_free_bytes", lambda device, ordinal: seen.append((device, ordinal)) or 7
    )
    assert video._h3_resident_free_bytes("cuda", 1) == 7
    assert seen == [("cuda", 1)]


def test_live_weights_are_credited_before_the_working_set_cap(monkeypatch):
    import core.inference.video as video

    _fake_mac(monkeypatch, ram_gib = 83, working_set_gib = 96)
    assert video._h3_resident_free_bytes("mps", None, credit_bytes = 24 * GIB) == 96 * GIB
    assert video._h3_resident_free_bytes("mps", None) == 80 * GIB


def test_cuda_credit_adds_to_the_card(monkeypatch):
    import core.inference.video as video

    monkeypatch.setattr(video, "_h3_card_free_bytes", lambda device, ordinal: 7)
    assert video._h3_resident_free_bytes("cuda", 0, credit_bytes = 5) == 12
    monkeypatch.setattr(video, "_h3_card_free_bytes", lambda device, ordinal: None)
    assert video._h3_resident_free_bytes("cuda", 0, credit_bytes = 5) is None
