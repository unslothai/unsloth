# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A chat-only (no-torch) ROCm install sizes its cards from llama-server --list-devices (#22093).
Measured on a Ryzen 7 9700X + Radeon AI PRO R9700 host, two ways that went wrong:

- Under HIP_VISIBLE_DEVICES=0 the inventory declined, so Auto planned blind (-c 8192, no MoE cache).
- Without a mask the 9700X's integrated GPU (Raphael / Granite Ridge, gfx1036), listed as
  "AMD Radeon Graphics (15340 MiB, ...)" with half of host RAM, was counted as a second discrete
  card and the model was split onto it.
"""

import sys
from types import SimpleNamespace

import pytest

import core.inference.llama_cpp as llama_cpp
import core.training.worker  # noqa: F401 - imported before torch is hidden
from core.inference.llama_cpp import LlamaCppBackend

BINARY = "/opt/llama/llama-server"
R9700 = ("ROCm0", "AMD Radeon AI PRO R9700 (32624 MiB, 32556 MiB free)")
RAPHAEL_LINUX = ("ROCm1", "AMD Radeon Graphics (15340 MiB, 15336 MiB free)")
MASK_ENV = (
    "CUDA_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "GPU_DEVICE_ORDINAL",
)
SWITCHES = (
    "UNSLOTH_HIP_IGPU_FILTER",
    "UNSLOTH_HIP_MASKED_INVENTORY",
    "UNSLOTH_LLAMA_HIP_LIST_DEVICES",
)


@pytest.fixture
def host(monkeypatch):
    """Linux HIP prebuilt, no torch, no nvidia-smi / NVML; the listing and KFD's gfx targets are set per test."""
    from utils.hardware import amd, gpu_query, mig

    monkeypatch.setitem(sys.modules, "torch", None)  # `import torch` raises ImportError
    for name in MASK_ENV + SWITCHES:
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(llama_cpp, "_hip_inventory_cache", {}, raising = False)
    monkeypatch.setattr(llama_cpp.sys, "platform", "linux")
    monkeypatch.setattr(mig, "visible_devices", lambda **_k: None)

    def _no_nvidia_smi(*_a, **_k):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(gpu_query, "run_nvidia_smi", _no_nvidia_smi)
    monkeypatch.setattr(LlamaCppBackend, "_get_gpu_memory_nvml", staticmethod(lambda: []))
    monkeypatch.setattr(LlamaCppBackend, "_is_vulkan_backend", staticmethod(lambda b = None: False))
    monkeypatch.setattr(
        LlamaCppBackend, "_is_sycl_only_backend", staticmethod(lambda b = None: False)
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "_installed_ggml_backends",
        staticmethod(lambda b = None: frozenset({"base", "cpu", "hip"})),
    )
    monkeypatch.setattr(LlamaCppBackend, "_find_llama_server_binary", staticmethod(lambda: BINARY))
    state = {"rows": [R9700, RAPHAEL_LINUX], "calls": [], "kfd": ["gfx1201", "gfx1036"]}

    def _rows(binary, env = None):
        state["calls"].append(binary)
        return list(state["rows"])

    monkeypatch.setattr(LlamaCppBackend, "_run_list_device_rows", staticmethod(_rows))
    monkeypatch.setattr(amd, "amd_kfd_gpu_gfx_targets", lambda *a, **k: state["kfd"])
    return state


def _sizes():
    return LlamaCppBackend._get_gpu_memory(BINARY, for_llama_server = True)


# ---- (2) the desktop iGPU beside a discrete card ----------------------------------------------


def test_the_ryzen_desktop_igpu_is_not_a_second_gpu(host):
    assert _sizes() == [(0, 32556, 32624)]


def test_without_a_readable_kfd_topology_the_bare_name_still_names_it(host):
    host["kfd"] = None
    assert _sizes() == [(0, 32556, 32624)]


def test_windows_lists_it_as_radeon_tm_graphics(host, monkeypatch):
    monkeypatch.setattr(llama_cpp.sys, "platform", "win32")
    host["rows"] = [R9700, ("ROCm1", "AMD Radeon(TM) Graphics (16112 MiB, 15900 MiB free)")]
    assert _sizes() == [(0, 32556, 32624)]


def test_an_igpu_listed_first_keeps_the_discrete_cards_physical_id(host):
    host["rows"] = [
        ("ROCm0", "AMD Radeon Graphics (15340 MiB, 15336 MiB free)"),
        ("ROCm1", "AMD Radeon AI PRO R9700 (32624 MiB, 32556 MiB free)"),
    ]
    host["kfd"] = ["gfx1036", "gfx1201"]
    assert _sizes() == [(1, 32556, 32624)]


def test_kfd_overrules_a_bare_name_on_a_discrete_card(host):
    """A new discrete card can list under the bare name before the driver knows its marketing name."""
    host["rows"] = [R9700, ("ROCm1", "AMD Radeon Graphics (16304 MiB, 16152 MiB free)")]
    host["kfd"] = ["gfx1201", "gfx1201"]
    assert _sizes() == [(0, 32556, 32624), (1, 16152, 16304)]


def test_two_bare_named_cards_with_no_kfd_both_count(host):
    host["rows"] = [
        ("ROCm0", "AMD Radeon Graphics (16304 MiB, 16152 MiB free)"),
        ("ROCm1", "AMD Radeon Graphics (16304 MiB, 16100 MiB free)"),
    ]
    host["kfd"] = None
    assert _sizes() == [(0, 16152, 16304), (1, 16100, 16304)]


def test_an_igpu_only_host_plans_as_before(host):
    """No discrete card beside it: the APU / iGPU-only path is not this filter's business."""
    host["rows"] = [("ROCm0", "AMD Radeon Graphics (15340 MiB, 15336 MiB free)")]
    host["kfd"] = ["gfx1036"]
    assert _sizes() == [(0, 15336, 15340)]


def test_strix_halo_alone_stays_on_the_unsized_path(host):
    host["rows"] = [("ROCm0", "AMD Radeon(TM) 8060S Graphics (65536 MiB, 65000 MiB free)")]
    host["kfd"] = ["gfx1151"]
    assert _sizes() == []


def test_a_rocm_torch_keeps_its_own_arms(host, monkeypatch):
    fake_torch = SimpleNamespace(version = SimpleNamespace(hip = "7.2"), __version__ = "2.9.0+rocm7.2")
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert LlamaCppBackend.hip_device_inventory(BINARY) == []
    assert host["calls"] == []


def test_the_igpu_kill_switch_counts_it_again(host, monkeypatch):
    monkeypatch.setenv("UNSLOTH_HIP_IGPU_FILTER", "off")
    assert _sizes() == [(0, 32556, 32624), (1, 15336, 15340)]


def test_the_launch_pins_the_child_past_the_hidden_igpu(host):
    with llama_cpp._load_probe_memo_scope():
        assert _sizes() == [(0, 32556, 32624)]
        assert LlamaCppBackend._arch_gate_survivors(BINARY) == [0]
        # The one card left is the measured R9700, so the listed-card pins and arch reach it.
        assert llama_cpp._LOAD_PROBE_STATE.hip_pin_cards[BINARY] is True
        assert llama_cpp._LOAD_PROBE_STATE.hip_listed_arch[BINARY] == "gfx1201"


def test_no_pin_without_a_hidden_igpu(host):
    host["rows"] = [R9700]
    host["kfd"] = ["gfx1201"]
    with llama_cpp._load_probe_memo_scope():
        assert _sizes() == [(0, 32556, 32624)]
        assert LlamaCppBackend._arch_gate_survivors(BINARY) == []


def test_no_pin_with_the_igpu_kill_switch(host, monkeypatch):
    monkeypatch.setenv("UNSLOTH_HIP_IGPU_FILTER", "off")
    with llama_cpp._load_probe_memo_scope():
        _sizes()
        assert LlamaCppBackend._arch_gate_survivors(BINARY) == []


def test_a_named_apu_beside_a_card_keeps_its_unpinned_launch(host):
    host["rows"] = [R9700, ("ROCm1", "AMD Radeon(TM) 8060S Graphics (65536 MiB, 65000 MiB free)")]
    host["kfd"] = ["gfx1201", "gfx1151"]
    with llama_cpp._load_probe_memo_scope():
        assert _sizes() == [(0, 32556, 32624)]
        assert LlamaCppBackend._arch_gate_survivors(BINARY) == []


def test_the_child_pin_masks_hip_not_only_cuda_visible_devices(host):
    """HIP reads HIP_VISIBLE_DEVICES before CUDA_VISIBLE_DEVICES: an inherited "0,1" would keep the iGPU."""
    env = {"HIP_VISIBLE_DEVICES": "0,1"}
    LlamaCppBackend._emit_child_gpu_visibility(env, "0", prefer_rocr = True)
    assert env.get("ROCR_VISIBLE_DEVICES") == "0"
    assert env.get("CUDA_VISIBLE_DEVICES") == "0"
    assert "HIP_VISIBLE_DEVICES" not in env


def test_the_child_pin_on_windows_masks_hip(host, monkeypatch):
    monkeypatch.setattr(llama_cpp.sys, "platform", "win32")
    env = {"HIP_VISIBLE_DEVICES": "0,1"}
    LlamaCppBackend._emit_child_gpu_visibility(env, "0", prefer_rocr = True)
    assert env["HIP_VISIBLE_DEVICES"] == "0"
    assert "ROCR_VISIBLE_DEVICES" not in env


def test_a_cuda_build_child_pin_is_unchanged(host, monkeypatch):
    monkeypatch.setattr(
        LlamaCppBackend,
        "_installed_ggml_backends",
        staticmethod(lambda b = None: frozenset({"base", "cpu", "cuda"})),
    )
    env = {}
    LlamaCppBackend._emit_child_gpu_visibility(env, "1", prefer_rocr = True)
    assert env == {"CUDA_VISIBLE_DEVICES": "1"}


# ---- (1) a visibility mask restricts the inventory instead of blinding it ---------------------


@pytest.mark.parametrize(
    "name", ["HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"]
)
def test_a_mask_hiding_the_igpu_sizes_the_card(host, name, monkeypatch):
    monkeypatch.setenv(name, "0")
    host["rows"] = [R9700]  # what the child, inheriting the mask, lists
    assert _sizes() == [(0, 32556, 32624)]
    assert host["calls"] == [BINARY]


def test_a_mask_maps_listed_ordinals_to_physical_ids(host, monkeypatch):
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    host["rows"] = [("ROCm0", "AMD Radeon AI PRO R9700 (32624 MiB, 32556 MiB free)")]
    host["kfd"] = ["gfx1036", "gfx1201"]
    assert _sizes() == [(1, 32556, 32624)]


def test_a_mask_showing_both_still_drops_the_igpu(host, monkeypatch):
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0,1")
    assert _sizes() == [(0, 32556, 32624)]


def test_the_masked_card_gets_the_listed_pins(host, monkeypatch):
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    host["rows"] = [R9700]
    with llama_cpp._load_probe_memo_scope():
        _sizes()
        assert llama_cpp._LOAD_PROBE_STATE.hip_listed_arch[BINARY] == "gfx1201"
        assert LlamaCppBackend._arch_gate_survivors(BINARY) == []


@pytest.mark.parametrize(
    "env",
    [
        {"ROCR_VISIBLE_DEVICES": "0", "HIP_VISIBLE_DEVICES": "0"},  # stacked: ordinals unprovable
        {"GPU_DEVICE_ORDINAL": "0"},
        {"HIP_VISIBLE_DEVICES": "GPU-1234abcd"},
        {"HIP_VISIBLE_DEVICES": ""},
        {"HIP_VISIBLE_DEVICES": "0,0"},
        {"HIP_VISIBLE_DEVICES": "0", "UNSLOTH_HIP_MASKED_INVENTORY": "off"},
    ],
)
def test_an_unmappable_mask_keeps_the_old_unsized_plan(host, env, monkeypatch):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert _sizes() == []
    assert host["calls"] == []


def test_a_mask_hip_did_not_fully_open_is_not_sized(host, monkeypatch):
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0,1")
    host["rows"] = [R9700]  # one listed under a two-entry mask: ordinal 0 is not provably id 0
    assert _sizes() == []


def test_windows_ignores_a_stray_rocr_mask(host, monkeypatch):
    monkeypatch.setattr(llama_cpp.sys, "platform", "win32")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "1")
    host["rows"] = [R9700, ("ROCm1", "AMD Radeon(TM) Graphics (16112 MiB, 15900 MiB free)")]
    assert _sizes() == [(0, 32556, 32624)]


def test_the_display_cache_is_per_mask(host, monkeypatch):
    from utils.hardware import gpu_query

    host["rows"] = [R9700]
    with gpu_query.display_reads():
        monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
        assert LlamaCppBackend.hip_device_inventory(BINARY)[0]["index"] == 0
        monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
        host["kfd"] = ["gfx1036", "gfx1201"]
        assert LlamaCppBackend.hip_device_inventory(BINARY)[0]["index"] == 1
    assert host["calls"] == [BINARY, BINARY]
