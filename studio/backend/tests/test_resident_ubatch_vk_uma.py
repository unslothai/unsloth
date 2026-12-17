# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""UNSLOTH_RESIDENT_UBATCH_VK_UMA=1: the priced resident MoE ubatch raise on Vulkan and AMD APUs.

Unset, a Vulkan launch and an AMD APU launch keep 512 exactly as before (the per-arch "on" switch
still forces Vulkan).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_llama_cpp_placement as placement  # noqa: E402
from test_inkling_resident_ubatch import (  # noqa: E402
    _QWEN4_ID,
    _auto_qwen4,
    _ctx,
    _cuda_rows,  # noqa: F401 - fixture
    _TIGHT,  # 12 GB free, +4 GiB per doubling: the 2048 raise does not fit
    _inkling_host,  # noqa: F401 - fixture
    _inkling_launch,
    _inkling_log,  # noqa: F401 - fixture
)
from test_llama_cpp_placement import (  # noqa: E402
    _discrete_linux_host,  # noqa: F401 - fixture
    _moe_cache_host,  # noqa: F401 - fixture
    _ubatch_values,
)
import core.inference.llama_cpp as llama_cpp_module  # noqa: E402

_ENV = "UNSLOTH_RESIDENT_UBATCH_VK_UMA"


@pytest.fixture
def _host(monkeypatch, _inkling_host):
    monkeypatch.delenv(_ENV, raising = False)
    return monkeypatch


def _as(
    monkeypatch,
    *,
    vulkan = False,
    apu = False,
):
    """Make every backend the launch helpers build a Vulkan one and / or an AMD APU."""
    real = placement._backend
    force_vulkan = vulkan

    def backend(
        tmp_path,
        *,
        vulkan = False,
        memory,
    ):  # noqa: ARG001 - force_vulkan wins
        b, gguf = real(tmp_path, vulkan = force_vulkan, memory = memory)
        if apu:
            b._amd_apu_wants_unified_memory = lambda *args, **kwargs: True
        return b, gguf

    monkeypatch.setattr(placement, "_backend", backend)


def _qwen4(tmp_path, **kw):
    return _inkling_launch(tmp_path, arch = "qwen4exp", model_identifier = _QWEN4_ID, **kw)


def test_the_switch_parses_like_the_moe_switches():
    read = llama_cpp_module._resident_ubatch_vk_uma
    assert llama_cpp_module._RESIDENT_UBATCH_VK_UMA_ENV == _ENV
    assert read({}) is False
    for on in ("1", "on", "TRUE", " yes "):
        assert read({_ENV: on}) is True
    for off in ("0", "off", "auto", "bogus", ""):
        assert read({_ENV: off}) is False


def test_vulkan_keeps_512_without_the_switch(tmp_path, _host, _inkling_log):
    _as(_host, vulkan = True)
    backend, cmd = _qwen4(tmp_path)

    assert _ubatch_values(cmd) == [], cmd
    assert backend._moe_spill_batch_restore is None
    assert _inkling_log == []


def test_vulkan_takes_the_priced_raise_with_the_switch(tmp_path, _host, _inkling_log):
    _as(_host, vulkan = True)
    _host.setenv(_ENV, "1")
    backend, cmd = _qwen4(tmp_path)

    assert _ubatch_values(cmd) == ["2048"], cmd
    assert backend._n_ubatch == 2048
    assert backend._moe_spill_batch_restore == (None, None)
    assert _inkling_log == [
        "Qwen4 on GPU: raising --ubatch-size 512 -> 2048 for faster prompt processing "
        "(+512 MiB compute buffer).",
        "Qwen4 on GPU: the raise is admitted by UNSLOTH_RESIDENT_UBATCH_VK_UMA=1 (Vulkan).",
    ], _inkling_log


def test_vulkan_with_the_switch_still_prices_the_raise(tmp_path, _host, _inkling_log):
    """Unlike UNSLOTH_QWEN4_UBATCH=on, the opt-in keeps the headroom gate."""
    _as(_host, vulkan = True)
    _host.setenv(_ENV, "1")
    backend, cmd = _qwen4(tmp_path, **_TIGHT)

    assert _ubatch_values(cmd) == [], cmd
    assert backend._moe_spill_batch_restore is None
    assert len(_inkling_log) == 1 and _inkling_log[0].startswith(
        "Qwen4 on GPU: keeping --ubatch-size 512; 2048"
    ), _inkling_log


def test_vulkan_inkling_takes_1024_with_the_switch(tmp_path, _host):
    _as(_host, vulkan = True)
    _host.setenv(_ENV, "on")
    backend, cmd = _inkling_launch(tmp_path)

    assert _ubatch_values(cmd) == ["1024"], cmd
    assert backend._n_ubatch == 1024


def test_the_per_arch_off_switch_still_wins(tmp_path, _host):
    _as(_host, vulkan = True)
    _host.setenv(_ENV, "1")
    _host.setenv("UNSLOTH_QWEN4_UBATCH", "off")
    _backend, cmd = _qwen4(tmp_path)

    assert _ubatch_values(cmd) == [], cmd


def test_an_amd_apu_keeps_512_without_the_switch(tmp_path, _host, _inkling_log):
    _as(_host, apu = True)
    backend, cmd = _qwen4(tmp_path)

    assert _ubatch_values(cmd) == [], cmd
    assert backend._moe_spill_batch_restore is None
    assert _inkling_log == []


@pytest.mark.parametrize("vulkan, label", [(False, "AMD APU"), (True, "Vulkan")])
def test_an_amd_apu_takes_the_raise_with_the_switch(tmp_path, _host, _inkling_log, vulkan, label):
    _as(_host, vulkan = vulkan, apu = True)
    _host.setenv(_ENV, "1")
    backend, cmd = _qwen4(tmp_path)

    assert _ubatch_values(cmd) == ["2048"], cmd
    assert backend._n_ubatch == 2048
    assert _inkling_log[-1] == (
        f"Qwen4 on GPU: the raise is admitted by UNSLOTH_RESIDENT_UBATCH_VK_UMA=1 ({label})."
    ), _inkling_log


def test_the_opt_in_never_trades_auto_context(tmp_path, _host, _inkling_log, _cuda_rows):
    """Where the shipped rule would shrink Auto context for 2048, the opt-in keeps both."""
    _as(_host, apu = True)
    (tmp_path / "off").mkdir()
    _backend, kept = _auto_qwen4(tmp_path / "off")
    _host.setenv(_ENV, "1")
    (tmp_path / "on").mkdir()
    _backend, cmd = _auto_qwen4(tmp_path / "on")

    assert _ubatch_values(kept) == _ubatch_values(cmd) == [], (kept, cmd)
    assert _ctx(cmd) == _ctx(kept), (_ctx(cmd), _ctx(kept))
    assert not any("so --ubatch-size 2048 fits" in line for line in _inkling_log), _inkling_log


def test_a_discrete_hip_card_is_unchanged_by_the_switch(tmp_path, _host, _inkling_log):
    """The shipped rule already covers it: same argv, and no opt-in line."""
    _backend, base = _qwen4(tmp_path)
    _host.setenv(_ENV, "1")
    (tmp_path / "b").mkdir()
    _backend, cmd = _qwen4(tmp_path / "b")

    assert _ubatch_values(base) == _ubatch_values(cmd) == ["2048"], (base, cmd)
    assert not any("admitted by" in line for line in _inkling_log), _inkling_log


def test_the_apu_gate(monkeypatch):
    backend = llama_cpp_module.LlamaCppBackend()
    monkeypatch.setattr(llama_cpp_module, "_metal_capable_host", lambda: False)
    backend._amd_apu_wants_unified_memory = lambda *args, **kwargs: True
    backend._integrated_cuda_unified_memory = lambda *args, **kwargs: False
    gate = backend._amd_apu_for_resident_ubatch

    assert gate([0], [(0, 90_000)]) is True
    assert gate(None, [(0, 90_000)]) is True
    # Nothing detected, or a Vulkan total-0 iGPU (host RAM as VRAM) chosen.
    assert gate([0], []) is False
    assert gate([0], [(0, 90_000)], {0}) is False
    assert gate(None, [(0, 8_000), (1, 8_000)], {1}) is False
    backend._integrated_cuda_unified_memory = lambda *args, **kwargs: True
    assert gate([0], [(0, 90_000)]) is False
    backend._integrated_cuda_unified_memory = lambda *args, **kwargs: False
    backend._amd_apu_wants_unified_memory = lambda *args, **kwargs: False
    assert gate([0], [(0, 90_000)]) is False
    monkeypatch.setattr(llama_cpp_module, "_metal_capable_host", lambda: True)
    backend._amd_apu_wants_unified_memory = lambda *args, **kwargs: True
    assert gate([0], [(0, 90_000)]) is False


# o1 r58: the opt-in never trades context, so a 2048 that misses the planned context steps down the
# halving ladder (Qwen4 1024) instead of staying at 512; Vulkan also caps the cell-wide KQ mask.
_STEP = dict(size_gib = 8, memory = [(0, 12_000, 16_000)], raise_cost_mib = 1536)


def test_the_ladder_helpers():
    steps = llama_cpp_module._resident_ubatch_steps
    fits = llama_cpp_module._vk_kq_mask_fits
    assert steps(2048, 512) == [1024]
    assert steps(1024, 512) == []
    assert steps(4096, 512) == [2048, 1024]
    assert steps(2048, 1024) == []
    # 1M cells x 2048 rows x 2 bytes is exactly 4 GiB: over RADV's 0xfffffffc buffer cap.
    assert fits(1_048_576, 1024) is True
    assert fits(1_048_576, 2048) is False
    assert fits(786_432, 2048) is True
    assert fits(2_097_152, 1024) is False


@pytest.mark.parametrize("vulkan, label", [(False, "AMD APU"), (True, "Vulkan")])
def test_the_opt_in_steps_down_when_2048_misses(tmp_path, _host, _inkling_log, vulkan, label):
    _as(_host, vulkan = vulkan, apu = True)
    _host.setenv(_ENV, "1")
    backend, cmd = _qwen4(tmp_path, **_STEP)

    assert _ubatch_values(cmd) == ["1024"], (cmd, _inkling_log)
    assert backend._n_ubatch == 1024
    assert backend._moe_spill_batch_restore == (None, None)
    assert any("stepping down to 1024" in line for line in _inkling_log), _inkling_log
    assert any(
        f"admitted by UNSLOTH_RESIDENT_UBATCH_VK_UMA=1 ({label})" in line for line in _inkling_log
    )


def test_the_step_down_is_off_without_the_switch(tmp_path, _host, _inkling_log):
    _as(_host, apu = True)
    backend, cmd = _qwen4(tmp_path, **_STEP)

    assert _ubatch_values(cmd) == [], cmd
    assert backend._moe_spill_batch_restore is None
    assert not any("stepping down" in line for line in _inkling_log), _inkling_log


def test_a_discrete_card_never_steps_down(tmp_path, _host, _inkling_log):
    """The shipped discrete rule is untouched by the switch: 2048 or 512, never 1024."""
    _host.setenv(_ENV, "1")
    _backend, cmd = _qwen4(tmp_path, **_STEP)

    assert _ubatch_values(cmd) == [], cmd
    assert not any("stepping down" in line for line in _inkling_log), _inkling_log


def test_vulkan_caps_the_kq_mask_at_1m_cells(tmp_path, _host, _inkling_log):
    """Plenty of memory, but 1M cells x 2048 rows of f16 mask is one 4 GiB tensor on Vulkan."""
    _as(_host, vulkan = True, apu = True)
    _host.setenv(_ENV, "1")
    backend, cmd = _qwen4(tmp_path, n_ctx = 1_048_576, context_length = 1_048_576, kv_per_cell = 8)

    assert _ubatch_values(cmd) == ["1024"], (cmd, _inkling_log)
    assert any(
        "(Vulkan KQ mask); stepping down to 1024" in line for line in _inkling_log
    ), _inkling_log


def test_hip_apu_keeps_2048_at_1m_cells(tmp_path, _host, _inkling_log):
    """The mask cap is Vulkan only: the same 1M launch on HIP takes 2048."""
    _as(_host, apu = True)
    _host.setenv(_ENV, "1")
    backend, cmd = _qwen4(tmp_path, n_ctx = 1_048_576, context_length = 1_048_576, kv_per_cell = 8)

    assert _ubatch_values(cmd) == ["2048"], (cmd, _inkling_log)
    assert not any("stepping down" in line for line in _inkling_log), _inkling_log


# o1 r65 (row 13c VOID on AMD CI Windows): Strix Halo under Windows Vulkan reports total 0, so Studio
# files it as a shared (host-RAM) device and the r58 gate refused the very APU it targets; argv stayed
# identical. A total-0 device now counts when the Vulkan probe names a large AMD APU.
_STRIX_WIN = [(0, 98_413, 0)]  # AMD CI gfx1151 Windows: Vulkan free 98413 MiB, total 0


def _probe_names(backend, names):
    backend._run_vulkan_probe = lambda _binary = None: [
        {"index": idx, "name": name, "is_igpu": True} for idx, name in names.items()
    ]


def test_the_apu_gate_admits_a_named_vulkan_strix_halo(monkeypatch):
    backend = llama_cpp_module.LlamaCppBackend()
    monkeypatch.setattr(llama_cpp_module, "_metal_capable_host", lambda: False)
    backend._amd_apu_wants_unified_memory = lambda *args, **kwargs: False  # no ROCm torch
    backend._integrated_cuda_unified_memory = lambda *args, **kwargs: False
    gate = backend._amd_apu_for_resident_ubatch
    _probe_names(backend, {0: "AMD Radeon(TM) 8060S Graphics"})

    assert gate([0], [(0, 98_413)], {0}, vulkan_binary = "x") is True
    assert gate(None, [(0, 98_413)], {0}, vulkan_binary = "x") is True
    # Not Vulkan (no binary passed): a shared device stays out, as in r58.
    assert gate([0], [(0, 98_413)], {0}) is False
    # A desktop iGPU on host RAM stays out.
    _probe_names(backend, {0: "AMD Radeon(TM) 780M Graphics"})
    assert gate([0], [(0, 30_000)], {0}, vulkan_binary = "x") is False
    # A mixed pick (named APU + discrete) stays out.
    _probe_names(backend, {0: "AMD Radeon(TM) 8060S Graphics", 1: "AMD Radeon RX 7900 XTX"})
    assert gate(None, [(0, 98_413), (1, 20_000)], {0}, vulkan_binary = "x") is False

    # A failing probe never raises.
    def boom(_binary = None):
        raise RuntimeError("probe")

    backend._run_vulkan_probe = boom
    assert gate([0], [(0, 98_413)], {0}, vulkan_binary = "x") is False


def _strix_win(monkeypatch, name = "AMD Radeon(TM) 8060S Graphics"):
    real = placement._backend

    def backend(
        tmp_path,
        *,
        vulkan = False,
        memory,
    ):  # noqa: ARG001 - Windows Vulkan Strix Halo
        b, gguf = real(tmp_path, vulkan = True, memory = _STRIX_WIN)
        _probe_names(b, {0: name})
        return b, gguf

    monkeypatch.setattr(placement, "_backend", backend)


def test_windows_vulkan_strix_halo_keeps_512_with_the_kill_switch(tmp_path, _host, _inkling_log):
    _strix_win(_host)
    _host.setenv(_ENV, "0")
    backend, cmd = _qwen4(tmp_path)

    assert _ubatch_values(cmd) == [], cmd
    assert backend._moe_spill_batch_restore is None
    assert _inkling_log == []


def test_windows_vulkan_strix_halo_takes_the_raise_with_the_switch(tmp_path, _host, _inkling_log):
    _strix_win(_host)
    (tmp_path / "off").mkdir()
    _b, off = _qwen4(tmp_path / "off")
    _host.setenv(_ENV, "1")
    (tmp_path / "on").mkdir()
    _b, cmd = _qwen4(tmp_path / "on")

    assert _ubatch_values(cmd) == ["2048"], (cmd, _inkling_log)
    assert _ctx(cmd) == _ctx(off), (_ctx(cmd), _ctx(off))
    assert _inkling_log[-1] == (
        "Qwen4 on GPU: the raise is admitted by UNSLOTH_RESIDENT_UBATCH_VK_UMA=1 (Vulkan)."
    ), _inkling_log


def test_windows_vulkan_strix_halo_at_1m_steps_to_1024(tmp_path, _host, _inkling_log):
    """The AMD CI plan: Auto 1M on Vulkan; the KQ-mask cap takes 2048 -> 1024, context kept."""
    _strix_win(_host)
    kw = dict(n_ctx = 1_048_576, context_length = 1_048_576, kv_per_cell = 8)
    (tmp_path / "off").mkdir()
    _host.setenv(_ENV, "0")
    _b, off = _qwen4(tmp_path / "off", **kw)
    _host.delenv(_ENV)  # default on for a large AMD APU
    (tmp_path / "on").mkdir()
    _b, cmd = _qwen4(tmp_path / "on", **kw)

    assert _ubatch_values(off) == [], off
    assert _ubatch_values(cmd) == ["1024"], (cmd, _inkling_log)
    assert _ctx(cmd) == _ctx(off) == 1_048_576, (_ctx(cmd), _ctx(off))
    assert any(
        "(Vulkan KQ mask); stepping down to 1024" in line for line in _inkling_log
    ), _inkling_log


def test_windows_vulkan_desktop_igpu_is_unchanged_by_the_switch(tmp_path, _host, _inkling_log):
    _strix_win(_host, name = "AMD Radeon(TM) 780M Graphics")
    _host.setenv(_ENV, "1")
    _backend, cmd = _qwen4(tmp_path)

    assert _ubatch_values(cmd) == [], cmd
    assert not any("admitted by" in line for line in _inkling_log), _inkling_log


# Default on for a large AMD APU (AMD CI gfx1151: Windows Vulkan pp8k +5.9%, Linux HIP pp8k +11-17%);
# UNSLOTH_RESIDENT_UBATCH_VK_UMA=0 restores 512.


def test_windows_vulkan_strix_halo_takes_the_raise_by_default(tmp_path, _host, _inkling_log):
    _strix_win(_host)
    (tmp_path / "off").mkdir()
    _host.setenv(_ENV, "0")
    _b, off = _qwen4(tmp_path / "off")
    _host.delenv(_ENV)
    (tmp_path / "on").mkdir()
    _b, cmd = _qwen4(tmp_path / "on")

    assert _ubatch_values(off) == [], off
    assert _ubatch_values(cmd) == ["2048"], (cmd, _inkling_log)
    assert _ctx(cmd) == _ctx(off), (_ctx(cmd), _ctx(off))
    assert _inkling_log[-1] == (
        "Qwen4 on GPU: the raise is admitted for a large AMD APU "
        "(UNSLOTH_RESIDENT_UBATCH_VK_UMA=0 turns it off) (Vulkan)."
    ), _inkling_log


@pytest.mark.parametrize("value", ["0", "off", "false"])
def test_the_kill_switch_keeps_512_on_a_large_apu(tmp_path, _host, _inkling_log, value):
    _strix_win(_host)
    _host.setenv(_ENV, value)
    _b, cmd = _qwen4(tmp_path)

    assert _ubatch_values(cmd) == [], cmd
    assert not any("admitted" in line for line in _inkling_log), _inkling_log


def test_hip_large_apu_takes_the_raise_by_default(tmp_path, _host, _inkling_log):
    _as(_host, apu = True)
    _host.setattr(
        llama_cpp_module.LlamaCppBackend, "_rocm_large_apu_gpu_ids", staticmethod(lambda: {0})
    )
    _b, cmd = _qwen4(tmp_path)

    assert _ubatch_values(cmd) == ["2048"], (cmd, _inkling_log)
    assert "(AMD APU)." in _inkling_log[-1], _inkling_log


def test_default_leaves_a_small_apu_and_a_discrete_vulkan_card_alone(tmp_path, _host, _inkling_log):
    # A HIP APU that is not a large one (Strix Point class) and a discrete Vulkan card keep 512
    # unless the switch is set to on.
    _as(_host, apu = True)
    _b, cmd = _qwen4(tmp_path)
    assert _ubatch_values(cmd) == [], cmd
    (tmp_path / "vk").mkdir()
    _as(_host, vulkan = True)
    _b, cmd = _qwen4(tmp_path / "vk")
    assert _ubatch_values(cmd) == [], cmd


def test_the_switch_modes():
    mode = llama_cpp_module._resident_ubatch_vk_uma_mode
    assert mode({}) == "auto"
    assert mode({_ENV: ""}) == "auto"
    for on in ("1", "on", "true", "yes"):
        assert mode({_ENV: on}) == "on"
    for off in ("0", "off", "false", "no", " 0 "):
        assert mode({_ENV: off}) == "off"


def test_rocm_large_apu_ids_match_the_name_or_arch(monkeypatch):
    import types

    props = {
        0: types.SimpleNamespace(name = "AMD Radeon 8060S Graphics", gcnArchName = "gfx1151"),
        1: types.SimpleNamespace(name = "AMD Radeon 890M Graphics", gcnArchName = "gfx1150"),
        2: types.SimpleNamespace(name = "AMD Radeon Graphics", gcnArchName = "gfx1151:xnack-"),
    }
    torch = types.SimpleNamespace(
        cuda = types.SimpleNamespace(device_count = lambda: 3, get_device_properties = props.get)
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    cls = llama_cpp_module.LlamaCppBackend
    monkeypatch.setattr(cls, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: {0, 1, 2}))
    monkeypatch.setattr(cls, "_resolve_visible_physical_ids", staticmethod(lambda: None))
    assert cls._rocm_large_apu_gpu_ids() == {0, 2}
