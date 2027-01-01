# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_llama_cpp_placement as placement  # noqa: E402
from test_llama_cpp_placement import (  # noqa: F401, E402
    _discrete_linux_host,
    _moe_cache_host,
)
from test_mapped_moe_cache_ram_paging import _QWEN4_IQ3, _low_ram_spilled_moe  # noqa: E402
from test_spilled_moe_auto_context import _flag  # noqa: E402

import core.inference.llama_cpp as lc  # noqa: E402

_QWEN4_Q4 = {**_QWEN4_IQ3, "size_gib": 34, "expert_gib": 20.4}


def _launch(
    tmp_path,
    monkeypatch,
    *,
    model = _QWEN4_Q4,
    guard = True,
    switch = None,
    avail_gib = 13,
    total_gib = 16,
    rocm = False,
    name = "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
    vram_mib = 14_913,
    vram_total_mib = 15_360,
    extra_args = None,
    sm = 75,
    wsl = False,
):
    monkeypatch.setattr(lc.LlamaCppBackend, "_single_cuda_gpu_sm", classmethod(lambda c, i: sm))
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    monkeypatch.setattr(lc, "_is_wsl", lambda: wsl)
    monkeypatch.delenv(lc._MOE_CACHE_LOWRAM_FIXED_ENV, raising = False)
    monkeypatch.setattr(lc.LlamaCppBackend, "_SYSMEM_FALLBACK_RISK", {})
    monkeypatch.setattr(lc, "_llama_lib_guards_mapped_experts", lambda _binary: guard)
    make = placement._moe_backend

    def named(path, **kwargs):
        backend, gguf = make(path, **kwargs)
        return backend, str(Path(gguf).replace(Path(gguf).with_name(name)))

    monkeypatch.setattr(placement, "_moe_backend", named)
    if switch is None:
        monkeypatch.delenv(lc._MOE_CACHE_SSD_ENV, raising = False)
    else:
        monkeypatch.setenv(lc._MOE_CACHE_SSD_ENV, switch)
    _backend, cmd = _low_ram_spilled_moe(
        tmp_path,
        monkeypatch,
        avail_mib = int(avail_gib * 1024),
        total_mib = int(total_gib * 1024),
        rocm = rocm,
        vram_mib = vram_mib,
        vram_total_mib = vram_total_mib,
        extra_args = extra_args,
        **model,
    )
    monkeypatch.setattr(placement, "_moe_backend", make)
    _launch.backend = _backend
    return _flag(cmd, "--moe-cache-mib"), cmd


_RTX_4060_TI = {"sm": 89, "vram_mib": 16_022, "vram_total_mib": 16_380}


@pytest.mark.parametrize(
    "pc",
    [
        {"avail_gib": 13},
        {"avail_gib": 10.5, "total_gib": 12.7},
        {"avail_gib": 11.3, "total_gib": 12.7},
        {**_RTX_4060_TI, "avail_gib": 12},
    ],
)
def test_q4_on_a_16gb_pc_gets_the_cache(tmp_path, _moe_cache_host, monkeypatch, pc):
    value, cmd = _launch(tmp_path, monkeypatch, **pc)
    assert value == "auto", cmd
    assert _launch.backend._moe_cache_ssd
    assert _flag(cmd, "--cache-ram") == "1024", cmd


@pytest.mark.parametrize(
    "case",
    [
        {"switch": "off"},
        {"guard": False},
        {"rocm": True},
        {"name": "Qwen4-35B-A3B-UD-Q5_K_XL.gguf"},
        {"avail_gib": 9},
        {"total_gib": 18},
        {"vram_mib": 11_800, "vram_total_mib": 12_282},
        {"vram_mib": 19_900, "vram_total_mib": 20_470},
        {"vram_mib": 23_000, "vram_total_mib": 24_564},
        {"vram_mib": 12_500},
        {"sm": 89, "vram_mib": 7_800, "vram_total_mib": 8_188},
        {"sm": 86},
        {"sm": 120, "vram_mib": 15_800, "vram_total_mib": 16_304},
        {"sm": None},
        {"wsl": True},
    ],
    ids = [
        "off",
        "no-guard-in-build",
        "rocm",
        "other-quant",
        "little-ram-free",
        "more-ram",
        "12gb-card",
        "20gb-card",
        "24gb-card",
        "card-in-use",
        "rtx40-8gb",
        "rtx30",
        "rtx50",
        "unknown-card",
        "wsl",
    ],
)
def test_todays_plan_stays(tmp_path, _moe_cache_host, monkeypatch, case):
    after, cmd = _launch(tmp_path, monkeypatch, **case)
    assert not _launch.backend._moe_cache_ssd
    before, today = _launch(tmp_path, monkeypatch, **{**case, "switch": "off"})
    assert after == before != "auto", cmd
    assert _flag(cmd, "--spec-type") == _flag(today, "--spec-type")


@pytest.mark.parametrize(
    "case", [{"name": "Qwen4-35B-A3B-UD-Q5_K_XL.gguf"}, {"avail_gib": 9}, {"sm": 86}]
)
def test_the_switch_drops_the_limits(tmp_path, _moe_cache_host, monkeypatch, case):
    value, cmd = _launch(tmp_path, monkeypatch, switch = "on", **case)
    assert value == "auto", cmd


@pytest.mark.parametrize("avail_gib", [6, 9, 12, 13, 15])
def test_iq3_keeps_todays_plan(tmp_path, _moe_cache_host, monkeypatch, avail_gib):
    iq3 = {"model": _QWEN4_IQ3, "name": "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"}
    before = _launch(tmp_path, monkeypatch, switch = "off", avail_gib = avail_gib, **iq3)[0]
    after, cmd = _launch(tmp_path, monkeypatch, avail_gib = avail_gib, **iq3)
    assert after == before, cmd


def test_a_fixed_cache_that_fits_ram_goes_first(tmp_path, _moe_cache_host, monkeypatch):
    pc = {"model": _QWEN4_IQ3, "avail_gib": 12, "total_gib": 15}
    card = {"sm": 120, "vram_mib": 15_800, "vram_total_mib": 16_304}
    before, cmd = _launch(tmp_path, monkeypatch, switch = "off", **pc, **card)
    assert before not in (None, "auto"), cmd
    after, cmd = _launch(tmp_path, monkeypatch, switch = "on", **pc, **card)
    assert after == before, cmd


def test_ample_ram_is_unchanged(tmp_path, _moe_cache_host, monkeypatch):
    off = _launch(tmp_path, monkeypatch, switch = "off", avail_gib = 58, total_gib = 64)[0]
    assert _launch(tmp_path, monkeypatch, avail_gib = 58, total_gib = 64)[0] == off


def test_guard_marker(tmp_path):
    (tmp_path / "libllama.so.1.1.1").write_bytes(b"\x7fELF\0LLAMA_MOE_CACHE_MAP_FIT\0")
    (tmp_path / "libllama.so.1").symlink_to("libllama.so.1.1.1")
    server = tmp_path / "llama-server"
    server.write_bytes(b"\x7fELF")
    assert lc._llama_lib_guards_mapped_experts(str(server))
    assert not lc._llama_lib_guards_mapped_experts(None)


@pytest.mark.parametrize(
    "ram_gib, name, want",
    [
        (16, "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", True),
        (16, "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", False),
        (32, "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", False),
    ],
)
def test_the_guard_is_set_only_for_the_auto_launch_of_this_case(monkeypatch, ram_gib, name, want):
    auto = ["llama-server", "-m", "/m/" + name, "--moe-cache-mib", "auto"]
    monkeypatch.setattr(
        lc.LlamaCppBackend, "_host_memory_capacity_mib", staticmethod(lambda: ram_gib * 1024)
    )
    monkeypatch.delenv(lc._MOE_CACHE_SSD_ENV, raising = False)
    assert lc._moe_cache_ssd_launch(auto, {}) is want
    monkeypatch.setenv(lc._MOE_CACHE_SSD_ENV, "off")
    assert not lc._moe_cache_ssd_launch(auto, {})
    monkeypatch.setenv(lc._MOE_CACHE_SSD_ENV, "on")
    assert lc._moe_cache_ssd_launch(auto, {})
    assert not lc._moe_cache_ssd_launch([*auto, "--moe-cache-mib", "3840"], {})
    assert not lc._moe_cache_ssd_launch([*auto, "--load-mode", "none"], {})
    row = next(r for r in lc._PIN_OPT_INS if r.env == "LLAMA_MOE_CACHE_MAP_FIT")
    assert row.when is lc._moe_cache_ssd_launch


@pytest.mark.parametrize(
    "case, want",
    [({}, "1024"), ({"switch": "off"}, None), ({"extra_args": ["--ubatch-size", "512"]}, "512")],
)
def test_prompts_use_the_measured_micro_batch(tmp_path, _moe_cache_host, monkeypatch, case, want):
    monkeypatch.setattr(lc, "_moe_spill_raise_keeps_experts", lambda *a, **k: False)
    monkeypatch.setattr(lc, "_MOE_SPILL_CACHE_MIN_KEPT", 2.0)
    monkeypatch.setattr(lc, "_MOE_SPILL_CACHE_MIN_KEPT_LEGACY", 2.0)
    monkeypatch.setattr(lc, "_MOE_SPILL_CACHE_PARTIAL_MIN_KEPT", 2.0)
    value, cmd = _launch(tmp_path, monkeypatch, **case)
    assert (
        value == (None if case.get("switch") else "auto") and _flag(cmd, "--ubatch-size") == want
    ), cmd


@pytest.mark.parametrize(
    "vram_mib, total_mib", [(14_300, 16_311), (14_807, 14_912), (14_913, 15_360), (15_200, 16_380)]
)
@pytest.mark.parametrize("avail_gib", [10, 11, 12, 13, 15])
def test_context_slots_and_drafter_stay(
    tmp_path, _moe_cache_host, monkeypatch, vram_mib, total_mib, avail_gib
):
    case = {"vram_mib": vram_mib, "vram_total_mib": total_mib, "avail_gib": avail_gib}
    _value, today = _launch(tmp_path, monkeypatch, switch = "off", **case)
    value, cmd = _launch(tmp_path, monkeypatch, **case)
    assert value == "auto", cmd
    for flag in ("-c", "--parallel", "--spec-type", "--fit-target"):
        assert _flag(cmd, flag) == _flag(today, flag), (flag, today, cmd)


def test_a_typed_prompt_cache_wins(tmp_path, _moe_cache_host, monkeypatch):
    value, cmd = _launch(tmp_path, monkeypatch, extra_args = ["--cache-ram", "256"])
    assert value == "auto" and _flag(cmd, "--cache-ram") == "256", cmd


@pytest.mark.parametrize("env", ["UNSLOTH_MOE_CACHE_MAP_FIT", "LLAMA_MOE_CACHE_MAP_FIT"])
def test_no_cache_without_the_guard(tmp_path, monkeypatch, env):
    (tmp_path / "libllama.so.1.1.1").write_bytes(b"\x7fELF\0LLAMA_MOE_CACHE_MAP_FIT\0")
    (tmp_path / "libllama.so.1").symlink_to("libllama.so.1.1.1")
    (tmp_path / "llama-server").write_bytes(b"\x7fELF")
    assert lc._llama_lib_guards_mapped_experts(str(tmp_path / "llama-server"))
    monkeypatch.setenv(env, "0")
    assert not lc._llama_lib_guards_mapped_experts(str(tmp_path / "llama-server"))


@pytest.mark.parametrize(
    "planned, switches, want",
    [
        (True, {}, True),
        (False, {}, False),
        (False, {"UNSLOTH_MOE_CACHE_SSD": "1"}, True),
        (False, {"UNSLOTH_MOE_CACHE_MAP_FIT": "1"}, True),
        (True, {"UNSLOTH_MOE_CACHE_MAP_FIT": "0"}, False),
    ],
)
def test_a_typed_cache_on_another_card_starts_as_before(
    tmp_path, monkeypatch, planned, switches, want
):
    (tmp_path / "libllama.so").write_bytes(b"\x7fELF\0LLAMA_MOE_CACHE_MAP_FIT\0")
    server = tmp_path / "llama-server"
    server.write_bytes(b"\x7fELF")
    monkeypatch.setattr(
        lc.LlamaCppBackend, "_host_memory_capacity_mib", staticmethod(lambda: 16 * 1024)
    )
    for name in ("UNSLOTH_MOE_CACHE_SSD", "UNSLOTH_MOE_CACHE_MAP_FIT", "LLAMA_MOE_CACHE_MAP_FIT"):
        monkeypatch.delenv(name, raising = False)
    for name, value in switches.items():
        monkeypatch.setenv(name, value)
    backend = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
    backend._architecture = "qwen4exp"
    backend._mtp_draft_gpu_backend = lambda _binary: "cuda"
    backend._moe_cache_ssd = planned
    model = "/m/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    cmd = [str(server), "-m", model, "--moe-cache-mib", "auto"]
    env = backend._pin_opt_in_spawn_env(cmd, {}, (0,)) or {}
    assert (env.get("LLAMA_MOE_CACHE_MAP_FIT") == "1") is want


@pytest.mark.parametrize(
    "case, want",
    [
        ({**_RTX_4060_TI, "avail_gib": 13.5}, False),
        ({**_RTX_4060_TI, "avail_gib": 13.5, "switch": "on"}, True),
        ({**_RTX_4060_TI, "avail_gib": 10.5}, True),
        ({"avail_gib": 13.5}, True),
    ],
    ids = ["rtx40-keeps-its-drafter", "rtx40-switch", "rtx40-less-ram", "t4"],
)
def test_experts_that_fit_in_ram_need_no_cache(tmp_path, _moe_cache_host, monkeypatch, case, want):
    model = {**_QWEN4_Q4, "size_gib": 31}
    value, cmd = _launch(
        tmp_path, monkeypatch, model = model, extra_args = ["-c", "8192"], total_gib = 16, **case
    )
    assert (value == "auto") is want, cmd
    assert _launch.backend._moe_cache_ssd is want
    if want:
        assert _flag(cmd, "--ubatch-size") == "1024", cmd


@pytest.mark.parametrize("sm, card_mib", [(75, (14_913, 15_360)), (89, (16_022, 16_380))])
@pytest.mark.parametrize(
    "planned, lib, env, want",
    [
        (True, b"LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB", {}, "288"),
        (False, b"LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB", {}, None),
        (True, b"LLAMA_MOE_CACHE_MAP_FIT", {}, None),
        (
            True,
            b"LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB",
            {"LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB": "0"},
            "0",
        ),
    ],
    ids = ["cache", "other-launch", "older-llama.cpp", "typed"],
)
def test_a_long_prompt_leaves_room_on_the_card(
    tmp_path, monkeypatch, sm, card_mib, planned, lib, env, want
):
    (tmp_path / "libllama.so").write_bytes(b"\x7fELF\0" + lib + b"\0")
    server = tmp_path / "llama-server"
    server.write_bytes(b"\x7fELF")
    backend = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
    backend._architecture = "qwen4exp"
    backend._mtp_draft_gpu_backend = lambda _binary: "cuda"
    backend._single_cuda_gpu_sm = lambda _gpu: sm
    backend._detected_gpu_free_mib, backend._detected_gpu_total_mib = ((x,) for x in card_mib)
    backend._moe_cache_ssd = planned
    model = "/m/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    cmd = [str(server), "-m", model, "--moe-cache-mib", "auto", "--fit-target", "512"]
    got = {**env, **(backend._pin_opt_in_spawn_env(cmd, env, (0,)) or {})}
    assert got.get("LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB") == want
