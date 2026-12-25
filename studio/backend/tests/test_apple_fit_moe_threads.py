# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Studio's --fit on spilled-MoE launches on an M5 Max engage _apple_cpu_moe_threads
(Super + Performance // 2) without affecting other chips, resident or dense loads."""

from __future__ import annotations

import sys
import zoneinfo  # noqa: F401 -- load before darwin platform monkeypatch

import psutil  # noqa: F401 -- same, or a later test finds it half imported
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_apple_cpu_moe_threads as afc  # noqa: E402
import test_metal_explicit_context_guard as g  # noqa: E402
import core.inference.llama_cpp as lc  # noqa: E402
import utils.hardware.hardware as hardware  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

GIB = 1024**3
MIB = 1024**2


def _named(chip, brand):
    return {**chip, "machdep.cpu.brand_string": brand}


M5_MAX = _named(afc.M5_MAX, "Apple M5 Max")
M5_PRO_15 = _named(afc.M5_PRO_15, "Apple M5 Pro")
M5_PRO_18 = _named(afc.M5_PRO_18, "Apple M5 Pro")
M4_MAX = _named(afc.M4_MAX, "Apple M4 Max")


@pytest.fixture(autouse = True)
def _clean_env(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio_home"))
    for name in (
        lc.APPLE_FAST_CORES_ENV,
        lc.APPLE_FIT_MOE_THREADS_ENV,
        "UNSLOTH_CPU_THREADS",
        "UNSLOTH_APPLE_SPILLED_MOE_CTX",
    ):
        monkeypatch.delenv(name, raising = False)
    # Set --threads for the PC that runs the tests: a CI runner with 2 cores and SMT.
    monkeypatch.setattr(lc, "_small_smt_host_threads", lambda *_a, **_k: None)


def _flag(cmd, *names):
    hit = None
    for i, tok in enumerate(cmd):
        if tok in names and i + 1 < len(cmd):
            hit = cmd[i + 1]
    return hit


def _launch_mac_moe(
    tmp_path,
    monkeypatch,
    *,
    chip,
    weights_gib: float,
    expert_gib: float,
    embd_gib: float = 0.0,
    budget_mib: int = 110_100,
    wired_mib: int | None = None,
    n_experts: int = 256,
    n_ctx: int = 0,
    kv_per_token: int = 12_800,
    extra_args = None,
    working_set_mib: int = 0,
):
    monkeypatch.setattr(lc.sys, "platform", "darwin")
    monkeypatch.setattr(lc, "_apple_sysctl", afc._fake_sysctl(chip))
    monkeypatch.setattr(
        hardware, "_metal_recommended_working_set_bytes", lambda *a, **k: working_set_mib * MIB
    )
    backend = LlamaCppBackend()
    backend._n_experts = n_experts
    named = {"per_layer_token_embd.weight": int(embd_gib * GIB)} if embd_gib > 0 else {}
    backend._gguf_tensor_scan = lambda _p: (
        "qwen4exp",
        named,
        int(expert_gib * GIB) if n_experts > 1 else 0,
    )
    backend._metal_demand_paged_embedding_bytes = lambda *a, **k: int(embd_gib * GIB)
    backend._apple_lookup_table_discount = lambda embd, *a, **k: embd
    out = g._launch(
        tmp_path,
        monkeypatch,
        n_ctx = n_ctx,
        backend = backend,
        real_fit = True,
        budget_bytes = budget_mib * MIB,
        wired_bytes = (budget_mib if wired_mib is None else wired_mib) * MIB,
        weights_bytes = int(weights_gib * GIB),
        kv_per_token = kv_per_token,
        native = 1_048_576,
        extra_args = extra_args,
    )
    return out["cmd"]


def test_deepseek_spilled_moe_on_128gb_m5_max_emits_12_threads(tmp_path, monkeypatch):
    cmd = _launch_mac_moe(
        tmp_path,
        monkeypatch,
        chip = M5_MAX,
        weights_gib = 217.9,
        expert_gib = 106.0,
        embd_gib = 103.5,
        budget_mib = 93_585,
        wired_mib = 110_100,
    )
    assert _flag(cmd, "--fit") == "on", cmd
    assert _flag(cmd, "--threads") == "12", cmd


@pytest.mark.parametrize(
    "chip, working_set_mib, weights_gib, embd_gib, switch, expected",
    [
        (M5_MAX, 27_648, 54.0, 0.0, None, "12"),
        (M5_PRO_15, 18_432, 34.5, 11.0, None, None),
        (M5_PRO_18, 18_432, 34.5, 11.0, None, None),
        (_named(afc.M5_MAX, "Apple M6 Max"), 27_648, 54.0, 0.0, None, None),
        (afc.M5_MAX, 27_648, 54.0, 0.0, None, None),
        (M5_PRO_15, 18_432, 34.5, 11.0, "on", "10"),
        (M5_PRO_18, 18_432, 34.5, 11.0, "on", "12"),
        (M4_MAX, 27_648, 54.0, 0.0, "on", None),
    ],
    ids = [
        "m5_max",
        "m5_pro_15",
        "m5_pro_18",
        "m6_max",
        "no_name",
        "pro_15_on",
        "pro_18_on",
        "m4_on",
    ],
)
def test_spilled_moe_takes_the_fast_cores_on_an_m5_max_only(
    tmp_path, monkeypatch, chip, working_set_mib, weights_gib, embd_gib, switch, expected
):
    if switch:
        monkeypatch.setenv(lc.APPLE_FIT_MOE_THREADS_ENV, switch)
    cmd = _launch_mac_moe(
        tmp_path,
        monkeypatch,
        chip = chip,
        weights_gib = weights_gib,
        expert_gib = 20.4,
        embd_gib = embd_gib,
        budget_mib = int(working_set_mib * 0.85),
        wired_mib = working_set_mib,
    )
    assert _flag(cmd, "--threads") == expected, cmd


def test_resident_qwen4_on_128gb_m5_max_keeps_default_6_threads(tmp_path, monkeypatch):
    # Matches 0685 M5 Max 128 GB: Qwen4-35B-A3B fits Metal in full at 262K, so --threads stays unset.
    cmd = _launch_mac_moe(
        tmp_path,
        monkeypatch,
        chip = M5_MAX,
        weights_gib = 34.5,
        expert_gib = 20.4,
        embd_gib = 11.0,
        budget_mib = 93_585,
        wired_mib = 110_100,
    )
    assert _flag(cmd, "--threads") is None, cmd


@pytest.mark.parametrize("wired_mib, expected", [(60_000, None), (18_432, "12")])
def test_gpu_memory_of_other_apps_is_counted_once(tmp_path, monkeypatch, wired_mib, expected):
    # The rest of the 110,100 MiB working set is wired by other apps: the model fits beside 50 GB, not beside 90 GB.
    cmd = _launch_mac_moe(
        tmp_path,
        monkeypatch,
        chip = M5_MAX,
        weights_gib = 23.5,
        expert_gib = 20.4,
        budget_mib = int(wired_mib * 0.85),
        wired_mib = wired_mib,
        working_set_mib = 110_100,
    )
    assert _flag(cmd, "--threads") == expected, cmd


def test_spilled_dense_model_keeps_default_threads(tmp_path, monkeypatch):
    cmd = _launch_mac_moe(
        tmp_path,
        monkeypatch,
        chip = M5_MAX,
        weights_gib = 36.0,
        expert_gib = 0.0,
        budget_mib = int(18_432 * 0.85),
        wired_mib = 18_432,
        n_experts = 0,
    )
    assert _flag(cmd, "--threads") is None, cmd


def test_m4_max_without_super_tier_stays_unchanged(tmp_path, monkeypatch):
    cmd = _launch_mac_moe(
        tmp_path,
        monkeypatch,
        chip = M4_MAX,
        weights_gib = 217.9,
        expert_gib = 106.0,
        embd_gib = 103.5,
        budget_mib = 93_585,
        wired_mib = 110_100,
    )
    assert _flag(cmd, "--threads") is None, cmd


@pytest.mark.parametrize(
    "switch",
    [lc.APPLE_FAST_CORES_ENV, lc.APPLE_FIT_MOE_THREADS_ENV],
)
def test_kill_switches_restore_stock_unset_threads(tmp_path, monkeypatch, switch):
    monkeypatch.setenv(switch, "0")
    cmd = _launch_mac_moe(
        tmp_path,
        monkeypatch,
        chip = M5_MAX,
        weights_gib = 217.9,
        expert_gib = 106.0,
        embd_gib = 103.5,
        budget_mib = 93_585,
        wired_mib = 110_100,
    )
    assert _flag(cmd, "--threads") is None, cmd


def test_explicit_user_zero_cpu_moe_is_not_overridden(tmp_path, monkeypatch):
    cmd = _launch_mac_moe(
        tmp_path,
        monkeypatch,
        chip = M5_MAX,
        weights_gib = 217.9,
        expert_gib = 106.0,
        embd_gib = 103.5,
        budget_mib = 93_585,
        wired_mib = 110_100,
        extra_args = ["--n-cpu-moe", "0"],
    )
    assert _flag(cmd, "--threads") is None, cmd
