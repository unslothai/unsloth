# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _TESTS_DIR.parent
for _p in (str(_BACKEND_DIR), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402
import core.inference.llama_cpp as lc  # noqa: E402

SWITCH = lc._RESIDENT_MOE_UBATCH_EXT_ENV


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    for key in (SWITCH, lc._NEMOCHONK_UBATCH_ENV, lc._GEMMA4_UBATCH_ENV):
        monkeypatch.delenv(key, raising = False)


def test_entry_lookup_respects_switch_and_expert_floor():
    assert lc._resident_moe_ubatch_entry("nemochonk", env = {}) is None
    assert lc._resident_moe_ubatch_entry("gemma4", n_experts = 128, env = {}) is None
    on_env = {SWITCH: "1"}
    assert lc._resident_moe_ubatch_entry("nemochonk", env = on_env) == (
        2048,
        "NemoChonk",
        "UNSLOTH_NEMOCHONK_UBATCH",
    )
    assert lc._resident_moe_ubatch_entry("gemma4", n_experts = 128, env = on_env) == (
        2048,
        "Gemma 4",
        "UNSLOTH_GEMMA4_UBATCH",
    )
    assert lc._resident_moe_ubatch_entry("gemma4", n_experts = 0, env = on_env) is None
    assert lc._resident_moe_ubatch_entry("gemma4", n_experts = 8, env = on_env) is None
    assert lc._resident_moe_ubatch_entry("qwen4exp", env = {})[0] == 2048
    assert lc._resident_moe_ubatch_entry("inkling2", env = {})[0] == 1024
    # The Spark Windows default-on cell admits Gemma-4 MoE only, never NemoChonk.
    assert (
        lc._resident_moe_ubatch_entry("gemma4", n_experts = 128, env = {}, ext_default = True)[0] == 2048
    )
    assert lc._resident_moe_ubatch_entry("nemochonk", env = {}, ext_default = True) is None


def test_spark_win_default_cell_needs_windows_integrated_gpu_and_unset_switch():
    def default(
        arch = "gemma4",
        n = 128,
        shared = True,
        env = None,
        windows = True,
    ):
        return lc._resident_moe_ubatch_spark_win_default(
            arch, n, integrated_all_shared = shared, env = {} if env is None else env, windows = windows
        )

    assert default()
    assert not default(windows = False)  # Gemma 4 on DGX Spark Linux stays opt-in
    assert not default(shared = False)
    assert not default(n = 8)
    assert not default(arch = "nemochonk")
    assert default(arch = "qwen4exp", n = 256)
    assert default(arch = "qwen4exp", n = 256, windows = False)
    assert not default(arch = "qwen35moe", n = 256, windows = False)
    assert not default(arch = "qwen4exp", n = 256, shared = False, windows = False)
    assert not default(arch = "qwen4exp", n = 256, env = {SWITCH: "0"}, windows = False)
    assert not default(arch = "qwen4exp", n = 256, shared = False)
    assert not default(arch = "qwen4exp", n = 256, env = {SWITCH: "0"})
    assert not default(env = {SWITCH: "0"})
    # =1 is the explicit opt-in path, not the default cell.
    assert not default(env = {SWITCH: "1"})


def _run_harness_cells(
    tmp_path: Path, group: str, cells: list[dict], extra_env: dict[str, str]
) -> dict:
    H.needs_fork()
    models_dir = tmp_path / "models"
    if not models_dir.exists():
        H.materialize(str(models_dir))
    cdir = tmp_path / f"run_{group}_{len(list(tmp_path.iterdir()))}"
    cdir.mkdir(parents = True, exist_ok = True)
    spec = cdir / "cells.json"
    spec.write_text(json.dumps(cells), encoding = "utf-8")
    env = dict(os.environ)
    env["LAUNCH_PLAN_ENV"] = json.dumps(extra_env)
    cmd = [
        sys.executable,
        str(_TESTS_DIR / "_launch_plan_harness.py"),
        "--group",
        group,
        "--cells",
        str(spec),
        "--models",
        str(models_dir),
        "--workdir",
        str(cdir),
        "-j",
        "1",
    ]
    res = subprocess.run(cmd, capture_output = True, text = True, env = env, timeout = 300)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    loaded = json.loads((cdir / "results.json").read_text(encoding = "utf-8"))
    return {cid: (row, H.summary(row, str(models_dir))) for cid, row in loaded.items()}


def test_gb10_linux_and_96gb_nemochonk_and_gemma4_ubatch_without_context_loss(tmp_path):
    linux_cells = [
        dict(
            id = "cuda-linux|nemochonk_95b_a7b_q4kxl|v96|g4|r64|auto",
            group = "cuda-linux",
            model = "nemochonk_95b_a7b_q4kxl",
            vram_gb = 96,
            gen = 4,
            ram_gb = 64,
            profile = "auto",
        ),
        dict(
            id = "cuda-linux|nemochonk_95b_a7b_q4kxl|v110|g4|r128|gb10_linux",
            group = "cuda-linux",
            model = "nemochonk_95b_a7b_q4kxl",
            vram_gb = 110,
            gen = 4,
            ram_gb = 128,
            profile = "gb10_linux",
        ),
        dict(
            id = "cuda-linux|qwen4_35b_a3b_q4kxl|v110|g4|r128|gb10_linux",
            group = "cuda-linux",
            model = "qwen4_35b_a3b_q4kxl",
            vram_gb = 110,
            gen = 4,
            ram_gb = 128,
            profile = "gb10_linux",
        ),
        dict(
            id = "cuda-linux|gemma4_26b_a4b_q4kxl|v110|g4|r128|gb10_linux",
            group = "cuda-linux",
            model = "gemma4_26b_a4b_q4kxl",
            vram_gb = 110,
            gen = 4,
            ram_gb = 128,
            profile = "gb10_linux",
        ),
        dict(
            id = "cuda-linux|gemma4_26b_a4b_q4kxl|v32|g4|r32|auto",
            group = "cuda-linux",
            model = "gemma4_26b_a4b_q4kxl",
            vram_gb = 32,
            gen = 4,
            ram_gb = 32,
            profile = "auto",
        ),
        dict(
            id = "cuda-linux|gemma4_26b_a4b_q4kxl|v24|g4|r32|auto",
            group = "cuda-linux",
            model = "gemma4_26b_a4b_q4kxl",
            vram_gb = 24,
            gen = 4,
            ram_gb = 32,
            profile = "auto",
        ),
    ]
    stock = _run_harness_cells(tmp_path, "cuda-linux", linux_cells, {})
    for cid in (
        "cuda-linux|nemochonk_95b_a7b_q4kxl|v96|g4|r64|auto",
        "cuda-linux|nemochonk_95b_a7b_q4kxl|v110|g4|r128|gb10_linux",
        "cuda-linux|qwen4_35b_a3b_q4kxl|v110|g4|r128|gb10_linux",
    ):
        assert "ub=-" in stock[cid][1], (cid, stock[cid][1])

    forced_off = _run_harness_cells(tmp_path, "cuda-linux", linux_cells, {SWITCH: "0"})
    for cell in linux_cells:
        cid = cell["id"]
        assert stock[cid][1] == forced_off[cid][1], (cid, stock[cid][1], forced_off[cid][1])
    gb10_gemma = "cuda-linux|gemma4_26b_a4b_q4kxl|v110|g4|r128|gb10_linux"
    assert H.flag(stock[gb10_gemma][0]["argv"], "-ub", "--ubatch-size") != "2048", stock[
        gb10_gemma
    ][1]

    on = _run_harness_cells(tmp_path, "cuda-linux", linux_cells, {SWITCH: "1"})
    for cid in (
        "cuda-linux|nemochonk_95b_a7b_q4kxl|v96|g4|r64|auto",
        "cuda-linux|nemochonk_95b_a7b_q4kxl|v110|g4|r128|gb10_linux",
        "cuda-linux|qwen4_35b_a3b_q4kxl|v110|g4|r128|gb10_linux",
        "cuda-linux|gemma4_26b_a4b_q4kxl|v110|g4|r128|gb10_linux",
        "cuda-linux|gemma4_26b_a4b_q4kxl|v32|g4|r32|auto",
    ):
        stock_ctx = H.flag(stock[cid][0]["argv"], "-c", "--ctx-size")
        on_ctx = H.flag(on[cid][0]["argv"], "-c", "--ctx-size")
        on_ub = H.flag(on[cid][0]["argv"], "-ub", "--ubatch-size")
        assert on_ctx == stock_ctx, (cid, on_ctx, stock_ctx)
        assert on_ub in ("1024", "2048"), (cid, on[cid][1])

    # 24 GB vision Gemma-4 preserves #24602 (ub=1120, --spec-draft-n-ubatch 64, c=164096).
    assert (
        on["cuda-linux|gemma4_26b_a4b_q4kxl|v24|g4|r32|auto"][1]
        == stock["cuda-linux|gemma4_26b_a4b_q4kxl|v24|g4|r32|auto"][1]
    )


def _spark_win_cell(model: str, profile: str = "spark_win") -> dict:
    return dict(
        id = f"cuda-win|{model}|v110|g4|r64|{profile}",
        group = "cuda-win",
        model = model,
        vram_gb = 110,
        gen = 4,
        ram_gb = 64,
        profile = profile,
    )


def _spark_now() -> dict:
    return {
        k: v
        for k, v in H.PROFILES["spark_win"].items()
        if k not in ("hide", "prebuilt", "release_tag") and not k.endswith("_lib")
    }


def test_spark_win_qwen4_commit_floor_counts_what_the_plan_misses():
    # MiB left on an RTX Spark at 399,616 tokens.
    planned, measured = 7227, 4826
    floor = lc._SPARK_WIN_UBATCH_COMMIT_LEFT_MIB
    assert floor <= planned
    assert floor - (planned - measured) >= 4096


def test_spark_win_qwen4_manual_context_keeps_the_commit_floor(tmp_path):
    profiles = {
        f"spark_{ctx}": {
            **_spark_now(),
            "ctx": ctx,
            "commit_mib": (52000, 71577),
            "avail_mib": 52199,
        }
        for ctx in (131072, 262144)
    }
    cells = [_spark_win_cell("qwen4_35b_a3b_q4kxl", name) for name in profiles]
    (plans,) = H.plan_variants(tmp_path, [(cells, {}, {"LAUNCH_PLAN_RELEASE": "1"})], profiles)
    roomy, tight = (plans[c["id"]][2] for c in cells)
    assert H.flag(roomy, "-ub", "--ubatch-size") == "4096"
    # 4096 and 2048 fit too, but would leave Windows under 4 GiB.
    assert H.flag(tight, "-ub", "--ubatch-size") == "1024"
    assert H.flag(tight, "-c", "--ctx-size") == "262144"


def test_spark_win_qwen4_takes_4096_at_the_same_context(tmp_path):
    profile = _spark_now()
    cell = _spark_win_cell("qwen4_35b_a3b_q4kxl", "spark_now")
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    plans = H.plan_variants(
        tmp_path,
        [([cell], {}, release), ([cell], {lc._QWEN4_UBATCH_ENV: "0"}, release)],
        {"spark_now": profile},
    )
    now, off = (p[cell["id"]][2] for p in plans)
    assert H.flag(now, "-ub", "--ubatch-size") == "4096"
    assert int(H.flag(now, "-b", "--batch-size")) >= 4096
    assert H.flag(now, "--spec-draft-n-ubatch") == "512"
    assert H.flag(off, "-ub", "--ubatch-size") is None
    assert 0 <= int(H.flag(now, "-c", "--ctx-size")) - int(H.flag(off, "-c", "--ctx-size")) <= 1024
    for flag in ("--parallel", "--fit", "--spec-type", "--spec-draft-n-max", "--cache-ram"):
        assert H.flag(now, flag) == H.flag(off, flag), flag


def test_spark_win_qwen36_only_changes_the_micro_batch(tmp_path):
    cell = _spark_win_cell("qwen36_35b_a3b_q4kxl", "spark_now")
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    plans = H.plan_variants(
        tmp_path,
        [([cell], {}, release), ([cell], {"UNSLOTH_QWEN36_UBATCH": "0"}, release)],
        {"spark_now": _spark_now()},
    )
    now, off = (list(p[cell["id"]][2]) for p in plans)
    assert H.flag(now, "-ub", "--ubatch-size") == "4096"
    assert H.flag(off, "-ub", "--ubatch-size") is None
    for flag in ("-c", "--parallel", "--fit", "--spec-type", "--cache-ram", "--ctx-checkpoints"):
        assert H.flag(now, flag) == H.flag(off, flag), flag


def test_spark_win_qwen36_takes_less_rather_than_context(tmp_path):
    # With 42 GB left to promise, 4096 made Auto cut 262144 tokens to 236288.
    busy = {**_spark_now(), "avail_mib": 43000, "commit_mib": (42000, 69612)}
    cell = _spark_win_cell("qwen36_35b_a3b_mtp_q4kxl", "spark_busy")
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    plans = H.plan_variants(
        tmp_path,
        [([cell], {}, release), ([cell], {"UNSLOTH_QWEN36_UBATCH": "0"}, release)],
        {"spark_busy": busy},
    )
    now, off = (p[cell["id"]][2] for p in plans)
    assert H.flag(now, "-c", "--ctx-size") == H.flag(off, "-c", "--ctx-size") == "262144"
    assert int(H.flag(now, "-ub", "--ubatch-size") or 512) < 4096


def _dgx_spark(avail_mib: int, **extra) -> dict:
    return {
        **{
            k: v
            for k, v in H.PROFILES["gb10_linux"].items()
            if k not in ("hide", "prebuilt", "release_tag") and not k.endswith("_lib")
        },
        "avail_mib": avail_mib,
        "free_mib": avail_mib,
        **extra,
    }


def test_dgx_spark_qwen4_only_changes_the_micro_batch(tmp_path):
    profiles = {f"dgx_{gb}": _dgx_spark(gb * 1024) for gb in (32, 40, 48, 56, 64, 72, 80, 96, 115)}
    profiles["dgx_ctx"] = _dgx_spark(115 * 1024, ctx = 131072)
    cells = [
        dict(
            id = f"cuda-linux|qwen4_35b_a3b_q4kxl|v110|g4|r128|{name}",
            group = "cuda-linux",
            model = "qwen4_35b_a3b_q4kxl",
            vram_gb = 110,
            gen = 4,
            ram_gb = 128,
            profile = name,
        )
        for name in profiles
    ]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    now, off = H.plan_variants(
        tmp_path, [(cells, {}, release), (cells, {lc._QWEN4_UBATCH_ENV: "0"}, release)], profiles
    )
    taken = {}
    for cell in cells:
        a, b = (list(p[cell["id"]][2]) for p in (now, off))
        taken[cell["profile"]] = int(H.flag(a, "-ub", "--ubatch-size") or 512)
        assert H.flag(b, "-ub", "--ubatch-size") is None
        for flag in ("-c", "--parallel", "--fit", "--spec-type", "--spec-draft-n-max"):
            assert H.flag(a, flag) == H.flag(b, flag), (cell["profile"], flag)
    # From 80 GB down, the plan with 4096 would leave less than the floor, so the launch keeps 512.
    assert taken["dgx_96"] == taken["dgx_115"] == taken["dgx_ctx"] == 4096
    assert {taken[f"dgx_{gb}"] for gb in (32, 40, 48, 56, 64, 72, 80)} == {512}


@pytest.mark.parametrize("platform, left", [("linux", 60000 - 50000), ("win32", 0)])
def test_ram_left_without_a_commit_limit(monkeypatch, platform, left):
    B = lc.LlamaCppBackend
    monkeypatch.setattr(lc.sys, "platform", platform)
    monkeypatch.setattr(B, "_WINDOWS_COMMIT_FREE_MIB", {})
    monkeypatch.setattr(B, "_available_system_memory_mib", staticmethod(lambda: 60000))
    got = B._windows_commit_after_trim_mib(
        object.__new__(B), [(0, 1, 1)], 50000, short_mib = 0, slack_mib = 0, trimmable_mib = 0
    )
    assert got == left


def test_qwen36_keeps_its_launch_off_the_spark():
    def default(
        windows,
        shared,
        env = {},
    ):
        return lc._resident_moe_ubatch_spark_win_default(
            "qwen35moe", 256, integrated_all_shared = shared, env = env, windows = windows
        )

    assert default(True, True)
    assert not default(False, True)
    assert not default(True, False)
    assert not default(True, True, {lc._RESIDENT_MOE_UBATCH_EXT_ENV: "0"})
    assert lc._resident_moe_ubatch_entry("qwen35moe", n_experts = 256) is None


@pytest.mark.parametrize(
    "commit, need, short, slack, trimmable, left",
    [
        (56000, 52039, 3896, 0, 9000, 7857),
        (56000, 52039, 3896, 0, 1000, 4961),
        (56000, 48000, 4096, 5000, 9000, 8000),
    ],
)
def test_commit_left_after_auto_gives_context_back(
    monkeypatch, commit, need, short, slack, trimmable, left
):
    B = lc.LlamaCppBackend
    monkeypatch.setattr(B, "_WINDOWS_COMMIT_FREE_MIB", {} if commit is None else {0: commit})
    monkeypatch.setattr(B, "_available_system_memory_mib", staticmethod(lambda: 60000))
    assert (
        B._windows_commit_after_trim_mib(
            object.__new__(B),
            [(0, 1, 1)],
            need,
            short_mib = short,
            slack_mib = slack,
            trimmable_mib = trimmable,
        )
        == left
    )


def test_spark_win_gemma4_default_on_and_preserves_commit_saturated_auto_ctx(tmp_path):
    win_cells = [
        dict(
            id = f"cuda-win|{model}|v110|g4|r64|spark_win",
            group = "cuda-win",
            model = model,
            vram_gb = 110,
            gen = 4,
            ram_gb = 64,
            profile = "spark_win",
        )
        for model in (
            "gemma4_26b_a4b_q4kxl",
            "qwen4_35b_a3b_q4kxl",
            "inkling2_mini_q4kxl",
            "inkling2_mini_q4kxl_dspark",
        )
    ]
    default = _run_harness_cells(tmp_path, "cuda-win", win_cells, {})
    off = _run_harness_cells(tmp_path, "cuda-win", win_cells, {SWITCH: "0"})
    on = _run_harness_cells(tmp_path, "cuda-win", win_cells, {SWITCH: "1"})
    gemma_cid = "cuda-win|gemma4_26b_a4b_q4kxl|v110|g4|r64|spark_win"
    for cell in win_cells:
        cid = cell["id"]
        assert "ub=-" in off[cid][1], (cid, off[cid][1])
        off_ctx = H.flag(off[cid][0]["argv"], "-c", "--ctx-size")
        for plan in (default, on):
            ctx = H.flag(plan[cid][0]["argv"], "-c", "--ctx-size")
            assert ctx == off_ctx or ("qwen4" in cid and int(ctx) > int(off_ctx))
        if cid != gemma_cid and "qwen4" not in cid:
            assert default[cid][1] == off[cid][1], (cid, default[cid][1], off[cid][1])
    for plans in (default, on):
        assert H.flag(plans[gemma_cid][0]["argv"], "-ub", "--ubatch-size") == "2048", plans[
            gemma_cid
        ][1]
    gemma_off = _run_harness_cells(
        tmp_path, "cuda-win", [win_cells[0]], {lc._GEMMA4_UBATCH_ENV: "0"}
    )
    assert gemma_off[gemma_cid][1] == off[gemma_cid][1]
    for sat_model in ("inkling2_mini_q4kxl", "inkling2_mini_q4kxl_dspark"):
        sat_cid = f"cuda-win|{sat_model}|v110|g4|r64|spark_win"
        assert H.flag(on[sat_cid][0]["argv"], "-ub", "--ubatch-size") is None, on[sat_cid][1]


def test_spark_win_gemma4_raise_log_names_the_ext_switch(tmp_path, monkeypatch):
    monkeypatch.setenv("LAUNCH_PLAN_LOG_LEVEL", "INFO")
    cell = dict(
        id = "cuda-win|gemma4_26b_a4b_q4kxl|v110|g4|r64|spark_win",
        group = "cuda-win",
        model = "gemma4_26b_a4b_q4kxl",
        vram_gb = 110,
        gen = 4,
        ram_gb = 64,
        profile = "spark_win",
    )
    _run_harness_cells(tmp_path, "cuda-win", [cell], {})
    (log_path,) = tmp_path.glob("run_*/studio.log")
    log = log_path.read_text(encoding = "utf-8")
    assert f"admitted by default on this integrated GPU ({SWITCH}=0 turns it off)" in log, log[
        -2000:
    ]
    assert "AMD APU" not in log
