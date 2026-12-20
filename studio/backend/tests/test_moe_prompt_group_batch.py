# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""--batch-size 3072 for single-GPU CUDA pinned Auto expert-cache launches at -ub 1536, so layer-major prompt groups
engage. Default on for Qwen4 UD-Q4_K_XL MTP / DFlash plans on Linux (12 GB MTP, 24 GB DFlash); other models, plans
and Windows only with UNSLOTH_MOE_PROMPT_GROUP_BATCH=1; =0 keeps 2048. The 12 GB Qwen4 IQ3 rule is unchanged.
The same Qwen4 plans on the mmap Auto expert cache (low-RAM hosts) also take it by default; sized and other mmap caches
only with UNSLOTH_MOE_PROMPT_GROUP_SIZED_MMAP=1."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import _launch_plan_harness as H  # noqa: E402

_PAIR = ["--batch-size", "3072"]

# RTX 4070 12 GB Qwen4-35B-A3B UD-Q4_K_XL Auto MTP plan (lm=0 without -b 3072).
_CMD_4070_Q4_MTP = [
    "--parallel",
    "1",
    "--flash-attn",
    "on",
    "-c",
    "32768",
    "--ubatch-size",
    "1536",
    "--fit",
    "on",
    "--fit-target",
    "512",
    "--spec-type",
    "draft-mtp",
    "--spec-draft-n-max",
    "1",
    "--load-mode",
    "none",
    "--no-mmproj-auto",
    "--moe-cache-mib",
    "auto",
]

# RTX 3090 / 4090 24 GB Qwen4-35B-A3B UD-Q4_K_XL Auto DFlash plan (lm=0 without -b 3072).
_CMD_4090_Q4_DFLASH = [
    "--parallel",
    "4",
    "--flash-attn",
    "on",
    "-c",
    "139264",
    "--ubatch-size",
    "1536",
    "--fit",
    "on",
    "--kv-unified",
    "--model-draft",
    "dflash-Qwen4-35B-A3B-Q8_0.gguf",
    "--spec-type",
    "draft-dflash",
    "--spec-draft-n-max",
    "3",
    "--spec-draft-n-ubatch",
    "64",
    "--load-mode",
    "none",
    "--moe-cache-mib",
    "auto",
    "--fit-target",
    "1763",
]

# Golden 10 GB Linux CUDA Gemma-4-26B-A4B UD-Q4_K_XL Auto plan at -ub 1536 with mmproj.
_CMD_10GB_GEMMA = [
    "--parallel",
    "1",
    "--flash-attn",
    "on",
    "-c",
    "115712",
    "--ubatch-size",
    "1536",
    "--cache-type-k",
    "q8_0",
    "--cache-type-v",
    "q8_0",
    "--fit",
    "on",
    "--fit-target",
    "512",
    "--spec-type",
    "none",
    "--load-mode",
    "none",
    "--mmproj",
    "mmproj-F16.gguf",
    "--moe-cache-mib",
    "auto",
]


_SWITCH = "UNSLOTH_MOE_PROMPT_GROUP_BATCH"


@pytest.fixture(autouse = True)
def _linux(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")


def _call(
    cmd,
    env = None,
    switch = None,
    **kw,
):
    args = dict(
        qwen4_iq3 = False,
        gpu_backend = "cuda",
        single_gpu = True,
        qwen4_q4 = True,
        switch_env = {} if switch is None else {_SWITCH: switch},
    )
    args.update(kw)
    return lc._qwen4_prompt_group_batch(cmd, env or {}, **args)


@pytest.mark.parametrize(
    "cmd", [_CMD_4070_Q4_MTP, _CMD_4090_Q4_DFLASH], ids = ["4070_q4_mtp", "4090_q4_dflash"]
)
def test_default_on_for_qwen4_q4_draft_plans_on_linux(cmd):
    assert _call(cmd) == _PAIR
    assert _call(cmd, switch = "1") == _PAIR


@pytest.mark.parametrize("val", ["0", "false", "off", "no"])
@pytest.mark.parametrize(
    "cmd", [_CMD_4070_Q4_MTP, _CMD_4090_Q4_DFLASH], ids = ["4070_q4_mtp", "4090_q4_dflash"]
)
def test_kill_switch_keeps_default_batch(cmd, val):
    assert _call(cmd, switch = val) == []


@pytest.mark.parametrize(
    "cmd, kw",
    [
        (_CMD_10GB_GEMMA, {"qwen4_q4": False}),
        (_CMD_4090_Q4_DFLASH, {"qwen4_q4": False}),
        ([*_CMD_4070_Q4_MTP, "--spec-type", "none"], {}),
        ([*_CMD_4070_Q4_MTP, "--spec-type", "ngram-mod"], {}),
    ],
    ids = ["gemma", "other_qwen4_quant", "qwen4_q4_no_draft", "qwen4_q4_ngram"],
)
def test_unmeasured_plans_stay_opt_in(cmd, kw):
    assert _call(cmd, **kw) == []
    assert _call(cmd, switch = "1", **kw) == _PAIR
    assert _call(cmd, switch = "0", **kw) == []


def test_windows_cuda_stays_opt_in(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    assert _call(_CMD_4070_Q4_MTP) == []
    assert _call(_CMD_4070_Q4_MTP, switch = "1") == _PAIR


def test_iq3_rule_and_its_kill_switch_unchanged():
    # The 12 GB IQ3 plan (np 1, F16 KV, no projector) keeps its own switch; the new default does not reach it.
    kw = dict(qwen4_iq3 = True, qwen4_q4 = False, gpu_backend = "cuda", single_gpu = True)
    assert lc._qwen4_prompt_group_batch(_CMD_4070_Q4_MTP, {}, switch_env = {}, **kw) == _PAIR
    off = {"UNSLOTH_QWEN4_PROMPT_GROUPS": "0"}
    assert lc._qwen4_prompt_group_batch(_CMD_4070_Q4_MTP, {}, switch_env = off, **kw) == []
    assert lc._qwen4_prompt_group_batch(_CMD_4090_Q4_DFLASH, {}, switch_env = {}, **kw) == []


@pytest.mark.parametrize("switch", [None, "1"], ids = ["default", "opt_in"])
@pytest.mark.parametrize(
    "extra, env, kw",
    [
        (["-b", "2048"], {}, {}),
        (["--batch-size", "4096"], {}, {}),
        (["-ub", "512"], {}, {}),
        ([], {"LLAMA_ARG_BATCH": "2048"}, {}),
        ([], {"LLAMA_ARG_UBATCH": "1536"}, {}),
        (["--ubatch-size", "1024"], {}, {}),
        (["--flash-attn", "off"], {}, {}),
        (["--moe-cache-mib", "2048"], {}, {}),
        (["--load-mode", "mlock"], {}, {}),
        (["--load-mode", "dio"], {}, {}),
        (["-c", "2048"], {}, {}),
        ([], {}, {"gpu_backend": "rocm"}),
        ([], {}, {"gpu_backend": "vulkan"}),
        ([], {}, {"single_gpu": False}),
    ],
)
def test_user_batch_and_safety_guards_win(extra, env, kw, switch):
    for cmd in (_CMD_4070_Q4_MTP, _CMD_4090_Q4_DFLASH):
        assert _call([*cmd, *extra], env, switch = switch, **kw) == []


_MOVED_CELLS = (
    "cuda-linux|qwen4_35b_a3b_q4kxl|v12|g3|r64|rows_txt16_f11931",
    "cuda-linux|qwen4_35b_a3b_q4kxl|v12|g4|r64|rows_txt16_f11931",
    "cuda-linux|qwen4_35b_a3b_q4kxl|v24|g3|r32|x4_used512",
)


def _golden():
    with open(H.GOLDEN, encoding = "utf-8") as f:
        return dict(
            ln.rstrip("\n").split("  ", 1) for ln in f if ln.strip() and not ln.startswith("#")
        )


def test_golden_moved_cells_are_exactly_the_measured_scope():
    golden = _golden()
    for cid in _MOVED_CELLS:
        assert " b=3072 ub=1536 " in golden[cid], cid


def test_kill_switch_restores_previous_plans_end_to_end(tmp_path):
    """UNSLOTH_MOE_PROMPT_GROUP_BATCH=0 relaunches each moved cell with the default batch and nothing else changed."""
    golden = _golden()
    out = tmp_path / "plan.json"
    env = dict(
        os.environ,
        LAUNCH_PLAN_ENV = json.dumps({_SWITCH: "0"}),
        LAUNCH_PLAN_FILTER = "^(" + "|".join(re.escape(cid) for cid in _MOVED_CELLS) + ")$",
    )
    r = subprocess.run(
        [
            sys.executable,
            os.path.join(HERE, "_launch_plan_harness.py"),
            "--out",
            str(out),
            "-j",
            "3",
            "--root",
            str(tmp_path / "work"),
        ],
        capture_output = True,
        text = True,
        timeout = 900,
        env = env,
    )
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    with open(out) as f:
        data = json.load(f)
    got = dict(ln.split("  ", 1) for ln in H.golden_lines(data["results"], data["models_dir"]))
    assert sorted(got) == sorted(_MOVED_CELLS)
    for cid in _MOVED_CELLS:
        assert got[cid] == golden[cid].replace(" b=3072 ub=1536 ", " b=- ub=1536 "), cid


_SIZED_MMAP_SWITCH = "UNSLOTH_MOE_PROMPT_GROUP_SIZED_MMAP"

# The measured plan: RTX 4090, 32 GB RAM host profile with 21 GB available, Qwen4-35B-A3B UD-Q4_K_XL + DFlash2, mmap
# Auto expert cache (no --load-mode none). +-b 3072: pp8k +11..16%, pp32k +25..28%, decode flat, text identical.
_CMD_4090_Q4_DFLASH_MMAP = [
    "--parallel",
    "2",
    "--flash-attn",
    "on",
    "-c",
    "209920",
    "--ubatch-size",
    "1536",
    "--fit",
    "on",
    "--model-draft",
    "dflash-Qwen4-35B-A3B-Q8_0.gguf",
    "--spec-type",
    "draft-dflash",
    "--spec-draft-n-max",
    "3",
    "--cache-ram",
    "8192",
    "--moe-cache-mib",
    "auto",
    "--fit-target",
    "1740",
]


def _sized_mmap(switch):
    return {} if switch is None else {_SIZED_MMAP_SWITCH: switch}


@pytest.mark.parametrize("extra", [[], ["--load-mode", "mmap"]], ids = ["auto_mode", "mmap_named"])
def test_measured_mmap_plan_default_on(extra):
    cmd = [*_CMD_4090_Q4_DFLASH_MMAP, *extra]
    assert _call(cmd) == _PAIR
    assert _call(cmd, switch_env = _sized_mmap("1")) == _PAIR
    # MTP shares #24656's draft scope.
    assert _call([*cmd, "--spec-type", "draft-mtp"]) == _PAIR


@pytest.mark.parametrize("val", ["0", "off"])
def test_mmap_kill_switches(val):
    assert _call(_CMD_4090_Q4_DFLASH_MMAP, switch_env = {_SIZED_MMAP_SWITCH: val}) == []
    assert _call(_CMD_4090_Q4_DFLASH_MMAP, switch_env = {_SWITCH: val}) == []
    assert _call(_CMD_4090_Q4_DFLASH_MMAP, switch_env = {_SWITCH: val, _SIZED_MMAP_SWITCH: "1"}) == []
    # The pinned #24656 plan keeps its own default under SIZED_MMAP=0.
    assert _call(_CMD_4090_Q4_DFLASH, switch_env = {_SIZED_MMAP_SWITCH: val}) == _PAIR


@pytest.mark.parametrize(
    "cmd, kw, measured_q4",
    [
        ([*_CMD_4090_Q4_DFLASH_MMAP, "--moe-cache-mib", "8448"], {}, True),
        ([*_CMD_4090_Q4_DFLASH, "--moe-cache-mib=4096"], {}, True),
        (_CMD_4090_Q4_DFLASH_MMAP, {"qwen4_q4": False}, False),
        ([*_CMD_4090_Q4_DFLASH_MMAP, "--spec-type", "none"], {}, False),
        ([*_CMD_10GB_GEMMA, "--load-mode", "mmap"], {"qwen4_q4": False}, False),
    ],
    ids = ["sized_mmap", "sized_pinned", "other_quant_mmap", "no_draft_mmap", "gemma_mmap"],
)
def test_unmeasured_sized_and_mmap_plans_stay_opt_in(cmd, kw, measured_q4):
    assert _call(cmd, **kw) == []
    # UNSLOTH_MOE_PROMPT_GROUP_BATCH=1 alone widens only the pinned Auto rule.
    assert _call(cmd, switch = "1", **kw) == []
    both = {_SIZED_MMAP_SWITCH: "1", _SWITCH: "1"}
    assert _call(cmd, switch_env = both, **kw) == _PAIR
    # SIZED_MMAP=1 alone opens them inside #24656's default model / draft / OS scope only.
    assert _call(cmd, switch_env = _sized_mmap("1"), **kw) == (_PAIR if measured_q4 else [])
    assert _call(cmd, switch_env = {_SIZED_MMAP_SWITCH: "1", _SWITCH: "0"}, **kw) == []


@pytest.mark.parametrize(
    "bad_moe", [["--moe-cache-mib", "0"], ["--moe-cache-mib", "-1"], ["--moe-cache-mib", "off"]]
)
def test_sized_mmap_still_requires_an_expert_cache(bad_moe):
    cmd = [*_CMD_4090_Q4_DFLASH_MMAP, *bad_moe]
    assert _call(cmd) == []
    assert _call(cmd, switch_env = {_SIZED_MMAP_SWITCH: "1", _SWITCH: "1"}) == []


@pytest.mark.parametrize("switch", [None, "1"], ids = ["default", "opt_in"])
@pytest.mark.parametrize(
    "extra, env, kw",
    [
        (["-b", "2048"], {}, {}),
        (["--batch-size", "4096"], {}, {}),
        (["-ub", "512"], {}, {}),
        ([], {"LLAMA_ARG_BATCH": "2048"}, {}),
        ([], {"LLAMA_ARG_UBATCH": "1536"}, {}),
        (["--flash-attn", "off"], {}, {}),
        (["-c", "2048"], {}, {}),
        ([], {}, {"gpu_backend": "rocm"}),
        ([], {}, {"single_gpu": False}),
    ],
)
def test_mmap_user_batch_and_safety_guards_win(extra, env, kw, switch):
    sw = _sized_mmap(switch)
    assert _call([*_CMD_4090_Q4_DFLASH_MMAP, *extra], env, switch_env = sw, **kw) == []


def test_windows_mmap_stays_opt_in(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    assert _call(_CMD_4090_Q4_DFLASH_MMAP) == []
    assert _call(_CMD_4090_Q4_DFLASH_MMAP, switch_env = _sized_mmap("1")) == []
    assert (
        _call(_CMD_4090_Q4_DFLASH_MMAP, switch_env = {_SIZED_MMAP_SWITCH: "1", _SWITCH: "1"}) == _PAIR
    )


def test_iq3_rule_keeps_its_pinned_scope_under_sized_mmap():
    kw = dict(qwen4_iq3 = True, qwen4_q4 = False, gpu_backend = "cuda", single_gpu = True)
    mmap_iq3 = [a for a in _CMD_4070_Q4_MTP if a != "none"]
    mmap_iq3.remove("--load-mode")
    assert lc._qwen4_prompt_group_batch(mmap_iq3, {}, switch_env = {}, **kw) == []
    assert lc._qwen4_prompt_group_batch(mmap_iq3, {}, switch_env = _sized_mmap("1"), **kw) == []


# Golden cells the mmap default moves from b=- to b=3072 (Linux CUDA 24 GB, Qwen4 UD-Q4_K_XL DFlash, mmap Auto cache).
_MMAP_MOVED_CELLS = (
    "cuda-linux|qwen4_35b_a3b_q4kxl|v24|g4|r26|avail21",
    "cuda-linux|qwen4_35b_a3b_q4kxl|v24|g4|r27|avail22",
)
# Sized-cache and Windows mmap neighbours that stay at the default batch unless UNSLOTH_MOE_PROMPT_GROUP_SIZED_MMAP=1.
_SIZED_CELL = "cuda-linux|qwen4_35b_a3b_q4kxl|v24|g4|r24|auto"
_WIN_MMAP_CELL = "cuda-win|qwen4_35b_a3b_q4kxl|v24|g4|r26|avail21"
_NO_CACHE_CELL = "cuda-linux|qwen4_35b_a3b_q4kxl|v24|g4|r16|auto"


def test_golden_mmap_moved_cells_are_exactly_the_measured_scope():
    golden = _golden()
    for cid in _MMAP_MOVED_CELLS:
        assert (
            " b=3072 ub=1536 " in golden[cid]
            and " moe=auto " in golden[cid]
            and " load=- " in golden[cid]
        ), cid
        assert " spec=dflash:" in golden[cid], cid
    for cid in (_SIZED_CELL, _WIN_MMAP_CELL, _NO_CACHE_CELL):
        assert " b=- ub=1536 " in golden[cid], cid


def _run_cells(tmp_path, cells, switch_env):
    out = tmp_path / "plan.json"
    env = dict(
        os.environ,
        LAUNCH_PLAN_ENV = json.dumps(switch_env),
        LAUNCH_PLAN_FILTER = "^(" + "|".join(re.escape(cid) for cid in cells) + ")$",
    )
    r = subprocess.run(
        [
            sys.executable,
            os.path.join(HERE, "_launch_plan_harness.py"),
            "--out",
            str(out),
            "-j",
            "3",
            "--root",
            str(tmp_path / "work"),
        ],
        capture_output = True,
        text = True,
        timeout = 900,
        env = env,
    )
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    with open(out) as f:
        data = json.load(f)
    got = dict(ln.split("  ", 1) for ln in H.golden_lines(data["results"], data["models_dir"]))
    assert sorted(got) == sorted(cells)
    return got


@pytest.mark.parametrize(
    "switch_env", [{_SIZED_MMAP_SWITCH: "0"}, {_SWITCH: "0"}], ids = ["sized_mmap_0", "batch_0"]
)
def test_mmap_kill_switches_restore_previous_plans_end_to_end(tmp_path, switch_env):
    golden = _golden()
    got = _run_cells(tmp_path, _MMAP_MOVED_CELLS, switch_env)
    for cid in _MMAP_MOVED_CELLS:
        assert got[cid] == golden[cid].replace(" b=3072 ub=1536 ", " b=- ub=1536 "), cid


def test_sized_mmap_opt_in_end_to_end(tmp_path):
    """UNSLOTH_MOE_PROMPT_GROUP_SIZED_MMAP=1 moves the sized cell too; the no-cache cell and Windows stay put."""
    golden = _golden()
    cells = (_SIZED_CELL, _WIN_MMAP_CELL, _NO_CACHE_CELL)
    got = _run_cells(tmp_path, cells, {_SIZED_MMAP_SWITCH: "1"})
    assert got[_SIZED_CELL] == golden[_SIZED_CELL].replace(" b=- ub=1536 ", " b=3072 ub=1536 ")
    assert got[_WIN_MMAP_CELL] == golden[_WIN_MMAP_CELL]
    assert got[_NO_CACHE_CELL] == golden[_NO_CACHE_CELL]
