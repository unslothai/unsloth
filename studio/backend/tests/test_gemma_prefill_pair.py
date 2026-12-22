# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Gemma 4 26B MTP assistant reservations on spilled and resident plans."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import _launch_plan_harness as H  # noqa: E402

import core.inference.llama_cpp as lc  # noqa: E402
import utils.models.gguf_metadata as gm  # noqa: E402

# One worker plans the shared launches once.
pytestmark = pytest.mark.xdist_group("gemma_prefill_pair")

ON = {"supports_spec_draft_n_ubatch": True}


@pytest.fixture
def arch(monkeypatch):
    def set_arch(name):
        monkeypatch.setattr(gm, "read_gguf_architecture", lambda path: name)

    return set_arch


def test_shared_assistant_detected(arch):
    arch("gemma4-assistant")
    assert lc._gemma_shared_assistant("/m/mtp.gguf", ON, [], {}) is True


@pytest.mark.parametrize(
    "path, caps, args, env, name",
    [
        (None, ON, [], {}, "gemma4-assistant"),
        ("/m/mtp.gguf", {}, [], {}, "gemma4-assistant"),
        ("/m/mtp.gguf", ON, ["--spec-draft-n-ubatch", "64"], {}, "gemma4-assistant"),
        ("/m/mtp.gguf", ON, [], {"LLAMA_ARG_SPEC_DRAFT_N_UBATCH": "64"}, "gemma4-assistant"),
        ("/m/mtp.gguf", ON, [], {}, "qwen35moe"),
        ("/m/mtp.gguf", ON, [], {}, None),
    ],
)
def test_shared_assistant_rejected(arch, path, caps, args, env, name):
    arch(name)
    assert lc._gemma_shared_assistant(path, caps, args, env) is False


def test_unreadable_draft_is_not_shared(monkeypatch):
    def boom(path):
        raise OSError("gone")

    monkeypatch.setattr(gm, "read_gguf_architecture", boom)
    assert lc._gemma_shared_assistant("/m/mtp.gguf", ON, [], {}) is False


CELLS = {
    "resident": "cuda-linux|gemma4_26b_a4b_q4kxl|v24|g4|r32|g26_ctx_off",
    "extended": "cuda-linux|gemma4_26b_a4b_q4kxl|v24|g4|r32|auto",
    "override": "cuda-linux|gemma4_26b_a4b_q4kxl|v24|g4|r32|g26_ctx_user",
    "explicit": "cuda-linux|gemma4_26b_a4b_q4kxl|v24|g4|r32|c112k",
    "spill16": "cuda-linux|gemma4_26b_a4b_q4kxl|v16|g4|r64|auto",
    "win": "cuda-win|gemma4_26b_a4b_q4kxl|v24|g4|r32|auto",
    "win_on": "cuda-win|gemma4_26b_a4b_q4kxl|v24|g4|r32|g26_ctx",
    "rocm": "rocm-linux|gemma4_26b_a4b_q4kxl|v24|g4|r32|auto",
    "rocm_on": "rocm-linux|gemma4_26b_a4b_q4kxl|v24|g4|r32|g26_ctx",
    "rocm_win": "rocm-win|gemma4_26b_a4b_q4kxl|v24|g4|r32|auto",
    "rocm_win_on": "rocm-win|gemma4_26b_a4b_q4kxl|v24|g4|r32|g26_ctx",
    "pair": "cuda-linux|gemma4_26b_a4b_q4kxl|v12|g4|r64|txt32",
    "off": "cuda-linux|gemma4_26b_a4b_q4kxl|v12|g4|r64|txt32_pair_off",
    "10gb": "cuda-linux|gemma4_26b_a4b_q4kxl|v10|g4|r64|txt32",
    "vision": "cuda-linux|gemma4_26b_a4b_q4kxl|v12|g4|r64|auto",
}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    root = tmp_path_factory.mktemp("gemma_pair")
    out = root / "plan.json"
    pat = "^(" + "|".join(c.replace("|", r"\|") for c in CELLS.values()) + ")$"
    r = subprocess.run(
        [
            sys.executable,
            os.path.join(HERE, "_launch_plan_harness.py"),
            "--out",
            str(out),
            "-j",
            "4",
            "--root",
            str(root / "work"),
        ],
        capture_output = True,
        text = True,
        timeout = 900,
        env = {
            **os.environ,
            "LAUNCH_PLAN_FILTER": pat,
            # These rules read "no draft ubatch" as "stood down"; the slot-sized one has its own tests.
            "LAUNCH_PLAN_ENV": json.dumps({"UNSLOTH_GEMMA_SHARED_MTP_UBATCH": "0"}),
        },
    )
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    with open(out) as f:
        res = json.load(f)["results"]
    assert set(res) == set(CELLS.values())
    return {k: res[cid]["argv"] for k, cid in CELLS.items()}


def _flags(argv):
    return {
        "c": H.flag(argv, "-c", "--ctx-size"),
        "b": H.flag(argv, "-b", "--batch-size"),
        "ub": H.flag(argv, "-ub", "--ubatch-size"),
        "dnub": H.flag(argv, "--spec-draft-n-ubatch"),
        "spec": H.flag(argv, "--spec-type"),
        "moe": H.flag(argv, "--moe-cache-mib"),
    }


def test_12gb_gets_the_pair_at_the_same_context(plans):
    pair, off = _flags(plans["pair"]), _flags(plans["off"])
    assert (pair["b"], pair["ub"], pair["dnub"]) == ("1792", "896", "1")
    assert pair["spec"] == "draft-mtp" and pair["moe"] == "auto"
    assert pair["c"] == off["c"] and int(pair["c"]) >= 170000


def test_kill_switch_restores_the_stock_launch(plans):
    off = _flags(plans["off"])
    assert (off["b"], off["ub"], off["dnub"]) == (None, None, None)


@pytest.mark.parametrize(
    "cell", ["10gb", "vision", "resident", "explicit", "spill16", "win", "rocm", "rocm_win"]
)
def test_other_gemma_launches_untouched(plans, cell):
    assert H.flag(plans[cell], "--spec-draft-n-ubatch") is None
    assert H.flag(plans[cell], "-ub", "--ubatch-size") != "896"


def test_resident_vision_prices_only_the_assistant_at_64(plans):
    stock, extended = plans["resident"], plans["extended"]
    before, after = _flags(stock), _flags(extended)
    assert before["dnub"] is None and after["dnub"] == "64"
    assert int(after["c"]) > int(before["c"])
    assert int(after["c"]) % 256 == 0
    assert before["ub"] == after["ub"] == "1120"
    assert before["spec"] == after["spec"] == "draft-mtp"
    assert H.flag(extended, "--fit") == "off" and after["moe"] is None
    assert H.flag(extended, "--parallel") == "1"


def test_resident_vision_respects_draft_override(plans):
    argv = plans["override"]
    assert argv.count("--spec-draft-n-ubatch") == 1
    assert _flags(argv)["dnub"] == "256"


@pytest.mark.parametrize(
    "default, opted",
    [("win", "win_on"), ("rocm", "rocm_on"), ("rocm_win", "rocm_win_on")],
)
def test_windows_and_rocm_only_on_opt_in(plans, default, opted):
    before, after = _flags(plans[default]), _flags(plans[opted])
    assert before["dnub"] is None and after["dnub"] == "64"
    assert int(after["c"]) > int(before["c"])
    assert before["ub"] == after["ub"] == "1120"


def test_explicit_context_keeps_the_target_width(plans):
    f = _flags(plans["explicit"])
    assert f["c"] == "114688" and f["dnub"] is None
