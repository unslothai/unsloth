# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Spilled Gemma 4 26B + MTP on a 12 GB card: 1792 / 896 target passes and a one-row assistant, same context."""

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
        env = {**os.environ, "LAUNCH_PLAN_FILTER": pat},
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


@pytest.mark.parametrize("cell", ["10gb", "vision"])
def test_other_gemma_launches_untouched(plans, cell):
    assert H.flag(plans[cell], "--spec-draft-n-ubatch") is None
    assert H.flag(plans[cell], "-ub", "--ubatch-size") != "896"
