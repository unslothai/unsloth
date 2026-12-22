# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The shared-KV Gemma 4 assistant launches with --spec-draft-n-ubatch = slots, so --fit sizes its
compute buffer at the rows it drafts instead of the target's prompt ubatch."""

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
pytestmark = pytest.mark.xdist_group("gemma_shared_mtp_ubatch")

ON = {"supports_spec_draft_n_ubatch": True}
SWITCH = "UNSLOTH_GEMMA_SHARED_MTP_UBATCH"


@pytest.fixture
def arch(monkeypatch):
    def set_arch(name):
        monkeypatch.setattr(gm, "read_gguf_architecture", lambda path: name)

    return set_arch


@pytest.mark.parametrize("n_parallel, want", [(None, 1), (0, 1), (1, 1), (2, 2), (4, 4)])
def test_one_row_per_slot(arch, n_parallel, want):
    arch("gemma4-assistant")
    assert lc._gemma_shared_mtp_n_ubatch("/m/mtp.gguf", n_parallel, ON, [], {}) == want


@pytest.mark.parametrize("value", ["0", "off", "OFF", "false"])
def test_kill_switch(arch, value):
    arch("gemma4-assistant")
    assert lc._gemma_shared_mtp_n_ubatch("/m/mtp.gguf", 2, ON, [], {SWITCH: value}) is None


@pytest.mark.parametrize(
    "caps, args, env, name",
    [
        ({}, [], {}, "gemma4-assistant"),
        (ON, ["--spec-draft-n-ubatch", "64"], {}, "gemma4-assistant"),
        (ON, [], {"LLAMA_ARG_SPEC_DRAFT_N_UBATCH": "64"}, "gemma4-assistant"),
        (ON, [], {}, "qwen35moe"),
        (ON, [], {}, None),
    ],
)
def test_not_shared_or_user_set(arch, caps, args, env, name):
    arch(name)
    assert lc._gemma_shared_mtp_n_ubatch("/m/mtp.gguf", 2, caps, args, env) is None


CELLS = {
    "v16": "cuda-linux|gemma4_26b_a4b_q4kxl|v16|g4|r64|auto",
    "v12": "cuda-linux|gemma4_26b_a4b_q4kxl|v12|g4|r64|auto",
    "v32": "cuda-linux|gemma4_26b_a4b_q4kxl|v32|g4|r32|auto",
    "win16": "cuda-win|gemma4_26b_a4b_q4kxl|v16|g4|r64|auto",
    "rocm16": "rocm-linux|gemma4_26b_a4b_q4kxl|v16|g4|r64|auto",
    "resident": "cuda-linux|gemma4_26b_a4b_q4kxl|v24|g4|r32|auto",
    "user": "cuda-linux|gemma4_26b_a4b_q4kxl|v24|g4|r32|g26_ctx_user",
    "pair": "cuda-linux|gemma4_26b_a4b_q4kxl|v12|g4|r64|txt32",
    "qwen": "cuda-linux|qwen36_35b_a3b_q4kxl|v16|g4|r64|auto",
}


def _plans(root, extra_env):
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
        ],
        capture_output = True,
        text = True,
        timeout = 900,
        env = {**os.environ, "LAUNCH_PLAN_FILTER": pat, **extra_env},
    )
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    with open(out) as f:
        res = json.load(f)["results"]
    assert set(res) == set(CELLS.values())
    return {k: res[cid] for k, cid in CELLS.items()}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    return _plans(tmp_path_factory.mktemp("shared_mtp_on"), {})


@pytest.fixture(scope = "module")
def plans_off(tmp_path_factory):
    return _plans(
        tmp_path_factory.mktemp("shared_mtp_off"), {"LAUNCH_PLAN_ENV": json.dumps({SWITCH: "0"})}
    )


@pytest.fixture(scope = "module")
def plans_retry(tmp_path_factory):
    return _plans(tmp_path_factory.mktemp("shared_mtp_retry"), {"LAUNCH_PLAN_TEXTONLY_RETRY": "1"})


def _dnub(argv):
    return H.flag(argv, "--spec-draft-n-ubatch")


@pytest.mark.parametrize("cell", ["v16", "v12", "v32", "win16", "rocm16"])
def test_assistant_sized_at_the_slots(plans, cell):
    argv = plans[cell]["argv"]
    assert H.flag(argv, "--spec-type") == "draft-mtp" and "--model-draft" in argv
    assert _dnub(argv) == H.flag(argv, "--parallel")
    assert argv.count("--spec-draft-n-ubatch") == 1


@pytest.mark.parametrize("cell", ["v16", "v12", "v32", "win16", "rocm16"])
def test_kill_switch_restores_the_stock_launch(plans, plans_off, cell):
    on, off = plans[cell]["argv"], plans_off[cell]["argv"]
    assert _dnub(off) is None

    def strip(argv):
        argv = [x for x in argv if "llama_api_key" not in x]
        i = argv.index("--spec-draft-n-ubatch")
        rest = argv[:i] + argv[i + 2 :]
        return [x for j, x in enumerate(rest) if j == 0 or rest[j - 1] != "--port"]

    def norm(argv):
        argv = [x for x in argv if "llama_api_key" not in x]
        return [x for j, x in enumerate(argv) if j == 0 or argv[j - 1] != "--port"]

    # Only the draft ubatch differs: the target's -c, -ub and MoE cache are planned as before.
    assert [os.path.basename(x) for x in strip(on)] == [os.path.basename(x) for x in norm(off)]


@pytest.mark.parametrize("cell", ["v16", "v32"])
def test_text_only_retry_keeps_it(plans_retry, cell):
    r = plans_retry[cell]
    assert r.get("retry_argv"), "the cell did not reach the text-only retry"
    assert "--mmproj" not in r["retry_argv"]
    assert _dnub(r["retry_argv"]) == H.flag(r["retry_argv"], "--parallel")


def test_existing_draft_ubatch_rules_win(plans):
    # The resident 24 GB plan is priced at one row per slot (64 with UNSLOTH_GEMMA_SHARED_MTP_RESIDENT_CTX=0).
    assert _dnub(plans["resident"]["argv"]) == "1"
    assert _dnub(plans["pair"]["argv"]) == "1"
    user = plans["user"]["argv"]
    assert _dnub(user) == "256" and user.count("--spec-draft-n-ubatch") == 1


def test_other_models_untouched(plans):
    assert _dnub(plans["qwen"]["argv"]) is None
