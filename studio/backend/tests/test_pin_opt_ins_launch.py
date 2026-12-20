# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Measured pin opt-ins reach the env of the llama-server child that load_model really spawns."""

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

CELLS = {
    "g12": "cuda-linux|gemma4_26b_a4b_q4kxl|v12|g4|r64|pin_oi_lib",
    "g12_ot": "cuda-linux|gemma4_26b_a4b_q4kxl|v12|g4|r64|pin_oi_lib_ot",
    "g12_off": "cuda-linux|gemma4_26b_a4b_q4kxl|v12|g4|r64|pin_oi_lib_off",
    "g24": "cuda-linux|gemma4_26b_a4b_q4kxl|v24|g4|r64|pin_oi_lib",
    "g16_rocm": "rocm-linux|gemma4_26b_a4b_q4kxl|v16|g4|r64|pin_oi_lib",
    "ink": "cuda-linux|inkling2_mini_q4kxl_dspark|v24|g4|r32|pin_oi_lib",
    "q4": "cuda-linux|qwen4_35b_a3b_q4kxl|v24|g4|r64|pin_oi_lib",
    "g12_stock": "cuda-linux|gemma4_26b_a4b_q4kxl|v12|g4|r64|auto",
}
PINS = (
    "LLAMA_GRAMMAR_INDEX",
    "LLAMA_GRAMMAR_TILES",
    "GGML_CUDA_FA_SERIAL_KV",
    "GGML_CPU_MMID_LOCAL_WIDE",
)


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    root = tmp_path_factory.mktemp("pin_oi")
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
    return {k: res[cid] for k, cid in CELLS.items()}


def _pins(row):
    assert row.get("argv"), row.get("error")
    env = row.get("env_added") or {}
    return {k for k in PINS if env.get(k) == "1"}


def test_gemma_moe_cache_launch_gets_its_rows(plans):
    assert _pins(plans["g12"]) == {
        "LLAMA_GRAMMAR_INDEX",
        "LLAMA_GRAMMAR_TILES",
        "GGML_CUDA_FA_SERIAL_KV",
    }
    assert "--moe-cache-mib" in plans["g12"]["argv"]


def test_cpu_experts_launch_gets_mmid_wide_not_serial_kv(plans):
    assert _pins(plans["g12_ot"]) == {
        "LLAMA_GRAMMAR_INDEX",
        "LLAMA_GRAMMAR_TILES",
        "GGML_CPU_MMID_LOCAL_WIDE",
    }


def test_resident_gemma_skips_the_cache_row(plans):
    assert _pins(plans["g24"]) == {"LLAMA_GRAMMAR_INDEX", "LLAMA_GRAMMAR_TILES"}


def test_rocm_gets_only_the_host_side_rows(plans):
    assert _pins(plans["g16_rocm"]) == {"LLAMA_GRAMMAR_INDEX", "LLAMA_GRAMMAR_TILES"}


def test_qwen4_gets_the_grammar_rows(plans):
    assert _pins(plans["q4"]) == {"LLAMA_GRAMMAR_INDEX", "LLAMA_GRAMMAR_TILES"}


def test_inkling_dspark_is_left_alone(plans):
    assert plans["ink"].get("argv") and _pins(plans["ink"]) == set()


def test_kill_switches(plans):
    # TILES is stacked on INDEX, so switching INDEX off drops both.
    assert _pins(plans["g12_off"]) == set()


def test_build_without_the_switches_is_left_alone(plans):
    assert _pins(plans["g12_stock"]) == set()
    stock = dict(plans["g12_stock"]["env_added"] or {})
    on = {k: v for k, v in (plans["g12"]["env_added"] or {}).items() if k not in PINS}
    assert on == stock
    # Same plan (context, batch, fit, cache, spec): the rows only add env.
    plain = {**plans["g12"], "env_added": {}}
    assert H.summary(plain) == H.summary({**plans["g12_stock"], "env_added": {}})
