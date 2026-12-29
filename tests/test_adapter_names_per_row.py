# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""model(..., adapter_names = ["__base__", "default", ...]): each row must be scored by its own LoRA adapter."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKER = Path(__file__).with_name("_adapter_names_worker.py")
FAMILIES = ["Llama", "Mistral", "Qwen2", "Qwen3", "Gemma", "Granite"]


@pytest.fixture(scope = "module")
def result(tmp_path_factory):
    for name in ("torch", "peft", "triton", "unsloth_zoo"):
        if importlib.util.find_spec(name) is None:
            pytest.skip(reason = f"needs {name}: the worker runs the fused LoRA kernels")
    env = dict(os.environ, HF_HUB_OFFLINE = "1", UNSLOTH_IS_PRESENT = "1")
    env.update(UNSLOTH_COMPILE_LOCATION = str(tmp_path_factory.mktemp("compiled")))
    env.update(UNSLOTH_DISABLE_CPU_FALLBACK = "0", CUDA_VISIBLE_DEVICES = "")
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")])
    done = subprocess.run(
        [sys.executable, str(WORKER)], env = env, capture_output = True, text = True, timeout = 900
    )
    lines = [x for x in done.stdout.splitlines() if x.startswith("RESULT ")]
    assert lines, (done.stdout + done.stderr)[-4000:]
    return json.loads(lines[-1][len("RESULT ") :])


@pytest.mark.parametrize("family", FAMILIES)
def test_each_row_is_scored_by_its_own_adapter(result, family):
    got = result[family]
    assert got["forward"] == "PeftModel_fast_forward"
    assert got["in_mixed"] == ["asked"] * 2  # both layers asked for the fused kernel, none ran
    assert got["in_plain"] == ["asked", "LoRA_QKV", "LoRA_W"] * 2
    assert min(got["apart"]) > 0.05  # the rows differ from the active adapter's
    assert got["mixed"] < 1e-3
    assert got["plain"] < 1e-3 and got["plain_after"] == got["plain"]


@pytest.mark.parametrize("family", FAMILIES)
def test_a_wrong_request_is_refused_and_leaves_no_hooks(result, family):
    got = result[family]
    assert got["wrong_name"].startswith("ValueError") and "nope" in got["wrong_name"]
    assert got["wrong_count"].startswith("ValueError") and "adapter_names" in got["wrong_count"]
    assert got["hooks_left"] == 0


def test_the_number_of_names_is_checked_without_pefts_own_check(result):
    assert result["count_without_peft_check"].startswith("ValueError")


def test_generate_runs_without_recorded_graphs_and_cleans_up(result):
    during = result["during_generate"]
    assert during["hooks"] > 0
    assert during["graphs"] is False and during["compiled_steps"] is False
    assert result["generate_error"] == "RuntimeError: no memory"
    assert result["hooks_after_generate"] == 0


def test_a_mixed_batch_is_never_recorded(result):
    assert result["recordable_plain"] is True and result["recordable_mixed"] is False


def test_finished_rows_stay_in_a_mixed_batch(result):
    assert result["drops_rows_plain"] is True and result["drops_rows_mixed"] is False
