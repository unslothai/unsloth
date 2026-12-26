# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""get_peft_model collects garbage several times: only the first pass may go over everything imported before."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import unsloth

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("FastLanguageModel", "FastModel", "FastVisionModel")
pytestmark = pytest.mark.skipif(
    getattr(unsloth, "_IS_MLX", False), reason = "MLX adds its adapters without these classes"
)


@pytest.fixture(scope = "module")
def results():
    path = os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))
    run = subprocess.run(
        [sys.executable, str(ROOT / "tests" / "_peft_gc_scope_worker.py")],
        env = {**os.environ, "PYTHONPATH": path, "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1"},
        capture_output = True,
        text = True,
        encoding = "utf-8",
        errors = "replace",
        timeout = 900,
    )
    found = [line for line in run.stdout.splitlines() if line.startswith("RESULT ")]
    assert found, run.stdout[-3000:] + run.stderr[-6000:]
    return json.loads(found[-1].removeprefix("RESULT "))


@pytest.fixture(params = CLASSES)
def case(request, results):
    return results[request.param]


@pytest.mark.parametrize("seed", [None, 3407])
def test_the_import_heap_is_left_out(case, seed):
    on, off = case[f"seed={seed} switch=None"], case[f"seed={seed} switch=0"]
    assert on["total"] > 0 and off["total"] > 0
    assert on["whole"] == 0
    assert off["whole"] == off["total"]  # the switch keeps the old behaviour
    assert not on["frozen"] and not off["frozen"]


@pytest.mark.parametrize("seed", [None, 3407])
def test_the_adapters_start_from_the_same_weights(case, seed):
    on, off = case[f"seed={seed} switch=None"], case[f"seed={seed} switch=0"]
    assert on["weights"] == off["weights"]


def test_with_device_memory_in_use_one_pass_frees_old_garbage(case):
    assert case["memory in use"] == {"whole": 1, "freed": True, "frozen": False}


def test_a_second_call_collects_nothing(case, results):
    second = case["second call"]
    kept = case is results["FastLanguageModel"]
    assert second == {
        "error": None if kept else "RuntimeError",
        "total": 0,
        "same": True,
        "frozen": False,
    }


def test_full_finetuning_collects_nothing(case):
    assert case["full finetuning"] == {"same": True, "total": 0}


def test_nothing_stays_frozen_after_an_error(case):
    assert case["error"] == {"error": "TypeError", "frozen": False}


def test_nested_in_a_load(case):
    assert case["nested"] == {"inside": True, "after": False}


def test_a_freeze_by_the_user_is_kept(case):
    assert case["frozen by the user"] is True


def test_a_deleted_model_is_freed(case):
    assert case["deleted"] == 0


def test_the_call_is_unchanged(case, results):
    assert case["keyword"].startswith("PeftModel")
    assert results["signature"] == [["model", "r", "target_modules"]] * 3


def test_the_zoo_heap_walk_sees_all_layers(results):
    assert results["walker"] is True
