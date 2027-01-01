# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""RTX Spark, Windows: Auto leaves commit for the server."""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _launch_plan_harness as H  # noqa: E402

from core.inference import llama_cpp as L  # noqa: E402

pytestmark = pytest.mark.xdist_group("windows_igpu_commit_left")

LEFT = L._WINDOWS_INTEGRATED_CUDA_COMMIT_LEFT_MIB
SWITCH = L._WINDOWS_INTEGRATED_CUDA_COMMIT_LEFT_ENV
RELEASE = {"LAUNCH_PLAN_RELEASE": "1"}
SPARK = {
    k: v for k, v in H.PROFILES["spark_win"].items() if k not in ("hide", "prebuilt", "release_tag")
}
GB = 1024
PROFILES = {
    "left": SPARK,
    "left_busy": {**SPARK, "avail_mib": 51700, "commit_mib": (55000, 69612)},
    "left_44": {**SPARK, "avail_mib": 44 * GB + 300, "commit_mib": (44 * GB, 74733)},
    "left_typed": {**SPARK, "ctx": 262144},
    "left_gb10": H.PROFILES["gb10_linux"],
}
QWEN4, IQ3 = "qwen4_35b_a3b_q4kxl", "qwen4_35b_a3b_iq3xxs"
KEEP_512 = {L._QWEN4_UBATCH_ENV: "0"}
MODELS = {
    "left": (
        QWEN4,
        IQ3,
        "inkling2_mini_q4kxl_dspark",
        "nemochonk_95b_a7b_q4kxl",
        "qwen35_9b_q4kxl",
    ),
    "left_busy": (IQ3,),
    "left_44": (QWEN4,),
    "left_typed": (QWEN4,),
    "left_gb10": (QWEN4,),
}
CELLS = [
    f"cuda-{'linux' if p == 'left_gb10' else 'win'}|{m}|v110|g4|r{128 if p == 'left_gb10' else 64}|{p}"
    for p, models in MODELS.items()
    for m in models
]


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    return H.plan_variants(
        tmp_path_factory.mktemp("commit_left"),
        [(CELLS, KEEP_512, RELEASE), (CELLS, {SWITCH: "0", **KEEP_512}, RELEASE)],
        PROFILES,
    )


def _split(row):
    # With a longer context Windows has room for fewer saved states (test_saved_states_in_shared_memory.py).
    argv = L._argv_without_run_values(row[0]["argv"], ("-c", "--fit-target", "--ctx-checkpoints"))[
        1:
    ]
    target = H.flag(row[2], "--fit-target")
    return int(H.flag(row[2], "-c")), int(float(target or 0)), argv


@pytest.mark.parametrize("cell", CELLS)
def test_only_the_context_pays(plans, cell):
    on, off = (_split(rows[cell]) for rows in plans)
    model, profile = cell.split("|")[1], cell.rpartition("|")[2]
    assert on[2] == off[2]
    if profile in ("left_typed", "left_gb10") or model == "qwen35_9b_q4kxl":
        assert on == off
        return
    kept = on[0] / off[0]
    assert L._WINDOWS_INTEGRATED_CUDA_CTX_KEPT <= kept < 1
    assert on[1] - off[1] == (LEFT if model.startswith("nemochonk") else 0)


def test_a_plan_bound_by_free_ram_gives_up_only_the_rest(plans):
    on, off = plans
    full, busy = (f"cuda-win|{IQ3}|v110|g4|r64|{p}" for p in ("left", "left_busy"))
    lost = [_split(off[c])[0] - _split(on[c])[0] for c in (full, busy)]
    assert 0 < lost[1] < lost[0] / 3


@pytest.mark.parametrize(
    "ram, commit, env, want",
    [
        (55355, 55156, {}, 4096),
        (None, 55156, {}, 4096),
        (51700, 55000, {}, 796),
        (40000, 55000, {}, 0),
        (9000, 10500, {}, 0),
        (10500, 10500, {}, 1050),
        (55355, 55156, {SWITCH: "0"}, 0),
        (55355, 55156, {SWITCH: "2048"}, 2048),
        (55355, 55156, {SWITCH: "x"}, 0),
    ],
)
def test_what_is_missing(monkeypatch, ram, commit, env, want):
    B = L.LlamaCppBackend
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(B, "_WINDOWS_COMMIT_FREE_MIB", {0: commit})
    monkeypatch.setattr(B, "_integrated_cuda_gpu_ids", staticmethod(lambda: {0}))
    monkeypatch.setattr(B, "_available_system_memory_mib", staticmethod(lambda: ram))
    short = lambda gpus = ((0, 54132),), vulkan = False: B()._windows_commit_short_mib(
        gpus, vulkan, env
    )
    assert short() == want
    assert short(((0, 1), (1, 1))) == short(vulkan = True) == short(()) == 0
    monkeypatch.setattr(B, "_integrated_cuda_gpu_ids", staticmethod(lambda: set()))
    assert short() == 0, "a discrete card keeps its own rule"


def test_without_pytorch_the_plans_are_skipped_and_not_wrong(monkeypatch):
    monkeypatch.setattr(H.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(pytest.skip.Exception, match = "PyTorch"):
        H.needs_torch_for_shared_memory([SPARK])
    H.needs_torch_for_shared_memory([{"avail_mib": 1}])
    monkeypatch.setattr(H, "__name__", "__main__")
    H.needs_torch_for_shared_memory([SPARK])
