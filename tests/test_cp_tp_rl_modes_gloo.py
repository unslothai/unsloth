# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.


import pytest

from tests._cp_tp_rl_runs import check, reference  # noqa: F401

pytestmark = pytest.mark.timeout(900)
_RUNS = {
    "lora-block": dict(compile = True),
    "full-block": dict(full = True, compile = True),
    "full-eager-unsloth_gc": dict(full = True, gc = "unsloth"),
}


@pytest.mark.parametrize("run", list(_RUNS))
@pytest.mark.parametrize("kind", ["sft", "dpo", "grpo"])
def test_cp_x_tp_training_modes_match_one_process(reference, kind, run):
    run = _RUNS[run]
    check(reference, kind, "Qwen3", 4, "tp=2,cp=2", 2, 2, 1, **run)
