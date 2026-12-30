# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.


import pytest

from tests._cp_tp_rl_runs import check, reference  # noqa: F401

pytestmark = pytest.mark.timeout(900)
_RUNS = {
    "qlora-block-unsloth_gc": dict(four = True, compile = True, gc = "unsloth"),
    "qlora-eager": dict(four = True),
    "qlora-eager-packed": dict(four = True, args = dict(packing = True)),
    "qlora-block-packed": dict(four = True, compile = True, args = dict(packing = True)),
}


@pytest.mark.parametrize("run", list(_RUNS))
@pytest.mark.parametrize("kind", ["sft", "dpo", "grpo"])
def test_cp_x_tp_training_modes_match_one_process(reference, kind, run):
    if run.endswith("packed") and kind != "sft":
        pytest.skip(reason = "TRL packs rows in SFTTrainer only")
    run = _RUNS[run]
    pytest.importorskip("bitsandbytes")
    check(reference, kind, "Qwen3", 4, "tp=2,cp=2", 2, 2, 1, **run)
