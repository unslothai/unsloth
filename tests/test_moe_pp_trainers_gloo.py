# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _cp_tp_rl_runs import close as _close  # noqa: E402
from _cp_tp_rl_runs import reference  # noqa: E402,F401
from _cp_tp_rl_runs import run_worker as _run  # noqa: E402

pytestmark = [
    pytest.mark.timeout(900),
    pytest.mark.skipif(sys.platform == "win32", reason = "torchrun needs libuv, absent on Windows"),
]
CLASSES = {
    "Qwen3Moe": "Qwen3MoeConfig",
    "mm:gemma4_moe": "Gemma4Config",
    "mm:qwen3_5_moe": "Qwen3_5MoeConfig",
    "mm:qwen4_moe": "Qwen4MoeConfig",
    "mm:qwen4_exp": "Qwen4ExpConfig",
    "nemochonk": None,
    "deepseek_v41": None,
}


RUNS = {
    "lora": dict(four = False),
    "qlora": dict(four = True),
    "lora-router_loss": dict(four = False, args = dict(router_aux_loss_coef = 0.5)),
    "qlora-router_loss": dict(four = True, args = dict(router_aux_loss_coef = 0.5)),
}


@pytest.mark.parametrize("run", list(RUNS))
@pytest.mark.parametrize("kind", ["sft", "dpo", "grpo"])
@pytest.mark.parametrize("arch", list(CLASSES))
def test_pp2_moe_trainers_match_one_process(reference, arch, kind, run):  # noqa: F811
    pytest.importorskip("torch.distributed.pipelining")
    transformers = pytest.importorskip("transformers")
    if CLASSES[arch] and not (
        hasattr(transformers, "Gemma4Config") and hasattr(transformers, CLASSES[arch])
    ):
        pytest.skip(reason = f"{arch} needs a newer transformers")
    if kind == "sft" and (arch, run) != ("deepseek_v41", "qlora"):
        pytest.skip(reason = "the test_pp_moe_*_gloo.py files and test_parallel_deepseek_v41_gloo.py")
    if kind != "sft" and arch == "deepseek_v41":
        pytest.skip(reason = "refused: its stages run a forward of their own")
    if run.endswith("router_loss") and (kind != "dpo" or "wen" not in arch):
        pytest.skip(reason = "DPO of the families with a router loss")
    if kind == "grpo" and not hasattr(
        pytest.importorskip("trl").GRPOTrainer, "_generate_single_turn"
    ):
        pytest.skip(reason = "the worker records the rollouts of a newer TRL")
    run = dict(RUNS[run], gc = "unsloth")
    four = run["four"]
    if four:
        pytest.importorskip("bitsandbytes")
    tmp, one = reference(kind, arch, 4, **run)
    stages = _run(tmp, kind, 4, arch, 2, "pp=2", **run)
    for rank, res in enumerate(stages):
        assert f"stage {rank}" in res["stage"], res["stage"]
        assert res["ran"] == one["ran"] and res["ran"]["expert_lora"], (res["ran"], one["ran"])
        assert res["ran"]["memory"] != "none", res["ran"]
    kept = [(r["four_bit"] + r["four_bit_experts"]) for r in (one, *stages)]
    assert kept[0] == kept[1] + kept[2] and bool(kept[0]) == four, kept
    first, last = (set(r["grads"]) for r in stages)
    assert first and last and not first & last, "both stages train their own layers"
    whole = dict(
        stages[1],
        grads = {**stages[0]["grads"], **stages[1]["grads"]},
        state = {k: v for r in stages for k, v in r["state"].items() if k in r["grads"]},
    )
    _close(whole, one, (arch, kind), near_zero = arch == "deepseek_v41")
