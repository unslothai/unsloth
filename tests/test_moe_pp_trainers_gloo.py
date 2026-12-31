# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _cp_tp_rl_runs import WORKER  # noqa: E402
from _cp_tp_rl_runs import _without_checkpointing  # noqa: E402
from _cp_tp_rl_runs import close as _close  # noqa: E402
from _cp_tp_rl_runs import run_worker as _run  # noqa: E402
from _shared.warm_script import WarmScripts  # noqa: E402
from pp_gloo_train import moe_layer_modes  # noqa: E402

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


@pytest.fixture(scope = "module")
def launch(tmp_path_factory):
    # On a CPU the import does not depend on the rank: one warm process for all ranks saves gigabytes.
    warm = WarmScripts(
        tmp_path_factory.mktemp("warm"), ("unsloth", "datasets"), per_run = ("RANK", "LOCAL_RANK")
    )

    def run(args, env, cwd, world, port):
        env = dict(env, UNSLOTH_FORCE_CPU = "1")  # the warm server imports unsloth with this env
        if world > 1:
            env.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port), TORCHELASTIC_RUN_ID = "none")
        ranks = []
        for rank in range(world):
            if world > 1:
                env.update(RANK = str(rank), LOCAL_RANK = str(rank))
                env.update(WORLD_SIZE = str(world), LOCAL_WORLD_SIZE = str(world))
            ranks.append(warm.start(WORKER, args, env, cwd, cwd / f"{world}.{rank}.log"))
        code = 0
        try:
            for rank in ranks:
                code = rank.wait(60 if code else 900) or code
        finally:
            for rank in ranks:
                rank.kill()
        return code, "\n".join(open(rank.log, errors = "replace").read() for rank in ranks)

    yield run
    warm.close()


@pytest.mark.parametrize(
    "run",
    [
        pytest.param(name, marks = pytest.mark.xdist_group(f"moe_pp_trainers_{run['four']}"))
        for name, run in RUNS.items()
    ],
)
@pytest.mark.parametrize("kind", ["sft", "dpo", "grpo"])
@pytest.mark.parametrize("arch", list(CLASSES))
def test_pp2_moe_trainers_match_one_process(launch, tmp_path, arch, kind, run):
    pytest.importorskip("torch.distributed.pipelining")
    transformers = pytest.importorskip("transformers")
    if CLASSES[arch] and not (
        hasattr(transformers, "Gemma4Config") and hasattr(transformers, CLASSES[arch])
    ):
        pytest.skip(reason = f"{arch} needs a newer transformers")
    if kind == "sft" and (arch, run) != ("deepseek_v41", "qlora"):
        pytest.skip(reason = "the test_pp_moe_*_gloo.py files and test_parallel_deepseek_v41_gloo.py")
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
    (one,) = _run(tmp_path, kind, 4, arch, 1, None, launch, **run)
    # DeepSeek-V4.1's layers have no compiled region.
    for compiled in moe_layer_modes() if arch != "deepseek_v41" else (False,):
        stages = _run(tmp_path, kind, 4, arch, 2, "pp=2", launch, compile = compiled, **run)
        _check_stages(stages, one, arch, kind, run, compiled)


def _check_stages(stages, one, arch, kind, run, compiled):
    for rank, res in enumerate(stages):
        assert f"stage {rank}" in res["stage"], res["stage"]
        assert (res["blocks_compiled"] > 0) == compiled, res["blocks_compiled"]
        ran = dict(one["ran"], compile = "block" if compiled else "eager")
        assert res["ran"] == ran and res["ran"]["expert_lora"], (res["ran"], one["ran"])
        assert (res["ran"]["memory"] == "none") == _without_checkpointing(run), res["ran"]
    if arch == "deepseek_v41" and kind != "sft":
        driver = stages[1]["driver"]  # the last stage drives
        # Packed DPO rows and left-padded GRPO rows get rows of their own; an answer token runs from the cache.
        assert driver["relayouts"], driver
        assert (kind == "grpo") == (driver["decode_steps"] > 0), driver
    kept = [(r["four_bit"] + r["four_bit_experts"]) for r in (one, *stages)]
    assert kept[0] == kept[1] + kept[2] and bool(kept[0]) == run["four"], kept
    first, last = (set(r["grads"]) for r in stages)
    assert first and last and not first & last, "both stages train their own layers"
    whole = dict(
        stages[1],
        grads = {**stages[0]["grads"], **stages[1]["grads"]},
        state = {k: v for r in stages for k, v in r["state"].items() if k in r["grads"]},
    )
    _close(whole, one, (arch, kind), near_zero = arch == "deepseek_v41")
