# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import json
import os
import subprocess
import sys
import types

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKER = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "_grpo_tp_prompt_coverage_worker.py"
)


def _free_port():
    from tests._rendezvous_port import free_port
    return free_port()


@pytest.mark.parametrize(
    "nproc, mode",
    [(2, "whole"), (4, "whole"), (4, "split")],
    ids = ["tp2", "dp2_tp2", "dp2_tp2_split"],
)
def test_grpo_tensor_parallel_epoch_reaches_every_prompt(tmp_path, nproc, mode):
    for name in ("trl", "datasets", "torch"):
        pytest.importorskip(name, reason = f"real GRPO training needs {name}")
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES = "",
        OMP_NUM_THREADS = "1",
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "c"),
    )
    for key in (
        "UNSLOTH_PP_SIZE",
        "UNSLOTH_CP_SIZE",
        "UNSLOTH_EP_SIZE",
        "UNSLOTH_FSDP2",
        "UNSLOTH_PARALLEL",
        "RANK",
        "WORLD_SIZE",
        "LOCAL_RANK",
        "MASTER_ADDR",
        "MASTER_PORT",
    ):
        env.pop(key, None)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nproc-per-node",
            str(nproc),
            "--master-port",
            str(_free_port()),
            WORKER,
            str(tmp_path),
            ROOT,
            mode,
        ],
        env = env,
        cwd = str(tmp_path),
        capture_output = True,
        text = True,
        timeout = 900,
    )
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-6000:]
    results = [json.loads((tmp_path / f"result_{rank}.json").read_text()) for rank in range(nproc)]
    # tp is the inner mesh dim: ranks 2k and 2k + 1 are the tp pair of dp replica k.
    for dp in range(nproc // 2):
        assert (
            results[2 * dp] == results[2 * dp + 1]
        ), "tp ranks disagree on the prompts they scored"
    replicas = results[::2]
    aligned = [res["aligned"] for res in replicas]
    for res in aligned:
        assert res["error"] is None, res["error"]
        assert all(len(group) == 2 and group[0] == group[1] for group in res["seen"]), res["seen"]
        assert res["grad_norms"] and all(g > 0 for g in res["grad_norms"]), res["grad_norms"]
    scored = sorted(group[0] for res in aligned for group in res["seen"])
    assert scored == list(range(8)), [res["seen"] for res in aligned]
    for res in replicas:
        misaligned = res["misaligned"]
        assert misaligned["seen"] == [], misaligned
        assert (
            misaligned["error"] is not None and "multiple of num_generations" in misaligned["error"]
        ), misaligned


def _fake_sampler_case(
    trainer_name,
    sampler_cls,
    split = False,
    dp = 1,
    bs = 1,
    steps = 2,
    next_trial = None,
):
    from unsloth.models import tp_native

    args = types.SimpleNamespace(
        num_generations = 2,
        steps_per_generation = steps,
        per_device_train_batch_size = bs,
        generation_batch_size = bs * steps * 2 * dp,
    )
    trainer = type(trainer_name, (), {})()
    trainer.args = args
    trainer.accelerator = types.SimpleNamespace(split_batches = split)
    sampler = sampler_cls()
    sampler.mini_repeat_count = 2
    sampler.batch_size = args.generation_batch_size // 2
    if next_trial is not None:
        trainer.num_generations, args.num_generations = 2, next_trial
    return tp_native._tp_grpo_repeat_sampler(trainer, sampler, dp)


def _trl_repeat_sampler():
    utils = pytest.importorskip(
        "trl.trainer.utils", reason = "the resize targets TRL's RepeatSampler"
    )
    return type("RepeatSampler", (), {"__module__": utils.__name__})


def test_resize_follows_subclassed_repeat_sampler_and_split_batches():
    base = _trl_repeat_sampler()
    npr = type("_UnslothNPRSampler", (base,), {})
    assert _fake_sampler_case("UnslothGRPOTrainer", npr).batch_size == 1
    assert _fake_sampler_case("UnslothRLOOTrainer", base, dp = 2).batch_size == 2
    # The config was edited for the next trial after this trainer was made.
    assert _fake_sampler_case("UnslothGRPOTrainer", base, next_trial = 4).batch_size == 1
    # split_batches: one batch of 4 rows dealt over 2 replicas, 2 prompts per block.
    assert _fake_sampler_case("UnslothGRPOTrainer", base, split = True, dp = 2, bs = 2).batch_size == 2
    with pytest.raises(ValueError, match = "multiple of num_generations"):
        _fake_sampler_case("UnslothGRPOTrainer", base, split = True, dp = 2, bs = 1)


def test_resize_leaves_non_group_trainers_alone():
    base = _trl_repeat_sampler()
    # SDFT shares the sampler but has no group mean: no resize, no refusal.
    assert _fake_sampler_case("UnslothSDFTTrainer", base, steps = 1).batch_size == 1
    with pytest.raises(ValueError, match = "multiple of num_generations"):
        _fake_sampler_case("UnslothGRPOTrainer", base, steps = 1)
