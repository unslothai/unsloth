# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import json
import os
import subprocess
import sys
import types

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_grpo_tp_eval_groups_worker.py")


def _free_port():
    from tests._rendezvous_port import free_port
    return free_port()


def test_grpo_rloo_tensor_parallel_eval_keeps_whole_groups(tmp_path):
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
            "2",
            "--master-port",
            str(_free_port()),
            WORKER,
            str(tmp_path),
            ROOT,
        ],
        env = env,
        cwd = str(tmp_path),
        capture_output = True,
        text = True,
        timeout = 900,
    )
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-6000:]
    results = [json.loads((tmp_path / f"result_{rank}.json").read_text()) for rank in range(2)]
    assert results[0] == results[1], "tp ranks disagree"
    res = results[0]
    for algo in ("grpo", "rloo"):
        ok = res[f"{algo}_8"]
        assert ok["error"] is None, ok["error"]
        assert ok["eval_bs"] == 2, ok
        assert ok["eval_draws"], ok
        for draw in ok["eval_draws"]:
            assert len(draw["pid"]) == 2 and draw["pid"][0] == draw["pid"][1], draw
            assert draw["ids"][0] != draw["ids"][1], draw
        assert sorted({draw["pid"][0] for draw in ok["eval_draws"]}) == [0, 1], ok
        assert ok["eval_prepared"] and all(p == [False, 2] for p in ok["eval_prepared"]), ok
        assert ok["eval_steps"] and all(a == b for a, b in ok["eval_steps"]), ok
        if algo == "grpo":
            assert ok["eval_logs"] and ok["eval_logs"][-1]["eval_frac_reward_zero_std"] == 0.0, ok
        bad = res[f"{algo}_1"]
        assert (
            bad["error"] is not None
            and "per_device_eval_batch_size (1) must be a multiple of 2" in bad["error"]
        ), bad
        assert bad["eval_draws"] == [], bad


def _eval_case(
    eval_bs,
    requested = None,
    dp = 1,
    split = False,
    strategy = "steps",
    eval_dataset = True,
    per_gpu = None,
    generations = 2,
):
    from unsloth.models import tp_native

    trl_utils = pytest.importorskip(
        "trl.trainer.utils", reason = "the guard targets TRL's RepeatSampler"
    )
    repeat = type("RepeatSampler", (), {"__module__": trl_utils.__name__})
    trainer = type("UnslothGRPOTrainer", (), {})()
    trainer.args = types.SimpleNamespace(
        num_generations = generations,
        num_generations_eval = None,
        per_device_eval_batch_size = eval_bs,
        per_gpu_eval_batch_size = per_gpu,
        eval_strategy = strategy,
    )
    trainer.accelerator = types.SimpleNamespace(split_batches = split)
    trainer.eval_dataset = [0] if eval_dataset else None
    trainer._get_eval_sampler = lambda *a, **k: repeat()
    if requested is not None:
        trainer._unsloth_eval_batch_before_shrink = requested
    tp_native._tp_grpo_eval_batch(trainer, dp)
    return trainer


def test_eval_batch_restores_shrunk_request_and_refuses_partial_groups():
    assert _eval_case(1, requested = 8).args.per_device_eval_batch_size == 2
    assert _eval_case(4).args.per_device_eval_batch_size == 4
    assert _eval_case(1, requested = 8, dp = 2, split = True).args.per_device_eval_batch_size == 4
    with pytest.raises(ValueError, match = "multiple of 4"):
        _eval_case(2, dp = 2, split = True)
    with pytest.raises(ValueError, match = "multiple of 2"):
        _eval_case(1)
    with pytest.raises(ValueError, match = "multiple of 2"):
        _eval_case(3, requested = 2)
    # The deprecated per_gpu_eval_batch_size wins on transformers 4.x, so it is the size checked.
    with pytest.raises(ValueError, match = r"per_gpu_eval_batch_size \(1\) must be a multiple of 2"):
        _eval_case(2, per_gpu = 1)
    with pytest.raises(ValueError, match = r"\(1, shrunk from the requested 8\)"):
        _eval_case(1, requested = 8, dp = 2, split = True, generations = 8)
    trainer = _eval_case(1, strategy = "no", eval_dataset = False)
    with pytest.raises(ValueError, match = "multiple of 2"):
        trainer._get_eval_sampler()


def _vllm_case(
    eval_bs,
    generations = 2,
    **case,
):
    """TRL's engine appears after Trainer.__init__, so setup itself cannot check the evaluation batch."""
    from unsloth.models import tp_native

    trainer = _eval_case(8, generations = generations, **case)
    trainer.args.per_device_eval_batch_size = eval_bs
    trainer.use_vllm = True
    trainer.get_eval_dataloader = lambda: trainer._get_eval_sampler()

    def share():
        trainer._unsloth_tp_shared_vllm = True

    tp_native._tp_grpo_eval_batch(trainer, 1)
    return trainer, tp_native._tp_before_loaders(trainer, 1, share)


def test_vllm_eval_batch_is_checked_when_rows_are_asked_for():
    trainer, before = _vllm_case(1)
    for _ in range(2):  # a retried train() is refused again
        with pytest.raises(ValueError, match = "multiple of 2"):
            before()
    trainer.args.per_device_eval_batch_size = 2
    before()
    trainer.get_eval_dataloader()

    trainer, before = _vllm_case(8, generations = 8)
    sampler = trainer._get_eval_sampler
    before()
    before()
    assert trainer._get_eval_sampler is sampler

    class Config:
        def __init__(self, per_device_eval_batch_size = 4):
            pass

    # Unsloth's default of 4 holds half of 8 generations: raised, as on one card. A chosen 2 is refused.
    for size, want in ((4, 8), (2, None)):
        trainer, before = _vllm_case(size, generations = 8)
        args = Config()
        args.__dict__.update(vars(trainer.args))
        trainer.args = args
        if want is None:
            with pytest.raises(ValueError, match = "multiple of 8"):
                before()
        else:
            before()
            assert args.per_device_eval_batch_size == want

    trainer, before = _vllm_case(1, strategy = "no", eval_dataset = False)
    before()
    sampler = trainer._get_eval_sampler
    before()
    assert trainer._get_eval_sampler is sampler
    with pytest.raises(ValueError, match = "multiple of 2"):
        trainer.get_eval_dataloader()
