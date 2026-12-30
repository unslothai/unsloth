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


def _block(
    monkeypatch,
    read,
    copies = 1,
    dp = 1,
    each = 2,
    repeats = 2,
    split = False,
    sampler_cls = None,
    train = 1,
    **attributes,
):
    """The prompts in one repeated block after the loader of a layout with `copies` ranks per replica is prepared."""
    import torch.distributed as dist

    from unsloth.models import tp_native

    monkeypatch.setattr(dist, "get_world_size", lambda *a: copies * dp)
    sampler = (sampler_cls or type("AnySampler", (), {"__module__": "trl.any"}))()
    if sampler_cls is None:
        # As TRL sizes it: every rank reads its own rows.
        sampler.batch_size = read * copies * dp // each
        sampler.mini_repeat_count, sampler.repeat_count = each, repeats
    if train:
        sampler._unsloth_tp_train = train  # as the train sampler of a tp / pp trainer is marked
    vars(sampler).update(attributes)
    tp_native._tp_repeated_rows(types.SimpleNamespace(sampler = sampler, batch_size = read), dp, split)
    return getattr(sampler, "batch_size", None)


def test_repeated_rows_follow_what_the_replicas_read(monkeypatch):
    # No trainer or sampler is known by name: the loader's batch and the block decide.
    assert _block(monkeypatch, 2, copies = 1) == 1
    assert _block(monkeypatch, 2, copies = 2) == 1
    assert _block(monkeypatch, 2, copies = 2, dp = 2) == 2
    assert _block(monkeypatch, 4, copies = 4) == 2
    assert _block(monkeypatch, 1, copies = 2, dp = 2) == 1  # a group over two replicas
    assert _block(monkeypatch, 4, copies = 2, dp = 2, split = True) == 2
    assert _block(monkeypatch, 2, copies = 2, batch_size = 1) == 1  # sized for the layout already
    assert _block(monkeypatch, 4, copies = 2, repeats = 1, batch_size = 1) == 1  # evaluation
    # Half a group per batch: right while every rollout reads another part of the block.
    assert _block(monkeypatch, 1, copies = 2) == 1
    assert _block(monkeypatch, 1, copies = 4) == 2
    with pytest.raises(ValueError, match = "gradient_accumulation_steps = 1"):
        _block(monkeypatch, 1, copies = 4, repeats = 4)
    with pytest.raises(ValueError, match = "repeats blocks of 8 rows"):
        _block(monkeypatch, 2, copies = 2, batch_size = 4)
    new = type("NewSampler", (), {"__module__": "trl.trainer.utils"})
    with pytest.raises(NotImplementedError, match = "NewSampler is not tested"):
        _block(monkeypatch, 2, copies = 2, sampler_cls = new)
    assert (
        _block(
            monkeypatch,
            2,
            copies = 2,
            sampler_cls = type("Own", (new,), {}),
            batch_size = 2,
            repeat_count = 2,
            mini_repeat_count = 2,
        )
        == 1
    )
    # Not marked: evaluation, SFT, DPO and the user's own samplers stay as they are, whatever their shape.
    assert _block(monkeypatch, 2, copies = 2, train = None) == 2
    assert _block(monkeypatch, 2, copies = 2, train = None, batch_size = 7) == 7
    assert _block(monkeypatch, 2, copies = 2, train = None, sampler_cls = new) is None
    # auto_find_batch_size: the loader reads half of what TRL sized the block for.
    assert _block(monkeypatch, 2, copies = 2, train = 2, batch_size = 4) == 1
    assert _block(monkeypatch, 2, copies = 2, train = 2, batch_size = 4, repeats = 1) == 1


def test_group_mean_trainers_need_whole_groups_on_each_rank():
    from unsloth.models import tp_native

    def check(
        bs,
        steps,
        dp = 1,
        split = False,
        name = "UnslothGRPOTrainer",
        **attributes,
    ):
        trainer = type(name, (), {})()
        trainer.args = types.SimpleNamespace(
            num_generations = 2, steps_per_generation = steps, per_device_train_batch_size = bs
        )
        trainer.accelerator = types.SimpleNamespace(split_batches = split)
        vars(trainer).update(attributes)
        tp_native._tp_refuse_split_groups(trainer, dp)

    check(1, 2)
    check(2, 2, dp = 2, split = True)
    check(1, 1, name = "SDFTTrainer")  # no group mean
    check(1, 1, rollout_func = print)  # pipeline stages alone: the replicas gather the group
    shared = dict(use_vllm = True, _unsloth_tp_shared_vllm = True)
    for own in ({}, shared, {"name": "RLOOTrainer"}):
        for case in (dict(bs = 1, steps = 1), dict(bs = 1, steps = 2, dp = 2, split = True)):
            with pytest.raises(ValueError, match = "multiple of num_generations"):
                check(**case, **own)
