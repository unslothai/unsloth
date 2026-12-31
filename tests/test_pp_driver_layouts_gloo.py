# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import pytest
import torch
from tests.pp_gloo_train import GRPO, MULTIMODAL, checkpoint, same_logs, same_training, train


@pytest.mark.parametrize("family", [f for f in MULTIMODAL if f != "gemma4_moe"])
@pytest.mark.parametrize("trainer", ["dpo", "grpo"])
def test_pp2_multimodal_checkpoints_train_on_text(trainer, family, tmp_path):
    # Gemma 4 E2B's per-layer inputs are looked up by every stage.
    pytest.importorskip("trl")
    pytest.importorskip("transformers.models." + family.replace("_e2b", ""))
    import transformers

    if int(transformers.__version__.split(".")[0]) < 5:
        pytest.skip("4.x: TRL's DPO wants a processor, and the pipeline refuses these models' loss")
    checkpoint(family, str(tmp_path / "model"))
    path = str(tmp_path / "model")
    args = dict(GRPO, max_completion_length = 8) if trainer == "grpo" else {}
    # The tiny Gemma 4's norms amplify fp32 rounding, so it runs in fp64.
    kw = dict(trainer = trainer, args = args, double = family.startswith("gemma4"))
    [one] = train(str(tmp_path), "one", path, **kw)
    two = train(str(tmp_path), "two", path, "pp=2", 2, **kw)
    if kw["double"]:
        assert {g.dtype for g in one["grads"][1].values() if g is not None} == {torch.float64}
    assert trainer == "dpo" or two[1]["driver"]["decode_steps"] > 0, two[1]["driver"]
    same_training(two, one, limit = 1e-3 if family == "gemma4_unified" else 3e-4, loss = 1e-4)


def test_pp2_x_ddp2_dpo_replicas_match_the_mean_of_two_batches(tmp_path):
    # DDP semantics: each replica's loss is over its own pairs, gradients are averaged.
    pytest.importorskip("trl")
    checkpoint("llama", str(tmp_path / "model"))
    path = str(tmp_path / "model")
    kw = dict(trainer = "dpo", args = dict(per_device_train_batch_size = 2))
    ddp = train(str(tmp_path), "ddp", path, "dp=2", 2, **kw)
    four = train(str(tmp_path), "four", path, "pp=2,dp=2", 4, **kw)
    stages = [[r for r in four if f"stage {k}" in r["stage"]] for k in range(2)]
    assert [len(s) for s in stages] == [2, 2]
    for pair in zip(*stages):
        same_training(pair, ddp[0])
        same_logs(pair, ddp[0])


@pytest.mark.parametrize(
    "trainer,family",
    [
        ("dpo", "llama"),
        ("dpo", "qwen3"),
        ("kto", "gemma3_text"),
        ("grpo", "llama"),
        ("grpo", "gemma3_text"),
    ],
)
def test_pp2_x_tp2_matches_one_process(trainer, family, tmp_path):
    pytest.importorskip("trl")
    checkpoint(family, str(tmp_path / "model"))
    path = str(tmp_path / "model")
    args = GRPO if trainer == "grpo" else dict(gradient_accumulation_steps = 2)
    [one] = train(str(tmp_path), "one", path, trainer = trainer, args = args)
    four = train(str(tmp_path), "four", path, "pp=2,tp=2", 4, trainer = trainer, args = args)
    assert trainer != "grpo" or four[-1]["driver"]["decode_steps"] > 0, four[-1]["driver"]
    same_training(four, one, limit = 2e-4 if trainer == "grpo" else 3e-5, loss = 1e-4)
    same_logs(four, one)


def test_pp4_dpo_matches_one_process(tmp_path):
    pytest.importorskip("trl")
    checkpoint("qwen3", str(tmp_path / "model"))
    path = str(tmp_path / "model")
    [one] = train(str(tmp_path), "one", path, trainer = "dpo")
    four = train(str(tmp_path), "four", path, "pp=4", 4, trainer = "dpo")
    same_training(four, one)
    same_logs(four, one)


def test_pp4_grpo_matches_one_process(tmp_path):
    pytest.importorskip("trl")
    checkpoint("llama", str(tmp_path / "model"))
    path = str(tmp_path / "model")
    [one] = train(str(tmp_path), "one", path, trainer = "grpo", args = GRPO)
    four = train(str(tmp_path), "four", path, "pp=4", 4, trainer = "grpo", args = GRPO)
    same_training(four, one, limit = 2e-4, loss = 1e-4)
