# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Full finetuning over two pipeline stages (UNSLOTH_PARALLEL=pp=2) with SFTTrainer and DPOTrainer: losses, every
gradient and the weights equal one process, a checkpoint resumes, and the saved model loads in one process. CPU
gloo, fp32, tiny random checkpoints."""

import os

import pytest
import torch
from pp_gloo_train import checkpoint, close, merged, same_training, train


@pytest.mark.parametrize(
    "family,trainer", [("llama", "sft"), ("qwen3", "sft"), ("qwen3_moe", "sft"), ("llama", "dpo")]
)
def test_pp2_full_finetuning_matches_one_process_and_saves_one_model(family, trainer, tmp_path):
    pytest.importorskip("torch.distributed.pipelining")
    pytest.importorskip("trl")
    checkpoint(family, str(tmp_path / "model"))
    path = str(tmp_path / "model")
    args = dict(router_aux_loss_coef = 0.0, learning_rate = 1e-3)
    if trainer == "dpo":
        args["precompute_ref_log_probs"] = True  # no second copy of the model for the reference
    kw = dict(trainer = trainer, args = args, full = True, save = True, loaded = family == "qwen3")
    [one] = train(str(tmp_path), "one", path, **kw)
    two = train(str(tmp_path), "two", path, "pp=2", 2, **kw)
    same_training(two, one, limit = 5e-5)
    import transformers

    def load(name):
        model = transformers.AutoModelForCausalLM.from_pretrained(
            str(tmp_path / name), torch_dtype = torch.float32
        )
        return dict(model.state_dict())

    close(load("two_saved"), load("one_saved"), 5e-5, "saved model")
    assert sorted(os.listdir(tmp_path / "two_saved")) == sorted(os.listdir(tmp_path / "one_saved"))


@pytest.mark.parametrize("trainer", ["sft", "dpo"])
def test_pp2_x_tp2_full_finetuning_matches_one_process_and_saves_one_model(trainer, tmp_path):
    pytest.importorskip("trl")
    checkpoint("llama", str(tmp_path / "model"))
    path = str(tmp_path / "model")
    args = dict(learning_rate = 1e-3)
    if trainer == "dpo":
        args["precompute_ref_log_probs"] = True
    kw = dict(trainer = trainer, args = args, full = True, save = True, loaded = trainer == "sft")
    [one] = train(str(tmp_path), "one", path, **kw)
    four = train(str(tmp_path), "four", path, "pp=2,tp=2", 4, **kw)
    same_training(four, one, limit = 5e-5)
    from safetensors.torch import load_file

    saved = [load_file(str(tmp_path / f"{n}_saved" / "model.safetensors")) for n in ("four", "one")]
    close(*saved, 5e-5, "saved model")


def test_pp2_full_finetuning_resumes_a_checkpoint(tmp_path):
    pytest.importorskip("trl")
    checkpoint("llama", str(tmp_path / "model"))
    path = str(tmp_path / "model")
    args = dict(max_steps = 4, save_strategy = "steps", save_steps = 2)
    whole = train(str(tmp_path), "whole", path, "pp=2", 2, trainer = "sft", full = True, args = args)
    again = train(
        str(tmp_path),
        "again",
        path,
        "pp=2",
        2,
        trainer = "sft",
        full = True,
        args = args,
        resume = str(tmp_path / "whole_run" / "checkpoint-2"),
    )
    close(merged(again, "weights"), merged(whole, "weights"), 1e-6, "resumed weights")
    assert again[0]["loss"][-2:] == pytest.approx(whole[0]["loss"][-2:], abs = 1e-6)
