# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Packed SFT, DPO, KTO, ORPO and GRPO at their defaults (offloaded checkpointing, compiled blocks where they are on)
over two GPUs (UNSLOTH_PARALLEL=pp=2) against the same run on one GPU. NCCL, fp32, tiny checkpoints."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pp_gloo_train import MOE, checkpoint, close, same_training, train, two_cards  # noqa: E402

needs_two_gpus = pytest.mark.skipif(
    two_cards() is None,
    reason = "two pipeline stages over NCCL need two CUDA GPUs",
)
GRPO = dict(
    num_generations = 4, max_completion_length = 12, max_prompt_length = 64, beta = 0.1, learning_rate = 1e-2
)
# What cutting its batches alone moves one GPU by after 0, 1 and 2 updates: 0.36%, 1.65% and 3.01% of the gradient norm
# (Gemma 3 GRPO, bf16, RTX 3090). Two stages gave the same bits as that cut run.
CUT_DRIFT = (5e-3, 2e-2, 3.5e-2)
CASES = {
    "sft_padding_free": (
        "sft",
        dict(padding_free = True, packing = False, per_device_train_batch_size = 12),
    ),
    "sft_packing": ("sft", dict(packing = True, per_device_train_batch_size = 2, max_length = 48)),
    "sft_label_smoothing": ("sft", dict(label_smoothing_factor = 0.1)),
    "dpo": ("dpo", dict(gradient_accumulation_steps = 2)),
    "kto": ("kto", {}),
    "orpo": ("orpo", {}),
    "grpo": ("grpo", GRPO),
}


@needs_two_gpus
@pytest.mark.parametrize("family", ["qwen3", "gemma3_text", "qwen3_moe"])
@pytest.mark.parametrize("case", list(CASES))
def test_pp2_default_run_matches_one_gpu(case, family, tmp_path):
    pytest.importorskip("trl")
    trainer, args = CASES[case]
    checkpoint(family, str(tmp_path / "model"))
    path = str(tmp_path / "model")
    # TRL refuses a router loss for a model without routers.
    args = dict(args, router_aux_loss_coef = 0.001 if family in MOE and trainer != "grpo" else 0.0)
    kw = dict(trainer = trainer, args = args, rows = 80, gc = "default", max_seq_length = 1024)
    [one] = train(str(tmp_path), "one", path, gpus = "0", **kw)
    two = train(str(tmp_path), "two", path, "pp=2", 2, gpus = two_cards(), **kw)
    for rank, res in enumerate(two):
        assert f"stage {rank}" in res["stage"], res["stage"]
    if trainer == "sft" and "padding_free" in args or "packing" in args:
        assert two[0]["fold"].get("packed", 0) >= 1, two[0]["fold"]
    else:
        assert two[1]["driver"]["microbatches"] > two[1]["driver"]["forwards"], two[1]["driver"]
    if (
        trainer == "grpo" and family == "qwen3"
    ):  # rollouts take the fast one-token step on every stage
        stats = two[1]["driver"]
        assert stats["fast_decode_steps"] == stats["decode_steps"] > 0, stats
    if trainer != "sft" and family not in MOE:
        # Same micro-batches, same bits: what two stages add on their own.
        [cut] = train(str(tmp_path), "cut", path, gpus = "0", cut = True, **kw)
        assert cut["cut_forwards"] > 0
        if case == "orpo" and family == "gemma3_text":
            # Up to 0.8% and 3e-4 in the loss on RTX 3090s; the cut alone moves one GPU by up to 1.2%.
            same_training(two, cut, limit = (5e-3, 1.2e-2), loss = 5e-4)
        else:
            same_training(two, cut, limit = 1e-3, loss = 1e-5)
    same_training(two, one, limit = CUT_DRIFT if trainer == "grpo" else 3e-2, loss = 5e-3)


@needs_two_gpus
@pytest.mark.parametrize("family", ["qwen3_5", "gemma4_e2b"])
@pytest.mark.parametrize("trainer", ["sft", "dpo", "grpo"])
def test_pp2_multimodal_checkpoint_on_text_matches_one_gpu(trainer, family, tmp_path):
    pytest.importorskip("trl")
    pytest.importorskip("transformers.models." + family.replace("_e2b", ""))
    checkpoint(family, str(tmp_path / "model"))
    path = str(tmp_path / "model")
    kw = dict(trainer = trainer, args = GRPO if trainer == "grpo" else {}, rows = 40, gc = "default")
    [one] = train(str(tmp_path), "one", path, gpus = "0", **kw)
    two = train(str(tmp_path), "two", path, "pp=2", 2, gpus = two_cards(), **kw)
    same_training(two, one, limit = CUT_DRIFT if trainer == "grpo" else 3e-2, loss = 5e-3)


@needs_two_gpus
@pytest.mark.parametrize("trainer", ["sft", "dpo", "grpo"])
@pytest.mark.parametrize("layout", ["pp=4", "pp=2,tp=2"], ids = ["pp4", "pp2_tp2"])
def test_four_ranks_match_one_gpu(layout, trainer, tmp_path):
    """Two ranks per card where there are two cards: NCCL allows it for ranks that ask for it."""
    pytest.importorskip("trl")
    path = str(tmp_path / "model")
    # Wide enough that a tensor parallel half still holds whole heads.
    checkpoint("qwen3", path, hidden_size = 128, intermediate_size = 128, head_dim = 32)
    kw = dict(trainer = trainer, args = GRPO if trainer == "grpo" else {}, rows = 40, gc = "default")
    [one] = train(str(tmp_path), "one", path, gpus = "0", **kw)
    gpus = ",".join(map(str, range(min(torch.cuda.device_count(), 4))))
    four = train(str(tmp_path), "four", path, layout, 4, gpus = gpus, **kw)
    assert {res["stage"].split(" / ")[0] for res in four} == {
        f"PipelineParallel(stage {k}" for k in range(4 if layout == "pp=4" else 2)
    }
    same_training(four, one, limit = CUT_DRIFT if trainer == "grpo" else 3e-2, loss = 5e-3)


@needs_two_gpus
@pytest.mark.parametrize("trainer", ["rloo", "cpo"])
def test_pp2_more_trainers_match_one_gpu(trainer, tmp_path):
    pytest.importorskip("trl")
    path = str(tmp_path / "model")
    checkpoint("qwen3", path)
    args = {k: v for k, v in GRPO.items() if k != "beta"} if trainer == "rloo" else {}
    kw = dict(trainer = trainer, args = args, rows = 40, gc = "default")
    [one] = train(str(tmp_path), "one", path, gpus = "0", **kw)
    two = train(str(tmp_path), "two", path, "pp=2", 2, gpus = two_cards(), **kw)
    same_training(two, one, limit = CUT_DRIFT if trainer == "rloo" else 3e-2, loss = 5e-3)


@needs_two_gpus
@pytest.mark.parametrize("trainer", ["sft", "dpo"])
@pytest.mark.parametrize("layout", ["pp=2", "pp=2,tp=2"], ids = ["pp2", "pp2_tp2"])
def test_full_finetuning_matches_one_gpu_and_saves_one_model(layout, trainer, tmp_path):
    pytest.importorskip("trl")
    from safetensors.torch import load_file

    path = str(tmp_path / "model")
    checkpoint("qwen3", path, hidden_size = 128, intermediate_size = 128, head_dim = 32)
    args = dict(learning_rate = 1e-3)
    if trainer == "dpo":
        args["precompute_ref_log_probs"] = True  # no second copy of the model for the reference
    kw = dict(trainer = trainer, args = args, rows = 40, gc = "default", full = True, save = True)
    [one] = train(str(tmp_path), "one", path, gpus = "0", **kw)
    ranks = 4 if "tp" in layout else 2
    gpus = ",".join(map(str, range(min(torch.cuda.device_count(), ranks))))
    many = train(str(tmp_path), "many", path, layout, ranks, gpus = gpus, **kw)
    assert all("PipelineParallel(stage" in res["stage"] for res in many)
    same_training(many, one, limit = 3e-2, loss = 5e-3)
    before, *saved = [
        load_file(str(tmp_path / f"{name}" / "model.safetensors"))
        for name in ("model", "many_saved", "one_saved")
    ]
    moved = sum(float((saved[1][k].float() - before[k].float()).square().sum()) for k in before)
    apart = sum(float((saved[0][k].float() - saved[1][k].float()).square().sum()) for k in before)
    print("SAVED", layout, trainer, "apart", apart**0.5, "of", moved**0.5)
    assert moved > 0 and apart**0.5 <= 0.1 * moved**0.5
    close(*saved, 1e-2, "saved model")
