# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Packed and padding-free SFTTrainer batches over two pipeline stages (UNSLOTH_PARALLEL=pp=2): the documents of
each batch are laid out as micro-batches of equal length, and losses, every gradient and the weights equal one
process. CPU gloo, fp32, tiny random checkpoints."""

import pytest
import torch
from pp_gloo_train import checkpoint, same_training, train

MODES = {
    "padding_free": dict(padding_free = True, packing = False, per_device_train_batch_size = 12),
    "packing": dict(packing = True, per_device_train_batch_size = 2, max_length = 48),
}


@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("family", ["llama", "qwen3", "gemma3_text", "qwen3_moe", "qwen2_moe"])
def test_pp2_packed_sft_matches_one_process(family, mode, tmp_path):
    pytest.importorskip("torch.distributed.pipelining")
    pytest.importorskip("trl")
    path = checkpoint(family, str(tmp_path / "model"))
    path = str(tmp_path / "model")
    moe = family.endswith("_moe")
    for ga, aux in ((1, 0.5 if moe else 0.0), (2, 0.0)):
        args = dict(MODES[mode], gradient_accumulation_steps = ga, router_aux_loss_coef = aux)
        kw = dict(trainer = "sft", args = args, rows = 80, eval = True)
        [one] = train(str(tmp_path), f"one{ga}", path, **kw)
        two = train(str(tmp_path), f"two{ga}", path, "pp=2", 2, **kw)
        for res in (one, *two):
            assert all("position_ids" in s and "attention_mask" not in s for s in res["seen"]), res[
                "seen"
            ]
        for rank, res in enumerate(two):
            assert f"stage {rank}" in res["stage"], res["stage"]
            assert res["fold"]["packed"] >= 1, res["fold"]  # documents ran back to back, not padded
        same_training(two, one)
