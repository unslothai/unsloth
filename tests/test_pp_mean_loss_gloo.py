# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Forwards that average the loss over one micro-batch (Gemma 3 / 4, Qwen3.5 up to Transformers 5.5) under pipeline parallel."""

from types import SimpleNamespace

import pytest
import torch

from tests._cp_tp_rl_runs import close, reference, run_worker  # noqa: F401

pytestmark = pytest.mark.timeout(900)


@pytest.mark.parametrize(
    "arch", ["mm:gemma3", "mm:gemma4", "mm:gemma4_moe", "mm:qwen3_5", "mm:qwen3_5_moe"]
)
def test_two_stages_match_one_process(reference, arch):  # noqa: F811
    pytest.importorskip("torch.distributed.pipelining")
    transformers = pytest.importorskip("transformers")
    config = {"mm:gemma3": "Gemma3Config", "mm:qwen3_5": "Qwen3_5Config"}
    config["mm:qwen3_5_moe"] = "Qwen3_5MoeConfig"
    if not hasattr(transformers, config.get(arch, "Gemma4Config")):
        pytest.skip(reason = f"{arch} needs a newer transformers")
    tmp, one = reference("sft", arch, 4, four = False, gc = "unsloth", args = {})
    ranks = run_worker(tmp, "sft", 4, arch, 2, "pp=2", four = False, gc = "unsloth", args = {})
    whole = dict(ranks[-1], grads = {}, state = {})
    for res in ranks:
        for name, grad in res["grads"].items():
            whole["grads"][name], whole["state"][name] = grad, res["state"][name]
    close(whole, one, arch)


def test_micro_batches_of_unequal_length_add_up_to_the_mean():
    from unsloth.models.pp_native import _token_share_of_mean_loss

    logits = torch.randn(4, 9, 11, requires_grad = True)
    labels = torch.randint(0, 11, (4, 9))
    labels[1, 3:] = -100
    mask = torch.ones(4, 9, dtype = torch.long)
    mask[2, 5:] = 0

    def mean(rows):
        kept = mask[rows][:, 1:] != 0
        return torch.nn.functional.cross_entropy(
            logits[rows][:, :-1][kept], labels[rows][:, 1:][kept]
        )

    items = int(((labels[:, 1:] != -100) & (mask[:, 1:] != 0)).sum())
    total = 0
    for row in range(4):
        out = SimpleNamespace(logits = logits[row : row + 1])
        kwargs = dict(labels = labels[row : row + 1], attention_mask = mask[row : row + 1])
        total = total + _token_share_of_mean_loss(out, mean([row]), kwargs, items, True)
    torch.testing.assert_close(total, mean([0, 1, 2, 3]))

    filler = dict(labels = torch.full((1, 9), -100), attention_mask = None)
    out = SimpleNamespace(logits = logits[:1])
    loss = _token_share_of_mean_loss(out, torch.tensor(float("nan")), filler, items, False)
    loss.backward()
    assert loss == 0 and torch.isfinite(logits.grad).all()
