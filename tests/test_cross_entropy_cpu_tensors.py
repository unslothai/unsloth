# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The patched causal LM loss also reaches a model kept on the CPU (another model in the process was loaded
through Unsloth). Triton cannot read host tensors, so CPU logits take the torch path with the same semantics."""

import pytest
import torch


@pytest.mark.parametrize("scaling, softcap", [(0, 0), (0.5, 0), (0, 30.0), (2.0, 4.0)])
@pytest.mark.parametrize("n_items", [None, 3, "tensor", 0])
def test_cpu_logits_match_torch_cross_entropy(scaling, softcap, n_items):
    from unsloth.kernels.cross_entropy_loss import fast_cross_entropy_loss

    torch.manual_seed(0)
    logits = torch.randn(2, 5, 64, dtype = torch.bfloat16) * 8
    labels = torch.randint(0, 64, (2, 5))
    labels[0, :2] = -100
    if n_items == 0:
        labels[:] = -100
    a = logits.clone().requires_grad_()
    b = logits.clone().requires_grad_()
    n = torch.tensor(4) if n_items == "tensor" else n_items
    got = fast_cross_entropy_loss(
        a, labels, logit_softcapping = softcap, logit_scaling = scaling, n_items = n
    )
    x = b.float().flatten(0, 1)
    if scaling:
        x = scaling * x
    if softcap:
        x = softcap * torch.tanh(x / softcap)
    want = torch.nn.functional.cross_entropy(x, labels.flatten(), reduction = "sum")
    denom = {None: max(int((labels != -100).sum()), 1), 3: 3, "tensor": 4, 0: 1}[n_items]
    want = want / denom
    torch.testing.assert_close(got, want)
    got.backward()
    want.backward()
    torch.testing.assert_close(a.grad, b.grad)
    assert torch.isfinite(got)


def test_patched_causal_lm_loss_runs_on_cpu_logits():
    import transformers.loss.loss_utils as lu

    from unsloth.kernels.cross_entropy_loss import patch_loss_functions

    patch_loss_functions(torch_compile = False)
    loss_fn = lu.LOSS_MAPPING["ForCausalLM"]
    torch.manual_seed(1)
    logits = torch.randn(2, 6, 32, requires_grad = True)
    labels = torch.randint(0, 32, (2, 6))
    got = loss_fn(logits, labels, vocab_size = 32)
    want = torch.nn.functional.cross_entropy(
        logits[:, :-1].flatten(0, 1).float(), labels[:, 1:].flatten()
    )
    torch.testing.assert_close(got, want)
    got.backward()
    assert torch.isfinite(logits.grad).all()
