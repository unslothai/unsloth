# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import pytest
from real_accelerator import has_real_cuda
import torch

pytestmark = pytest.mark.gpu


@pytest.mark.skipif(not has_real_cuda(), reason = "CUDA Triton kernels required")
@pytest.mark.parametrize("vocab_size", [3, 131075])
@pytest.mark.parametrize("offset", [0.0, 128.0, 2**20, 2**24, -(2**24)])
def test_cross_entropy_logit_shift(vocab_size, offset):
    from unsloth.kernels.cross_entropy_loss import Fast_CrossEntropyLoss

    logits = torch.zeros(4, vocab_size, device = "cuda", dtype = torch.float32)
    # Includes an empty chunk for large vocabs, a confident label, and an ignored row.
    logits[1].fill_(-float("inf"))
    logits[1, [0, 1, vocab_size - 1]] = torch.tensor([0.0, -2.0, 0.0], device = "cuda")
    logits[2].fill_(-20.0)
    logits[2, -1] = 0.0
    logits = (logits + offset).requires_grad_()
    labels = torch.tensor([0, 1, vocab_size - 1, -100], device = "cuda")
    weights = torch.tensor([0.5, -1.0, 2.0, 3.0], device = "cuda")

    reference = logits.detach().double().requires_grad_()
    expected = torch.nn.functional.cross_entropy(reference, labels, reduction = "none")
    expected.backward(weights.double())

    actual = Fast_CrossEntropyLoss.apply(logits, labels, 0.0, 0.0)
    actual.backward(weights)

    torch.testing.assert_close(actual, expected.float(), rtol = 3e-5, atol = 0.0)
    torch.testing.assert_close(logits.grad, reference.grad.float(), rtol = 3e-5, atol = 0.0)
    torch.testing.assert_close(
        logits.grad.sum(dim = 1), torch.zeros_like(actual), rtol = 0.0, atol = 2e-6
    )
