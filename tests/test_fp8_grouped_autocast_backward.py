# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""FP8GroupedLinear dequant fallback: backward multiplies in the dtype the forward bmm ran in (autocast)."""

import pytest
import torch

fp8 = pytest.importorskip("unsloth.kernels.fp8")
if not hasattr(fp8, "_FP8GroupedMM") or not hasattr(torch, "float8_e4m3fn"):
    pytest.skip("transformers without FP8GroupedLinear", allow_module_level = True)


@pytest.mark.parametrize("autocast", [None, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("x_dtype", [torch.float32, torch.bfloat16])
def test_grouped_fp8_backward_under_autocast(autocast, x_dtype):
    if autocast is torch.float16 and x_dtype is torch.bfloat16:
        pytest.skip("autocast leaves a bf16 input in bf16 either way")
    g = torch.Generator().manual_seed(0)
    n_groups, out_per, hidden = 2, 8, 16
    weight = (torch.randn(n_groups * out_per, hidden, generator = g) * 0.5).to(torch.float8_e4m3fn)
    scale_inv = torch.tensor(0.25)
    x = torch.randn(3, n_groups, hidden, generator = g).to(x_dtype).requires_grad_()
    ctx = (
        torch.autocast("cpu", dtype = autocast) if autocast else torch.autocast("cpu", enabled = False)
    )
    with ctx:
        y = fp8._FP8GroupedMM.apply(x, weight, scale_inv, n_groups, None, None)
    grad = torch.randn(y.shape, generator = g).to(y.dtype)
    y.backward(grad)
    assert x.grad.dtype == x.dtype and x.grad.shape == x.shape
    # Reference: the same multiply in the dtype bmm ran in.
    W = (weight.float() * 0.25).to(y.dtype).view(n_groups, out_per, hidden)
    want = torch.einsum("bgo,goh->bgh", grad.float(), W.float())
    torch.testing.assert_close(x.grad.float(), want, rtol = 2e-2, atol = 2e-2)
