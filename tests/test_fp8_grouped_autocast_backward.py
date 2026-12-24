# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""FP8GroupedLinear dequant fallback: backward multiplies by exactly the weight values the forward bmm used."""

import pytest
import torch

fp8 = pytest.importorskip("unsloth.kernels.fp8")
if not hasattr(fp8, "_FP8GroupedMM") or not hasattr(torch, "float8_e4m3fn"):
    pytest.skip("transformers without FP8GroupedLinear", allow_module_level = True)

N_GROUPS, OUT_PER, HIDDEN = 2, 16, 32


def _weight(block):
    g = torch.Generator().manual_seed(0)
    weight = (torch.randn(N_GROUPS * OUT_PER, HIDDEN, generator = g) * 2).to(torch.float8_e4m3fn)
    if block is None:
        return weight, torch.tensor(0.3711), None  # not a power of two: the dequant rounds
    rows, cols = N_GROUPS * OUT_PER // block[0], HIDDEN // block[1]
    scale_inv = torch.rand(rows, cols, generator = g) * 0.5 + 0.1137
    return weight, scale_inv, list(block)


def _autocast(device, dtype):
    return torch.autocast(device, dtype = dtype) if dtype else torch.autocast(device, enabled = False)


_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("block", [None, (8, 16)])
@pytest.mark.parametrize("autocast", [None, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("x_dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_grouped_fp8_backward_uses_the_forward_weight_values(autocast, x_dtype, block, device):
    if (
        device == "cuda"
        and torch.bfloat16 in (autocast, x_dtype)
        and not torch.cuda.is_bf16_supported()
    ):
        pytest.skip("this GPU has no bf16")
    weight, scale_inv, block_size = (
        t.to(device) if isinstance(t, torch.Tensor) else t for t in _weight(block)
    )
    # Forward weights: one-hot rows of x read W[g, :, h] out of y exactly (products with 1, sums of zeros).
    eye = (
        torch.eye(HIDDEN, dtype = x_dtype, device = device)
        .unsqueeze(1)
        .expand(HIDDEN, N_GROUPS, HIDDEN)
        .contiguous()
    )
    with _autocast(device, autocast):
        y = fp8._FP8GroupedMM.apply(eye, weight, scale_inv, N_GROUPS, block_size, None)
    w_forward = y.permute(1, 2, 0).float()  # (groups, out_per, hidden)
    # Backward weights: a one-hot grad reads W[g, o, :] out of grad_x exactly.
    x = torch.randn(OUT_PER, N_GROUPS, HIDDEN, device = device).to(x_dtype).requires_grad_()
    with _autocast(device, autocast):
        out = fp8._FP8GroupedMM.apply(x, weight, scale_inv, N_GROUPS, block_size, None)
    assert out.dtype == y.dtype
    grad = (
        torch.eye(OUT_PER, dtype = out.dtype, device = device)
        .unsqueeze(1)
        .expand(OUT_PER, N_GROUPS, OUT_PER)
        .contiguous()
    )
    out.backward(grad)
    assert x.grad.dtype == x_dtype and x.grad.shape == x.shape
    w_backward = x.grad.to(y.dtype).transpose(0, 1).float()  # (groups, out_per, hidden)
    assert torch.equal(w_backward, w_forward)
