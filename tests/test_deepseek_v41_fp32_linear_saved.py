# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""fp32_linear (router logits, mHC projection) must not keep fp32 copies of a bf16 x / weight for backward:
an fp32 [T, hidden] x per router when the weight trains, an fp32 weight copy when it is frozen. Outputs and
grads must stay bitwise equal to autograd on F.linear(x.float(), weight.float())."""

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from unsloth.models.deepseek_v41 import modeling as dsv41  # noqa: E402


def _saved(fn, live):
    """(fp32 bytes autograd saves that are not one of the live inputs, saved storages)."""
    seen, total = set(), 0

    def pack(t):
        nonlocal total
        ptr = t.untyped_storage().data_ptr()
        if ptr not in seen and ptr not in live and t.dtype == torch.float32:
            total += t.untyped_storage().nbytes()
        seen.add(ptr)
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = fn()
    return out, total, seen


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("weight_trains", [False, True])
@pytest.mark.parametrize("autocast", [False, True])
def test_fp32_linear_saves_no_fp32_copies_and_matches(dtype, weight_trains, autocast):
    torch.manual_seed(0)
    x = torch.randn(2, 32, 128, dtype = dtype, requires_grad = True)
    weight = torch.randn(16, 128, dtype = dtype, requires_grad = weight_trains)
    live = {x.untyped_storage().data_ptr(), weight.untyped_storage().data_ptr()}
    with torch.autocast("cpu", dtype = torch.bfloat16, enabled = autocast):
        out, new_fp32, saved = _saved(lambda: dsv41.fp32_linear(x, weight), live)
    assert out.dtype == torch.float32
    if dtype == torch.bfloat16:
        assert new_fp32 == 0, f"{new_fp32} bytes of fp32 copies saved for backward"
    if not weight_trains:
        # dX needs only the weight: a frozen router must not keep x alive.
        assert x.untyped_storage().data_ptr() not in saved
    grad = torch.randn_like(out)
    out.backward(grad)

    x_ref = x.detach().clone().requires_grad_()
    weight_ref = weight.detach().clone().requires_grad_(weight_trains)
    ref = F.linear(x_ref.float(), weight_ref.float())
    ref.backward(grad)
    assert torch.equal(out, ref)
    assert x.grad.dtype == dtype and torch.equal(x.grad, x_ref.grad)
    if weight_trains:
        assert weight.grad.dtype == dtype and torch.equal(weight.grad, weight_ref.grad)
    else:
        assert weight.grad is None


def test_fp32_linear_no_grad_and_frozen_input():
    x = torch.randn(4, 8, dtype = torch.bfloat16)
    weight = torch.randn(3, 8, dtype = torch.bfloat16, requires_grad = True)
    with torch.no_grad():
        out = dsv41.fp32_linear(x, weight)
    assert out.dtype == torch.float32 and out.grad_fn is None
    out = dsv41.fp32_linear(x, weight)
    out.sum().backward()
    ref = weight.detach().clone().requires_grad_()
    F.linear(x.float(), ref.float()).sum().backward()
    assert torch.equal(weight.grad, ref.grad)
