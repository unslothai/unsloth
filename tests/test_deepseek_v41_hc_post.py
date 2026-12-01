# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""hc_post (model.py:964-968) must not build the FP32 [b, s, hc, hc, d] product of comb and the residual stream,
in forward or backward, and must keep the reference's outputs and grads (bitwise on the tested devices)."""

import pytest

torch = pytest.importorskip("torch")
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

from unsloth.models.deepseek_v41 import modeling as dsv41  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _inputs(
    dtype,
    device,
    b = 2,
    s = 33,
    hc = 4,
    d = 256,
):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(b, s, d, generator = g).to(device, dtype)
    residual = torch.randn(b, s, hc, d, generator = g).to(device, dtype)
    post = (2 * torch.rand(b, s, hc, generator = g)).to(device)
    comb = torch.rand(b, s, hc, hc, generator = g).softmax(-1).to(device)
    grad = torch.randn(b, s, hc, d, generator = g).to(device, dtype)
    return [x, residual, post, comb], grad


def _run(fn, inputs, grad):
    inputs = [t.detach().clone().requires_grad_(True) for t in inputs]
    out = fn(*inputs)
    out.backward(grad)
    return [out.detach()] + [t.grad for t in inputs]


class _Shapes(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.shapes = []

    def __torch_dispatch__(
        self,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        out = func(*args, **(kwargs or {}))
        for t in out if isinstance(out, (tuple, list)) else (out,):
            if isinstance(t, torch.Tensor):
                self.shapes.append(tuple(t.shape))
        return out


def _largest_numel(fn, device):
    inputs, grad = _inputs(torch.bfloat16, device, b = 1, s = 16, hc = 4, d = 64)
    inputs = [t.requires_grad_(True) for t in inputs]
    with _Shapes() as mode:
        fn(*inputs).backward(grad)
    return max(torch.Size(s).numel() for s in mode.shapes)


@pytest.mark.parametrize("device", DEVICES)
def test_hc_post_has_no_hc_squared_temporary(device):
    stream = 1 * 16 * 4 * 64
    assert _largest_numel(dsv41.hc_post, device) == stream
    # The reference math does build the hc x larger product: the check above is not vacuous.
    assert _largest_numel(dsv41._hc_post_upcast, device) == 4 * stream


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("shape", [dict(), dict(hc = 2, d = 128), dict(hc = 8, d = 64)])
def test_hc_post_matches_the_reference(dtype, device, shape):
    inputs, grad = _inputs(dtype, device, **shape)
    ref = _run(dsv41._hc_post_upcast, inputs, grad)
    new = _run(dsv41.hc_post, inputs, grad)
    for name, a, b in zip(("out", "dx", "dresidual", "dpost", "dcomb"), ref, new):
        assert a.dtype == b.dtype, name
        assert torch.equal(a, b), name


@pytest.mark.parametrize("device", DEVICES)
def test_hc_post_error_vs_fp64_is_not_worse(device):
    inputs, grad = _inputs(torch.bfloat16, device, b = 1, s = 17, d = 512)
    exact = _run(dsv41._hc_post_upcast, [t.double() for t in inputs], grad.double())
    ref = _run(dsv41._hc_post_upcast, inputs, grad)
    new = _run(dsv41.hc_post, inputs, grad)
    for name, e, a, b in zip(("out", "dx", "dresidual", "dpost", "dcomb"), exact, ref, new):
        err_ref = (a.double() - e).abs().max()
        err_new = (b.double() - e).abs().max()
        assert err_new <= err_ref, name
