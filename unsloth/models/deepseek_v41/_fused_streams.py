# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Fuses the FP32 steps on DeepSeek-V4.1's residual streams for training: same formulas, no FP32 copies in between."""

import functools
import os
import types

import torch
from torch.autograd import Function
from torch.autograd.function import once_differentiable
from torch.utils.checkpoint import CheckpointError, _StopRecomputationError

from ...out_of_memory import out_of_memory_errors

_STATE = {"failed": False, "calls": 0}


def _switched_on():
    if os.environ.get("TORCHDYNAMO_DISABLE", "").strip().lower() in ("1", "true"):
        return False
    value = os.environ.get("UNSLOTH_DSV41_FUSED_STREAMS", "1").strip().lower()
    return value not in ("0", "false", "no", "off")


def _read(x, pre):
    return torch.sum(pre.unsqueeze(-1) * x.float(), dim = 2).to(x.dtype)


def _write(x, residual, post, comb):
    mix = comb[..., 0, :].unsqueeze(-1) * residual[..., 0, :].float().unsqueeze(-2)
    for i in range(1, comb.shape[-2]):
        mix = mix + comb[..., i, :].unsqueeze(-1) * residual[..., i, :].float().unsqueeze(-2)
    return (post.unsqueeze(-1) * x.float().unsqueeze(-2) + mix).to(x.dtype)


def _rsqrt(x, eps):
    return torch.rsqrt(x.float().square().mean(-1, keepdim = True) + eps)


def _rsqrt_backward(x, through_product, slope):
    return (through_product - slope * x.float()).to(x.dtype)


def _mix(mixes, scale, base, rounds, eps, hc):
    # Order of DeepseekV41HyperConnection.forward.
    pre = torch.sigmoid(mixes[..., :hc] * scale[0] + base[:hc]) + eps
    post = 2 * torch.sigmoid(mixes[..., hc : 2 * hc] * scale[1] + base[hc : 2 * hc])
    comb = (mixes[..., 2 * hc :] * scale[2] + base[2 * hc :]).unflatten(-1, (hc, hc))
    comb = comb.softmax(dim = -1) + eps
    comb = comb / (comb.sum(dim = -2, keepdim = True) + eps)
    for _ in range(rounds - 1):
        comb = comb / (comb.sum(dim = -1, keepdim = True) + eps)
        comb = comb / (comb.sum(dim = -2, keepdim = True) + eps)
    return pre, post, comb


@functools.lru_cache(maxsize = None)
def _compiled(function, device):
    # Its own code object for each card: Dynamo counts its limit of 8 variants per code object.
    code = function.__code__.replace(co_name = f"{function.__name__}_{device.type}_{device.index}")
    copy = types.FunctionType(code, function.__globals__, code.co_name)
    return torch.compile(copy, dynamic = True, fullgraph = True)


def _run(function, *args):
    with torch.autocast(device_type = args[0].device.type, enabled = False):
        return _compiled(function, args[0].device)(*args)


def _product(x, weight):
    with torch.autocast(device_type = x.device.type, enabled = False):
        return x.reshape(-1, x.shape[-1]).float().mm(weight).view(*x.shape[:-1], weight.shape[-1])


class _NormalizedProduct(Function):
    """(x @ fn.T) * rsqrt(mean(x^2) + eps) with a frozen fn. Both paths of x's gradient add up in FP32, before one rounding."""

    @staticmethod
    def forward(ctx, x, fn, eps):
        product, rsqrt = _product(x, fn.float().t()), _run(_rsqrt, x, eps)
        ctx.save_for_backward(x, fn, product, rsqrt)
        return product * rsqrt

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, fn, product, rsqrt = ctx.saved_tensors
        grad = grad.float()
        slope = (grad * product).sum(-1, keepdim = True) * rsqrt.pow(3) / x.shape[-1]
        return _run(_rsqrt_backward, x, _product(grad * rsqrt, fn.float()), slope), None, None


def _fits(hc, x):
    return (
        hc.training
        and x.is_cuda
        and torch.version.hip is None
        and x.dtype in (torch.bfloat16, torch.float16)
        and hc.fn.device
        == x.device  # offloaded: accelerate loads the weights in the module's forward hook
        and not hc.fn.requires_grad
        and not _STATE["failed"]
        and not torch.compiler.is_compiling()
        and _switched_on()
    )


def _guarded(function, *args):
    try:
        out = function(*args)
        _STATE["calls"] += 1
        return out
    except (_StopRecomputationError, CheckpointError, *out_of_memory_errors()):
        raise  # gradient checkpointing ends a recomputation with the first one
    except Exception as error:
        _STATE["failed"] = True
        print(
            "Unsloth: DeepSeek-V4.1 trains without its fused residual streams, which is slower: "
            f"{type(error).__name__}: {str(error)[:200]}"
        )
        return None


def _mixes(hc, x):
    mixes = _NormalizedProduct.apply(x.flatten(2), hc.fn, hc.norm_eps)
    return _run(
        _mix, mixes, hc.scale.float(), hc.base.float(), hc.sinkhorn_iters, hc.hc_eps, hc.hc_mult
    )


def fused_mixing(hc, x):
    """hc(x), or None: then the module's own code runs. The same holds for the two functions below."""
    return _guarded(_mixes, hc, x) if _fits(hc, x) else None


def read_streams(x, pre):
    return _guarded(_run, _read, x, pre)


def write_streams(x, residual, post, comb):
    return _guarded(_run, _write, x, residual, post, comb)
