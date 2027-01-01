# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import functools
import os
import types

import torch
from torch.autograd import Function
from torch.autograd.function import once_differentiable
from torch.utils.checkpoint import CheckpointError, _StopRecomputationError

from ...out_of_memory import out_of_memory_errors
from .._gc_train_scope import active_trainer

_STATE = {"failed": False, "calls": 0, "pays": False, "step": None, "gains": []}
# First step with the fused functions: about 20 s on a machine that never compiled them.
_COMPILE_SECONDS = 20.0


def _switched_on():
    if os.environ.get("TORCHDYNAMO_DISABLE", "").strip().lower() in ("1", "true"):
        return False
    value = os.environ.get("UNSLOTH_DSV41_FUSED_STREAMS", "auto").strip().lower()
    if value == "auto":
        return _STATE["pays"]
    return value not in ("0", "false", "no", "off")


def fuse_streams_now():
    """Asked where a layer is called, not inside it: its recomputation then runs the code its forward ran."""
    return not torch.compiler.is_compiling() and not _STATE["failed"] and _switched_on()


def _seconds_saved(layers, tokens):
    """In one forward and backward. RTX 3090, layers in RAM: 0.6 / 4 / 16 ms per layer at 512 / 1,024 / 2,048 tokens; on the card more."""
    size = tokens / 1024
    return layers * 0.003 * size * min(size, 2.0)


def weigh_run(model, layers, x):
    if _STATE["pays"] or not model.training or torch.compiler.is_compiling():
        return
    trainer = active_trainer()
    if trainer is None:
        return  # an own loop, of unknown length: UNSLOTH_DSV41_FUSED_STREAMS=1
    state = trainer.state
    step = (id(trainer), state.global_step)
    if step == _STATE["step"]:
        return  # an earlier forward of this step may still wait for its backward, which has to run the same code
    if _STATE["step"] is None or _STATE["step"][0] != step[0]:
        _STATE["gains"] = []
    _STATE["step"], gains = step, _STATE["gains"]
    gains.append(_seconds_saved(len(layers), x.shape[0] * x.shape[1]))
    left = (state.max_steps - state.global_step) * trainer.args.gradient_accumulation_steps
    _STATE["pays"] = left * sum(gains) / len(gains) > _COMPILE_SECONDS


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
    """Frozen fn. x's gradient adds both paths up in FP32, before one rounding."""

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
        args = x, _product(grad * rsqrt, fn.float()), slope
        out = _guarded(_run, _rsqrt_backward, *args)
        return _rsqrt_backward(*args) if out is None else out, None, None


def _fits(hc, x):
    return (
        hc.training
        and x.is_cuda
        and torch.version.hip is None
        and x.dtype in (torch.bfloat16, torch.float16)
        and hc.fn.device
        == x.device  # offloaded: accelerate loads the weights in the module's forward hook
        and not hc.fn.requires_grad
        and not torch.compiler.is_compiling()
    )


def _guarded(function, *args):
    try:
        out = function(*args)
        _STATE["calls"] += 1
        return out
    except (_StopRecomputationError, CheckpointError, *out_of_memory_errors()):
        raise  # gradient checkpointing ends a recomputation with the first one
    except Exception as error:
        if not _STATE["failed"]:
            print(
                "Unsloth: DeepSeek-V4.1 trains without its fused residual streams, which is slower: "
                f"{type(error).__name__}: {str(error)[:200]}"
            )
        _STATE["failed"] = True
        return None


def _mixes(hc, x):
    mixes = _NormalizedProduct.apply(x.flatten(2), hc.fn, hc.norm_eps)
    return _run(
        _mix, mixes, hc.scale.float(), hc.base.float(), hc.sinkhorn_iters, hc.hc_eps, hc.hc_mult
    )


def fused_mixing(hc, x, fuse):
    """hc(x), or None: then the module's own code runs. The same holds for the two functions below."""
    # `fuse` last: a compiled layer never reads it, so it does not compile again when it changes.
    return _guarded(_mixes, hc, x) if _fits(hc, x) and fuse else None


def read_streams(x, pre):
    return _guarded(_run, _read, x, pre)


def write_streams(x, residual, post, comb):
    return _guarded(_run, _write, x, residual, post, comb)


# Not in modeling.py: unsloth_zoo compiles that file's functions as whole graphs; before PyTorch 2.13 those cannot call hc.
_MIXING_ROUNDS = {"kernel": None, "failed": False}


def _token_mixing(hc, x):
    """Runs hc's rounds in one kernel for a one-token step; hc keeps its loop for unsloth_zoo's compiler and training"""
    if (
        not x.is_cuda
        or torch.version.hip is not None
        or _MIXING_ROUNDS["failed"]
        or hc.hc_mult & (hc.hc_mult - 1)
        or hc.fn.is_meta  # offloaded: accelerate loads the weights in the module's forward hook
    ):
        return hc(x)
    try:
        if _MIXING_ROUNDS["kernel"] is None:
            from ._mixing_kernel import mixing_rounds
            _MIXING_ROUNDS["kernel"] = mixing_rounds
        with torch.cuda.device(x.device):
            return _mixing_in_one_kernel(hc, x, _MIXING_ROUNDS["kernel"])
    except out_of_memory_errors():
        raise
    except Exception:
        _MIXING_ROUNDS["failed"] = True
        return hc(x)


def _mixing_in_one_kernel(hc, x, rounds):
    from .modeling import fp32_linear

    n, eps = hc.hc_mult, hc.hc_eps
    flat = x.flatten(2).float()
    rsqrt = torch.rsqrt(flat.square().mean(-1, keepdim = True) + hc.norm_eps)
    mixes = fp32_linear(flat, hc.fn) * rsqrt
    scale, base = hc.scale.float(), hc.base.float()
    pre = torch.sigmoid(mixes[..., :n] * scale[0] + base[:n]) + eps
    post = 2 * torch.sigmoid(mixes[..., n : 2 * n] * scale[1] + base[n : 2 * n])
    comb = (mixes[..., 2 * n :] * scale[2] + base[2 * n :]).unflatten(-1, (n, n))
    return pre, post, rounds(comb.softmax(dim = -1) + eps, hc.sinkhorn_iters, eps)


def mixing(hc, x, one_token, fuse):
    from . import modeling

    if one_token:
        return _token_mixing(hc, x), modeling.hc_pre, modeling.hc_post
    out = fused_mixing(hc, x, fuse)
    if out is None:
        return hc(x), modeling.hc_pre, modeling.hc_post
    return out, _pre, _post


def _pre(x, pre_mix):
    from . import modeling
    out = read_streams(x, pre_mix)
    return modeling.hc_pre(x, pre_mix) if out is None else out


def _post(x, residual, post, comb):
    from . import modeling
    out = write_streams(x, residual, post, comb)
    return modeling.hc_post(x, residual, post, comb) if out is None else out
