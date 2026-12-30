# SPDX-License-Identifier: Apache-2.0
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import collections
import os
import sys
import threading
import torch
from transformers.activations import ACT2FN
from unsloth_zoo.utils import Version
from .utils import (
    _LORA_DTENSOR,
    _has_active_dora_adapter,
    _has_active_lora_bias,
    _has_multiple_active_adapters,
    addmm_,
    fast_dequantize,
    _base_quant_state,
    get_lora_parameters,
    get_lora_parameters_bias,
    get_lora_master_parameters_bias,
    Float8Tensor,
    _lora_fused_ok,
    matmul_lora,
    torch_amp_custom_fwd,
    torch_amp_custom_bwd,
)
from . import rms_layernorm as _rms_layernorm
from . import dequant_cache as _dq
from .fp8_lora import has_fp8_dgrad
from .input_rounding import apply_rounding, mlp_input_rounding, shared_input_rounding
from ..rocm_build import is_rocm_torch, rocm_version

_is_compiling = torch.compiler.is_compiling

# Inductor before torch 2.11 miscompiles traced backward passes and produces wrong LoRA gradients.
TRACE_LORA_FUNCTIONS = Version(torch.__version__) >= Version("2.11.0")


def _apply(function, *args):
    return function.apply(*args)


# None before torch 2.5.
_KEEP_GRAPH = getattr(torch._C._autograd, "_get_current_graph_task_keep_graph", None)


def _graph_retained():
    """True under retain_graph / create_graph, when a later traversal reads the saved tensors again."""
    if _KEEP_GRAPH is None or _is_compiling():
        return False
    return bool(_KEEP_GRAPH())


if not TRACE_LORA_FUNCTIONS:
    _apply = torch._dynamo.disable(_apply)


# torchao's NVFP4 / MX QAT linears fake-quantize inside forward(), so fused LoRA would train unquantized.
_FORWARD_FAKE_QUANT_LINEARS = None


def _forward_fake_quant_linears():
    global _FORWARD_FAKE_QUANT_LINEARS
    if _FORWARD_FAKE_QUANT_LINEARS is None:
        qat = sys.modules.get("torchao.prototype.qat")
        if qat is None:
            return ()
        _FORWARD_FAKE_QUANT_LINEARS = tuple(
            cls
            for cls in (
                getattr(qat, "NVFP4FakeQuantizedLinear", None),
                getattr(qat, "MXFakeQuantizedLinear", None),
            )
            if isinstance(cls, type)
        )
    return _FORWARD_FAKE_QUANT_LINEARS


def _torchao_weight_without_transpose(weight):
    """torchao INT8 / INT4 weights only multiply through their layer: the fused kernels would transpose them."""
    ao = sys.modules.get("torchao.utils")
    base = getattr(ao, "TorchAOBaseTensor", None)
    return (
        isinstance(base, type) and isinstance(weight, base) and not isinstance(weight, Float8Tensor)
    )


def _has_activation_fake_quantizer(proj):
    # A plain nn.Linear after merge_and_unload() has no lora_A / lora_B: check the layer itself.
    forward_fake_quant_linears = _forward_fake_quant_linears()
    modules = proj._modules
    base_layer = modules.get("base_layer", proj)
    if _torchao_weight_without_transpose(base_layer._parameters.get("weight")):
        return True
    lora_A, lora_B = modules.get("lora_A"), modules.get("lora_B")
    for module in (
        base_layer,
        *(() if lora_A is None else lora_A.values()),
        *(() if lora_B is None else lora_B.values()),
    ):
        if module._modules.get("activation_fake_quantizer") is not None or isinstance(
            module, forward_fake_quant_linears
        ):
            return True
    return False


# "0" restores the PEFT fallback.
FUSED_LORA_DROPOUT = os.environ.get("UNSLOTH_FUSED_LORA_DROPOUT", "1") != "0"
FUSED_LORA_BIAS = os.environ.get("UNSLOTH_FUSED_LORA_BIAS", "1") != "0"


def _active_lora_adapter(proj):
    if getattr(proj, "disable_adapters", True) or getattr(proj, "merged", False):
        return None
    adapter = getattr(proj, "active_adapters", None)
    if adapter is None:
        adapter = getattr(proj, "active_adapter", "default")
    if not isinstance(adapter, str):
        if not adapter:  # PEFT can leave an empty list here after delete_adapter.
            return None
        adapter = adapter[0]
    return adapter if adapter in proj.lora_A else None


def _lora_dropout_p(
    proj,
    X,
    adapter = False,
):
    """Dropout probability of the active adapter, 0.0 when it is a no-op, None when only PEFT can run it."""
    if adapter is False:
        adapter = _active_lora_adapter(proj)
    dropout = getattr(proj, "lora_dropout", None)
    if adapter is None or dropout is None or adapter not in dropout:
        return 0.0
    dropout = dropout[adapter]
    if isinstance(dropout, torch.nn.Identity) or not dropout.training:
        return 0.0
    if (
        type(dropout) is not torch.nn.Dropout
        or dropout.inplace
        or not FUSED_LORA_DROPOUT
        or X.device.type not in ("cuda", "xpu", "cpu")
    ):
        return None
    p = float(dropout.p)
    if p == 0:
        return 0.0
    return p if p < 1 else None


_silu = torch.nn.functional.silu
_SILU_TYPES = frozenset((type(ACT2FN["silu"]), torch.nn.SiLU))
# Gemma 1 configs name the exact GELU, but the model was trained with the tanh one that Unsloth computes.
_GELU_TYPES = frozenset(
    (
        torch.nn.GELU,
        *(type(ACT2FN[f"gelu{kind}"]) for kind in ("", "_new", "_fast", "_pytorch_tanh")),
    )
)


def has_silu_activation(mlp):
    """The fused SwiGLU kernel computes SiLU directly instead of calling mlp.act_fn."""
    # Decode runs this per layer and token, where nn.Module.__getattr__ costs more than the rest of the check.
    activation = mlp.__dict__.get("_modules", {}).get("act_fn")
    if activation is None:
        activation = getattr(mlp, "act_fn", None)
    return type(activation) in _SILU_TYPES and activation.__dict__.get("act", _silu) is _silu


def has_gelu_activation(mlp):
    """The fused GEGLU kernel computes the tanh GELU directly instead of calling mlp.act_fn."""
    return type(getattr(mlp, "act_fn", None)) in _GELU_TYPES


def lora_bias_blocks_fused(proj):
    return not FUSED_LORA_BIAS and _has_active_lora_bias(proj)


def _needs_peft_forward(proj, adapter):
    # LoRA variants and trainable base weights need PEFT's forward.
    variants = proj.__dict__.get("lora_variant")
    if variants and adapter in variants:
        return True
    return _base_weight_requires_grad(proj)


def _base_weight_requires_grad(proj):
    # A plain nn.Linear (after merge_and_unload() / unload()) is its own base layer.
    base = proj._modules.get("base_layer", proj)
    W = base._parameters.get("weight")
    return W is not None and W.requires_grad


_is_any_autocast_enabled = getattr(torch._C, "_is_any_autocast_enabled", None)


def _active_lora_requires_grad(projs):
    # One trainable adapter makes autograd run the fused backward even when X needs no grad.
    for proj in projs:
        adapter = _active_lora_adapter(proj)
        if adapter is None:
            continue
        for module in (proj.lora_A[adapter], proj.lora_B[adapter]):
            for p in module.parameters():
                if p.requires_grad:
                    return True
    return False


def _autocast_dtype_mismatch(X):
    # Fused matmuls return the autocast dtype but in-place LoRA keeps X's dtype, so a mismatch cannot be fused.
    if (
        _is_any_autocast_enabled is not None
        and not _is_compiling()
        and not _is_any_autocast_enabled()
    ):
        return False
    device_type = "cuda" if X.is_cuda else X.device.type
    return (
        torch.is_autocast_enabled(device_type) and torch.get_autocast_dtype(device_type) != X.dtype
    )


# Set by patch_peft_model on modules with float32 LoRA bases: they fuse only under bfloat16 autocast.
_BF16_AUTOCAST_ONLY = "_unsloth_fused_lora_bf16_autocast_only"

# Set when an earlier sibling branch also reads this QKV input (FalconH1 Mamba): QKV must not write dX into X.
_QKV_INPUT_SHARED = "_unsloth_fused_lora_qkv_input_shared"


def _autocast_master_dtype(module, projs, X):
    # PEFT adds LoRA to the bf16-rounded base and loses small updates; the fused path rounds base + LoRA once.
    if X.dtype is not torch.float32 and not (
        X.dtype is torch.bfloat16 and module.__dict__.get(_BF16_AUTOCAST_ONLY, False)
    ):
        return None
    if (
        _is_any_autocast_enabled is not None
        and not _is_compiling()
        and not _is_any_autocast_enabled()
    ):
        return None
    device_type = "cuda" if X.is_cuda else X.device.type
    if (
        not torch.is_autocast_enabled(device_type)
        or torch.get_autocast_dtype(device_type) is not torch.bfloat16
    ):
        return None
    for proj in projs:
        if proj.__dict__.get("_unsloth_tp_local") is not None:
            return None
        base = proj._modules.get("base_layer")
        if base is None or getattr(base, "weight_fake_quantizer", None) is not None:
            return None
        if getattr(type(base), "_unsloth_mxfp4_packed_linear", False):
            return None
        if getattr(base, "quant_method", None) is not None:
            return None
        W = base._parameters.get("weight")
        if (
            type(W) is not torch.nn.Parameter
            or type(W.data) is not torch.Tensor
            or W.dtype is not torch.float32
            or W.requires_grad
            or W.ndim != 2
            or W.shape[1] == 1
            or getattr(W, "quant_state", None) is not None
        ):
            return None
    return torch.bfloat16


def _is_plain_lora(proj):
    # Reads __dict__ because getattr is slower on this per-call path.
    state = proj.__dict__
    adapter = state.get("_active_adapter")
    if type(adapter) is not str:
        if type(adapter) is not list or len(adapter) != 1:
            return False
        adapter = adapter[0]
    if state.get("_disable_adapters", True) or state.get("merged_adapters"):
        return False
    variants = state.get("lora_variant")
    if variants and adapter in variants:
        return False
    modules = proj._modules
    base = modules.get("base_layer")
    W = None if base is None else base._parameters.get("weight")
    if W is not None and W.requires_grad:
        return False
    dropout = modules.get("lora_dropout")
    lora_B = modules.get("lora_B")
    if dropout is None or lora_B is None:
        return False
    lora_B = lora_B._modules.get(adapter)
    return (
        type(dropout._modules.get(adapter)) is torch.nn.Identity
        and lora_B is not None
        and lora_B._parameters.get("bias") is None
    )


def _lora_dropout_and_bias(projs, X):
    """Returns (dropout probabilities or None, lora_B biases), or None when PEFT must run."""
    if _autocast_dtype_mismatch(X):
        return None
    for proj in projs:
        if not _is_plain_lora(proj):
            break
    else:
        return None, (None,) * len(projs)
    dropout_p, biases = [], []
    # Before torch 2.11 fused Functions are Dynamo-disabled: PEFT's forward avoids a graph break here.
    peft_when_unplain = not TRACE_LORA_FUNCTIONS and _is_compiling()
    has_dropout_module = False
    grad_enabled = None
    for proj in projs:
        if peft_when_unplain and not _is_plain_lora(proj):
            return None
        adapter = _active_lora_adapter(proj)
        if adapter is None:
            # Enabled adapter missing from this projection: PEFT runs the base layer alone.
            if not getattr(proj, "disable_adapters", True) and not getattr(proj, "merged", False):
                return None
            # Disabled or merged: fused backward needs LoRA weights, so PEFT runs it under grad.
            if grad_enabled is None:
                grad_enabled = torch.is_grad_enabled()
            if grad_enabled and (
                X.requires_grad
                or _base_weight_requires_grad(proj)
                or _active_lora_requires_grad(projs)
            ):
                return None
            dropout_p.append(0.0)
            biases.append(None)
            continue
        if _needs_peft_forward(proj, adapter):
            return None
        dropout = getattr(proj, "lora_dropout", None)
        has_dropout_module |= (
            dropout is not None
            and adapter in dropout
            and type(dropout[adapter]) is not torch.nn.Identity
        )
        p = _lora_dropout_p(proj, X, adapter)
        if p is None:
            return None
        if p and proj.__dict__.get("_unsloth_tp_style") == "rowwise":
            # Row-parallel X is this rank's shard: the projection's own forward draws the matching mask slice.
            return None
        dropout_p.append(p)
        biases.append(proj.lora_B[adapter].bias)
    if any(lora_bias_blocks_fused(proj) for proj in projs):
        return None
    # Eval dropout (p = 0) keeps the dropout route, still skipping the global dequant scratch.
    keep = any(dropout_p) or has_dropout_module
    return (tuple(dropout_p) if keep else None), tuple(biases)


def _dropout_forward(X, p):
    # Matches torch.nn.Dropout RNG: native_dropout on CUDA/XPU, bernoulli_ in X's dtype on CPU.
    if not p:
        return X, None
    if X.device.type == "cpu":
        noise = torch.empty_like(X).bernoulli_(1 - p)
        mask = noise.bool()
        return X * noise.div_(1 - p), mask
    return torch.native_dropout(X, p, True)


def _dropout_replay(
    T,
    mask,
    p,
    S = 1.0,
):
    # S * T * mask / (1 - p): with S = 1 exactly the dropout forward's output.
    if mask.device.type == "cpu":
        T = T * mask.to(T.dtype).div_(1 - p)
        return T if S == 1 else T.mul_(S)
    return torch.ops.aten.native_dropout_backward(T, mask, S / (1.0 - p))


def _matmul_lora_ext(X, X_lora, W, W_quant, A, B, S, bias):
    # matmul_lora: LoRA branch reads X_lora and lora_B's bias; no global dequant scratch.
    dtype = X.dtype
    fused = bias is None and _lora_traced_ok(A, B, X = X) and _lora_fused_ok(W, W_quant, dtype)
    if A is None or fused or (X_lora is X and bias is None):
        XA = None
        if A is not None and X_lora is not X:
            XA = torch.matmul(X_lora.reshape(-1, X_lora.shape[-1]), A.to(dtype).t())
        return matmul_lora(X, W, W_quant, A, B, S, use_global_buffer = False, XA = XA, fused = fused)
    out = matmul_lora(X, W, W_quant, None, None, None, use_global_buffer = False)
    XA = torch.matmul(X_lora.reshape(-1, X_lora.shape[-1]), A.to(dtype).t())
    out2d = out.view(-1, out.shape[-1])
    if bias is None:
        out2d = addmm_(out2d, XA, B.to(dtype).t(), alpha = S)
    else:
        # PEFT's rounding order; add(alpha = S) is avoided because Inductor (torch 2.13) miscompiles it here.
        out2d = out2d.add_(torch.addmm(bias.to(dtype), XA, B.to(dtype).t()).mul_(S))
    # A subclass operand comes back from the in-place update as its own type; keep it.
    return out if type(out2d) is type(out) else out2d.view(out.shape)


def _add_lora_dX(dX, y_dB, A, S, mask, p):
    # dX += S * y_dB @ A.t(), through the dropout mask when there is one.
    if mask is None:
        addmm_(dX, y_dB, A.t(), alpha = S)
    else:
        dX.add_(_dropout_replay(y_dB @ A.t(), mask, p, S))


def _base_dgrad_accum(dX, dY, W, W_quant):
    # dX += dY @ base weight; the weight is dequantized transposed, so W.t() below restores it.
    if _dq.traced_route(W, W_quant):
        return _dq.nf4_addmm_(dX, dY, W.t(), W_quant)
    W = _dq.dequantize(W.t(), W_quant, dtype = dY.dtype, rows = _dq.rows_of(dY))
    if W.dtype != dX.dtype and _dq._is_bnb_nf4(W_quant):
        # NF4 decodes to the quant state's dtype and in-place addmm_ skips autocast.
        W = W.to(dX.dtype)
    return addmm_(dX, dY, W.t())


def _base_dgrad(
    dY,
    W,
    W_quant,
    out = None,
):
    # dY @ base weight into a new tensor (or out, eager only).
    if out is None and _dq.traced_route(W, W_quant):
        return _dq.nf4_matmul(dY, W.t(), W_quant)
    W = _dq.dequantize(W.t(), W_quant, dtype = dY.dtype, rows = _dq.rows_of(dY))
    if W.dtype != dY.dtype and _dq._is_bnb_nf4(W_quant):
        # matmul(out = ...) skips autocast too: as nf4_matmul.
        W = W.to(dY.dtype)
    return torch.matmul(dY, W.t(), out = out)


def _grad_needed(ctx, index):
    # A handcrafted ctx without the flags computes every gradient.
    needs = getattr(ctx, "needs_input_grad", None)
    return needs is None or index >= len(needs) or bool(needs[index])


def _t(x):
    return None if x is None else x.t()


# gfx12 16-bit GEMMs can read past operands when the inner dim is not a multiple of 128 (#22051),
# except past an operand whose width is a multiple of 512.
_KTAIL = 128
_KWIDTH = 512
_KTAIL_MODE = os.environ.get("UNSLOTH_ROCM_GEMM_KTAIL_PAD", "auto").strip().lower()
_KTAIL_FORCE = _KTAIL_MODE in ("1", "true", "yes", "on")
_KTAIL_OFF = _KTAIL_MODE in ("0", "false", "no", "off")


def _rocm_repaired(version):
    """AMD repaired it in ROCm 10.1 (HIP 7.16; ROCm 10.0 is HIP 7.15). A wheel without a HIP version names ROCm's own."""
    try:
        version = tuple(int(part) for part in str(version).split(".")[:2])
    except ValueError:
        return False
    return (7, 16) <= version < (10, 0) or version >= (10, 1)


def _ktail_device_indices():
    """Read once at import: a lazy fill in the traced backward is a graph break."""
    if _KTAIL_OFF or not is_rocm_torch(torch) or _rocm_repaired(rocm_version(torch)):
        return frozenset()
    try:
        count = torch.cuda.device_count()
    except Exception:
        return frozenset()
    indices = set()
    for index in range(count):
        try:
            arch = str(getattr(torch.cuda.get_device_properties(index), "gcnArchName", ""))
        except Exception:
            continue
        if arch.startswith("gfx12"):
            indices.add(index)
    return frozenset(indices)


_KTAIL_DEVICES = _ktail_device_indices()


def _ktail_pad(x):
    if _KTAIL_OFF:
        return False
    if _KTAIL_FORCE:
        return True
    return bool(_KTAIL_DEVICES) and x.is_cuda and x.device.index in _KTAIL_DEVICES


_KTAIL_KEEP = {}


def _ktail_keep(t, device):
    # Bool mask over the last _KTAIL tokens: True for the t tail tokens the aligned main GEMM misses.
    key = (t, device)
    keep = _KTAIL_KEEP.get(key)
    if keep is None:
        with torch.inference_mode(False):
            if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
                # Captured kernels do not run now: a mask built here is valid only inside the graph.
                return torch.arange(_KTAIL, device = device) >= (_KTAIL - t)
            # Blocking host copy: the mask is ready before any other stream can read it from the cache.
            keep = (torch.arange(_KTAIL) >= (_KTAIL - t)).to(device)
        _KTAIL_KEEP[key] = keep
    return keep


def tokens_mm(a, b):
    if not _ktail_pad(a) or a.shape[1] % _KTAIL == 0:
        return torch.mm(a, b)
    if torch.is_autocast_enabled(a.device.type):  # mm would cast the copies to new, tight ones
        dtype = torch.get_autocast_dtype(a.device.type)
        a, b = a.to(dtype), b.to(dtype)
    return torch.mm(_spare_rows(a.t()).t(), _spare_rows(b))


def _spare_rows(x):
    # The width limit needs whole rows in memory: mm clones an expanded or stepped x, maybe along the tokens.
    if x.shape[1] % _KWIDTH == 0 and x.stride(1) == 1 and x.stride(0) >= x.shape[1]:
        return x
    # Not a no-op: the kernel reads on to the end of its tile, at most 512 values (1 KB) past x.
    rows = max(_KTAIL, -(-512 // x.shape[1]))
    return torch.cat((x, x.new_zeros((rows, x.shape[1]))))[: x.shape[0]]


def _tokens_addmm_(out, a, b, alpha):
    # Device first: off-ROCm, a traced backward must not guard on the token count.
    if not _ktail_pad(a) or a.shape[1] % _KTAIL == 0:
        return out.addmm_(a, b, alpha = alpha, beta = 0)
    K = a.shape[1]
    K0 = K - K % _KTAIL
    if K0 and not _is_compiling():
        # Tail GEMM reads the last 128 tokens in place, overlap masked to 0; the view must be 16-byte aligned.
        tail_a, tail_b = a[:, K - _KTAIL :], b[K - _KTAIL :]
        copy_a = a.shape[0] <= b.shape[1]
        if (tail_b if copy_a else tail_a).data_ptr() % 16 == 0:
            keep = _ktail_keep(K - K0, a.device)
            if copy_a:
                tail_a = torch.where(keep, tail_a, 0)
            else:
                tail_b = torch.where(keep[:, None], tail_b, 0)
            out.addmm_(tail_a, tail_b, alpha = alpha, beta = 0)
            out.addmm_(a[:, :K0], b[:K0], alpha = alpha, beta = 1)
            return out
    tail_a = a.new_zeros((a.shape[0], _KTAIL))
    tail_a[:, : K - K0] = a[:, K0:]
    tail_b = b.new_zeros((_KTAIL, b.shape[1]))
    tail_b[: K - K0] = b[K0:]
    # Tail first: beta = 0 initializes out, which the main GEMM (if any) accumulates onto.
    out.addmm_(tail_a, tail_b, alpha = alpha, beta = 0)
    if K0:
        out.addmm_(a[:, :K0], b[:K0], alpha = alpha, beta = 1)
    return out


def _lora_AB_grads(X, mask, p, y_dB, A, B, dY, S, need_A, need_B):
    # A, B transposed; Xd = X through the LoRA dropout mask. None for a frozen factor.
    if not (need_A or need_B):
        return None, None
    d_A = d_B = None
    Xd = X if mask is None else _dropout_replay(X, mask, p)
    if need_A:
        d_A = torch.empty_like(A)
        _tokens_addmm_(d_A, Xd.t(), y_dB, S)
    if need_B:
        d_B = torch.empty_like(B)
        _tokens_addmm_(d_B, A.t() @ Xd.t(), dY, S)
    return d_A, d_B


def _shared_XA(X, As, dtype):
    # Eager only: one X @ concatenated A's for strided layouts; sparse adapters stay separate.
    if not all(A.layout == torch.strided for A in As):
        return [torch.matmul(X, A.to(dtype).t()) for A in As]
    XA = torch.matmul(X, torch.cat([A if A.dtype is dtype else A.to(dtype) for A in As], 0).t())
    return XA.split_with_sizes([A.shape[0] for A in As], 1)


def _shared_lora_backward(
    X,
    dYs,
    As,
    Bs,
    S,
    dX_out,
    need_A = None,
    need_B = None,
    lora_dX = True,
):
    # lora_dX = False returns (dB, A rows) so a base dgrad can add S * dB @ A itself.
    need_A = (True,) * len(As) if need_A is None else need_A
    need_B = (True,) * len(Bs) if need_B is None else need_B
    A_rows = torch.cat([A.t() for A in As], 0)
    rs = [B.shape[0] for B in Bs]
    d_Bs = [None] * len(Bs)
    if any(need_B):
        for i, (AX_, dY, B) in enumerate(zip((A_rows @ X.t()).split_with_sizes(rs, 0), dYs, Bs)):
            if need_B[i]:
                d_Bs[i] = _tokens_addmm_(torch.empty_like(B), AX_, dY, S)
        # The last view keeps the whole A @ X.t() buffer alive otherwise.
        del AX_
    if _is_compiling() or torch.is_grad_enabled():
        # Traced: slice writes add scatter copies; create_graph can't write into split views.
        dB = torch.cat([dY @ B.t() for dY, B in zip(dYs, Bs)], 1)
    else:
        dB = dYs[0].new_empty((X.shape[0], A_rows.shape[0]))
        for dB_, dY, B in zip(dB.split_with_sizes(rs, 1), dYs, Bs):
            dB_.addmm_(dY, B.t(), beta = 0)
    d_As = [None] * len(As)
    if any(need_A):
        dA = dB.new_empty((A_rows.shape[0], X.shape[1]))
        _tokens_addmm_(dA, dB.t(), X, S)
        d_As = [dA_.t() if need else None for dA_, need in zip(dA.split_with_sizes(rs, 0), need_A)]
        del dA
    if not lora_dX:
        return d_As, d_Bs, (dB, A_rows)
    return d_As, d_Bs, _shared_lora_dX(dB, A_rows, S, dX_out)


def _shared_lora_dX(dB, A_rows, S, dX_out):
    if dX_out is None and _is_compiling():
        return torch.addmm(dB.new_zeros(1), dB, A_rows, beta = 0, alpha = S)
    if dX_out is None:
        # beta = 0 never reads the uninitialized buffer.
        return dB.new_empty((dB.shape[0], A_rows.shape[1])).addmm_(dB, A_rows, beta = 0, alpha = S)
    addmm_(dX_out, dB, A_rows, alpha = S, beta = 0)
    return dX_out


def _has_dgrad_lora(W_quant) -> bool:
    return callable(getattr(type(W_quant), "dgrad_lora", None))


def _dgrad_lora_first(dB_A, W_quant, W, dY, S, dX_out):
    dB, A_rows = dB_A
    dX = W_quant.dgrad_lora(dY, W, dB, A_rows, S)
    if dX is None:
        dX = W_quant.dgrad_accum(dY, W, _shared_lora_dX(dB, A_rows, S, dX_out))
    return dX


def _lora_traced_ok(*lora_weights, X = None):
    # DTensor X or LoRA weights use base-then-LoRA order; backward must take the same path.
    if any(isinstance(t, _LORA_DTENSOR) for t in (X, *lora_weights)):
        return False
    # Traced plain tensors of dynamic shape can recompile with a zero output width on torch 2.14.
    return not _is_compiling() or all(
        t is None or isinstance(t, torch.nn.Parameter) for t in lora_weights
    )


def _mlp_fused_ok(
    gateW,
    gateW_quant,
    upW,
    upW_quant,
    downW,
    downW_quant,
    dtype,
    allow_fp16 = False,
    fp8 = False,
):
    # All or none: the forward and backward of one module use one order.
    return (
        _lora_fused_ok(gateW, gateW_quant, dtype, allow_fp16, fp8)
        and _lora_fused_ok(upW, upW_quant, dtype, allow_fp16, fp8)
        and _lora_fused_ok(downW, downW_quant, dtype, allow_fp16, fp8)
    )


def _qkv_fused_ok(
    QW,
    QW_quant,
    KW,
    KW_quant,
    VW,
    VW_quant,
    dtype,
    allow_fp16 = False,
    fp8 = False,
):
    return (
        _lora_fused_ok(QW, QW_quant, dtype, allow_fp16, fp8)
        and _lora_fused_ok(KW, KW_quant, dtype, allow_fp16, fp8)
        and _lora_fused_ok(VW, VW_quant, dtype, allow_fp16, fp8)
    )


def _has_fp8_weight(*weights):
    return any(isinstance(W, Float8Tensor) or W.dtype == torch.float8_e4m3fn for W in weights)


def _record_fused(ctx, fused_dtype):
    # The weights passed _lora_fused_ok at this dtype in the forward; the backward reuses that answer.
    ctx.fused_dtype = fused_dtype
    ctx.fused_compiling = _is_compiling()


def _fused_reused(ctx, dtype):
    return (
        dtype is getattr(ctx, "fused_dtype", None)
        and getattr(ctx, "fused_compiling", None) == _is_compiling()
    )


def _lora_bias_grad(dY, S):
    # Autograd casts it to the bias dtype.
    return dY.sum(0, dtype = torch.float32).mul_(S)


def _may_overwrite_input(X):
    # Backward writes dX into X, unsafe when an RMSNorm saved X, even via a view (tiled MLP).
    if _is_compiling():
        return True
    base = X._base
    return not (
        getattr(X, "_unsloth_rmsnorm_saved", False)
        or (base is not None and getattr(base, "_unsloth_rmsnorm_saved", False))
    )


# Checkpoint replay may skip the down projection only if the layer is the whole checkpointed function.
_SKIP_DOWN_TLS = threading.local()
MLP_DOWN_SKIP_STATS = collections.Counter()
_SKIP_DOWN_ENABLED = os.environ.get("UNSLOTH_GC_SKIP_MLP_DOWN", "1") != "0"
_SKIPPED_FILL = None  # tests fill the unused output (NaN) to prove nothing reads it


def _replay_module():
    try:
        from unsloth_zoo.gradient_checkpointing import gradient_checkpoint_replay_module
    except ImportError:  # unsloth_zoo without the replay root: never skip
        return None
    return gradient_checkpoint_replay_module()


def _mlp_output_unobserved(layer, mlp):
    """True when nothing outside layer can read or re-enter mlp(x); checked on every call."""
    module = torch.nn.modules.module
    if module._global_forward_hooks or module._global_forward_pre_hooks:
        return False
    slots = getattr(mlp, "__dict__", None)
    layer_slots = getattr(layer, "__dict__", None)
    if slots is None or layer_slots is None:
        return False
    if "_hf_hook" in slots or "_old_forward" in slots or hasattr(mlp, "_unsloth_forward"):
        return False
    if type(mlp).__call__ is not torch.nn.Module.__call__:
        # An overridden __call__ wraps forward and can read or transform mlp(x) outside it.
        return False
    forward = slots.get("forward")
    if getattr(forward, "__self__", None) is not mlp:
        return False
    if getattr(forward, "__func__", None) not in _SKIP_DOWN_MLP_FUNCTIONS:
        return False
    if slots.get("_forward_hooks") or slots.get("_forward_pre_hooks"):
        return False
    if "_hf_hook" in layer_slots or "_old_forward" in layer_slots:
        return False
    if not layer_slots.get("_forward_hooks"):
        return True
    try:
        from unsloth_zoo.gradient_checkpointing import forward_hooks_read_output
    except ImportError:
        return False
    return not forward_hooks_read_output(layer)


def arm_mlp_output_unread(layer, mlp):
    """For layers returning residual + mlp(x) with no other reader; if True, disarm after mlp(x)."""
    if _is_compiling() or not _SKIP_DOWN_ENABLED:
        return False
    if _replay_module() is not layer or not _mlp_output_unobserved(layer, mlp):
        return False
    _SKIP_DOWN_TLS.armed = (layer, mlp)
    return True


def disarm_mlp_output_unread():
    _SKIP_DOWN_TLS.armed = None


# Traced blocks cannot read the thread-local token, so the replay passes _unsloth_skip_down as a constant.
def block_skip_down_eligible(layer, layer_forward):
    """Caller checks the replay root. Only SwiGLU can skip with fused adapter dropout."""
    if not (_SKIP_DOWN_ENABLED and TRACE_LORA_FUNCTIONS):
        return False
    if not getattr(layer_forward, "_unsloth_mlp_output_unread", False):
        return False
    mlp = getattr(layer, "mlp", None)
    if not _mlp_output_unobserved(layer, mlp):
        return False
    if _has_active_dora_adapter(getattr(mlp, "down_proj", None)):
        return False
    return all(
        _replay_projection_ok(getattr(mlp, name, None), mlp)
        for name in ("gate_proj", "up_proj", "down_proj")
    )


def _replay_projection_ok(proj, mlp):
    if proj is None:
        return False
    if _is_plain_lora(proj):
        return True
    adapter = _active_lora_adapter(proj)
    if adapter is None:  # disabled, merged or no adapter: the base matmul alone
        return True
    dropout = getattr(proj, "lora_dropout", None)
    if (
        dropout is not None
        and adapter in dropout
        and type(dropout[adapter]) is not torch.nn.Identity
    ):
        if not (
            FUSED_LORA_DROPOUT
            and mlp.forward.__func__ is apply_lora_mlp_swiglu
            and type(dropout[adapter]) is torch.nn.Dropout
            and not dropout[adapter].inplace
            and 0 <= dropout[adapter].p < 1
        ):
            return False
    lora_B = getattr(proj, "lora_B", None)
    return not (lora_B is not None and adapter in lora_B and lora_B[adapter].bias is not None)


def _take_skip_down(mlp):
    # One shot and checked against the live replay, so a token left by an exception never fires elsewhere.
    if _is_compiling():
        return False
    armed = getattr(_SKIP_DOWN_TLS, "armed", None)
    if armed is None or armed[1] is not mlp:
        return False
    _SKIP_DOWN_TLS.armed = None
    return _replay_module() is armed[0]


# DoRA: out = c * (X W^T + s X A^T B^T), c = m / ||W + s B A||_row; the norm is detached, as in PEFT.
FUSED_DORA = os.environ.get("UNSLOTH_FUSED_DORA", "1") != "0"
# The fused route takes the factored norm, so UNSLOTH_DORA_FACTORED_NORM=0 keeps PEFT's forward.
DORA_FACTORED_NORM = os.environ.get("UNSLOTH_DORA_FACTORED_NORM", "1") != "0"
DORA_FUSED_STATS = collections.Counter()


def dora_blocks_fused(proj):
    return bool(getattr(proj, "lora_magnitude_vector", None)) and not fused_dora_enabled()


def fused_dora_enabled():
    return FUSED_DORA and DORA_FACTORED_NORM


def _peft_dora_layer_class():
    try:
        from peft.tuners.lora.dora import DoraLinearLayer
    except Exception:
        return None
    return DoraLinearLayer


def _dora_norm(
    proj,
    adapter,
    A,
    B,
    X,
    dtype = None,
):
    # dtype is PEFT's x.dtype: the block input's dtype before any autocast cast.
    from . import dora as _dora

    base_layer = proj.get_base_layer()
    scaling = proj.scaling[adapter]
    dtype = X.dtype if dtype is None else dtype
    shape = (B.shape[0], A.shape[1])
    norm = _dora._peek_cached_norm(
        shape, dtype if dtype in _dora._HALF else None, X.device, A, B, base_layer, scaling, dtype
    )
    if norm is not None:
        return norm
    # The traced dequant checks the input's width: X belongs to the block (the MLP input for down_proj).
    probe = X.new_empty((1, A.shape[1]))
    norm = _dora._traced_nf4_norm(base_layer, probe, A, B, scaling, dtype)
    if norm is not None:
        return norm
    weight = _dora._traced_base_weight(base_layer, probe)
    if weight is None:
        if _is_compiling():
            return None
        w_raw = getattr(base_layer, "weight", None)
        w_quant = _base_quant_state(base_layer, w_raw)
        if w_raw is not None and w_raw.is_cuda and w_quant is not None and _dq._is_bnb_nf4(w_quant):
            weight = _dq.dequantize(
                w_raw,
                w_quant,
                use_global_buffer = False,
                dtype = dtype if dtype in _dora._HALF else None,
                rows = X.numel() // max(X.shape[-1], 1),
            )
        else:
            from peft.tuners.lora import dora as peft_dora
            weight = peft_dora.dequantize_module_weight(base_layer)
    if (
        not _dora._plain_2d(weight)
        or weight.dtype not in _dora._HALF
        or tuple(weight.shape) != shape
    ):
        return None
    if dtype in _dora._HALF:
        weight = weight.to(dtype)
    if weight.device != X.device:
        return None
    return _dora._dora_weight_norm(weight, A, B, base_layer, scaling, dtype)


def _dora_scales(
    module,
    projs,
    X,
    norm_dtype = None,
    mlp = False,
):
    """Per projection (magnitude, norm, out dtype) or None for plain LoRA; None overall if PEFT must run."""
    if not fused_dora_enabled() or (_is_compiling() and not TRACE_LORA_FUNCTIONS):
        return None
    if module.__dict__.get(_BF16_AUTOCAST_ONLY, False) or _autocast_dtype_mismatch(X):
        return None
    if X.dtype not in (torch.float16, torch.bfloat16):
        return None
    layer_class = _peft_dora_layer_class()
    if layer_class is None:
        return None
    scales = []
    for i, proj in enumerate(projs):
        if mlp and i == 2 and any(s is not None for s in scales):
            # PEFT's down projection sees act(gate) * up, so its norm takes that dtype, not the block input's.
            norm_dtype = torch.promote_types(*(X.dtype if s is None else s[2] for s in scales))
        if not _has_active_dora_adapter(proj):
            if not _is_plain_lora(proj):
                return None
            scales.append(None)
            continue
        adapter = _active_lora_adapter(proj)
        if adapter is None or _base_weight_requires_grad(proj):
            return None
        layer = proj.lora_magnitude_vector[adapter]
        if type(layer) is not layer_class or getattr(layer, "fan_in_fan_out", False):
            return None
        if (
            getattr(proj, "fan_in_fan_out", False)
            or getattr(proj.get_base_layer(), "bias", None) is not None
        ):
            return None
        variant = (proj.__dict__.get("lora_variant") or {}).get(adapter)
        if variant is not None and type(variant).__name__ != "DoraLinearVariant":
            return None
        if not layer.training or not proj.training:
            try:
                from peft.tuners.lora import dora as peft_dora
                if getattr(peft_dora, "ENABLE_DORA_CACHING", False):
                    return None
            except Exception:
                return None
        if _lora_dropout_p(proj, X, adapter) != 0.0:
            return None
        lora_B = proj.lora_B[adapter]
        if lora_B.bias is not None:
            return None
        A, B, magnitude = proj.lora_A[adapter].weight, lora_B.weight, layer.weight
        if not all(
            type(t) in (torch.Tensor, torch.nn.Parameter) and t.device == X.device
            for t in (A, B, magnitude)
        ):
            return None
        norm = _dora_norm(proj, adapter, A, B, X, norm_dtype)
        if norm is None:
            return None
        scales.append((magnitude, norm.detach(), _dora_out_dtype(proj, X, magnitude)))
    if not _is_compiling():
        DORA_FUSED_STATS["fused"] += sum(s is not None for s in scales)
    return tuple(scales)


# 1 keeps DoRA outputs and the GLU in the compute dtype; PEFT promotes them under autocast.
FUSED_DORA_LOWP = os.environ.get("UNSLOTH_FUSED_DORA_LOWP", "0") == "1"


def _dora_out_dtype(proj, X, magnitude):
    # Under autocast PEFT's bitsandbytes layers keep the promoted dtype; its other Linear layers cast back.
    if FUSED_DORA_LOWP:
        return X.dtype
    if type(proj).__name__ not in ("Linear4bit", "Linear8bitLt"):
        return X.dtype
    device_type = "cuda" if X.is_cuda else X.device.type
    if not torch.is_autocast_enabled(device_type):
        return X.dtype
    return torch.promote_types(X.dtype, magnitude.dtype)


def _dora_acc_dtype(magnitude, norm):
    return torch.promote_types(torch.promote_types(magnitude.dtype, norm.dtype), torch.float32)


def _dora_factor(magnitude, norm):
    acc = _dora_acc_dtype(magnitude, norm)
    return magnitude.to(acc) / norm.to(acc)


def _dora_scale(
    Z,
    magnitude,
    norm,
    out_dtype = None,
):
    from .dora import dora_scale_forward
    return dora_scale_forward(Z, _dora_factor(magnitude, norm), out_dtype)


def _dora_scale_backward(
    dY,
    Z,
    magnitude,
    norm,
    out = None,
):
    """(dY * c, magnitude gradient) for Y = Z * c, c = magnitude / norm; out may alias dY or Z."""
    from .dora import dora_scale_backward

    n = Z.shape[-1]
    c = _dora_factor(magnitude, norm)
    dZ, dm = dora_scale_backward(
        dY.reshape(-1, n), Z.reshape(-1, n), c, None if out is None else out.view(-1, n)
    )
    return dZ, dm.div_(norm.to(dm.dtype)).to(magnitude.dtype)


class LoRA_DoRA_Scale(torch.autograd.Function):
    """Y = Z * (magnitude / norm) per output feature, norm constant (DoRA after a fused LoRA projection)."""

    @staticmethod
    @torch_amp_custom_fwd
    def forward(
        ctx,
        Z,
        magnitude,
        norm,
        out_dtype = None,
    ):
        ctx.save_for_backward(Z, magnitude, norm)
        return _dora_scale(Z, magnitude, norm, out_dtype)

    @staticmethod
    @torch_amp_custom_bwd
    def backward(ctx, dY):
        Z, magnitude, norm = ctx.saved_tensors
        # The saved Z is ours: dZ overwrites it unless the graph is kept for another backward.
        out = None if _graph_retained() or _is_compiling() or not Z.is_contiguous() else Z
        dZ, dm = _dora_scale_backward(dY, Z, magnitude, norm, out = out)
        return dZ.view(Z.shape), (dm if _grad_needed(ctx, 1) else None), None, None


def _dora_apply(Z, scale):
    if scale is None:
        return Z
    return _apply(LoRA_DoRA_Scale, Z, scale[0], scale[1], scale[2])


def _lora_XA(X, A, dtype):
    # The LoRA reads the exact X, so its product cannot come from the rounded one the base weight reads.
    return None if A is None else torch.matmul(X.reshape(-1, X.shape[-1]), A.to(dtype).t())


def _rounded_lora(rounded, X, W, W_quant, A, B, S, XA, fused, checked):
    out = matmul_lora(rounded, W, W_quant, A, B, S, XA = XA, fused = fused, fused_checked = checked)
    return out.view(*X.shape[:-1], out.shape[-1])


def _rounding_args(rounding, *defaults):
    return () if rounding is None else (*defaults, rounding)


class LoRA_MLP(torch.autograd.Function):
    """f = act(X @ G), g = X @ U, Y = (f * g) @ W; D = dY @ W.T, dU = X.T @ (D * f), dG = X.T @ (D * f' * g)"""

    @staticmethod
    @torch_amp_custom_fwd
    def forward(
        ctx,
        X: torch.Tensor,
        gateW,
        gateW_quant,
        gateA,
        gateB,
        gateS,
        upW,
        upW_quant,
        upA,
        upB,
        upS,
        downW,
        downW_quant,
        downA,
        downB,
        downS,
        _forward_function,
        _backward_function,
        inplace = True,
        dropout_p = None,
        gateBias = None,
        upBias = None,
        downBias = None,
        replay_skip_down = False,
        gateM = None,
        gateN = None,
        upM = None,
        upN = None,
        dora_glu = False,
        dora_fp16 = False,
        rounding = None,
    ):
        dtype = X.dtype

        plain = dropout_p is None and gateBias is None and upBias is None and downBias is None
        if replay_skip_down or _is_compiling():
            skip_down = replay_skip_down
        else:
            skip_down = getattr(_SKIP_DOWN_TLS, "active", False)
            if skip_down:
                _SKIP_DOWN_TLS.active = False
                MLP_DOWN_SKIP_STATS["skipped"] += 1
        if plain:
            fused = _mlp_fused_ok(
                gateW, gateW_quant, upW, upW_quant, downW, downW_quant, dtype, dora_fp16, fp8 = True
            ) and _lora_traced_ok(gateA, gateB, upA, upB, downA, downB, X = X)
            gateXA = upXA = None
            # Eager only: traced, the shared intermediate fails the block compile (saved output aliasing).
            if fused and not _is_compiling() and gateA is not None and upA is not None:
                gateXA, upXA = _shared_XA(X.reshape(-1, X.shape[-1]), (gateA, upA), dtype)
            checked = dtype if fused else None
            if rounding is None:
                e = matmul_lora(
                    X,
                    gateW,
                    gateW_quant,
                    gateA,
                    gateB,
                    gateS,
                    XA = gateXA,
                    fused = fused,
                    fused_checked = checked,
                )
                g = matmul_lora(
                    X, upW, upW_quant, upA, upB, upS, XA = upXA, fused = fused, fused_checked = checked
                )
            else:
                if gateXA is None:
                    gateXA, upXA = _lora_XA(X, gateA, dtype), _lora_XA(X, upA, dtype)
                rounded = apply_rounding(rounding[0], X)
                e = _rounded_lora(
                    rounded, X, gateW, gateW_quant, gateA, gateB, gateS, gateXA, fused, checked
                )
                g = _rounded_lora(rounded, X, upW, upW_quant, upA, upB, upS, upXA, fused, checked)
                del rounded
            del gateXA, upXA
            # DoRA: e and g are saved before the per-feature scale; backward rebuilds the scaled ones.
            e_saved, g_saved = e, g
            if not dora_glu:
                if gateM is not None:
                    e = _dora_scale(e, gateM, gateN)
                if upM is not None:
                    g = _dora_scale(g, upM, upN)
            if skip_down:
                # Backward needs X, e, g; out of place: fill_ miscompiles the grad (#14712).
                i = (
                    X.new_empty(X.shape)
                    if _SKIPPED_FILL is None
                    else X.new_full(X.shape, _SKIPPED_FILL)
                )
            else:
                if dora_glu:
                    # float32 silu(gate) * up from the unscaled outputs, as PEFT's float32 DoRA outputs give.
                    from .dora import dora_glu_forward
                    h = dora_glu_forward(e, g, _dora_factor(gateM, gateN), _dora_factor(upM, upN))
                else:
                    h = _forward_function(e, g)
                if rounding is None:
                    i = matmul_lora(
                        h,
                        downW,
                        downW_quant,
                        downA,
                        downB,
                        downS,
                        fused = fused,
                        fused_checked = checked,
                    )
                else:
                    downXA = _lora_XA(h, downA, dtype)
                    rounded = apply_rounding(rounding[1], h)
                    i = _rounded_lora(
                        rounded, h, downW, downW_quant, downA, downB, downS, downXA, fused, checked
                    )
                    del rounded, downXA
            masks = (None, None, None)
            e, g = e_saved, g_saved
        else:
            fused = False
            # Masks are drawn gate, up, down: the order PEFT's down(act(gate(X)) * up(X)) draws them in.
            gate_p, up_p, down_p = dropout_p or (0.0, 0.0, 0.0)
            base_X = X if rounding is None else apply_rounding(rounding[0], X)
            Xd, gate_mask = _dropout_forward(X, gate_p)
            e = _matmul_lora_ext(base_X, Xd, gateW, gateW_quant, gateA, gateB, gateS, gateBias)
            Xd, up_mask = _dropout_forward(X, up_p)
            g = _matmul_lora_ext(base_X, Xd, upW, upW_quant, upA, upB, upS, upBias)
            del base_X, Xd
            h = _forward_function(e, g)
            hd, down_mask = _dropout_forward(h, down_p)
            if skip_down:
                # Keep all three draws on the replay forward: an empty output here would let AOT move
                # them past the checkpoint's RNG restore. Only the residual add reads this view.
                i = hd[..., :1].expand_as(X)
                if _SKIPPED_FILL is not None:
                    i = i + _SKIPPED_FILL
            else:
                if rounding is not None:
                    h = apply_rounding(rounding[1], h)
                i = _matmul_lora_ext(h, hd, downW, downW_quant, downA, downB, downS, downBias)
            del hd
            masks = (gate_mask, up_mask, down_mask)

        ctx.custom_saved_tensors = (
            gateW,
            gateW_quant,
            gateS,
            upW,
            upW_quant,
            upS,
            downW,
            downW_quant,
            downS,
            _backward_function,
        )
        ctx.save_for_backward(
            gateA, gateB, upA, upB, downA, downB, X, e, g, *masks, gateM, gateN, upM, upN
        )
        # Only an opt-in UNSLOTH_RMSNORM_SAVE_OUTPUT norm marks its output; skip the check otherwise.
        ctx.inplace = inplace and (not _rms_layernorm._SAVE_OUTPUT or _may_overwrite_input(X))
        ctx.dropout_p = dropout_p or (0.0, 0.0, 0.0)
        ctx.biases = (gateBias is not None, upBias is not None, downBias is not None)
        # FP8 keeps its backward: fused, it would pass torchao's FP8 weight to addmm_, which refuses it.
        ctx.fused = fused = fused and not _has_fp8_weight(gateW, upW, downW)
        _record_fused(ctx, dtype if fused else None)
        ctx.global_buffer = plain
        ctx.dora_glu = dora_glu
        return i

    @staticmethod
    @torch_amp_custom_bwd
    def backward(ctx, dY: torch.Tensor):
        (
            gateW,
            gateW_quant,
            gateS,
            upW,
            upW_quant,
            upS,
            downW,
            downW_quant,
            downS,
            _backward_function,
        ) = ctx.custom_saved_tensors
        (
            gateA,
            gateB,
            upA,
            upB,
            downA,
            downB,
            X,
            e,
            g,
            gate_mask,
            up_mask,
            down_mask,
            gateM,
            gateN,
            upM,
            upN,
        ) = ctx.saved_tensors
        gate_p, up_p, down_p = ctx.dropout_p

        x_shape = X.shape
        hd = x_shape[-1]
        dY = dY.reshape(-1, dY.shape[-1])
        X = X.reshape(-1, hd)
        e = e.view(-1, e.shape[-1])
        g = g.view(-1, g.shape[-1])
        dtype = X.dtype

        gateA, gateB, upA, upB, downA, downB = (
            gateA.to(dtype),
            gateB.to(dtype),
            upA.to(dtype),
            upB.to(dtype),
            downA.to(dtype),
            downB.to(dtype),
        )

        gateA, gateB, upA, upB, downA, downB = (
            gateA.t(),
            gateB.t(),
            upA.t(),
            upB.t(),
            downA.t(),
            downB.t(),
        )

        # Decided on the stored weights, before the FP8 down weight is dequantized.
        fused = getattr(ctx, "fused", False) and (
            _fused_reused(ctx, dY.dtype)
            or _mlp_fused_ok(gateW, gateW_quant, upW, upW_quant, downW, downW_quant, dY.dtype)
        )
        if downW.dtype == torch.float8_e4m3fn:
            # matmul_lora would send the FP8 weight to fp8_linear, quantizing dY to FP8.
            downW, downW_quant = fast_dequantize(downW.t(), downW_quant, dtype = dY.dtype), None
        else:
            downW = downW.t()
        if down_mask is None:
            DW = matmul_lora(
                dY,
                downW,
                downW_quant,
                downB,
                downA,
                downS,
                use_global_buffer = getattr(ctx, "global_buffer", True),
                fused = fused,
                fused_checked = dY.dtype if fused else None,
            )
        else:
            # Only the LoRA branch saw the dropped out h, so only its gradient goes through the mask.
            DW = matmul_lora(dY, downW, downW_quant, None, None, None, use_global_buffer = False)
            down_mask = down_mask.view(-1, down_mask.shape[-1])
            DW.add_(_dropout_replay((dY @ downB.t()) @ downA.t(), down_mask, down_p, downS))
        del downW
        # The GLU backward overwrites the saved e, g and dX may reuse X: a retained graph reads them again.
        retained = _graph_retained()
        dX_into_X = ctx.inplace and not retained and not _is_compiling()
        # DoRA: the GLU reads the scaled e, g; e_z, g_z (unscaled, saved) feed the magnitude gradients.
        e_z, g_z = e, g
        d_gateM = d_upM = None
        if ctx.dora_glu:
            from .dora import dora_glu_backward

            h, df, de, d_gateM, d_upM = dora_glu_backward(
                DW,
                e,
                g,
                _dora_factor(gateM, gateN),
                _dora_factor(upM, upN),
                inplace = not retained and not _is_compiling(),
            )
            d_gateM = (
                d_gateM.div_(gateN.to(d_gateM.dtype)).to(gateM.dtype)
                if _grad_needed(ctx, 24)
                else None
            )
            d_upM = d_upM.div_(upN.to(d_upM.dtype)).to(upM.dtype) if _grad_needed(ctx, 26) else None
            gateM = upM = None  # done
        if gateM is not None:
            e = _dora_scale(e, gateM, gateN)
        elif retained and not ctx.dora_glu:
            e = e.clone()
        if upM is not None:
            g = _dora_scale(g, upM, upN)
        elif retained and not ctx.dora_glu:
            g = g.clone()
        if not ctx.dora_glu:
            DW, e, g = _backward_function(DW, e, g)
            h, df, de = DW, e, g
        if gateM is not None:
            de, d_gateM = _dora_scale_backward(de, e_z, gateM, gateN, out = de)
            d_gateM = d_gateM if _grad_needed(ctx, 24) else None
        if upM is not None:
            df, d_upM = _dora_scale_backward(df, g_z, upM, upN, out = df)
            d_upM = d_upM if _grad_needed(ctx, 26) else None
        # h aliases DW's storage; drop DW so the dropout replay can free the pre-mask h.
        del DW
        if down_mask is not None:
            h = _dropout_replay(h, down_mask, down_p)

        # Forward input indices of gate / up / down A, B.
        need_gateA, need_gateB, need_upA, need_upB, need_downA, need_downB = (
            _grad_needed(ctx, i) for i in (3, 4, 8, 9, 13, 14)
        )

        # d_downA = h.t() @ (dY @ downB.t()), d_downB = (downA.t() @ h.t()) @ dY, both scaled by downS.
        d_downA = d_downB = None
        if need_downA:
            d_downA = torch.empty_like(downA)
            _tokens_addmm_(d_downA, h.t(), dY @ downB.t(), downS)
        if need_downB:
            d_downB = torch.empty_like(downB)
            _tokens_addmm_(d_downB, downA.t() @ h.t(), dY, downS)
        # The gate / up gradients below never read h: free it before they allocate.
        del h

        if fused and gateS == upS and df.dtype == de.dtype == dY.dtype:
            up_dgrad_lora = _has_dgrad_lora(upW_quant)
            (d_gateA, d_upA), (d_gateB, d_upB), dX = _shared_lora_backward(
                X,
                (de, df),
                (gateA, upA),
                (gateB, upB),
                gateS,
                X if dX_into_X else None,
                need_A = (need_gateA, need_upA),
                need_B = (need_gateB, need_upB),
                lora_dX = not up_dgrad_lora,
            )
            if up_dgrad_lora:
                dX = _dgrad_lora_first(dX, upW_quant, upW, df, gateS, X if dX_into_X else None)
            elif has_fp8_dgrad(upW_quant):
                dX = upW_quant.dgrad_accum(df, upW, dX)
            else:
                _base_dgrad_accum(dX, df, upW, upW_quant)
            del upW
            if has_fp8_dgrad(gateW_quant):
                dX = gateW_quant.dgrad_accum(de, gateW, dX)
            else:
                _base_dgrad_accum(dX, de, gateW, gateW_quant)
            del gateW
            d_gateBias = d_upBias = None
            d_downBias = _lora_bias_grad(dY, downS) if ctx.biases[2] else None
            return (
                dX.view(x_shape),
                None,
                None,
                _t(d_gateA),
                _t(d_gateB),
                None,
                None,
                None,
                _t(d_upA),
                _t(d_upB),
                None,
                None,
                None,
                _t(d_downA),
                _t(d_downB),
                None,
                None,
                None,
                None,
                None,
                d_gateBias,
                d_upBias,
                d_downBias,
                None,
                d_gateM,
                None,
                d_upM,
                None,
                None,
                None,
                None,
            )

        up_dB = df @ upB.t()
        gate_dB = de @ gateB.t()

        if up_mask is not None:
            up_mask = up_mask.view(-1, hd)
        if gate_mask is not None:
            gate_mask = gate_mask.view(-1, hd)

        # d_upA = X.t() @ (df @ upB.t()), d_upB = (upA.t() @ X.t()) @ df, both scaled by upS.
        d_upA, d_upB = _lora_AB_grads(
            X, up_mask, up_p, up_dB, upA, upB, df, upS, need_upA, need_upB
        )
        # d_gateA = X.t() @ (de @ gateB.t()), d_gateB = (gateA.t() @ X.t()) @ de, both scaled by gateS.
        d_gateA, d_gateB = _lora_AB_grads(
            X, gate_mask, gate_p, gate_dB, gateA, gateB, de, gateS, need_gateA, need_gateB
        )

        gate_has_bias, up_has_bias, down_has_bias = ctx.biases
        d_gateBias = _lora_bias_grad(de, gateS) if gate_has_bias else None
        d_upBias = _lora_bias_grad(df, upS) if up_has_bias else None
        d_downBias = _lora_bias_grad(dY, downS) if down_has_bias else None

        if has_fp8_dgrad(upW_quant):
            dX = upW_quant.dgrad(df, upW)
        else:
            # Eager only: AOT autograd rejects a backward mutating a forward input that requires grad.
            dX = _base_dgrad(df, upW, upW_quant, out = X if dX_into_X else None)
            del upW
        _add_lora_dX(dX, up_dB, upA, upS, up_mask, up_p)

        if has_fp8_dgrad(gateW_quant):
            dX.add_(gateW_quant.dgrad(de, gateW))
        else:
            _base_dgrad_accum(dX, de, gateW, gateW_quant)
            del gateW
        _add_lora_dX(dX, gate_dB, gateA, gateS, gate_mask, gate_p)

        return (
            dX.view(x_shape),
            None,
            None,
            _t(d_gateA),
            _t(d_gateB),
            None,
            None,
            None,
            _t(d_upA),
            _t(d_upB),
            None,
            None,
            None,
            _t(d_downA),
            _t(d_downB),
            None,
            None,
            None,
            None,
            None,
            d_gateBias,
            d_upBias,
            d_downBias,
            None,
            d_gateM,
            None,
            d_upM,
            None,
            None,
            None,
            None,
        )


from .swiglu import swiglu_fg_kernel, swiglu_DWf_DW_dfg_kernel


def _dora_route(
    module,
    projs,
    X,
    mlp = False,
):
    if not fused_dora_enabled() or not any(_has_active_dora_adapter(proj) for proj in projs):
        return None
    if shared_input_rounding(projs) is not None or any(
        _has_multiple_active_adapters(proj) or _has_activation_fake_quantizer(proj)
        for proj in projs
    ):
        return None
    norm_dtype = X.dtype
    if X.dtype is torch.float32:
        # PEFT's float32 DoRA outputs feed the next block; its matmuls run in the autocast dtype, so cast X to it.
        device_type = "cuda" if X.is_cuda else X.device.type
        if not torch.is_autocast_enabled(device_type):
            return None
        dtype = torch.get_autocast_dtype(device_type)
        if dtype not in (torch.float16, torch.bfloat16):
            return None
        X = X.to(dtype)
    scales = _dora_scales(module, projs, X, norm_dtype, mlp)
    return None if scales is None else (scales, X)


def _lora_mlp_dora(self, X, scales, forward_kernel, backward_kernel, inplace, _unsloth_skip_down):
    """None when PEFT must run it: the float32 GLU exists only for SwiGLU with DoRA on both gate and up."""
    gate, up, down = scales
    dora_glu = False
    if gate is not None or up is not None:
        if (gate or up)[2] != X.dtype:
            if gate is None or up is None or forward_kernel is not swiglu_fg_kernel:
                return None
            dora_glu = True
    gateW, gateW_quant, gateA, gateB, gateS = get_lora_parameters(self.gate_proj)
    upW, upW_quant, upA, upB, upS = get_lora_parameters(self.up_proj)
    downW, downW_quant, downA, downB, downS = get_lora_parameters(self.down_proj)
    # A DoRA down projection needs its unscaled output for the magnitude gradient, so a replay keeps it.
    skip = _take_skip_down(self) and down is None
    if skip:
        _SKIP_DOWN_TLS.active = True
    try:
        out = _apply(
            LoRA_MLP,
            X,
            gateW,
            gateW_quant,
            gateA,
            gateB,
            gateS,
            upW,
            upW_quant,
            upA,
            upB,
            upS,
            downW,
            downW_quant,
            downA,
            downB,
            downS,
            forward_kernel,
            backward_kernel,
            inplace,
            None,
            None,
            None,
            None,
            _unsloth_skip_down and down is None,
            *(gate[:2] if gate is not None else (None, None)),
            *(up[:2] if up is not None else (None, None)),
            dora_glu,
            # PEFT's fp16 DoRA rounds the rank-r term on its own too, so fp16 takes the one-rounding order here.
            X.dtype is torch.float16,
        )
    finally:
        if skip:
            _SKIP_DOWN_TLS.active = False
    return _dora_apply(out, down)


def apply_lora_mlp_swiglu(
    self,
    X,
    inplace = True,
    *,
    _unsloth_skip_down = False,
):
    projs = (self.gate_proj, self.up_proj, self.down_proj)
    route = _dora_route(self, projs, X, mlp = True)
    if route is not None:
        out = _lora_mlp_dora(
            self,
            route[1],
            route[0],
            swiglu_fg_kernel,
            swiglu_DWf_DW_dfg_kernel,
            inplace,
            _unsloth_skip_down,
        )
        if out is not None:
            return out
    extras = None
    cast = None
    rounding = mlp_input_rounding(*projs)
    if rounding is not False and not any(
        _has_multiple_active_adapters(proj)
        or _has_active_dora_adapter(proj)
        or _has_activation_fake_quantizer(proj)
        for proj in projs
    ):
        cast = _autocast_master_dtype(self, projs, X)
        X_cast = X if cast is None else X.to(cast)
        if cast is not None or not self.__dict__.get(_BF16_AUTOCAST_ONLY, False):
            extras = _lora_dropout_and_bias(projs, X_cast)
    if extras is None:
        return self.down_proj(self.act_fn(self.gate_proj(X)) * self.up_proj(X))
    dropout_p, biases = extras
    gateW, gateW_quant, gateA, gateB, gateS = get_lora_parameters(self.gate_proj)
    upW, upW_quant, upA, upB, upS = get_lora_parameters(self.up_proj)
    downW, downW_quant, downA, downB, downS = get_lora_parameters(self.down_proj)
    if cast is not None:
        X = X_cast
        gateW, upW, downW = gateW.to(cast), upW.to(cast), downW.to(cast)
    skip = _take_skip_down(self) and all(b is None for b in biases)
    if skip:
        _SKIP_DOWN_TLS.active = True
    try:
        out = _apply(
            LoRA_MLP,
            X,
            gateW,
            gateW_quant,
            gateA,
            gateB,
            gateS,
            upW,
            upW_quant,
            upA,
            upB,
            upS,
            downW,
            downW_quant,
            downA,
            downB,
            downS,
            swiglu_fg_kernel,
            swiglu_DWf_DW_dfg_kernel,
            inplace,
            dropout_p,
            *biases,
            _unsloth_skip_down,
            *_rounding_args(rounding, None, None, None, None, False, False),
        )
    finally:
        if skip:
            _SKIP_DOWN_TLS.active = False
    return out


from .geglu import geglu_exact_forward_kernel, geglu_exact_backward_kernel


def apply_lora_mlp_geglu_exact(
    self,
    X,
    inplace = True,
    *,
    _unsloth_skip_down = False,
):
    projs = (self.gate_proj, self.up_proj, self.down_proj)
    route = _dora_route(self, projs, X, mlp = True)
    if route is not None:
        out = _lora_mlp_dora(
            self,
            route[1],
            route[0],
            geglu_exact_forward_kernel,
            geglu_exact_backward_kernel,
            inplace,
            _unsloth_skip_down,
        )
        if out is not None:
            return out
    extras = None
    cast = None
    rounding = mlp_input_rounding(*projs)
    if rounding is not False and not any(
        _has_multiple_active_adapters(proj)
        or _has_active_dora_adapter(proj)
        or _has_activation_fake_quantizer(proj)
        for proj in projs
    ):
        cast = _autocast_master_dtype(self, projs, X)
        X_cast = X if cast is None else X.to(cast)
        if cast is not None or not self.__dict__.get(_BF16_AUTOCAST_ONLY, False):
            extras = _lora_dropout_and_bias(projs, X_cast)
    if extras is None:
        return self.down_proj(self.act_fn(self.gate_proj(X)) * self.up_proj(X))
    dropout_p, biases = extras
    gateW, gateW_quant, gateA, gateB, gateS = get_lora_parameters(self.gate_proj)
    upW, upW_quant, upA, upB, upS = get_lora_parameters(self.up_proj)
    downW, downW_quant, downA, downB, downS = get_lora_parameters(self.down_proj)
    if cast is not None:
        X = X_cast
        gateW, upW, downW = gateW.to(cast), upW.to(cast), downW.to(cast)
    skip = _take_skip_down(self) and dropout_p is None and all(b is None for b in biases)
    if skip:
        _SKIP_DOWN_TLS.active = True
    try:
        out = _apply(
            LoRA_MLP,
            X,
            gateW,
            gateW_quant,
            gateA,
            gateB,
            gateS,
            upW,
            upW_quant,
            upA,
            upB,
            upS,
            downW,
            downW_quant,
            downA,
            downB,
            downS,
            geglu_exact_forward_kernel,
            geglu_exact_backward_kernel,
            inplace,
            dropout_p,
            *biases,
            _unsloth_skip_down,
            *_rounding_args(rounding, None, None, None, None, False, False),
        )
    finally:
        if skip:
            _SKIP_DOWN_TLS.active = False
    return out


from .geglu import geglu_approx_forward_kernel, geglu_approx_backward_kernel


def apply_lora_mlp_geglu_approx(
    self,
    X,
    *,
    _unsloth_skip_down = False,
):
    projs = (self.gate_proj, self.up_proj, self.down_proj)
    route = _dora_route(self, projs, X, mlp = True)
    if route is not None:
        out = _lora_mlp_dora(
            self,
            route[1],
            route[0],
            geglu_approx_forward_kernel,
            geglu_approx_backward_kernel,
            True,
            _unsloth_skip_down,
        )
        if out is not None:
            return out
    extras = None
    cast = None
    rounding = mlp_input_rounding(*projs)
    if rounding is not False and not any(
        _has_multiple_active_adapters(proj)
        or _has_active_dora_adapter(proj)
        or _has_activation_fake_quantizer(proj)
        for proj in projs
    ):
        cast = _autocast_master_dtype(self, projs, X)
        X_cast = X if cast is None else X.to(cast)
        if cast is not None or not self.__dict__.get(_BF16_AUTOCAST_ONLY, False):
            extras = _lora_dropout_and_bias(projs, X_cast)
    if extras is None:
        return self.down_proj(self.act_fn(self.gate_proj(X)) * self.up_proj(X))
    dropout_p, biases = extras
    gateW, gateW_quant, gateA, gateB, gateS = get_lora_parameters(self.gate_proj)
    upW, upW_quant, upA, upB, upS = get_lora_parameters(self.up_proj)
    downW, downW_quant, downA, downB, downS = get_lora_parameters(self.down_proj)
    if cast is not None:
        X = X_cast
        gateW, upW, downW = gateW.to(cast), upW.to(cast), downW.to(cast)
    skip = _take_skip_down(self) and dropout_p is None and all(b is None for b in biases)
    if skip:
        _SKIP_DOWN_TLS.active = True
    try:
        out = _apply(
            LoRA_MLP,
            X,
            gateW,
            gateW_quant,
            gateA,
            gateB,
            gateS,
            upW,
            upW_quant,
            upA,
            upB,
            upS,
            downW,
            downW_quant,
            downA,
            downB,
            downS,
            geglu_approx_forward_kernel,
            geglu_approx_backward_kernel,
            True,
            dropout_p,
            *biases,
            _unsloth_skip_down,
            *_rounding_args(rounding, None, None, None, None, False, False),
        )
    finally:
        if skip:
            _SKIP_DOWN_TLS.active = False
    return out


_SKIP_DOWN_MLP_FUNCTIONS = (
    apply_lora_mlp_swiglu,
    apply_lora_mlp_geglu_exact,
    apply_lora_mlp_geglu_approx,
)


class LoRA_QKV(torch.autograd.Function):
    """dA = S * X.T @ dY @ B.T, dB = S * A.T @ X.T @ dY per projection; dX sums over Q, K, V."""

    @staticmethod
    @torch_amp_custom_fwd
    def forward(
        ctx,
        X: torch.Tensor,
        QW,
        QW_quant,
        QA,
        QB,
        QS,
        KW,
        KW_quant,
        KA,
        KB,
        KS,
        VW,
        VW_quant,
        VA,
        VB,
        VS,
        inplace = True,
        dropout_p = None,
        QBias = None,
        KBias = None,
        VBias = None,
        dora_fp16 = False,
        rounding = None,
    ):
        dtype = X.dtype

        # bitsandbytes 8-bit matmul needs 2D inputs; Inductor fails on 3D tensors in backward.
        orig_shape = X.shape
        X_for_matmul = X
        if X.dim() == 3:
            X_for_matmul = X.reshape(-1, X.shape[-1])  # a sliced X cannot be viewed flat
        if dropout_p is None and QBias is None and KBias is None and VBias is None:
            fused = _qkv_fused_ok(
                QW, QW_quant, KW, KW_quant, VW, VW_quant, dtype, dora_fp16, fp8 = True
            ) and _lora_traced_ok(QA, QB, KA, KB, VA, VB, X = X)
            QXA = KXA = VXA = None
            # Eager only, as in LoRA_MLP.
            if (
                fused
                and not _is_compiling()
                and QA is not None
                and KA is not None
                and VA is not None
            ):
                QXA, KXA, VXA = _shared_XA(X_for_matmul, (QA, KA, VA), dtype)
            checked = dtype if fused else None
            if rounding is None:
                Q = matmul_lora(
                    X_for_matmul,
                    QW,
                    QW_quant,
                    QA,
                    QB,
                    QS,
                    XA = QXA,
                    fused = fused,
                    fused_checked = checked,
                )
                K = matmul_lora(
                    X_for_matmul,
                    KW,
                    KW_quant,
                    KA,
                    KB,
                    KS,
                    XA = KXA,
                    fused = fused,
                    fused_checked = checked,
                )
                V = matmul_lora(
                    X_for_matmul,
                    VW,
                    VW_quant,
                    VA,
                    VB,
                    VS,
                    XA = VXA,
                    fused = fused,
                    fused_checked = checked,
                )
            else:
                X2 = X_for_matmul
                if QXA is None:
                    QXA, KXA, VXA = (_lora_XA(X2, A, dtype) for A in (QA, KA, VA))
                rounded = apply_rounding(rounding, X2)
                Q = _rounded_lora(rounded, X2, QW, QW_quant, QA, QB, QS, QXA, fused, checked)
                K = _rounded_lora(rounded, X2, KW, KW_quant, KA, KB, KS, KXA, fused, checked)
                V = _rounded_lora(rounded, X2, VW, VW_quant, VA, VB, VS, VXA, fused, checked)
                del rounded, X2
            del QXA, KXA, VXA
            masks = (None, None, None)
        else:
            fused = False
            Q_p, K_p, V_p = dropout_p or (0.0, 0.0, 0.0)
            base_X = X_for_matmul
            if rounding is not None:
                base_X = apply_rounding(rounding, X_for_matmul)
            Xd, Q_mask = _dropout_forward(X_for_matmul, Q_p)
            Q = _matmul_lora_ext(base_X, Xd, QW, QW_quant, QA, QB, QS, QBias)
            Xd, K_mask = _dropout_forward(X_for_matmul, K_p)
            K = _matmul_lora_ext(base_X, Xd, KW, KW_quant, KA, KB, KS, KBias)
            Xd, V_mask = _dropout_forward(X_for_matmul, V_p)
            V = _matmul_lora_ext(base_X, Xd, VW, VW_quant, VA, VB, VS, VBias)
            del base_X, Xd
            masks = (Q_mask, K_mask, V_mask)

        if len(orig_shape) == 3:
            Q = Q.view(orig_shape[0], orig_shape[1], -1)
            K = K.view(orig_shape[0], orig_shape[1], -1)
            V = V.view(orig_shape[0], orig_shape[1], -1)

        ctx.custom_saved_tensors = (
            QW,
            QW_quant,
            QS,
            KW,
            KW_quant,
            KS,
            VW,
            VW_quant,
            VS,
        )
        ctx.save_for_backward(
            X,
            QA,
            QB,
            KA,
            KB,
            VA,
            VB,
            *masks,
        )
        # Only an opt-in UNSLOTH_RMSNORM_SAVE_OUTPUT norm marks its output; skip the check otherwise.
        ctx.inplace = inplace and (not _rms_layernorm._SAVE_OUTPUT or _may_overwrite_input(X))
        ctx.dropout_p = dropout_p or (0.0, 0.0, 0.0)
        ctx.biases = (QBias is not None, KBias is not None, VBias is not None)
        ctx.fused = fused = fused and not _has_fp8_weight(QW, KW, VW)
        _record_fused(ctx, dtype if fused else None)
        return Q, K, V

    @staticmethod
    @torch_amp_custom_bwd
    def backward(ctx, dQ, dK, dV):
        QW, QW_quant, QS, KW, KW_quant, KS, VW, VW_quant, VS = ctx.custom_saved_tensors
        dX_into_X = ctx.inplace and not _is_compiling() and not _graph_retained()
        (
            X,
            QA,
            QB,
            KA,
            KB,
            VA,
            VB,
            Q_mask,
            K_mask,
            V_mask,
        ) = ctx.saved_tensors
        Q_p, K_p, V_p = ctx.dropout_p

        x_shape = X.shape
        hd = x_shape[-1]
        dQ = dQ.reshape(-1, dQ.shape[-1])
        dK = dK.reshape(-1, dK.shape[-1])  # view doesn't work on K.T
        dV = dV.reshape(-1, dV.shape[-1])
        X = X.reshape(-1, hd)
        dtype = X.dtype

        QA, QB, KA, KB, VA, VB = (
            QA.to(dtype),
            QB.to(dtype),
            KA.to(dtype),
            KB.to(dtype),
            VA.to(dtype),
            VB.to(dtype),
        )

        QA, QB, KA, KB, VA, VB = QA.t(), QB.t(), KA.t(), KB.t(), VA.t(), VB.t()

        # Forward input indices of Q / K / V A, B.
        need_QA, need_QB, need_KA, need_KB, need_VA, need_VB = (
            _grad_needed(ctx, i) for i in (3, 4, 8, 9, 13, 14)
        )

        if (
            getattr(ctx, "fused", False)
            and QS == KS == VS
            and (
                _fused_reused(ctx, dQ.dtype)
                or _qkv_fused_ok(QW, QW_quant, KW, KW_quant, VW, VW_quant, dQ.dtype)
            )
            and dQ.dtype == dK.dtype == dV.dtype
        ):
            q_dgrad_lora = _has_dgrad_lora(QW_quant)
            (d_QA, d_KA, d_VA), (d_QB, d_KB, d_VB), dX = _shared_lora_backward(
                X,
                (dQ, dK, dV),
                (QA, KA, VA),
                (QB, KB, VB),
                QS,
                X if dX_into_X else None,
                need_A = (need_QA, need_KA, need_VA),
                need_B = (need_QB, need_KB, need_VB),
                lora_dX = not q_dgrad_lora,
            )
            for W_, W_quant_, dY_ in ((QW, QW_quant, dQ), (KW, KW_quant, dK), (VW, VW_quant, dV)):
                if q_dgrad_lora:
                    dX = _dgrad_lora_first(dX, W_quant_, W_, dY_, QS, X if dX_into_X else None)
                    q_dgrad_lora = False
                elif has_fp8_dgrad(W_quant_):
                    dX = W_quant_.dgrad_accum(dY_, W_, dX)
                elif W_quant_ is None:
                    addmm_(dX, dY_, W_)
                else:
                    _base_dgrad_accum(dX, dY_, W_, W_quant_)
                del W_
            return (
                dX.view(x_shape),
                None,
                None,
                _t(d_QA),
                _t(d_QB),
                None,
                None,
                None,
                _t(d_KA),
                _t(d_KB),
                None,
                None,
                None,
                _t(d_VA),
                _t(d_VB),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        q_dB = dQ @ QB.t()
        k_dB = dK @ KB.t()
        v_dB = dV @ VB.t()

        Q_mask, K_mask, V_mask = (
            None if mask is None else mask.view(-1, hd) for mask in (Q_mask, K_mask, V_mask)
        )

        # d_QA = X.t() @ (dQ @ QB.t()), d_QB = (QA.t() @ X.t()) @ dQ, scaled by QS; K, V alike.
        d_QA, d_QB = _lora_AB_grads(X, Q_mask, Q_p, q_dB, QA, QB, dQ, QS, need_QA, need_QB)
        d_KA, d_KB = _lora_AB_grads(X, K_mask, K_p, k_dB, KA, KB, dK, KS, need_KA, need_KB)
        d_VA, d_VB = _lora_AB_grads(X, V_mask, V_p, v_dB, VA, VB, dV, VS, need_VA, need_VB)

        Q_has_bias, K_has_bias, V_has_bias = ctx.biases
        d_QBias = _lora_bias_grad(dQ, QS) if Q_has_bias else None
        d_KBias = _lora_bias_grad(dK, KS) if K_has_bias else None
        d_VBias = _lora_bias_grad(dV, VS) if V_has_bias else None

        if has_fp8_dgrad(QW_quant):
            dX = QW_quant.dgrad(dQ, QW)
        else:
            dX = _base_dgrad(dQ, QW, QW_quant, out = X if dX_into_X else None)
            del QW
        _add_lora_dX(dX, q_dB, QA, QS, Q_mask, Q_p)

        if has_fp8_dgrad(KW_quant):
            dX.add_(KW_quant.dgrad(dK, KW))
        else:
            _base_dgrad_accum(dX, dK, KW, KW_quant)
            del KW
        _add_lora_dX(dX, k_dB, KA, KS, K_mask, K_p)

        if has_fp8_dgrad(VW_quant):
            dX.add_(VW_quant.dgrad(dV, VW))
        else:
            _base_dgrad_accum(dX, dV, VW, VW_quant)
            del VW
        _add_lora_dX(dX, v_dB, VA, VS, V_mask, V_p)

        return (
            dX.view(x_shape),
            None,
            None,
            _t(d_QA),
            _t(d_QB),
            None,
            None,
            None,
            _t(d_KA),
            _t(d_KB),
            None,
            None,
            None,
            _t(d_VA),
            _t(d_VB),
            None,
            None,
            None,
            d_QBias,
            d_KBias,
            d_VBias,
            None,
            None,
        )


def apply_lora_qkv(
    self,
    X,
    inplace = True,
):
    projs = (self.q_proj, self.k_proj, self.v_proj)
    if self.__dict__.get(_QKV_INPUT_SHARED, False):
        inplace = False
    route = _dora_route(self, projs, X)
    if route is not None:
        scales, X = route
        QW, QW_quant, QA, QB, QS = get_lora_parameters(self.q_proj)
        KW, KW_quant, KA, KB, KS = get_lora_parameters(self.k_proj)
        VW, VW_quant, VA, VB, VS = get_lora_parameters(self.v_proj)
        Q, K, V = _apply(
            LoRA_QKV,
            X,
            QW,
            QW_quant,
            QA,
            QB,
            QS,
            KW,
            KW_quant,
            KA,
            KB,
            KS,
            VW,
            VW_quant,
            VA,
            VB,
            VS,
            inplace,
            None,
            None,
            None,
            None,
            X.dtype is torch.float16,
        )
        return tuple(_dora_apply(Z, scale) for Z, scale in zip((Q, K, V), scales))
    extras = None
    cast = None
    rounding = shared_input_rounding(projs)
    if rounding is not False and not any(
        _has_multiple_active_adapters(proj)
        or _has_active_dora_adapter(proj)
        or _has_activation_fake_quantizer(proj)
        for proj in projs
    ):
        cast = _autocast_master_dtype(self, projs, X)
        X_cast = X if cast is None else X.to(cast)
        if cast is not None or not self.__dict__.get(_BF16_AUTOCAST_ONLY, False):
            extras = _lora_dropout_and_bias(projs, X_cast)
    if extras is None:
        return self.q_proj(X), self.k_proj(X), self.v_proj(X)
    dropout_p, biases = extras
    QW, QW_quant, QA, QB, QS = get_lora_parameters(self.q_proj)
    KW, KW_quant, KA, KB, KS = get_lora_parameters(self.k_proj)
    VW, VW_quant, VA, VB, VS = get_lora_parameters(self.v_proj)
    if cast is not None:
        X = X_cast
        QW, KW, VW = QW.to(cast), KW.to(cast), VW.to(cast)
    Q, K, V = _apply(
        LoRA_QKV,
        X,
        QW,
        QW_quant,
        QA,
        QB,
        QS,
        KW,
        KW_quant,
        KA,
        KB,
        KS,
        VW,
        VW_quant,
        VA,
        VB,
        VS,
        inplace,
        dropout_p,
        *biases,
        *_rounding_args(rounding, False),
    )
    return Q, K, V


class LoRA_W(torch.autograd.Function):
    """Y = X @ W + S * X @ A @ B; dA = S * X.T @ dY @ B.T, dB = S * A.T @ X.T @ dY"""

    @staticmethod
    @torch_amp_custom_fwd
    def forward(
        ctx,
        X: torch.Tensor,
        W,
        W_quant,
        A,
        B,
        S,
        dropout_p = None,
        bias = None,
        dora_fp16 = False,
        rounding = None,
    ):
        dtype = X.dtype
        fused = fused_w = False
        if dropout_p is None and bias is None:
            fused = _lora_traced_ok(A, B, X = X)
            fused_w = fused and _lora_fused_ok(W, W_quant, dtype, dora_fp16, fp8 = True)
            checked = dtype if fused_w else None
            if rounding is None:
                XW = matmul_lora(X, W, W_quant, A, B, S, fused = fused_w, fused_checked = checked)
            else:
                rounded, XA = apply_rounding(rounding, X), _lora_XA(X, A, dtype)
                XW = _rounded_lora(rounded, X, W, W_quant, A, B, S, XA, fused_w, checked)
                del rounded, XA
            mask = None
        else:
            Xd, mask = _dropout_forward(X, dropout_p or 0.0)
            base_X = X if rounding is None else apply_rounding(rounding, X)
            XW = _matmul_lora_ext(base_X, Xd, W, W_quant, A, B, S, bias)
            del Xd
        ctx.custom_saved_tensors = (
            W,
            W_quant,
            S,
        )
        ctx.save_for_backward(A, B, X, mask)
        ctx.dropout_p = dropout_p
        ctx.has_bias = bias is not None
        ctx.fused = fused = fused and not _has_fp8_weight(W)
        _record_fused(ctx, dtype if fused and fused_w else None)
        return XW

    @staticmethod
    @torch_amp_custom_bwd
    def backward(ctx, dY: torch.Tensor):
        W, W_quant, S = ctx.custom_saved_tensors
        A, B, X, mask = ctx.saved_tensors

        x_shape = X.shape
        hd = x_shape[-1]
        dY = dY.reshape(-1, dY.shape[-1])  # Must be reshape
        X = X.reshape(-1, hd)
        if mask is not None:
            mask = mask.reshape(-1, hd)
        dtype = X.dtype

        A, B = A.to(dtype), B.to(dtype)

        A, B = A.t(), B.t()

        y_dB = dY @ B.t()

        d_A, d_B = _lora_AB_grads(
            X, mask, ctx.dropout_p, y_dB, A, B, dY, S, _grad_needed(ctx, 3), _grad_needed(ctx, 4)
        )
        d_bias = _lora_bias_grad(dY, S) if ctx.has_bias else None

        if getattr(ctx, "fused", False) and (
            _fused_reused(ctx, dY.dtype) or _lora_fused_ok(W, W_quant, dY.dtype)
        ):
            # dX starts as the rank-r term; the base GEMM accumulates onto it in its epilogue.
            if _has_dgrad_lora(W_quant):
                dX = _dgrad_lora_first((y_dB, A.t()), W_quant, W, dY, S, None)
            else:
                if _is_compiling():
                    dX = torch.addmm(y_dB.new_zeros(1), y_dB, A.t(), beta = 0, alpha = S)
                else:
                    dX = y_dB.new_empty((y_dB.shape[0], A.shape[0])).addmm_(
                        y_dB, A.t(), beta = 0, alpha = S
                    )
                if has_fp8_dgrad(W_quant):
                    dX = W_quant.dgrad_accum(dY, W, dX)
                else:
                    _base_dgrad_accum(dX, dY, W, W_quant)
            del W
        else:
            if has_fp8_dgrad(W_quant):
                dX = W_quant.dgrad(dY, W)
            else:
                dX = _base_dgrad(dY, W, W_quant)
            del W
            _add_lora_dX(dX, y_dB, A, S, mask, ctx.dropout_p)

        return dX.view(x_shape), None, None, _t(d_A), _t(d_B), None, None, d_bias, None, None


def apply_lora_o(self, X):
    route = _dora_route(self, (self.o_proj,), X)
    if route is not None:
        scales, X = route
        OW, OW_quant, OA, OB, OS = get_lora_parameters(self.o_proj)
        return _dora_apply(
            _apply(LoRA_W, X, OW, OW_quant, OA, OB, OS, None, None, X.dtype is torch.float16),
            scales[0],
        )
    extras = None
    cast = None
    rounding = shared_input_rounding((self.o_proj,))
    if rounding is not False and not (
        _has_multiple_active_adapters(self.o_proj)
        or _has_active_dora_adapter(self.o_proj)
        or _has_activation_fake_quantizer(self.o_proj)
    ):
        cast = _autocast_master_dtype(self, (self.o_proj,), X)
        X_cast = X if cast is None else X.to(cast)
        if cast is not None or not self.__dict__.get(_BF16_AUTOCAST_ONLY, False):
            extras = _lora_dropout_and_bias((self.o_proj,), X_cast)
    if extras is None:
        return self.o_proj(X)
    dropout_p, (bias,) = extras
    OW, OW_quant, OA, OB, OS = get_lora_parameters(self.o_proj)
    if cast is not None:
        X = X_cast
        OW = OW.to(cast)
    if dropout_p is None and bias is None:
        return _apply(
            LoRA_W, X, OW, OW_quant, OA, OB, OS, *_rounding_args(rounding, None, None, False)
        )
    dropout_p = dropout_p and dropout_p[0]
    return _apply(
        LoRA_W, X, OW, OW_quant, OA, OB, OS, dropout_p, bias, *_rounding_args(rounding, False)
    )


FROZEN_BASE_FUSED_STATS = {"fused": 0}


def frozen_base_fused_enabled():
    # Read at attach time (enable_fp8_lora), not at import.
    return os.environ.get("UNSLOTH_FROZEN_BASE_FUSED", "1") != "0"


def frozen_base_lora_forward(proj, x, args, kwargs):
    """Called first by unsloth_zoo's compiled PEFT forward; None means PEFT's forward must run."""
    if args or kwargs:
        return None
    if not TRACE_LORA_FUNCTIONS and _is_compiling():
        # Before torch 2.11 LoRA_W runs Dynamo-disabled (_apply): a graph break the unfused path does not have.
        return None
    if getattr(proj.base_layer, "_unsloth_fp8_lora", None) is None:
        return None
    rounding = shared_input_rounding((proj,))
    if (
        rounding is False
        or _has_multiple_active_adapters(proj)
        or _has_active_dora_adapter(proj)
        or _has_activation_fake_quantizer(proj)
    ):
        return None
    extras = _lora_dropout_and_bias((proj,), x)
    if extras is None:
        return None
    dropout_p, (bias,) = extras
    W, W_quant, A, B, S = get_lora_parameters(proj)
    if W_quant is None or x.dtype != W.dtype:
        return None
    shape = x.shape
    X = (
        x if x.dim() == 3 else x.reshape(1, -1, shape[-1])
    )  # LoRA_W's backward reads (batch, seq, hidden)
    if not _is_compiling():
        FROZEN_BASE_FUSED_STATS["fused"] += 1
    if dropout_p is None and bias is None:
        args = (None, None) if rounding is not None else ()
    else:
        args = (dropout_p and dropout_p[0], bias)
    out = _apply(LoRA_W, X, W, W_quant, A, B, S, *args, *_rounding_args(rounding, False))
    base_bias = proj.base_layer.bias
    if base_bias is not None:
        out = out + base_bias.to(out.dtype)
    return out if x.dim() == 3 else out.reshape(*shape[:-1], out.shape[-1])


PACKED_GGUF_LORA_STATS = collections.Counter()


def _packed_gguf_lora_declined(proj, x, args, kwargs):
    if args or kwargs:
        return "call arguments"
    if not proj.training:
        return "not training"
    if _is_compiling() and not TRACE_LORA_FUNCTIONS:
        return "compiling before torch 2.11"
    if (
        proj.disable_adapters
        or proj.merged
        or _has_multiple_active_adapters(proj)
        or _has_active_dora_adapter(proj)
        or _has_activation_fake_quantizer(proj)
    ):
        return "no or several adapters, DoRA or fake quantization"
    base = proj.base_layer
    if not getattr(type(base), "_unsloth_gguf_packed_linear", False):
        return "no longer packed"
    # LoRA_W calls no submodule: a replaced forward (accelerate's offload hook) would be skipped.
    if "forward" in base.__dict__ or "_hf_hook" in base.__dict__:
        return "hooks"
    if (
        base.__dict__.get("_unsloth_gguf_packed_home", base._parameters["weight_packed"].device)
        != x.device
    ):
        return "devices"
    return None


def packed_gguf_lora_forward(proj, x, args, kwargs):
    reason = _packed_gguf_lora_declined(proj, x, args, kwargs)
    if reason is None:
        kind = "cuda" if x.is_cuda else x.device.type
        dtype = torch.get_autocast_dtype(kind) if torch.is_autocast_enabled(kind) else x.dtype
        extras = _lora_dropout_and_bias((proj,), x) if dtype is torch.bfloat16 else None
        # None also when the active adapter does not target this layer: it has no A or B to read.
        if extras is not None:
            W, W_quant, A, B, S = get_lora_parameters(proj)
        if (
            extras is None
            or extras[0] is not None
            or extras[1][0] is not None
            or not x.is_floating_point()
            or not _lora_traced_ok(A, B, X = x)
            or not _lora_fused_ok(W, W_quant, dtype)
        ):
            reason = "dtype, dropout or bias"
    if reason is not None:
        if not _is_compiling():
            PACKED_GGUF_LORA_STATS[reason] += 1
        return None
    if not _is_compiling():
        PACKED_GGUF_LORA_STATS["fused"] += 1
    shape, X = x.shape, x if x.dtype is dtype else x.to(dtype)
    # LoRA_W's backward reads (batch, tokens, hidden).
    out = _apply(LoRA_W, X if len(shape) == 3 else X.reshape(1, -1, shape[-1]), W, W_quant, A, B, S)
    if proj.base_layer.bias is not None:
        out = out + proj.base_layer.bias.to(dtype)
    return out if len(shape) == 3 else out.reshape(*shape[:-1], out.shape[-1])


def int8_gguf_lora_forward(proj, x, args, kwargs):
    if "_unsloth_gguf_int8_codes" not in proj.base_layer.__dict__:
        return None
    return packed_gguf_lora_forward(proj, x, args, kwargs)


IDENTITY_DROPOUT = torch.nn.Identity


@torch._disable_dynamo
def fast_lora_forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    raise NotImplementedError("Unsloth: Currently not supported yet - reshaping done incorrectly")
    self._check_forward_args(x, *args, **kwargs)
    adapter_names = kwargs.pop("adapter_names", None)

    if self.disable_adapters:
        if self.merged:
            self.unmerge()
        result = self.base_layer(x, *args, **kwargs)
    elif adapter_names is not None:
        result = self._mixed_batch_forward(x, *args, adapter_names = adapter_names, **kwargs)
    elif self.merged:
        result = self.base_layer(x, *args, **kwargs)
    else:
        if len(self.active_adapters) == 1:
            active_adapter = self.active_adapters[0]
            if active_adapter not in self.lora_A.keys():
                return self.base_layer(x, *args, **kwargs)

            dropout = self.lora_dropout[active_adapter]
            if isinstance(dropout, IDENTITY_DROPOUT) and not self.use_dora[active_adapter]:
                lora_A = self.lora_A[active_adapter].weight
                lora_B = self.lora_B[active_adapter].weight
                scaling = self.scaling[active_adapter]
                W = self.base_layer.weight
                W_quant = getattr(W, "quant_state", None)
                if W_quant is None and W.ndim == 2 and W.shape[1] == 1:
                    W_quant = _base_quant_state(self.base_layer, W)
                return _apply(LoRA_W, x, W, W_quant, lora_A, lora_B, scaling)

        result = self.base_layer(x, *args, **kwargs)
        # Per Tim Dettmers: for 4bit, defensively clone, since backprop can fail on a manipulated view.
        result = result.clone()

        for active_adapter in self.active_adapters:
            if active_adapter not in self.lora_A.keys():
                continue
            lora_A = self.lora_A[active_adapter]
            lora_B = self.lora_B[active_adapter]
            dropout = self.lora_dropout[active_adapter]
            scaling = self.scaling[active_adapter]

            requires_conversion = not torch.is_autocast_enabled()
            if requires_conversion:
                expected_dtype = result.dtype
                x = x.to(lora_A.weight.dtype)

            if not self.use_dora[active_adapter]:
                result = result + lora_B(lora_A(dropout(x))) * scaling
            else:
                if isinstance(dropout, torch.nn.Identity) or not self.training:
                    base_result = result
                else:
                    x = dropout(x)
                    base_result = None

                result = result + self.lora_magnitude_vector[active_adapter](
                    x,
                    lora_A = lora_A,
                    lora_B = lora_B,
                    scaling = scaling,
                    base_layer = self.get_base_layer(),
                    base_result = base_result,
                )
            if requires_conversion:
                result = result.to(expected_dtype)

    return result
