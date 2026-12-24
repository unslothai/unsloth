# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import collections
import os
import sys
import threading
import torch
from unsloth_zoo.utils import Version
from .utils import (
    _LORA_DTENSOR,
    _has_active_dora_adapter,
    _has_active_lora_bias,
    _has_multiple_active_adapters,
    _is_packed_state,
    _functorch_active,
    _forward_ad_active,
    addmm_,
    bnb as _bnb,
    fast_dequantize,
    _base_quant_state,
    get_lora_parameters,
    get_lora_parameters_bias,
    get_lora_master_parameters_bias,
    _lora_fused_ok,
    matmul_lora,
    torch_amp_custom_fwd,
    torch_amp_custom_bwd,
)
from . import rms_layernorm as _rms_layernorm
from . import dequant_cache as _dq
from .fp8_lora import has_fp8_dgrad
from ..rocm_build import is_rocm_torch

_is_compiling = torch.compiler.is_compiling

# Inductor before torch 2.11 miscompiles traced backward passes and produces wrong LoRA gradients.
TRACE_LORA_FUNCTIONS = Version(torch.__version__) >= Version("2.11.0")


def _apply(function, *args):
    return function.apply(*args)


# torch >= 2.5; None before, where the in-place backward stays as it was.
_KEEP_GRAPH = getattr(torch._C._autograd, "_get_current_graph_task_keep_graph", None)


def _graph_retained():
    """True in an eager backward under retain_graph / create_graph (a later traversal reads the saved
    tensors again). Outside the engine torch returns True, so a direct call keeps its inputs."""
    if _KEEP_GRAPH is None or _is_compiling():
        return False
    return bool(_KEEP_GRAPH())


if not TRACE_LORA_FUNCTIONS:
    _apply = torch._dynamo.disable(_apply)


# torchao's NVFP4 / MX QAT linears fake-quantize inside forward() with no quantizer children, so fused LoRA
# would train unquantized. Read lazily from sys.modules so importing Unsloth never imports torchao.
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


def _has_activation_fake_quantizer(proj):
    # Fused LoRA skips per-layer activation fake quantizers; explicit children, as proj.modules() is slow per call.
    # A plain nn.Linear (after merge_and_unload / unload) has no lora_A / lora_B: check the layer itself.
    forward_fake_quant_linears = _forward_fake_quant_linears()
    modules = proj._modules
    lora_A, lora_B = modules.get("lora_A"), modules.get("lora_B")
    for module in (
        modules.get("base_layer", proj),
        *(() if lora_A is None else lora_A.values()),
        *(() if lora_B is None else lora_B.values()),
    ):
        if module._modules.get("activation_fake_quantizer") is not None or isinstance(
            module, forward_fake_quant_linears
        ):
            return True
    return False


# lora_dropout > 0 and lora_bias = True run inside the fused kernels; "0" restores the PEFT fallback.
FUSED_LORA_DROPOUT = os.environ.get("UNSLOTH_FUSED_LORA_DROPOUT", "1") != "0"
FUSED_LORA_BIAS = os.environ.get("UNSLOTH_FUSED_LORA_BIAS", "1") != "0"


def _active_lora_adapter(proj):
    if getattr(proj, "disable_adapters", True) or getattr(proj, "merged", False):
        return None
    adapter = getattr(proj, "active_adapters", None)
    if adapter is None:
        adapter = getattr(proj, "active_adapter", "default")
    if not isinstance(adapter, str):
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


def lora_bias_blocks_fused(proj):
    return not FUSED_LORA_BIAS and _has_active_lora_bias(proj)


def _needs_peft_forward(proj, adapter):
    # LoRA variants and trainable base weights need PEFT's forward, not fused Functions.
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
    # A trainable active adapter elsewhere in the block makes autograd run the fused backward even when X
    # needs no grad (frozen embeddings without an input-grad hook) and only some projections are merged.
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
    # Fused matmuls return the autocast dtype but in-place LoRA keeps X's dtype, so a mismatched
    # autocast dtype cannot be fused; eager only: Dynamo would trace the calls as constants.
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


# Set by patch_peft_model on attention / MLP modules whose LoRA bases are float32: their fused kernels run
# only under bfloat16 autocast (cast as below), and float32 training keeps PEFT's own forward.
_BF16_AUTOCAST_ONLY = "_unsloth_fused_lora_bf16_autocast_only"

# Set when an earlier sibling branch also reads this QKV input (FalconH1 Mamba); QKV must not write dX into X.
_QKV_INPUT_SHARED = "_unsloth_fused_lora_qkv_input_shared"


def _autocast_master_dtype(module, projs, X):
    # float32 master weights under bf16 autocast (bf16 = True, or neither flag on a bf16 GPU) lose
    # LoRA updates under half a bf16 ulp once PEFT adds them to the rounded base; returns bfloat16
    # only if every base is a frozen plain float32 weight (fused path rounds base + LoRA once), else
    # None.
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
    # One enabled unmerged adapter, no dropout or lora_B bias; __dict__ read beats getattr.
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
    """(dropout probabilities or None, lora_B biases) for the fused kernels, or None to use PEFT."""
    if _autocast_dtype_mismatch(X):
        return None
    for proj in projs:
        if not _is_plain_lora(proj):
            break
    else:
        return None, (None,) * len(projs)
    dropout_p, biases = [], []
    # Before torch 2.11 the fused Functions run Dynamo-disabled (see _apply): while compiling, a dropout
    # module or lora_B bias keeps PEFT's traceable forward, as before they were fused, not a graph break.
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
            # A LoRA variant, or a trainable base weight.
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
            # Tensor parallel row projection: X is this rank's in_features shard, so the mask must be the
            # rank's slice of one process's mask; the projection's own forward draws that (models/tp_native).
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
    # S * T * mask / (1 - p): with S = 1 exactly the dropout forward's output, and the dropout backward.
    if mask.device.type == "cpu":
        T = T * mask.to(T.dtype).div_(1 - p)
        return T if S == 1 else T.mul_(S)
    return torch.ops.aten.native_dropout_backward(T, mask, S / (1.0 - p))


def _lora_XA(X, A):
    # X @ A.t() as rows, in X's dtype (an autocast to another dtype would return its own). The width comes from A:
    # under torch.compile(dynamic = True) torch 2.11 cannot trace a size read from a dropped out X and runs eager.
    XA = torch.matmul(X.reshape(-1, A.shape[1]), A.to(X.dtype).t())
    return XA if XA.dtype is X.dtype else XA.to(X.dtype)


def _lora_first_ext(X, XA, W, W_quant, A, B, S, bias):
    # LoRA_W with dropout or a lora_B bias, LoRA term first: one rounding of base + LoRA, as without them.
    dtype = X.dtype
    if bias is None:
        return matmul_lora(
            X, W, W_quant, A, B, S, use_global_buffer = False, XA = XA, fused_checked = dtype
        )
    # PEFT's order for the bias: (lora_B(x) + bias) * scaling. No add(alpha = S), see _matmul_lora_ext.
    out = torch.addmm(bias.to(dtype), XA, B.to(dtype).t()).mul_(S)
    if W_quant is not None:
        W = _dq.dequantize(W, W_quant, use_global_buffer = False, dtype = dtype, rows = XA.shape[0])
    X2d = X.reshape(-1, X.shape[-1])
    if _is_compiling():
        # Functional, as in matmul_lora, and it follows an autocast. Never a no-op .to() on the output: torch 2.11
        # then traces a backward that returns zeros for every gradient.
        out = torch.addmm(out, X2d, W.t())
        if out.dtype is not dtype:
            out = out.to(dtype)
    else:
        out = out.addmm_(X2d, W.t())
    return out if X.dim() == 2 else out.view(*X.shape[:-1], B.shape[0])


def _matmul_lora_ext(X, X_lora, W, W_quant, A, B, S, bias):
    # matmul_lora: LoRA branch reads X_lora and lora_B's bias; no global dequant scratch.
    if A is None or (X_lora is X and bias is None):
        # fused = False: dropout or a lora_bias elsewhere in the module keeps the whole module on one order.
        return matmul_lora(X, W, W_quant, A, B, S, use_global_buffer = False, fused = False)
    out = matmul_lora(X, W, W_quant, None, None, None, use_global_buffer = False)
    dtype = X.dtype
    XA = torch.matmul(X_lora.reshape(-1, X_lora.shape[-1]), A.to(dtype).t())
    out2d = out.view(-1, out.shape[-1])
    if bias is None:
        out2d = addmm_(out2d, XA, B.to(dtype).t(), alpha = S)
    else:
        # PEFT's rounding order: (lora_B(x) + bias) * scaling, then + base. No add(alpha = S): Inductor
        # (torch 2.13) miscompiles it traced inside these Functions.
        out2d = out2d.add_(torch.addmm(bias.to(dtype), XA, B.to(dtype).t()).mul_(S))
    # A subclass operand comes back from the in-place update as its own type; keep it.
    return out if type(out2d) is type(out) else out2d.view(out.shape)


def _add_lora_dX(dX, y_dB, A, S, mask, p):
    # dX += S * y_dB @ A.t(), through the dropout mask when the LoRA branch saw a dropped out X.
    if mask is None:
        addmm_(dX, y_dB, A.t(), alpha = S)
    else:
        dX.add_(_dropout_replay(y_dB @ A.t(), mask, p, S))


def _base_dgrad_accum(dX, dY, W, W_quant):
    # dX += dY @ base weight: fast_dequantize(W.t()).t() is the weight, read from the dequant cache when it holds it.
    if _dq.traced_route(W, W_quant):
        return _dq.nf4_addmm_(dX, dY, W.t(), W_quant)
    W = _dq.dequantize(W.t(), W_quant, dtype = dY.dtype, rows = _dq.rows_of(dY))
    if W.dtype != dX.dtype and _dq._is_bnb_nf4(W_quant):
        # NF4 decodes to the quant state's dtype and in-place addmm_ skips autocast: as nf4_addmm_.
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
    # A ctx without the flags (handcrafted) computes every gradient.
    needs = getattr(ctx, "needs_input_grad", None)
    return needs is None or index >= len(needs) or bool(needs[index])


def _t(x):
    return None if x is None else x.t()


# gfx12 bf16 GEMMs can read past operands when the inner dim is not a multiple of 64 (#22051); see _tokens_addmm_.
_KTAIL = 64
_KTAIL_MODE = os.environ.get("UNSLOTH_ROCM_GEMM_KTAIL_PAD", "auto").strip().lower()
_KTAIL_FORCE = _KTAIL_MODE in ("1", "true", "yes", "on")
_KTAIL_OFF = _KTAIL_MODE in ("0", "false", "no", "off")


def _ktail_device_indices():
    """Visible ROCm gfx12 device indices, read once at import: a lazy fill in the traced backward is a graph break."""
    if _KTAIL_OFF or not is_rocm_torch(torch):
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


def _tokens_addmm_(out, a, b, alpha):
    # Device first: off-ROCm, a traced backward must not guard on the token count.
    if not _ktail_pad(a) or a.shape[1] % _KTAIL == 0:
        return out.addmm_(a, b, alpha = alpha, beta = 0)
    K = a.shape[1]
    K0 = K - K % _KTAIL
    if K0 and not _is_compiling():
        # Tail GEMM reads the last 64 tokens in place (overlap with the main GEMM masked to 0); view must be 16-byte aligned.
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


def _lora_AB_grads(
    X,
    mask,
    p,
    y_dB,
    A,
    B,
    dY,
    S,
    need_A,
    need_B,
    XA = None,
):
    # A, B transposed; Xd = X through the LoRA dropout mask. None for a frozen factor. XA: Xd @ A of the forward.
    if not (need_A or need_B):
        return None, None
    d_A = d_B = None
    if need_A or XA is None:
        Xd = X if mask is None else _dropout_replay(X, mask, p)
    if need_A:
        d_A = torch.empty_like(A)
        _tokens_addmm_(d_A, Xd.t(), y_dB, S)
    if need_B:
        d_B = torch.empty_like(B)
        _tokens_addmm_(d_B, A.t() @ Xd.t() if XA is None else XA.t(), dY, S)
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
    # lora_dX=False returns (dB, A rows) instead of dX, for a base dgrad to add S * dB @ A in its epilogue.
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
        # Eager, a fresh buffer (beta 0 never reads it) skips the fill the traced form needs.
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
    # Traced, the fused order needs nn.Parameter LoRA weights: plain tensors of dynamic shape can
    # recompile with a zero output width on torch 2.14.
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
):
    # All or none: the forward and backward of one module use one order.
    return (
        _lora_fused_ok(gateW, gateW_quant, dtype, allow_fp16)
        and _lora_fused_ok(upW, upW_quant, dtype, allow_fp16)
        and _lora_fused_ok(downW, downW_quant, dtype, allow_fp16)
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
):
    return (
        _lora_fused_ok(QW, QW_quant, dtype, allow_fp16)
        and _lora_fused_ok(KW, KW_quant, dtype, allow_fp16)
        and _lora_fused_ok(VW, VW_quant, dtype, allow_fp16)
    )


def _record_fused(ctx, fused_dtype):
    # The weights passed _lora_fused_ok at this dtype in the forward; the backward reuses that answer.
    ctx.fused_dtype = fused_dtype
    ctx.fused_compiling = _is_compiling()


def _fused_reused(ctx, dtype):
    # Same weights, dtype and compile state as the forward's check: the same answer, without rerunning it.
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


# Skips the down projection during checkpoint replay: only X, e, g are rebuilt and backward never
# reads h, the down output or the layer output; a decoder layer arms it via arm_mlp_output_unread
# only when it is the whole checkpointed function; UNSLOTH_GC_SKIP_MLP_DOWN=0 disables.
_SKIP_DOWN_TLS = threading.local()
MLP_DOWN_SKIP_STATS = collections.Counter()  # skipped: replays that did not run the down projection
_SKIP_DOWN_ENABLED = os.environ.get("UNSLOTH_GC_SKIP_MLP_DOWN", "1") != "0"
_SKIPPED_FILL = None  # tests fill the unused output (NaN) to prove nothing reads it


def _replay_module():
    try:
        from unsloth_zoo.gradient_checkpointing import gradient_checkpoint_replay_module
    except ImportError:  # unsloth_zoo without the replay root: never skip
        return None
    return gradient_checkpoint_replay_module()


def _mlp_output_unobserved(layer, mlp):
    """True when nothing outside layer can read or re-enter mlp(x), checked on every call:
    mlp.forward is a fused LoRA MLP bound directly to it, no pre/post hook on mlp, no forward
    hook or accelerate wrapper on layer, no global forward hook."""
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
    return not layer_slots.get("_forward_hooks")


def arm_mlp_output_unread(layer, mlp):
    """Call before `mlp(x)` in a decoder layer whose output is `residual + mlp(x)` and nothing else reads mlp(x);
    call disarm_mlp_output_unread() after it when this returned True. While a checkpoint replays exactly this
    layer, the fused LoRA MLP then skips its down projection. Plain code, no context manager: traced blocks
    fold _is_compiling() to True and keep no trace of it."""
    if _is_compiling() or not _SKIP_DOWN_ENABLED:
        return False
    if _replay_module() is not layer or not _mlp_output_unobserved(layer, mlp):
        return False
    _SKIP_DOWN_TLS.armed = (layer, mlp)
    return True


def disarm_mlp_output_unread():
    _SKIP_DOWN_TLS.armed = None


# Block compile (torch >= 2.11) traces the decoder layer, where the thread-local token above cannot be read.
# The block's eager wrapper instead passes `_unsloth_skip_down=True` into the one replay call of a layer that
# qualifies (block_skip_down_eligible); the tagged layer forward hands it to its MLP and the fused MLP to
# LoRA_MLP as a plain argument. Dynamo specialises on the constant, so the replay (grad mode) graph is
# compiled with the skip and the forward (no grad) graph without, and no other call, thread or layer sees it.
def block_skip_down_eligible(layer, layer_forward):
    """True when a compiled replay of `layer` may skip its down projection: the layer runs a tagged forward
    whose MLP output only feeds `residual + mlp(x)` and nothing outside the layer can observe mlp(x)
    (_mlp_output_unobserved). The caller still checks that the checkpoint replays exactly this layer
    (_replay_module). LoRA dropout / bias take LoRA_MLP's other branch, which always runs the projection, so
    they are not eligible: the block would count a skip that never happened and compile a replay graph for it."""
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
        _no_lora_dropout_or_bias(getattr(mlp, name, None))
        for name in ("gate_proj", "up_proj", "down_proj")
    )


def _no_lora_dropout_or_bias(proj):
    """False if the active adapter has dropout or a lora_B bias, forcing the down projection."""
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
        return False
    lora_B = getattr(proj, "lora_B", None)
    return not (lora_B is not None and adapter in lora_B and lora_B[adapter].bias is not None)


def _take_skip_down(mlp):
    # One shot, and re-checked against the live replay so a token left by an exception never fires elsewhere.
    if _is_compiling():
        return False
    armed = getattr(_SKIP_DOWN_TLS, "armed", None)
    if armed is None or armed[1] is not mlp:
        return False
    _SKIP_DOWN_TLS.armed = None
    return _replay_module() is armed[0]


# DoRA (PEFT's DoraLinearLayer) inside the fused kernels: out = c * (X W^T + s X A^T B^T), c = m / ||W + s B A||_row
# per output feature. The norm is detached (PEFT's default), so backward is the LoRA backward of dY * c plus
# dm = sum_tokens(dY * z) / norm. The norm comes from kernels/dora.py (factored, cached per optimizer step).
# UNSLOTH_FUSED_DORA=0 keeps PEFT's forward for DoRA adapters.
FUSED_DORA = os.environ.get("UNSLOTH_FUSED_DORA", "1") != "0"
# The fused route takes the factored norm, so UNSLOTH_DORA_FACTORED_NORM=0 (PEFT's dense norm) keeps PEFT's forward.
DORA_FACTORED_NORM = os.environ.get("UNSLOTH_DORA_FACTORED_NORM", "1") != "0"
DORA_FUSED_STATS = collections.Counter()  # fused: projection calls that ran the fused DoRA route


def dora_blocks_fused(proj):
    """True when proj has a DoRA adapter and the fused DoRA route is off (patch time check)."""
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
    # dtype: PEFT's x.dtype, the block input's dtype before any autocast cast (float32 after a float32 DoRA output).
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
    weight = _dora._traced_base_weight(base_layer, X.new_empty((1, A.shape[1])))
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
    """Per projection (magnitude, detached norm) for an active DoRA adapter or None for plain LoRA; returns None
    when only PEFT's forward can run the block (dropout, lora_B or base bias, fan_in_fan_out, a float32 base under
    autocast, PEFT's eval-time DoRA cache, other variants, weights on another device)."""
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
            # PEFT's down projection sees act(gate) * up, so its norm takes that dtype (float32 after float32
            # DoRA gate / up outputs), not the block input's.
            norm_dtype = torch.promote_types(*(X.dtype if s is None else s[2] for s in scales))
        if not _has_active_dora_adapter(proj):
            # Plain LoRA beside DoRA in the block: only the plain kind (no dropout, bias or variant).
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


# PEFT's DoRA output is promoted to the magnitude's dtype under autocast (float32 magnitude: float32 outputs, and
# float32 silu(gate) * up). The fused route returns the same dtype. UNSLOTH_FUSED_DORA_LOWP=1 keeps the outputs and
# the GLU in the compute dtype instead (as plain fused LoRA), slightly faster and further from PEFT's precision.
FUSED_DORA_LOWP = os.environ.get("UNSLOTH_FUSED_DORA_LOWP", "0") == "1"


def _dora_out_dtype(proj, X, magnitude):
    # PEFT's bitsandbytes layers keep the promoted DoRA result under autocast and cast it back without autocast;
    # its other Linear layers always cast back to the base output's dtype.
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
    # PEFT: magnitude / weight_norm, here in at least float32.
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
    """(dY * c, gradient of the magnitude) for Y = Z * c, c = magnitude / norm; out may alias dY or Z."""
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


class LoRA_MLP(torch.autograd.Function):
    """
    ### LoRA weights
    G = G + Ag @ Bg
    U = U + Au @ Bu
    W = W + Aw @ Bw

    ### SwiGLU(X)
    e = X @ G
    f = e * sigmoid(e)
    g = X @ U
    h = f * g
    i = h @ W

    ### Backpropagation chain rule
    See our blog post for more details

    df = sigmoid(e) * (1 - f) + f
    dC/dW = h.T @ dY
    dC/dU = X.T @ (D @ W.T * f)
    dC/dG = X.T @ (D @ W.T * df * g)

    ### Down projection LoRA weights
    dC/dAw = dC/dW @ B.T
    dC/dBw = A.T @ dC/dW
    dC/dAw =       h.T @ dY @ B.T
    dC/dBw = A.T @ h.T @ dY

    ### Up projection LoRA weights
    dC/dAu =       X.T @ (D @ W.T * f) @ B.T
    dC/dBu = A.T @ X.T @ (D @ W.T * f)

    ### Gate projection LoRA weights
    dC/dAg =       X.T @ (D @ W.T * df * g) @ B.T
    dC/dBg = A.T @ X.T @ (D @ W.T * df * g)

    Don't forget to see our blog post for more details!
    """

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
    ):
        dtype = X.dtype

        plain = dropout_p is None and gateBias is None and upBias is None and downBias is None
        if plain:
            fused = _mlp_fused_ok(
                gateW, gateW_quant, upW, upW_quant, downW, downW_quant, dtype, dora_fp16
            ) and _lora_traced_ok(gateA, gateB, upA, upB, downA, downB, X = X)
            gateXA = upXA = None
            # Eager only: traced, the shared intermediate fails the block compile (saved output aliasing).
            if fused and not _is_compiling() and gateA is not None and upA is not None:
                gateXA, upXA = _shared_XA(X.reshape(-1, X.shape[-1]), (gateA, upA), dtype)
            checked = dtype if fused else None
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
            del gateXA, upXA
            # DoRA: e and g are saved before the per-feature scale; backward rebuilds the scaled ones.
            e_saved, g_saved = e, g
            if not dora_glu:
                if gateM is not None:
                    e = _dora_scale(e, gateM, gateN)
                if upM is not None:
                    g = _dora_scale(g, upM, upN)
            if replay_skip_down or _is_compiling():
                # Passed by the one compiled block replay that qualified (block_skip_down_eligible).
                skip_down = replay_skip_down
            else:
                skip_down = getattr(_SKIP_DOWN_TLS, "active", False)
                if skip_down:
                    _SKIP_DOWN_TLS.active = False
                    MLP_DOWN_SKIP_STATS["skipped"] += 1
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
                i = matmul_lora(
                    h, downW, downW_quant, downA, downB, downS, fused = fused, fused_checked = checked
                )
            masks = (None, None, None)
            e, g = e_saved, g_saved
        else:
            fused = False
            # Masks are drawn gate, up, down: the order PEFT's down(act(gate(X)) * up(X)) draws them in.
            gate_p, up_p, down_p = dropout_p or (0.0, 0.0, 0.0)
            Xd, gate_mask = _dropout_forward(X, gate_p)
            e = _matmul_lora_ext(X, Xd, gateW, gateW_quant, gateA, gateB, gateS, gateBias)
            Xd, up_mask = _dropout_forward(X, up_p)
            g = _matmul_lora_ext(X, Xd, upW, upW_quant, upA, upB, upS, upBias)
            del Xd
            h = _forward_function(e, g)
            hd, down_mask = _dropout_forward(h, down_p)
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
        ctx.fused = fused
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

        # Decided on stored weights before FP8 down dequant; no ctx.fused means base-then-LoRA.
        fused = getattr(ctx, "fused", False) and (
            _fused_reused(ctx, dY.dtype)
            or _mlp_fused_ok(gateW, gateW_quant, upW, upW_quant, downW, downW_quant, dY.dtype)
        )
        if downW.dtype == torch.float8_e4m3fn:
            # Dequantize like gate / up: matmul_lora would send the FP8 weight to fp8_linear, quantizing dY to FP8.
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

        # dX = matmul_lora(df, upW.t(), ...) + matmul_lora(de, gateW.t(), ...), expanded below.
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
        )


from .swiglu import swiglu_fg_kernel, swiglu_DWf_DW_dfg_kernel


def _dora_route(
    module,
    projs,
    X,
    mlp = False,
):
    """Per projection DoRA scales when the block has an active DoRA adapter the fused kernels can run, else None."""
    if not fused_dora_enabled() or not any(_has_active_dora_adapter(proj) for proj in projs):
        return None
    if any(
        _has_multiple_active_adapters(proj) or _has_activation_fake_quantizer(proj)
        for proj in projs
    ):
        return None
    norm_dtype = X.dtype
    if X.dtype is torch.float32:
        # PEFT's float32 DoRA outputs make the next block's input float32; under a 16-bit autocast its matmuls
        # run in the autocast dtype, so the fused route casts the input the same way.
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
    """None when PEFT must run it: float32 DoRA gate / up outputs need the float32 GLU, which exists for SwiGLU with
    DoRA on both gate and up."""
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
    if not any(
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
            swiglu_fg_kernel,
            swiglu_DWf_DW_dfg_kernel,
            inplace,
            dropout_p,
            *biases,
            _unsloth_skip_down,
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
    if not any(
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
    if not any(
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
        )
    finally:
        if skip:
            _SKIP_DOWN_TLS.active = False
    return out


# The fused MLP forwards that take the replay token (block_skip_down_eligible).
_SKIP_DOWN_MLP_FUNCTIONS = (
    apply_lora_mlp_swiglu,
    apply_lora_mlp_geglu_exact,
    apply_lora_mlp_geglu_approx,
)


class LoRA_QKV(torch.autograd.Function):
    """
    ### LoRA weights
    Wq = Wq + Aq @ Bq
    Wk = Wk + Ak @ Bk
    Wv = Wv + Av @ Bv
    Q = X @ Wq = X @ Wq + X @ Aq @ Bq
    K = X @ Wk = X @ Wk + X @ Ak @ Bk
    V = X @ Wv = X @ Wv + X @ Av @ Bv

    ### Backpropagation chain rule
    See our blogpost for more details.

    dC/dWq = X.T @ D(Wq)
    dC/dWk = X.T @ D(Wk)
    dC/dWv = X.T @ D(Wv)
    We then sum them all find dC/dX

    ### Q projection LoRA weights
    dC/dAq =       X.T @ D(Wq) @ B.T
    dC/dBq = A.T @ X.T @ D(Wq)

    ### K projection LoRA weights
    dC/dAk =       X.T @ D(Wk) @ B.T
    dC/dBk = A.T @ X.T @ D(Wk)

    ### V projection LoRA weights
    dC/dAv =       X.T @ D(Wv) @ B.T
    dC/dBv = A.T @ X.T @ D(Wv)
    """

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
    ):
        dtype = X.dtype

        # bitsandbytes 8-bit matmul needs 2D inputs; Inductor fails on 3D tensors in backward.
        orig_shape = X.shape
        X_for_matmul = X
        if X.dim() == 3:
            X_for_matmul = X.reshape(-1, X.shape[-1])  # a sliced X cannot be viewed flat
        if dropout_p is None and QBias is None and KBias is None and VBias is None:
            fused = _qkv_fused_ok(
                QW, QW_quant, KW, KW_quant, VW, VW_quant, dtype, dora_fp16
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
            Q = matmul_lora(
                X_for_matmul, QW, QW_quant, QA, QB, QS, XA = QXA, fused = fused, fused_checked = checked
            )
            K = matmul_lora(
                X_for_matmul, KW, KW_quant, KA, KB, KS, XA = KXA, fused = fused, fused_checked = checked
            )
            V = matmul_lora(
                X_for_matmul, VW, VW_quant, VA, VB, VS, XA = VXA, fused = fused, fused_checked = checked
            )
            del QXA, KXA, VXA
            masks = (None, None, None)
        else:
            fused = False
            Q_p, K_p, V_p = dropout_p or (0.0, 0.0, 0.0)
            Xd, Q_mask = _dropout_forward(X_for_matmul, Q_p)
            Q = _matmul_lora_ext(X_for_matmul, Xd, QW, QW_quant, QA, QB, QS, QBias)
            Xd, K_mask = _dropout_forward(X_for_matmul, K_p)
            K = _matmul_lora_ext(X_for_matmul, Xd, KW, KW_quant, KA, KB, KS, KBias)
            Xd, V_mask = _dropout_forward(X_for_matmul, V_p)
            V = _matmul_lora_ext(X_for_matmul, Xd, VW, VW_quant, VA, VB, VS, VBias)
            del Xd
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
        ctx.fused = fused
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

        # Weight projection LoRA derivatives; see the Unsloth blogpost.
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
    if not any(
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
    )
    return Q, K, V


class LoRA_W(torch.autograd.Function):
    """
    ### LoRA weights
    Wq = Wq + Aq @ Bq
    Wk = Wk + Ak @ Bk
    Wv = Wv + Av @ Bv
    Q = X @ Wq = X @ Wq + X @ Aq @ Bq
    K = X @ Wk = X @ Wk + X @ Ak @ Bk
    V = X @ Wv = X @ Wv + X @ Av @ Bv

    ### Backpropagation chain rule
    dC/dWq = X.T @ D(Wq)
    dC/dWk = X.T @ D(Wk)
    dC/dWv = X.T @ D(Wv)

    ### Q projection LoRA weights
    dC/dAq =       X.T @ D(Wq) @ B.T
    dC/dBq = A.T @ X.T @ D(Wq)

    ### K projection LoRA weights
    dC/dAk =       X.T @ D(Wk) @ B.T
    dC/dBk = A.T @ X.T @ D(Wk)

    ### V projection LoRA weights
    dC/dAv =       X.T @ D(Wv) @ B.T
    dC/dBv = A.T @ X.T @ D(Wv)
    """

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
        keep_dropped = False,
    ):
        # keep_dropped: save the dropped out X instead of X, no replay in the backward (as much memory as PEFT).
        dtype = X.dtype
        fused = fused_w = False
        XA = None
        if dropout_p is None and bias is None:
            fused = _lora_traced_ok(A, B, X = X)
            fused_w = fused and _lora_fused_ok(W, W_quant, dtype, dora_fp16)
            if fused_w and A is not None:
                XA = _lora_XA(X, A)
            XW = matmul_lora(
                X,
                W,
                W_quant,
                A,
                B,
                S,
                XA = XA,
                fused = fused_w,
                fused_checked = dtype if fused_w else None,
            )
            mask = None
        else:
            Xd, mask = _dropout_forward(X, dropout_p or 0.0)
            # A lora_B bias on a packed (fp8 / int8) base keeps the base-then-LoRA order.
            fused = (
                A is not None
                and _lora_traced_ok(A, B, X = X)
                and (bias is None or not _is_packed_state(W_quant))
                and not (_functorch_active() or _forward_ad_active())
                and _lora_fused_ok(W, W_quant, dtype)
            )
            fused_w = fused
            if fused:
                XA = _lora_XA(Xd, A)
                XW = _lora_first_ext(X, XA, W, W_quant, A, B, S, bias)
            else:
                XW = _matmul_lora_ext(X, Xd, W, W_quant, A, B, S, bias)
            keep_dropped = keep_dropped and mask is not None
            if keep_dropped:
                X = Xd
            del Xd
        ctx.custom_saved_tensors = (
            W,
            W_quant,
            S,
        )
        # XA is rank wide: kept, the gradient of B needs no second X @ A.
        ctx.save_for_backward(A, B, X, mask, XA if _grad_needed(ctx, 4) else None)
        ctx.dropped = keep_dropped and mask is not None
        ctx.dropout_p = dropout_p
        ctx.has_bias = bias is not None
        ctx.fused = fused
        _record_fused(ctx, dtype if fused_w else None)
        return XW

    @staticmethod
    @torch_amp_custom_bwd
    def backward(ctx, dY: torch.Tensor):
        W, W_quant, S = ctx.custom_saved_tensors
        A, B, X, mask, XA = ctx.saved_tensors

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
            X,
            None if ctx.dropped else mask,
            ctx.dropout_p,
            y_dB,
            A,
            B,
            dY,
            S,
            _grad_needed(ctx, 3),
            _grad_needed(ctx, 4),
            XA = XA,
        )
        d_bias = _lora_bias_grad(dY, S) if ctx.has_bias else None

        if not _grad_needed(ctx, 0):
            # First trained layer: no base GEMM (nor 4-bit decode) for an input gradient nobody reads.
            return None, None, None, _t(d_A), _t(d_B), None, None, d_bias, None, None

        if getattr(ctx, "fused", False) and (
            _fused_reused(ctx, dY.dtype) or _lora_fused_ok(W, W_quant, dY.dtype)
        ):
            # dX starts as the rank-r term; the base GEMM accumulates onto it in its epilogue.
            if mask is None and _has_dgrad_lora(W_quant):
                dX = _dgrad_lora_first((y_dB, A.t()), W_quant, W, dY, S, None)
            else:
                if mask is not None:
                    dX = _dropout_replay(y_dB @ A.t(), mask, ctx.dropout_p, S)
                elif _is_compiling():
                    dX = torch.addmm(y_dB.new_zeros(1), y_dB, A.t(), beta = 0, alpha = S)
                else:
                    dX = y_dB.new_empty((y_dB.shape[0], A.shape[0])).addmm_(
                        y_dB, A.t(), beta = 0, alpha = S
                    )
                if has_fp8_dgrad(W_quant):
                    dX = W_quant.dgrad_accum(dY, W, dX)
                elif W_quant is None:
                    addmm_(dX, dY, W)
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
    if not (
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
        return _apply(LoRA_W, X, OW, OW_quant, OA, OB, OS)
    return _apply(LoRA_W, X, OW, OW_quant, OA, OB, OS, dropout_p and dropout_p[0], bias)


FROZEN_BASE_FUSED_STATS = {"fused": 0}


def frozen_base_fused_enabled():
    # Read at attach time (enable_fp8_lora), not import: UNSLOTH_FROZEN_BASE_FUSED=0 installs nothing.
    return os.environ.get("UNSLOTH_FROZEN_BASE_FUSED", "1") != "0"


def frozen_base_lora_forward(proj, x, args, kwargs):
    """PEFT lora.Linear forward for a base on the fp8 / int8 frozen-base GEMMs: the same fused LoRA_W op
    FastLanguageModel's projections run (base GEMM with the LoRA term in its epilogue, fused input gradient).
    unsloth_zoo's compiled PEFT forward calls it first; None means it cannot run here and PEFT's forward runs."""
    if args or kwargs:
        return None
    if not TRACE_LORA_FUNCTIONS and _is_compiling():
        # Before torch 2.11 LoRA_W runs Dynamo-disabled (_apply): a graph break the unfused path does not have.
        return None
    if getattr(proj.base_layer, "_unsloth_fp8_lora", None) is None:
        return None
    if (
        _has_multiple_active_adapters(proj)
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
        out = _apply(LoRA_W, X, W, W_quant, A, B, S)
    else:
        out = _apply(LoRA_W, X, W, W_quant, A, B, S, dropout_p and dropout_p[0], bias)
    base_bias = proj.base_layer.bias
    if base_bias is not None:
        out = out + base_bias.to(out.dtype)
    return out if x.dim() == 3 else out.reshape(*shape[:-1], out.shape[-1])


# fused: calls that ran LoRA_W; every other key counts calls left to PEFT's forward, by reason.
LORA_FIRST_PEFT_STATS = collections.Counter()
_HOOK_DICTS = ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")


def _has_global_module_hook():
    # torch._has_any_global_hook, which torch 2.6 does not have.
    module = torch.nn.modules.module
    return bool(
        module._global_forward_hooks
        or module._global_forward_pre_hooks
        or module._global_backward_hooks
        or module._global_backward_pre_hooks
    )


def _only_forward_runs(module):
    # LoRA_W reads the weights and calls no submodule: a hook or a replaced forward (accelerate offload, a clipping
    # layer, a user's probe) would be skipped.
    state = module.__dict__
    if "forward" in state or "_hf_hook" in state:
        return False
    for name in _HOOK_DICTS:
        if state.get(name):
            return False
    return True


def _is_bnb_4bit(base):
    # _bnb is None where bitsandbytes has no kernels for this device: our 4-bit decode cannot run.
    return _bnb is not None and type(base) is _bnb.nn.Linear4bit


def _lora_first_declined(proj, x, args, kwargs, plain):
    """Why this call needs PEFT's forward, or None."""
    if args or kwargs:
        return "call arguments"
    if _is_compiling():
        if not TRACE_LORA_FUNCTIONS:
            return "compiling before torch 2.11"
    elif _functorch_active() or _forward_ad_active():
        return "function transforms"
    if not torch.is_grad_enabled() and x.shape[-2:-1] == (1,):
        return "one token"  # generation: the 4-bit base has its own one-token kernel
    if plain:
        adapter = proj.__dict__["_active_adapter"]
        if type(adapter) is list:
            adapter = adapter[0]
    else:
        if _has_multiple_active_adapters(proj) or _has_active_dora_adapter(proj):
            return "several adapters or DoRA"
        adapter = _active_lora_adapter(proj)
        if adapter is None:
            return "no active adapter"
    base = proj.base_layer
    if type(base) is not torch.nn.Linear and not _is_bnb_4bit(base):
        return "base layer class"
    lora_A, lora_B = proj.lora_A[adapter], proj.lora_B[adapter]
    if type(lora_A) is not torch.nn.Linear or type(lora_B) is not torch.nn.Linear:
        return "LoRA layer class"
    if proj.__dict__.get("_unsloth_tp_local") is not None:
        return "tensor parallel"
    if _has_global_module_hook():
        return "hooks"
    for module in (base, lora_A, lora_B, proj.lora_dropout[adapter]):
        if not _only_forward_runs(module):
            return "hooks"
    device = x.device
    for weight in (base.weight, lora_A.weight, lora_B.weight):
        if weight.device != device or weight.is_meta:
            return "devices"
    return None


def lora_first_peft_forward(proj, x, args, kwargs):
    """PEFT Linear / Linear4bit forward as one LoRA_W op: base + LoRA is rounded to bf16 once, not the base alone
    and then the sum, which drops LoRA updates under half a bf16 step (and the same in the input gradient).
    unsloth_zoo's compiled PEFT forward calls it first; None means PEFT's forward runs."""
    plain = _is_plain_lora(proj)  # no dropout, no lora_B bias: skips the slower PEFT property reads
    reason = _lora_first_declined(proj, x, args, kwargs, plain)
    if reason is not None:
        return _lora_first_skip(reason)
    base = proj.base_layer
    in_dtype = x.dtype
    dense = type(base) is torch.nn.Linear
    device_type = "cuda" if x.is_cuda else x.device.type
    if torch.is_autocast_enabled(device_type):
        dtype = torch.get_autocast_dtype(device_type)
    else:
        # A 4-bit base computes in x's dtype and returns it: a float32 x already adds the LoRA in float32.
        dtype = base.weight.dtype if dense else in_dtype
    if dtype is not torch.bfloat16 or not in_dtype.is_floating_point:
        return _lora_first_skip("not bfloat16")
    X = x if in_dtype is dtype else x.to(dtype)
    extras = (None, (None,)) if plain else _lora_dropout_and_bias((proj,), X)
    if extras is None:
        return _lora_first_skip("dropout, variant or trainable base")
    dropout_p, (bias,) = extras
    W, W_quant, A, B, S = get_lora_parameters(proj)
    if dense and W.dtype is torch.float32:
        W = W.to(dtype)
    if not _lora_traced_ok(A, B, X = X) or not _lora_fused_ok(W, W_quant, dtype):
        return _lora_first_skip("weight format")
    if not _is_compiling():
        LORA_FIRST_PEFT_STATS["fused"] += 1
    # Rows only: a view made inside LoRA_W (its 3-D output) could not be changed in place by the model afterwards.
    shape = X.shape
    X = X.reshape(-1, shape[-1])
    if dropout_p is None and bias is None:
        out = _apply(LoRA_W, X, W, W_quant, A, B, S)
    else:
        out = _apply(LoRA_W, X, W, W_quant, A, B, S, dropout_p and dropout_p[0], bias, False, True)
    if len(shape) != 2:
        out = out.view(*shape[:-1], out.shape[-1])
    base_bias = base.bias
    if base_bias is not None:
        out = out + base_bias.to(dtype)
    # A 4-bit base returns x's dtype, a dense one the dtype it computed in.
    return out if dense or in_dtype is dtype else out.to(in_dtype)


def _lora_first_skip(reason):
    if not _is_compiling():
        LORA_FIRST_PEFT_STATS[reason] += 1
    return None


def enable_lora_first_peft_forward(model):
    """Mark the frozen bases of PEFT Linear / Linear4bit layers so that they run lora_first_peft_forward. Block swapped
    layers, FSDP launches and bases on the fp8 / int8 GEMMs keep their own. UNSLOTH_LORA_FIRST_PEFT=0 marks nothing."""
    from ..models.float8_training import _block_swapped_modules
    from ..models.loader_utils import fsdp_will_wrap

    enabled = os.environ.get("UNSLOTH_LORA_FIRST_PEFT", "1") != "0" and not fsdp_will_wrap()
    swapped = _block_swapped_modules(model) if enabled else ()
    marked = 0
    for module in model.modules():
        base = module._modules.get("base_layer")
        if base is None or "lora_A" not in module._modules or "_unsloth_fp8_lora" in base.__dict__:
            continue
        if (
            enabled
            and id(base) not in swapped
            and (type(base) is torch.nn.Linear or _is_bnb_4bit(base))
        ):
            base.__dict__["_unsloth_fused_lora_forward"] = lora_first_peft_forward
            marked += 1
        else:
            base.__dict__.pop("_unsloth_fused_lora_forward", None)
    return marked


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
