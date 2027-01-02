# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""NF4 forward; bnb>=0.50: sm100/120 only. UNSLOTH_BNB_NF4_LINEAR=1/0 forces, UNSLOTH_BNB_TRITON=0 disables."""

import os

import torch
import torch.nn.functional as F

from . import utils as _U
from ..rocm_build import is_rocm_torch

_ROCM = is_rocm_torch(torch)

__all__ = ["install_bnb_nf4_override", "uninstall_bnb_nf4_override"]

_ENABLED = os.environ.get("UNSLOTH_BNB_TRITON", "1") != "0"
_LINEAR = os.environ.get("UNSLOTH_BNB_NF4_LINEAR", "auto")
_MARK = "_unsloth_nf4_override"
_PICKS = "_unsloth_nf4_bnb_fused"  # per-layer {x.numel(): bitsandbytes runs its fused GEMM}
_FALLBACK = {}

try:
    from unsloth_zoo.utils import Version

    # Before 2.11 Inductor miscompiles the traced backward of these Functions: run opaque.
    _TRACE = Version(torch.__version__) >= Version("2.11.0") and hasattr(torch.library, "triton_op")
    # torch 2.7: several traced bitsandbytes layers in a block fail Dynamo's duplicate tensor guard.
    _TRACE_BNB = Version(torch.__version__) >= Version("2.8.0")
except Exception:
    _TRACE = _TRACE_BNB = False


def _bf16_traceable():
    # bf16 user Triton cannot be re-emitted on sm75 (T4); any visible GPU may hold a layer.
    try:
        if is_rocm_torch(torch):
            return True
        n = torch.cuda.device_count()
        return n > 0 and all(torch.cuda.get_device_capability(i)[0] >= 8 for i in range(n))
    except Exception:
        return False


_TRACE_BF16 = _TRACE and _bf16_traceable()
_CACHEABLE = os.environ.get("UNSLOTH_BNB_NF4_CACHEABLE", "1") != "0"
import torch.utils.checkpoint  # noqa: E402


def _apply(function, *args):
    # Dynamo special-cases Function.apply by name: call it via a plain function.
    return function.apply(*args)


class _NF4Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, quant_state, bias):
        ctx.unsloth_nf4 = (weight, quant_state)
        return F.linear(x, _U.fast_dequantize(weight, quant_state, dtype = x.dtype), bias)

    @staticmethod
    def backward(ctx, dY):
        weight, quant_state = ctx.unsloth_nf4
        W = _U.fast_dequantize(weight, quant_state, dtype = dY.dtype)
        # Matches bitsandbytes MatMul4Bit.backward.
        return torch.matmul(dY, W.to(dY.dtype)), None, None, None


def _decode(weight, quant_state, dtype):
    W = _U.fast_dequantize(weight, quant_state, dtype = dtype)
    # Autocast would round this float32 weight to bf16 too.
    return W if W.dtype is dtype else W.to(dtype)


class _NF4LinearAdd(torch.autograd.Function):
    """delta + x @ W.T for x [M, K], rounded once and written into delta: a LoRA term nothing else reads."""

    @staticmethod
    def forward(ctx, delta, x, weight, quant_state):
        ctx.unsloth_nf4 = (weight, quant_state)
        ctx.mark_dirty(delta)
        return delta.addmm_(x, _decode(weight, quant_state, x.dtype).t())

    @staticmethod
    def backward(ctx, dY):
        dX = None
        if ctx.needs_input_grad[1]:
            weight, quant_state = ctx.unsloth_nf4
            W = _U.fast_dequantize(weight, quant_state, dtype = dY.dtype)
            dX = torch.matmul(dY, W.to(dY.dtype))
        return dY, dX, None, None


def _traced_weight(weight, quant_state, dtype):
    """Checkpoint only dequantize: F.linear would redo matmul; avoids AOTAutogradCache bypass."""

    def dequantize(weight):
        return _decode(
            weight, quant_state, dtype
        )  # cast in here, or backward keeps the 16-bit weight

    # Looked up at call time: Unsloth's gradient checkpointing replaces this object.
    return torch.utils.checkpoint.checkpoint(dequantize, weight, use_reentrant = False)


def _traced_float32_add(delta, x, weight, quant_state):
    """delta + x @ W.T in float32 (autocast off: it would round x and W), rounded once."""
    with torch.autocast(x.device.type, enabled = False):
        W = _traced_weight(weight, quant_state, torch.float32)
        # Not addmm: it would write delta as float32 first. The backward pass keeps the 16-bit sum.
        return (x.float() @ W.t() + delta).to(delta.dtype).to(x.dtype)


def _traced_linear(x, weight, quant_state, bias):
    return F.linear(x, _traced_weight(weight, quant_state, x.dtype), bias)


def _linear(x, weight, quant_state, bias):
    if x.requires_grad and torch.is_grad_enabled():
        if _CACHEABLE and torch.compiler.is_compiling():
            return _traced_linear(x, weight, quant_state, bias)
        return _apply(_NF4Linear, x, weight, quant_state, bias)
    K = x.shape[-1]
    if (
        _U._SHIM_ROWS
        and quant_state.dtype is not torch.float32
        and x.numel() <= _U.shim_most_rows(x) * K
    ):
        out = _U._shim_one_launch(x.reshape(-1, K), weight, quant_state, bias)
        if out is not None:
            return out.reshape(*x.shape[:-1], quant_state.shape[0])
    if x.numel() == K and quant_state.dtype is not torch.float32:
        N = quant_state.shape[0]
        out = _U.fast_gemv(x.reshape(1, 1, K), weight, quant_state)
        if bias is not None:
            out = out + bias
        return out.reshape(*x.shape[:-1], N)
    if _U._SHIM_ROWS and x.numel() <= 16 * K and quant_state.dtype is not torch.float32:
        # The bitsandbytes stand-in has no fused small batch GEMM.
        out = _U._shim_rows_linear(x.reshape(-1, K), weight, quant_state, bias)
        if out is not None:
            return out.reshape(*x.shape[:-1], quant_state.shape[0])
    return F.linear(x, _U.fast_dequantize(weight, quant_state, dtype = x.dtype), bias)


def _bnb_ops_traceable():
    # bitsandbytes >= 0.46 uses registered torch.library ops (traceable); 0.45.5 calls ctypes.
    try:
        return hasattr(torch.ops.bitsandbytes, "dequantize_4bit")
    except Exception:
        return False


_BNB_OPS = False
# Row cap of bitsandbytes >= 0.50 fused 4-bit GEMM (_gemm_4bit_custom_max_m).
_BNB_FUSED = False
_BNB_FUSED_MAX_ROWS = 1536
_BNB_PICK = None


def _bnb_has_fused_gemm():
    try:
        return hasattr(torch.ops.bitsandbytes, "gemm_4bit")
    except Exception:
        return False


def _bnb_fused_heuristic():
    # bitsandbytes' own fused-vs-dequantize choice (backends/cuda/ops.py, 0.50).
    try:
        from bitsandbytes.backends.cuda import ops

        pick = ops._gemm_4bit_use_custom_fn
        max_rows = int(ops._gemm_4bit_custom_max_m)
        return (pick, max_rows) if callable(pick) else (None, 1536)
    except Exception:
        return None, 1536


def _default_on(capabilities, has_fused_gemm, hip):
    """On only for GPUs where no shape measured slower than bitsandbytes."""
    if hip or not capabilities or not all(cap >= (7, 5) for cap in capabilities):
        return False
    if not has_fused_gemm:
        return True
    return all(major in (10, 12) for major, _ in capabilities)


def _wanted():
    if _LINEAR == "0":
        return False
    if _LINEAR == "1":
        return True
    try:
        caps = [
            tuple(torch.cuda.get_device_capability(i)) for i in range(torch.cuda.device_count())
        ]
    except Exception:
        return False
    return _default_on(caps, _bnb_has_fused_gemm(), is_rocm_torch(torch))


def _eligible(
    self,
    x,
    weight,
    quant_state,
    lora_add = False,
):
    # On Radeon only the LoRA sum: blocks and DoRA also ask here and keep bitsandbytes.
    if (
        quant_state is None
        or type(quant_state) is list
        or x.device.type != "cuda"
        or (_ROCM and not lora_add)
        or weight.dtype is not torch.uint8
        or x.numel() == 0
        or not _U._USE_NF4_KERNELS
        or getattr(quant_state, "quant_type", None) != "nf4"
        or getattr(quant_state, "packing_format_for_cpu", False)
    ):
        return False
    shape = quant_state.shape
    dtype = quant_state.dtype
    blocksize = quant_state.blocksize
    if (
        len(shape) != 2
        or dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or x.shape[-1] != shape[1]
        or shape[1] % blocksize != 0
        or blocksize & (blocksize - 1) != 0
        or weight.numel() * 2 != shape[0] * shape[1]
    ):
        return False
    state2 = quant_state.state2
    if quant_state.nested and (state2 is None or state2.blocksize != 256):
        # bitsandbytes raises for any other nested blocksize; keep its behaviour.
        return False
    # Dequantizing straight to the compute dtype equals bitsandbytes' only when the dtypes match.
    if self.compute_dtype is not dtype:
        return False
    bias = self.bias
    if bias is not None and bias.requires_grad and torch.is_grad_enabled():
        return False
    autocast = torch.is_autocast_enabled(x.device.type)
    if autocast and torch.get_autocast_dtype(x.device.type) is not dtype:
        return (
            lora_add
            and dtype is torch.float32
            and (x.dtype is torch.bfloat16 or (x.dtype is dtype and torch.compiler.is_compiling()))
            and torch.get_autocast_dtype(x.device.type) is torch.bfloat16
        )
    return not lora_add or x.dtype is dtype


def _bnb_fused_takes(self, x, quant_state):
    K = x.shape[-1]
    n = x.numel()
    if n <= K or n > _BNB_FUSED_MAX_ROWS * K:
        return False
    if _BNB_PICK is None or torch.compiler.is_compiling():
        # No heuristic, or traced (symbolic sizes): leave the whole range to bitsandbytes.
        return True
    picks = self.__dict__.get(_PICKS)
    take = None if picks is None else picks.get(n)
    if take is not None:
        return take
    try:
        take = bool(_BNB_PICK(x.device.index, quant_state.dtype, n // K, quant_state.shape[0], K))
    except Exception:
        take = True
    if picks is None or len(picks) > 4096:
        picks = self.__dict__[_PICKS] = {}
    picks[n] = take
    return take


def _float_packed_as_uint8(weight):
    """FSDP2 QLoRA stores packed NF4 bytes as floats; the kernels read uint8."""
    if (
        weight.dtype in _FLOAT_PACKED
        and weight.dim() == 2
        and weight.shape[-1] == 1
        and weight.is_contiguous()
    ):
        return weight.view(torch.uint8)
    return weight


_FLOAT_PACKED = (torch.float16, torch.bfloat16, torch.float32)


def _forward(self, x):
    weight = self.weight
    quant_state = getattr(weight, "quant_state", None)
    if weight.dtype is not torch.uint8:
        # Gated on the weight: a process-global flag would become a Dynamo guard.
        weight = _float_packed_as_uint8(weight)
    if (
        _BNB_FUSED
        and quant_state is not None
        and type(quant_state) is not list
        and _bnb_fused_takes(self, x, quant_state)
    ):
        return _FALLBACK["forward"](self, x)
    if not self.compute_type_is_set or not _eligible(self, x, weight, quant_state):
        return _FALLBACK["forward"](self, x)
    dtype = quant_state.dtype
    if dtype is torch.float32 and x.numel() < 8 * x.shape[-1]:
        # bitsandbytes >= 0.50 runs fp32 below 8 rows on its own, more accurate kernel.
        return _FALLBACK["forward"](self, x)
    if dtype is torch.bfloat16 and not _TRACE_BF16 and torch.compiler.is_compiling():
        # sm75 cannot re-emit bf16 user Triton.
        if _BNB_OPS:
            return _FALLBACK["forward"](self, x)
        return _forward_opaque(self, x)
    inp_dtype = x.dtype
    x = x.to(dtype)
    bias = self.bias
    if bias is not None:
        bias = bias.to(dtype)
    return _linear(x, weight, quant_state, bias).to(inp_dtype)


_forward_opaque = torch._dynamo.disable(_forward)


# Below this, keep bitsandbytes' faster fused GEMM, although it rounds before adding the LoRA term.
_LORA_ADD_MIN_ROWS = 128


def _nf4_lora_add(self, x):
    """Returns add(delta): delta + this layer's output without bias, rounded once; None if ineligible."""
    weight = self.weight
    quant_state = getattr(weight, "quant_state", None)
    if weight.dtype is not torch.uint8:
        weight = _float_packed_as_uint8(weight)
    compiling = torch.compiler.is_compiling()
    if (
        _LINEAR == "0"
        or not self.compute_type_is_set
        or weight.device != x.device
        or (compiling and not (_TRACE and _CACHEABLE))
        or not _eligible(self, x, weight, quant_state, True)
        or (_ROCM and not _rocm_adds(x.device.index))
        or (
            _BNB_FUSED
            and not compiling  # compiled blocks never run it (_block_compile.py); a limit would add a guard
            and x.shape[0] < _LORA_ADD_MIN_ROWS
            and _bnb_fused_takes(self, x, quant_state)
        )
        or (compiling and x.dtype is torch.bfloat16 and not _TRACE_BF16)
    ):
        return None

    def add(delta):
        if compiling and quant_state.dtype is torch.float32:
            return _traced_float32_add(delta, x, weight, quant_state)
        if compiling:
            return torch.addmm(delta, x, _traced_weight(weight, quant_state, x.dtype).t())
        if torch.is_grad_enabled() and (x.requires_grad or delta.requires_grad):
            return _apply(_NF4LinearAdd, delta, x, weight, quant_state)
        return delta.addmm_(x, _decode(weight, quant_state, x.dtype).t())

    return add


def _nf4_forward(self, x: torch.Tensor):
    if _U._SHIM_AGAIN and not torch.compiler.is_compiling() and x.dtype is self.compute_dtype:
        parameters = self._parameters
        weight = parameters.get("weight")
        out = _U.shim_one_launch_again(
            x, weight, getattr(weight, "quant_state", None), parameters.get("bias")
        )
        if out is not None:
            return out
    if _BNB_FUSED and not torch.compiler.is_compiling():
        picks = self.__dict__.get(_PICKS)
        if picks is not None and picks.get(x.numel()) is True:
            return _FALLBACK["forward"](self, x)
    if not _TRACE and torch.compiler.is_compiling():
        # torch 2.8 to 2.10: keep traceable bitsandbytes (>= 0.46), else one opaque call.
        if _BNB_OPS and _TRACE_BNB:
            return _FALLBACK["forward"](self, x)
        return _forward_opaque(self, x)
    return _forward(self, x)


_nf4_forward._unsloth_nf4_override = True


# Timed faster on whole LoRA steps; gfx1151 was slower at 512 tokens (UNSLOTH_BNB_NF4_LINEAR=1 forces it).
_ROCM_LORA_ADD = ("gfx1201",)
_ROCM_ADDS = {}


@torch.compiler.assume_constant_result
def _rocm_adds(index):
    """Per card: built-in graphics keep bitsandbytes and do not stop the card beside them."""
    adds = _ROCM_ADDS.get(index)
    if adds is None:
        try:
            arch = str(getattr(torch.cuda.get_device_properties(index), "gcnArchName", "") or "")
        except Exception:
            arch = ""
        adds = _ROCM_ADDS[index] = _LINEAR == "1" or arch.split(":")[0] in _ROCM_LORA_ADD
    return adds


def _lora_add_wanted():
    if _LINEAR == "0":
        return False
    n = torch.cuda.device_count()
    if _ROCM:
        return any(_rocm_adds(i) for i in range(n))
    return n > 0 and all(torch.cuda.get_device_capability(i) >= (7, 5) for i in range(n))


def install_bnb_nf4_override():
    global _BNB_OPS, _BNB_FUSED, _BNB_PICK, _BNB_FUSED_MAX_ROWS
    if not _ENABLED:
        return False
    try:
        import bitsandbytes as bnb

        Linear4bit = bnb.nn.Linear4bit
        if not _U._USE_NF4_KERNELS:
            return False
        wanted = _wanted()
        lora_add = wanted or _lora_add_wanted()
    except Exception:
        return False
    current = Linear4bit.forward
    if getattr(current, _MARK, False):
        return True
    if lora_add:
        _BNB_OPS = _bnb_ops_traceable()
        _BNB_FUSED = _bnb_has_fused_gemm()
        _BNB_PICK, _BNB_FUSED_MAX_ROWS = _bnb_fused_heuristic() if _BNB_FUSED else (None, 1536)
        Linear4bit._unsloth_lora_add = _nf4_lora_add
    if not wanted:
        return False
    _FALLBACK["forward"] = current
    Linear4bit.forward = _nf4_forward
    if _U._SHIM_ROWS:
        _U.shim_rows_prepare()
    return True


def uninstall_bnb_nf4_override():
    try:
        import bitsandbytes as bnb
    except Exception:
        return
    if getattr(bnb.nn.Linear4bit.forward, _MARK, False) and "forward" in _FALLBACK:
        bnb.nn.Linear4bit.forward = _FALLBACK["forward"]
    if "_unsloth_lora_add" in bnb.nn.Linear4bit.__dict__:
        del bnb.nn.Linear4bit._unsloth_lora_add
