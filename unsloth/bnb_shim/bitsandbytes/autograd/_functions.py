# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""4-bit and 8-bit matmul for Unsloth's bitsandbytes stand-in. The weight stays packed: forward and backward
each dequantize it (4-bit: Triton on GPUs), so only the packed bytes are kept for the backward pass."""

import functools
import threading
import time
import weakref
from typing import Optional, Tuple

import torch
import torch.nn.functional as F_nn

from .. import functional as F

_TOP_HOOKS = getattr(torch._C._autograd, "_top_saved_tensors_default_hooks", None)
# torch 2.6 has no hook getter: track checkpoint-hook nesting depth per thread.
_CHECKPOINT_DEPTH = threading.local()


def _install_checkpoint_depth_counter():
    try:
        import torch.utils.checkpoint as cp
    except Exception:
        return False
    installed = False
    for name in ("_checkpoint_hook", "_recomputation_hook"):
        cls = getattr(cp, name, None)
        if cls is None or getattr(cls, "_unsloth_depth_counted", False):
            continue
        enter, exit_ = cls.__enter__, cls.__exit__

        def __enter__(self, _enter = enter):
            out = _enter(self)
            _CHECKPOINT_DEPTH.n = getattr(_CHECKPOINT_DEPTH, "n", 0) + 1
            return out

        def __exit__(
            self,
            *args,
            _exit = exit_,
        ):
            _CHECKPOINT_DEPTH.n = getattr(_CHECKPOINT_DEPTH, "n", 1) - 1
            return _exit(self, *args)

        cls.__enter__, cls.__exit__ = __enter__, __exit__
        cls._unsloth_depth_counted = True
        installed = True
    return installed


if _TOP_HOOKS is None:
    _install_checkpoint_depth_counter()


def _in_checkpoint_saved_tensors_hooks():
    top = _TOP_HOOKS
    if top is not None:
        try:
            hooks = top(False)
        except Exception:
            return False
        if not hooks:
            return False
        pack = hooks[0]
        if getattr(pack, "_checkpoint_internal", False):
            return True
        return getattr(pack, "__qualname__", "").startswith(
            ("_checkpoint_hook.", "_recomputation_hook.")
        )
    return getattr(_CHECKPOINT_DEPTH, "n", 0) > 0


def _dense_weight(B, quant_state, dtype):
    if B.device.type != "cpu" or torch.compiler.is_compiling():
        return F._dequantize_4bit_impl(B.reshape(-1, 1), quant_state).to(dtype)
    key = (id(quant_state), dtype)
    made_from = F._dense_made_from(B, quant_state)
    F._cpu_dense_limit()  # gives memory back when free RAM got short
    entry = F._CPU_DENSE.get(key)
    if entry is not None:
        if entry[0]() is quant_state and entry[1] == made_from and F._same_bytes(entry, B):
            return entry[3]
        F._forget_cpu_dense(key)
    if not F._cpu_dense_fits(2 * B.nbytes * dtype.itemsize):
        reuse = not torch.is_grad_enabled()  # else a graph may hold it
        return F._dequantize_4bit_impl(B.reshape(-1, 1), quant_state, reuse = reuse).to(dtype)
    # Not an inference tensor: training may read the kept weight later.
    with torch.inference_mode(False), torch.no_grad():
        W = F._dequantize_4bit_impl(B.reshape(-1, 1), quant_state).to(dtype)
    ref = weakref.ref(quant_state, functools.partial(F._forget_cpu_dense, key))
    F._keep_cpu_dense(key, ref, made_from, B, W)
    return W


# torch 2.6 and 2.7 cannot trace into a Params4bit: MatMul4Bit runs between their graphs and keeps nothing.
_TRACES_4BIT = tuple(int(x) for x in torch.__version__.split(".")[:2]) >= (2, 8)


def _traced_linear(A, decode, weight, bias):
    """The decoded weight as a checkpoint: torch.compile would save it from the forward to the backward, for every
    layer at once, which is the whole model in 16 bit."""
    import torch.utils.checkpoint

    # Looked up at call time: Unsloth's gradient checkpointing replaces this object.
    W = torch.utils.checkpoint.checkpoint(decode, weight, use_reentrant = False)
    return F_nn.linear(A, W, bias)


class _State:
    """What the kernels read off a QuantState, from the operands of _nf4_matmul."""

    quant_type = "nf4"
    nested = False
    state2 = offset = None
    dtype = torch.float32

    def __init__(self, absmax, code, blocksize):
        self.absmax, self.code, self.blocksize = absmax, code, blocksize


def _packed_state(dtype, absmax, code, code2, absmax2, offset, N, K, blocksize, blocksize2):
    state = _State(absmax, code, blocksize)
    state.shape, state.dtype = (N, K), dtype
    if code2 is not None:
        state.nested, state.offset, state.state2 = True, offset, _State(absmax2, code2, blocksize2)
    return state


def _without_memory(W):
    """Compiled graphs check the shape and strides of what an op returns."""
    W.untyped_storage().resize_(0)
    return W


@torch.library.custom_op("unsloth_bnb_shim::nf4_matmul", mutates_args = ())
def _nf4_matmul(
    A: torch.Tensor,
    B: torch.Tensor,
    absmax: torch.Tensor,
    code: torch.Tensor,
    code2: Optional[torch.Tensor],
    absmax2: Optional[torch.Tensor],
    offset: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    N: int,
    K: int,
    blocksize: int,
    blocksize2: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """A @ W.T (+ bias) as one step of a compiled graph, and what the backward needs of W: the decoded weight while the
    GPU has room for it, else the same tensor with its memory given back, and the backward decodes again."""
    state = _packed_state(
        A.dtype, absmax, code, code2, absmax2, offset, N, K, blocksize, blocksize2
    )
    if A.numel() <= K * _ONE_PASS_ROWS:
        kernels = _radeon_kernels()
        if kernels is not None and kernels.applies(A, state):
            out = kernels.nf4_linear(A.reshape(-1, K), B, state, bias)
            if out is not None:
                return out.reshape(*A.shape[:-1], N), _without_memory(A.new_empty((N, K)))
    W = F._dequantize_4bit_impl(B.reshape(-1, 1), state)
    out = F_nn.linear(A, W, bias)
    return out, W if _room_to_keep(W) else _without_memory(W)


@_nf4_matmul.register_fake
def _nf4_matmul_fake(A, B, absmax, code, code2, absmax2, offset, bias, N, K, blocksize, blocksize2):
    return A.new_empty((*A.shape[:-1], N)), A.new_empty((N, K))


@torch.library.custom_op("unsloth_bnb_shim::nf4_matmul_backward", mutates_args = ())
def _nf4_matmul_backward(
    G: torch.Tensor,
    W: torch.Tensor,
    B: torch.Tensor,
    absmax: torch.Tensor,
    code: torch.Tensor,
    code2: Optional[torch.Tensor],
    absmax2: Optional[torch.Tensor],
    offset: Optional[torch.Tensor],
    N: int,
    K: int,
    blocksize: int,
    blocksize2: int,
) -> torch.Tensor:
    if W.untyped_storage().nbytes() == 0:
        state = _packed_state(
            G.dtype, absmax, code, code2, absmax2, offset, N, K, blocksize, blocksize2
        )
        W = F._dequantize_4bit_impl(B.reshape(-1, 1), state)
    return torch.matmul(G, W)


@_nf4_matmul_backward.register_fake
def _nf4_matmul_backward_fake(
    G, W, B, absmax, code, code2, absmax2, offset, N, K, blocksize, blocksize2
):
    return G.new_empty((*G.shape[:-1], K))


# Rows up to which reading the packed weight in one pass beats keeping the decoded one for the backward.
_ONE_PASS_ROWS = 256
# Decoded weights stay until the backward, as they always did, unless they leave less than this share of the GPU free:
# activations, gradients and fragmentation need about that much, so there a step was about to run out of memory.
_MIN_FREE = 0.15
_ROOM = {}


def _free_above_limit(device):
    free, total = torch.cuda.mem_get_info(device)
    free += torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    return free - int(total * _MIN_FREE)


def _room_to_keep(W):
    """Whether this decoded weight may stay until the backward, asked every half second and counted down in between."""
    now, (until, left) = time.monotonic(), _ROOM.get(W.device, (0.0, 0))
    if now >= until:
        until, left = now + 0.5, _free_above_limit(W.device)
    size = W.numel() * W.element_size()
    _ROOM[W.device] = (until, left - size if left >= size else left)
    return left >= size


LAYERS = weakref.WeakSet()  # every Linear4bit
_FITS = {}


@torch._dynamo.assume_constant_result
def _fits(index):
    """Whether the decoded weights of the whole model may stay on this GPU. Asked once per model: a later trace already
    finds some of them decoded."""
    weights = [layer.weight for layer in list(LAYERS)]
    # 16 bit takes 4 times the packed bytes.
    decoded = 4 * sum(
        w.numel() * w.element_size() for w in weights if w.is_cuda and w.device.index == index
    )
    if (index, decoded) not in _FITS:
        _FITS[index, decoded] = _free_above_limit(index) >= decoded
    return _FITS[index, decoded]


@torch._dynamo.assume_constant_result
def _compiled_route(index):
    """How torch.compile runs the 4-bit layers of this GPU. "one step": the kernel of _nf4_matmul is fast here. "keep":
    decoded once, the weights stay until the backward. "twice": they do not, where the GPU has no room for them."""
    kernels = _radeon_kernels() if torch.version.hip is not None else None
    if kernels is not None and kernels.most_rows(index) > 0:
        return "one step"
    return "keep" if _fits(index) else "twice"


def _one_step(A, quant_state):
    return (
        torch.compiler.is_compiling()
        and A.device.type == "cuda"
        and A.dtype in (torch.bfloat16, torch.float16)
        and quant_state.quant_type == "nf4"
        and quant_state.code is not None
        and (not quant_state.nested or isinstance(quant_state.offset, torch.Tensor))
        and _compiled_route(A.device.index) == "one step"
        # More rows than the kernel takes: the graph keeps the decoded weight by itself, if there is room.
        and (A.numel() <= A.shape[-1] * _ONE_PASS_ROWS or not _fits(A.device.index))
    )


def _decode_twice(A):
    return A.device.type != "cuda" or _compiled_route(A.device.index) == "twice"


def _operands(quant_state):
    nested = quant_state.nested
    state2 = quant_state.state2 if nested else None
    tensors = (
        quant_state.absmax,
        quant_state.code,
        state2.code if nested else None,
        state2.absmax if nested else None,
        quant_state.offset if nested else None,
    )
    N, K = (int(x) for x in quant_state.shape)
    return tensors, (N, K, quant_state.blocksize, state2.blocksize if nested else 0)


class MatMul4Bit(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        A,
        B,
        out = None,
        bias = None,
        quant_state = None,
    ):
        ctx.state = quant_state
        # Save B so checkpoint recomputes it; ctx.B would pin a view that block swap refills.
        if not torch.compiler.is_compiling() and _in_checkpoint_saved_tensors_hooks():
            ctx.save_for_backward(B)
            ctx.B = None
        else:
            ctx.B = B
        ctx.has_bias = bias is not None
        ctx.dtype_bias = None if bias is None else bias.dtype
        if out is None and _one_step(A, quant_state):
            tensors, sizes = _operands(quant_state)
            bias = None if bias is None else bias.to(A.dtype)
            output, ctx.W = _nf4_matmul(A, B, *tensors, bias, *sizes)
            return output
        output = _radeon_rows(A, B, quant_state, bias)
        if output is None:
            output = F_nn.linear(A, _dense_weight(B, quant_state, A.dtype), bias)
        if out is not None:
            out.copy_(output)
            output = out
        return output

    @staticmethod
    def backward(ctx, grad_output):
        req_A, _, _, req_bias, _ = ctx.needs_input_grad
        grad_A = grad_bias = None
        if req_bias:
            # Sum over the batch dims only: an unbatched (1-D) input's bias grad is grad_output itself
            # (sum(dim = ()) would reduce everything to a scalar).
            grad_bias = grad_output
            if grad_output.dim() > 1:
                grad_bias = grad_output.reshape(-1, grad_output.shape[-1]).sum(0)
            grad_bias = grad_bias.to(ctx.dtype_bias)
        if req_A:
            B = ctx.saved_tensors[0] if ctx.B is None else ctx.B
            if _one_step(grad_output, ctx.state):
                tensors, sizes = _operands(ctx.state)
                grad_A = _nf4_matmul_backward(grad_output, ctx.W, B, *tensors, *sizes)
            else:
                grad_A = torch.matmul(grad_output, _dense_weight(B, ctx.state, grad_output.dtype))
        return grad_A, None, None, grad_bias, None


_KERNELS = []


def _unsloth_kernels():
    # unsloth.kernels.utils binds itself here at import; a stand-in loaded without it imports on an eager call.
    if not _KERNELS:
        if torch.compiler.is_compiling() or F._Q.light():
            return None
        try:
            from unsloth.kernels import utils
        except Exception:
            utils = None
        _KERNELS.append(utils)
    return _KERNELS[0]


def _radeon_kernels():
    if not _RADEON:
        module = None
        if torch.version.hip is not None:
            try:
                module = F._Q.kernel_module("nf4_rows_hip")
            except Exception:
                module = None
        _RADEON.append(module)
    return _RADEON[0]


_RADEON = []


def _raw_pointers_declined(A, B):
    """What kernels/utils.py `_shim_autocast_mismatch` and `_shim_rows_declined` ask, where Unsloth is not imported."""
    from torch.overrides import _get_current_function_mode_stack
    from torch.utils._python_dispatch import _get_current_dispatch_mode_stack

    wrapped = torch._C._functorch.is_functorch_wrapped_tensor
    return (
        (torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != A.dtype)
        or bool(_get_current_dispatch_mode_stack())
        or bool(_get_current_function_mode_stack())
        or torch.jit.is_tracing()
        or torch.autograd.forward_ad._current_level >= 0
        or type(A) is not torch.Tensor
        or not (type(B) is torch.Tensor or isinstance(B, torch.nn.Parameter))
        or type(B).__torch_dispatch__ is not torch.Tensor.__torch_dispatch__
        or wrapped(A)
        or wrapped(B)
    )


def _radeon_rows(A, B, quant_state, bias):
    """1 to 512 rows on a Radeon, in one pass over the packed weight; None where that does not apply."""
    if torch.version.hip is None or torch.compiler.is_compiling():
        return None
    if not A.is_cuda or B.device != A.device:
        return None
    H = _radeon_kernels()
    if H is None or not H.applies(A, quant_state):
        return None
    U = _unsloth_kernels()
    if (
        _raw_pointers_declined(A, B)
        if U is None
        else (U._shim_autocast_mismatch(A) or U._shim_rows_declined(A, B))
    ):
        return None
    N, K = (int(x) for x in quant_state.shape)
    if B.numel() * B.element_size() * 2 != N * K or not (
        B.is_contiguous() or B.t().is_contiguous()
    ):
        return None
    result = H.nf4_linear(
        A.reshape(-1, K), B, quant_state, None if bias is None else bias.to(A.dtype)
    )
    return None if result is None else result.reshape(*A.shape[:-1], N)


def _decode_rows(A, B, quant_state, bias):
    """Inference with up to 16 rows on Unsloth's NF4 GEMV / small batch kernels, where bitsandbytes runs its
    gemv_4bit (1 row) or fused gemm_4bit; None = dequantize the whole weight."""
    if torch.version.hip is not None:
        return _radeon_rows(A, B, quant_state, bias)
    if (
        not A.is_cuda
        or A.dtype not in (torch.float16, torch.bfloat16)
        or B.device != A.device
        or getattr(quant_state, "dtype", None) is not A.dtype
        or getattr(quant_state, "quant_type", None) != "nf4"
        or len(quant_state.shape) != 2
    ):
        return None
    N, K = (int(x) for x in quant_state.shape)
    rows = A.numel() // K if A.shape[-1] == K else 0
    if not 1 <= rows <= 16 or K % quant_state.blocksize:
        return None
    U = _unsloth_kernels()
    if U is None or not U._SHIM_ROWS or not U._USE_NF4_KERNELS:
        return None
    # The kernels read the packed rows in memory order, as the dense path's reshape would.
    if B.numel() * 2 != N * K or not (B.is_contiguous() or B.t().is_contiguous()):
        return None
    if rows == 1:
        compiling = torch.compiler.is_compiling()
        if (
            not (compiling or U._TRITON_GEMV_EAGER)
            or U._shim_autocast_mismatch(A)
            or (not compiling and U._shim_rows_declined(A, B))
        ):
            return None
        result = U.fast_gemv(A.reshape(1, 1, K), B, quant_state)
        if bias is not None:
            result = result + bias.to(result.dtype)
    else:
        result = U._shim_rows_linear(
            A.reshape(rows, K), B, quant_state, None if bias is None else bias.to(A.dtype)
        )
        if result is None:
            return None
    return result.reshape(*A.shape[:-1], N)


def matmul_4bit(
    A: torch.Tensor,
    B: torch.Tensor,
    quant_state,
    out: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
):
    if quant_state is None:
        raise ValueError("quant_state is required")
    if A.numel() == 0:
        # Empty batch: stay connected to autograd (bitsandbytes returns an empty result too).
        N, K = quant_state.shape
        return F_nn.linear(A, A.new_zeros(N, K), bias)
    if A.requires_grad or (bias is not None and bias.requires_grad):
        if torch.is_grad_enabled():
            if (
                _TRACES_4BIT
                and out is None
                and torch.compiler.is_compiling()
                and not _one_step(A, quant_state)
                and _decode_twice(A)
            ):
                return _traced_linear(
                    A,
                    lambda B: F._dequantize_4bit_impl(B.reshape(-1, 1), quant_state).to(A.dtype),
                    B,
                    bias,
                )
            return MatMul4Bit.apply(A, B, out, bias, quant_state)
    result = _decode_rows(A, B, quant_state, bias)
    if result is not None:
        if out is not None:
            out.copy_(result)
            return out
        return result
    W = _dense_weight(B, quant_state, A.dtype)
    result = F_nn.linear(A, W, bias)
    if out is not None:
        out.copy_(result)
        return out
    return result


class MatmulLtState:
    """What PEFT, accelerate and transformers read off a Linear8bitLt: the int8 codes (CB) and row absmax (SCB)."""

    CB = None
    SCB = None
    SB = None
    SBt = None
    CBt = None
    subB = None
    idx = None
    CxB = None
    CxBt = None
    formatB = None
    force_no_igemmlt = False
    has_accumulated_gradients = False
    has_fp16_weights = True
    is_training = True
    memory_efficient_backward = False
    outlier_pool = None
    threshold = 0.0
    use_pool = False

    def reset_grads(self):
        self.CB = self.SCB = self.SB = self.SBt = self.CBt = None


def _compute_dtype(A):
    if torch.is_autocast_enabled(A.device.type):
        return torch.get_autocast_dtype(A.device.type)
    return A.dtype


class MatMul8bitLt(torch.autograd.Function):
    """An LLM.int8 weight times a 16-bit activation. bitsandbytes also rounds the activation to int8 (except above
    the outlier threshold) on CUDA, and multiplies like this when it trains on a CPU or an Intel GPU."""

    @staticmethod
    def forward(
        ctx,
        A,
        B,
        out = None,
        bias = None,
        state = None,
    ):
        if state.has_fp16_weights or state.CB is None or state.SCB is None:
            state.CB, state.SCB, _ = F.int8_vectorwise_quant(B.detach().to(torch.float16))
        ctx.CB, ctx.SCB = state.CB, state.SCB
        ctx.dtype_A, ctx.dtype_B = A.dtype, B.dtype
        ctx.dtype_bias = None if bias is None else bias.dtype
        if ctx.needs_input_grad[1]:
            ctx.save_for_backward(A)
        dtype = ctx.dtype = _compute_dtype(A)
        W = F.int8_dequant_as(ctx.CB, ctx.SCB, dtype)
        output = F_nn.linear(A.to(dtype), W, None if bias is None else bias.to(dtype)).to(A.dtype)
        if out is not None:
            out.copy_(output)
            output = out
        return output

    @staticmethod
    def backward(ctx, grad_output):
        req_A, req_B, _, req_bias, _ = ctx.needs_input_grad
        grad_A = grad_B = grad_bias = None
        rows = grad_output.reshape(-1, grad_output.shape[-1])
        if req_bias:
            grad_bias = rows.sum(0, dtype = ctx.dtype_bias)
        if req_B:
            (A,) = ctx.saved_tensors
            grad_B = (rows.t() @ A.reshape(-1, A.shape[-1]).to(rows.dtype)).to(ctx.dtype_B)
        if req_A:
            W = F.int8_dequant_as(ctx.CB, ctx.SCB, ctx.dtype)
            grad_A = torch.matmul(grad_output.to(ctx.dtype), W).to(ctx.dtype_A)
        return grad_A, grad_B, None, grad_bias, None


def matmul(
    A,
    B,
    out = None,
    state = None,
    threshold = 0.0,
    bias = None,
):
    """bitsandbytes.matmul; `threshold` has nothing to do here, activations stay in 16 bit."""
    state = state or MatmulLtState()
    if A.numel() == 0:
        N, K = B.shape
        return F_nn.linear(A, A.new_zeros(N, K), bias)
    if (
        out is None
        and torch.compiler.is_compiling()
        and torch.is_grad_enabled()
        and not B.requires_grad
        and not state.has_fp16_weights
        and state.CB is not None
        and state.SCB is not None
    ):
        dtype = _compute_dtype(A)
        CB, SCB = state.CB, state.SCB
        return _traced_linear(
            A.to(dtype),
            lambda CB: F.int8_dequant_as(CB, SCB, dtype),
            CB,
            None if bias is None else bias.to(dtype),
        ).to(A.dtype)
    return MatMul8bitLt.apply(A, B, out, bias, state)
