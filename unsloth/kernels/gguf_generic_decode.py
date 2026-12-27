# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""One-token steps of packed GGUF layers in one launch per layer on NVIDIA, for models without a
fast inference forward of their own, in steps generate() records as CUDA graphs. Hooks exist
only while such a step runs (recorded_step). UNSLOTH_GGUF_LORA_ROWS_CUDA=0 turns it off.
"""

import contextlib
import functools
import threading
import weakref
from typing import Optional

import torch

from . import gguf_lora_rows_cuda as G
from . import nf4_lora_rows_cuda as NF4
from . import utils as K

__all__ = ["recorded_step", "keep_lora_casts", "GGUF_GENERIC_DECODE_STATS"]

GGUF_GENERIC_DECODE_STATS = {"base": 0, "lora": 0}
_DTYPES = (torch.float16, torch.bfloat16)
_KEPT = {}  # (address, type, N, K) of a packed weight -> launches without a LoRA
_LAYERS = (
    weakref.WeakValueDictionary()
)  # same keys, with a LoRA: hold card memory, so the layer owns them
_HOOKED = [False]
_ROWS = "_unsloth_gguf_one_launch_rows"  # on a LoRA layer: {adapter: ((fewest, most) rows, ...)}
_ADAPTERS = {}  # address of a LoRA A -> weakrefs to A and B; A holds both 16-bit copies


def _nothing():
    return None


def in_recorded_step():
    """In this thread, inside a step generate() replays as a CUDA graph."""
    try:
        from unsloth_zoo.decode_graph_state import in_graph_decode_step
    except ImportError:
        return False
    return in_graph_decode_step()


def _launches(packed, ggml_type, N, columns):
    key = (packed.data_ptr(), ggml_type, N, columns)
    kept = _LAYERS.get(key)
    return _KEPT.setdefault(key, NF4._Kept()) if kept is None else kept


def _base_rows(index, ggml_type, N, columns):
    if ggml_type not in G.TYPES or columns % max(64, G.TYPES[ggml_type][0]):
        return 0
    if not in_recorded_step():
        return 0
    ranges = G.rows_that_pay(N, columns, ggml_type, False, index)
    return ranges[-1][1] if ranges else 0


def _base(x, packed, ggml_type, N, bias):
    if bias is not None and bias.shape != (N,):
        return None
    kept = _launches(packed, ggml_type, N, x.shape[1])
    y = G.packed_lora_linear(
        x.unsqueeze(1), packed, ggml_type, N, None, None, 0.0, bias, None, kept
    )
    if y is not None:
        GGUF_GENERIC_DECODE_STATS["base"] += 1
    return y


def _casts(A, B, dtype):
    """The layer's 16-bit copies, refreshed in place before a decode graph replays."""
    own, other = (ref() for ref in _ADAPTERS.get(A.data_ptr(), (_nothing, _nothing)))
    if (
        own is not None
        and other is not None
        and own.data_ptr() == A.data_ptr()
        and other.data_ptr() == B.data_ptr()
        and own.shape == A.shape
    ):
        return K._fast_lora_weights(own, other, dtype)
    return A.to(dtype), B.to(dtype)


def _reordered(A, permutation, kept):
    """A in the order of the weight's blocks, copied on every step: a replayed graph sees a trained adapter."""
    key = ("A", A.shape, A.dtype)
    found = kept.get(key)
    if found is None or found.device != A.device:
        with torch.inference_mode(False):
            found = kept[key] = torch.empty(A.shape, dtype = A.dtype, device = A.device)
    return torch.index_select(A, 1, permutation, out = found)


@torch.library.custom_op("unsloth::gguf_lora_step", mutates_args = ())
def _lora_op(
    x: torch.Tensor,
    packed: torch.Tensor,
    ggml_type: int,
    N: int,
    A: torch.Tensor,
    B: torch.Tensor,
    scale: float,
    bias: Optional[torch.Tensor],
    permutation: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    with torch.no_grad(), torch.autocast(x.device.type, enabled = False):
        rows = x.reshape(-1, 1, x.shape[-1])
        A, B = _casts(A, B, x.dtype)
        kept = _launches(packed, ggml_type, N, x.shape[-1])
        if permutation is not None:
            rows, A = rows.index_select(-1, permutation), _reordered(A, permutation, kept)
        if bias is not None:
            bias = bias.to(x.dtype)
        y = None
        if x.is_cuda:
            y = G.packed_lora_linear(rows, packed, ggml_type, N, A, B, scale, bias, None, kept)
        if y is None:
            from unsloth_zoo.gguf_kernels import gguf_linear
            y = gguf_linear(rows, packed, ggml_type, (N, x.shape[-1]), bias)
            y = y + torch.nn.functional.linear(torch.nn.functional.linear(rows, A), B) * scale
        else:
            GGUF_GENERIC_DECODE_STATS["lora"] += 1
    return y.reshape(*x.shape[:-1], N)


@_lora_op.register_fake
def _lora_fake(
    x,
    packed,
    ggml_type,
    N,
    A,
    B,
    scale,
    bias,
    permutation = None,
):
    return x.new_empty((*x.shape[:-1], N))


def _lora_rows(index, ggml_type, N, columns, rank):
    """((fewest, most), ...) rows for which the LoRA layer takes the kernel."""
    if not 0 < rank <= NF4.MAX_RANK or ggml_type not in G.TYPES:
        return ()
    if columns % max(64, G.TYPES[ggml_type][0]):
        return ()
    return G.rows_that_pay(N, columns, ggml_type, True, index)


def _lora_first(base, x, A, B, scale):
    """What the kernel does not take (int8 codes, many rows): the base adds itself onto the LoRA, rounded once."""
    if x.dtype is not torch.bfloat16 or not (K.LORA_FUSED_PASSES and K._DECODE_LORA_FIRST):
        return None
    rows = x.reshape(-1, x.shape[-1])
    add = base._unsloth_lora_add(rows)
    if add is None:
        return None
    if torch.compiler.is_compiling():
        A, B = A.to(x.dtype), B.to(x.dtype)
    else:
        A, B = K._fast_lora_weights(A, B, x.dtype)
    delta = (rows @ A.t()) @ B.t() * scale
    if base.bias is not None:
        delta = delta + base.bias.to(x.dtype)
    return add(delta).view(*x.shape[:-1], -1)


def _with_lora(layer, x):
    """One token per row through PEFT's LoRA layer, or None: PEFT's forward runs."""
    base = layer.base_layer
    if (
        not _HOOKED[0]
        or not getattr(type(base), "_unsloth_gguf_packed_linear", False)
        or x.dim() != 3
        or x.shape[1] != 1
        or not x.is_cuda
        or x.dtype not in _DTYPES
        or torch.is_grad_enabled()
        or not (torch.compiler.is_compiling() or in_recorded_step())  # another thread's plain step
        or layer.disable_adapters
        or layer.merged
    ):
        return None
    adapters = layer.active_adapters
    if len(adapters) != 1 or adapters[0] not in layer.lora_A or adapters[0] in layer.lora_variant:
        return None
    adapter = adapters[0]
    lora_A, lora_B, dropout = (
        layer.lora_A[adapter],
        layer.lora_B[adapter],
        layer.lora_dropout[adapter],
    )
    packed = base._parameters.get("weight_packed")
    if (
        lora_A.bias is not None
        or lora_B.bias is not None
        or (dropout.training and type(dropout) is not torch.nn.Identity)
        or base.compute_dtype is not x.dtype
    ):
        return None
    scale = layer.scaling[adapter]
    if type(scale) not in (int, float) or scale == 0:
        return None
    # From prepare(): asking for layer sizes here would split a compiled block, and plain steps would run its first part too.
    ranges = layer.__dict__.get(_ROWS, {}).get(adapter, ())
    if (
        "_unsloth_gguf_packed_home" in base.__dict__
        or packed is None
        or packed.dim() != 2
        or packed.device != x.device
        or not any(fewest <= x.shape[0] <= most for fewest, most in ranges)
    ):
        return _lora_first(base, x, lora_A.weight, lora_B.weight, scale)
    N, ggml_type = base.out_features, base.ggml_type
    return _lora_op(
        x,
        packed,
        ggml_type,
        N,
        lora_A.weight,
        lora_B.weight,
        float(scale),
        base.bias,
        base.input_permutation,
    )


def _own_launches(base):
    key = (base.weight_packed.data_ptr(), base.ggml_type, base.out_features, base.in_features)
    _LAYERS[key] = base.__dict__.setdefault("_unsloth_lora_rows", NF4._Kept())


def keep_lora_casts(model):
    """Lets the operator find each layer's 16-bit adapter copies by address; notes its row limit. False without a packed GGUF layer."""
    packed = False
    for module in model.modules():
        packed = packed or getattr(type(module), "_unsloth_gguf_packed_linear", False)
        base = module._modules.get("base_layer")
        if base is None or not getattr(type(base), "_unsloth_gguf_packed_linear", False):
            continue
        lora_A, lora_B = module._modules.get("lora_A"), module._modules.get("lora_B")
        rows = {}
        for name, part in lora_A.items() if lora_A is not None else ():
            A = getattr(part, "weight", None)
            B = getattr(lora_B[name], "weight", None) if name in lora_B else None
            if (
                isinstance(A, torch.nn.Parameter)
                and isinstance(B, torch.nn.Parameter)
                and A.is_cuda
            ):
                _ADAPTERS[A.data_ptr()] = (weakref.ref(A), weakref.ref(B))
                _own_launches(base)
                rows[name] = _lora_rows(
                    A.device.index, base.ggml_type, base.out_features, base.in_features, A.shape[0]
                )
        if module.__dict__.get(_ROWS) != rows:
            module.__dict__[_ROWS] = rows
    return packed


_LOCK = threading.Lock()
_STEPS = [0]  # recorded steps running now, all threads
_TODAY = [None]  # PEFT's forward, as unsloth_zoo last left it


@functools.lru_cache(maxsize = 4)
def _hook(forward):
    @functools.wraps(forward)
    def one_launch_or_peft(self, x, *args, **kwargs):
        if not args and not kwargs:
            out = _with_lora(self, x)
            if out is not None:
                return out
        return forward(self, x, *args, **kwargs)

    return one_launch_or_peft


def _install():
    from peft.tuners.lora.layer import Linear
    from unsloth_zoo.gguf_kernels import ops

    from ..models import gguf_packed

    _TODAY[0] = Linear.forward
    Linear.forward = _hook(Linear.forward)
    if hasattr(ops, "ONE_LAUNCH"):  # an older unsloth_zoo has no hook
        ops.ONE_LAUNCH[0] = (_base_rows, _base)
    # Dynamo does not guard on a class's forward: this flag gives recorded steps their own compiled version.
    gguf_packed.IN_RECORDED_STEP[0] = _HOOKED[0] = True


def _remove():
    from peft.tuners.lora.layer import Linear
    from unsloth_zoo.gguf_kernels import ops

    from ..models import gguf_packed

    gguf_packed.IN_RECORDED_STEP[0] = _HOOKED[0] = False
    if hasattr(ops, "ONE_LAUNCH"):
        ops.ONE_LAUNCH[0] = None
    Linear.forward, _TODAY[0] = _TODAY[0], None


@functools.lru_cache(maxsize = None)
def _available():
    if not torch.version.cuda or K._is_rocm_torch(torch) or G._ENV == "0":
        return False
    try:
        import peft.tuners.lora.layer  # noqa: F401
        import unsloth_zoo.gguf_kernels.ops  # noqa: F401
    except ImportError:
        return False
    return True


@contextlib.contextmanager
def _hooked_step():
    with _LOCK:
        if _STEPS[0] == 0:
            _install()
        _STEPS[0] += 1
    try:
        yield
    finally:
        with _LOCK:
            _STEPS[0] -= 1
            if _STEPS[0] == 0:
                _remove()


def recorded_step(model):
    """Around a one-token step that generate() records or replays."""
    if not model.__dict__.get("_unsloth_gguf_one_launch", False):
        return contextlib.nullcontext()
    return _hooked_step()


def prepare(model):
    """Before a generate() call that records its steps."""
    model.__dict__["_unsloth_gguf_one_launch"] = _available() and keep_lora_casts(model)
