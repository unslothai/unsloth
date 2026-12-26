# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""One-token steps of packed GGUF layers in one launch per layer on NVIDIA, for models without a fast inference forward of
their own (FastModel: Gemma 3 and 4, Qwen4, vision models), in the steps generate() records as CUDA graphs, compiled
blocks too: base layers through unsloth_zoo's gguf_linear, PEFT's LoRA layers through an operator of their own. The hooks
exist only while such a step runs (recorded_step), so everything else calls the functions it always called.
UNSLOTH_GGUF_LORA_ROWS_CUDA=0 turns it off."""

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
_KEPT = {}  # (address, type, N, K) of a packed weight -> its launches without a LoRA: addresses and numbers only
_LAYERS = (
    weakref.WeakValueDictionary()
)  # same keys -> launches with a LoRA: they hold card memory, so the layer owns them
_HOOKED = [
    False
]  # read by _with_lora: compiled code of a recorded step then serves recorded steps only
_ROWS = "_unsloth_gguf_one_launch_rows"  # on a LoRA layer: {adapter: most rows}
_ADAPTERS = {}  # address of a LoRA A -> weak references to it and its B: the A Parameter holds both 16-bit copies


def _nothing():
    return None


def in_recorded_step():
    """Inside a one-token step that generate() replays as a CUDA graph, in this thread."""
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
    return G._most_rows(index) if G._pays(2, N, columns, ggml_type, False) else 0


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
    """The 16-bit copies the layer keeps, which a decode graph refreshes in place before it is replayed."""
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
) -> torch.Tensor:
    with torch.no_grad(), torch.autocast(x.device.type, enabled = False):
        rows = x.reshape(-1, 1, x.shape[-1])
        A, B = _casts(A, B, x.dtype)
        if bias is not None:
            bias = bias.to(x.dtype)
        y = None
        if x.is_cuda:
            kept = _launches(packed, ggml_type, N, x.shape[-1])
            y = G.packed_lora_linear(rows, packed, ggml_type, N, A, B, scale, bias, None, kept)
        if y is None:
            from unsloth_zoo.gguf_kernels import gguf_linear
            y = gguf_linear(rows, packed, ggml_type, (N, x.shape[-1]), bias)
            y = y + torch.nn.functional.linear(torch.nn.functional.linear(rows, A), B) * scale
        else:
            GGUF_GENERIC_DECODE_STATS["lora"] += 1
    return y.reshape(*x.shape[:-1], N)


@_lora_op.register_fake
def _lora_fake(x, packed, ggml_type, N, A, B, scale, bias):
    return x.new_empty((*x.shape[:-1], N))


def _lora_rows(index, ggml_type, N, columns, rank):
    """Most rows for which a layer with a LoRA of this rank takes the kernel on card `index`."""
    if not 0 < rank <= NF4.MAX_RANK or ggml_type not in G.TYPES:
        return 0
    if columns % max(64, G.TYPES[ggml_type][0]) or not G._pays(2, N, columns, ggml_type, True):
        return 0
    return G._most_rows(index)


def _with_lora(layer, x):
    """One token per row through PEFT's LoRA layer around a packed GGUF weight, or None: PEFT's forward runs."""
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
    # Written by prepare(). Not worked out here: a block compiled for every size does not know a layer's sizes, and asking
    # for them would split it in front of this layer. The part before the split has no check for a recorded step, so later
    # plain steps would run it too.
    rows = layer.__dict__.get(_ROWS, {}).get(adapter, 0)
    if not rows:
        return None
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
        or base.input_permutation is not None
        or "_unsloth_gguf_packed_home" in base.__dict__
        or packed is None
        or packed.dim() != 2
        or packed.device != x.device
    ):
        return None
    N, columns = base.out_features, base.in_features
    ggml_type, scale = base.ggml_type, layer.scaling[adapter]
    if type(scale) not in (int, float) or scale == 0:
        return None
    if x.shape[0] > rows:
        return None
    return _lora_op(x, packed, ggml_type, N, lora_A.weight, lora_B.weight, float(scale), base.bias)


def _own_launches(base):
    key = (base.weight_packed.data_ptr(), base.ggml_type, base.out_features, base.in_features)
    _LAYERS[key] = base.__dict__.setdefault("_unsloth_lora_rows", NF4._Kept())


def keep_lora_casts(model):
    """Lets the operator find each layer's own 16-bit copies of its adapters from their addresses, and notes on each layer
    for how many rows it takes the kernel. False without a packed GGUF layer."""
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
_STEPS = [0]  # recorded steps that run now, every thread together
_TODAY = [None]  # PEFT's forward (as unsloth_zoo last left it) while a step runs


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
    # Dynamo does not guard on a class's forward: every packed layer reads this flag, so a compiled block has one
    # version for recorded steps and one for all others.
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
    """Around a one-token step that generate() records or replays: packed GGUF layers ask the one launch kernel first."""
    if not model.__dict__.get("_unsloth_gguf_one_launch", False):
        return contextlib.nullcontext()
    return _hooked_step()


def prepare(model):
    """Before a generate() call that records its steps. Marks a model that has packed GGUF layers."""
    model.__dict__["_unsloth_gguf_one_launch"] = _available() and keep_lora_casts(model)
