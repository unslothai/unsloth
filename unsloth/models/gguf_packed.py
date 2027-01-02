# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Keeps a GGUF checkpoint's quantized Linears and MoE expert stacks in their blocks for LoRA training."""

import contextlib
import contextvars
import functools
import inspect
import math
import os
import re
import shutil
import sys
import threading
import types
import warnings
import weakref

import torch
from torch import nn

from .._gguf_load import (
    _drop_tokens_outside_the_gguf,
    ADAPTER_GGUF_RECORD,
    adapter_base,
    gguf_only_base_hint,
    recorded_gguf_retry_kwargs,
)
from ..kernels import dequant_cache as _dequant_cache
from ._transformers_minimum import raise_if_transformers_too_old_in_chain
from ..kernels import gguf_reference as _ref
from .packed_weight_metadata import weight_metadata
from .._module_walk import walk_modules
from ..out_of_memory import out_of_memory_errors

__all__ = [
    "GGUF_PACKED_KWARG",
    "UnslothGGUFLinear",
    "GgufPackedState",
    "gguf_ops",
    "gguf_packed_requested",
    "gguf_packed_supported",
    "gguf_packed_quantization_config",
    "check_gguf_packed_request",
    "gguf_packed_load",
    "gguf_packed_no_disk_spill",
    "gguf_packed_offload_disk",
    "gguf_packed_disk_reason",
    "gguf_offload_placement_message",
    "gguf_dense_load_goes_packed",
    "gguf_packed_offload_default",
    "gguf_input_embedding_on_host",
    "convert_gguf_packed_model",
    "is_gguf_packed_model",
    "stamp_lora_gguf_base",
    "lora_gguf_base_note",
    "fuse_hf_lora_gguf_halves",
    "fused_lora_gguf_sibling",
    "densify_gguf_packed_model",
]

GGUF_PACKED_KWARG = "gguf_packed"
# The release whose GGUF quantizer can keep blocks packed for every architecture it maps, MoE included.
GGUF_PACKED_MIN_TRANSFORMERS = "5.18.0"
_REQUIRED_ZOO_OPS = ("dequantize_gguf", "gguf_linear", "gguf_linear_backward_input")


def _reference_linear(
    x,
    packed,
    ggml_type,
    shape,
    bias = None,
):
    weight = _ref.dequantize_gguf(packed, ggml_type, shape, x.dtype, fast_cpu = True)
    return torch.nn.functional.linear(x, weight, None if bias is None else bias.to(x.dtype))


def _reference_linear_backward_input(grad_output, packed, ggml_type, shape):
    return torch.matmul(
        grad_output,
        _ref.dequantize_gguf(packed, ggml_type, shape, grad_output.dtype, fast_cpu = True),
    )


_OPS = []
_EAGER_OPS = []


def gguf_eager_ops():
    if not _EAGER_OPS:
        _EAGER_OPS.append(_resolve_ops(eager = True))
    return _EAGER_OPS[0]


def gguf_ops():
    """UNSLOTH_GGUF_KERNELS: auto (zoo if it traces its decode, else reference), zoo or reference; resolved once."""
    if not _OPS:
        _OPS.append(_resolve_ops())
    return _OPS[0]


def _resolve_ops(eager = False):
    reference = types.SimpleNamespace(
        name = "reference",
        dequantize = _ref.dequantize_gguf,
        linear = _reference_linear,
        linear_backward_input = _reference_linear_backward_input,
        # None: expert stacks take the zoo's chunked dequantize + grouped GEMM.
        grouped_mm = None,
        supports = _ref.is_supported,
    )
    choice = os.environ.get("UNSLOTH_GGUF_KERNELS", "auto").strip().lower()
    if choice not in ("auto", "zoo", ""):
        return reference
    try:
        import unsloth_zoo.gguf_kernels as zoo_kernels
    except Exception:
        return reference
    if not all(callable(getattr(zoo_kernels, name, None)) for name in _REQUIRED_ZOO_OPS):
        return reference
    if (
        choice != "zoo"
        and not eager
        and not getattr(zoo_kernels, "COMPILE_TRACED_DEQUANTIZE", False)
    ):
        # An older zoo runs every decode as a Python custom op: slower than the reference in training.
        return reference
    zoo_types = getattr(zoo_kernels, "SUPPORTED_TYPES", None)
    zoo_types = None if zoo_types is None else frozenset(int(t) for t in zoo_types)
    traced = bool(getattr(zoo_kernels, "COMPILE_TRACED_DEQUANTIZE", False))

    forced = choice == "zoo"

    def _zoo_has(ggml_type, packed):
        # Off CUDA the zoo decode is an opaque custom op that torch.compile cannot fuse, so auto uses the reference.
        return (forced or packed.is_cuda) and (zoo_types is None or int(ggml_type) in zoo_types)

    def _zoo_decodes(ggml_type, packed):
        if eager and not forced and _ON_ROCM and packed.is_cuda:
            return _zoo_unpacks_well(packed.device, ggml_type) and _zoo_has(ggml_type, packed)
        return _zoo_has(ggml_type, packed)

    def dequantize(
        packed,
        ggml_type,
        shape,
        dtype = torch.float32,
    ):
        if _zoo_decodes(ggml_type, packed):
            return zoo_kernels.dequantize_gguf(packed, ggml_type, tuple(shape), dtype)
        return _ref.dequantize_gguf(packed, ggml_type, shape, dtype)

    def linear(
        x,
        packed,
        ggml_type,
        shape,
        bias = None,
    ):
        if _zoo_decodes(ggml_type, packed):
            # The zoo's dequantize + F.linear path rejects a bias whose dtype differs from x.
            if bias is not None and bias.dtype != x.dtype:
                bias = bias.to(x.dtype)
            return zoo_kernels.gguf_linear(x, packed, ggml_type, tuple(shape), bias)
        return _reference_linear(x, packed, ggml_type, shape, bias)

    def linear_backward_input(grad_output, packed, ggml_type, shape):
        if _zoo_decodes(ggml_type, packed):
            return zoo_kernels.gguf_linear_backward_input(
                grad_output, packed, ggml_type, tuple(shape)
            )
        return _reference_linear_backward_input(grad_output, packed, ggml_type, shape)

    zoo_grouped = getattr(zoo_kernels, "gguf_grouped_mm", None)

    def grouped_mm(x, packed, ggml_type, shape, counts, transpose_b):
        # Rows sorted by expert, counts[e] each; transpose_b: x @ W[e]^T (forward), else x @ W[e] (dX).
        if zoo_grouped is None or not _zoo_has(ggml_type, packed):
            return None
        return zoo_grouped(
            x,
            packed,
            ggml_type,
            tuple(shape),
            counts.to(torch.int32),
            transpose_b = bool(transpose_b),
        )

    return types.SimpleNamespace(
        name = "unsloth_zoo.gguf_kernels",
        fused_bias_per_value = getattr(
            getattr(zoo_kernels, "ops", None), "FUSED_BIAS_PER_VALUE", False
        ),
        dequantize = dequantize,
        linear = linear,
        linear_backward_input = linear_backward_input,
        grouped_mm = grouped_mm,
        supports = lambda t: zoo_types is None or int(t) in zoo_types or _ref.is_supported(t),
        # Compiled, `linear` never puts the decoded weight in the graph, so autograd cannot save it.
        fused_linear = lambda t, packed: traced and _zoo_has(t, packed),
    )


def _compute_dtype(x):
    device_type = x.device.type
    try:
        if torch.is_autocast_enabled(device_type):
            return torch.get_autocast_dtype(device_type)
    except Exception:
        pass
    return x.dtype


def _is_transposed(W):
    # W is weight_packed (out, row_bytes) or its .t() view; only the view has a unit leading stride.
    return W.dim() == 2 and W.stride(0) == 1 and W.stride(1) != 1


def _effective_weight(
    packed,
    ggml_type,
    shape,
    dtype,
    inverse,
    ops = None,
):
    weight = (ops or gguf_ops()).dequantize(packed, ggml_type, shape, dtype)
    return weight if inverse is None else weight.index_select(1, inverse)


def _packed_matmul(
    x,
    packed,
    ggml_type,
    shape,
    inverse,
    bias,
    transposed,
    ops = None,
):
    ops = ops or gguf_ops()
    if inverse is None:
        if not torch.compiler.is_compiling():
            window = _dequant_cache._WINDOW_GGUF
            if (
                window is not None
                and x.dtype == _compute_dtype(x)
                and (bias is None or x.dim() == 2)
            ):
                weight = window.weight(x, packed, ggml_type, shape, ops)
                if weight is not None:
                    if transposed:
                        return x @ weight
                    return torch.nn.functional.linear(
                        x, weight, None if bias is None else bias.to(x.dtype)
                    )
        if transposed:
            return ops.linear_backward_input(x, packed, ggml_type, shape)
        return ops.linear(x, packed, ggml_type, shape, bias)
    weight = _effective_weight(packed, ggml_type, shape, x.dtype, inverse, ops)
    if transposed:
        return torch.matmul(x, weight)
    return torch.nn.functional.linear(x, weight, None if bias is None else bias.to(x.dtype))


# True during a one-token step that generate() records as a CUDA graph (kernels/gguf_generic_decode.py).
IN_RECORDED_STEP = [False]


_ON_ROCM = getattr(torch.version, "hip", None) is not None

# Radeon chips where prompts and evaluation of GGUF models were timed.
_TIMED_RADEON = ("gfx1151", "gfx1200", "gfx1201")
# Without Triton: chips and formats (Q8_0, Q4_K, Q6_K) that unpack faster in pieces. Q5_K lost 1 to 2%.
_FASTER_IN_PIECES = {"gfx1151": (8, 12, 14)}


@functools.cache
def _zoo_unpacks_with_triton(device):
    """Without Triton an older zoo unpacks with PyTorch operations of its own: same bits as _ref, but slower."""
    if os.environ.get("UNSLOTH_GGUF_TRITON", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    try:
        from unsloth_zoo.gguf_kernels import gguf_kernels_available
    except ImportError:
        return False
    return bool(gguf_kernels_available(device))


@functools.cache
def _zoo_unpacks_in_pieces():
    """A newer zoo unpacks with _ref in pieces when Triton cannot run: the peak is lower."""
    try:
        from unsloth_zoo.gguf_kernels import ops
    except ImportError:
        return False
    return hasattr(ops, "_unpack_in_pieces")


def _radeon_chip(device):
    if not _ON_ROCM or device.type != "cuda":
        return ""
    arch = str(getattr(torch.cuda.get_device_properties(device), "gcnArchName", "") or "")
    return arch.split(":")[0].strip().lower()


@functools.cache
def _faster_in_pieces(device, ggml_type):
    return ggml_type in _FASTER_IN_PIECES.get(_radeon_chip(device), ()) and _zoo_unpacks_in_pieces()


def _zoo_unpacks_well(device, ggml_type):
    return _zoo_unpacks_with_triton(device) or _faster_in_pieces(device, int(ggml_type))


@functools.cache
def _timed_radeon(device):
    return _radeon_chip(device) in _TIMED_RADEON


@functools.cache
def _nvidia_kernels_launch(device):
    return not _ON_ROCM and device.type == "cuda" and _zoo_unpacks_with_triton(device)


def _inference_ops(device, ggml_type):
    """Before torch 2.14 the kernels cannot be traced, and gguf_ops() is the slower reference: eager code need not follow it."""
    ops = gguf_ops()
    if ops.name == "reference" and (
        _nvidia_kernels_launch(device)
        or (_timed_radeon(device) and _zoo_unpacks_well(device, ggml_type))
    ):
        return gguf_eager_ops()
    return ops


@functools.cache
def _eval_joins_lora(device):
    """Whether outside training the LoRA joins the base product before it is rounded."""
    switch = os.environ.get("UNSLOTH_GGUF_EVAL_LORA_FIRST", "1").strip().lower()
    return switch not in ("0", "false", "no", "off") and _timed_radeon(device)


def _token_in_one_launch(module, x, bias):
    """One token per row without LoRA on a Radeon, read from the packed blocks. None: the caller's own path."""
    if not _ON_ROCM:
        return None
    if (
        x.dim() != 3
        or x.shape[1] != 1
        or x.shape[0] > 128
        or module.training
        or x.device.type != "cuda"
    ):
        return None
    if torch.is_grad_enabled() or _compiling():
        return None
    from ..kernels import utils as kernels

    if kernels._gguf_lora_linear is None:
        return None
    state = module.mxfp4_quant_state()
    if not getattr(type(state), "_unsloth_gguf_blocks", False):
        return None
    if bias is not None and bias.dtype != x.dtype:
        bias = bias.to(x.dtype)
    return kernels._gguf_lora_linear(x, state, None, None, 1.0, bias)


def _gguf_route(packed):
    return _dequant_cache.gguf_route(packed, gguf_ops().name == "reference")


def _keeps_output(module, packed):
    # in_features, not module.shape: that reads the ggml type, a Dynamo guard that splits shared graphs.
    return module.training and packed.is_cuda and _dequant_cache.keeps_linear(module.in_features)


def _cached_matmul(
    x,
    packed,
    ggml_type,
    shape,
    inverse,
    bias,
    transposed,
    keeps = False,
):
    if not keeps and not _gguf_route(packed):
        return _packed_matmul(x, packed, ggml_type, shape, inverse, bias, transposed)
    compiling = torch.compiler.is_compiling()
    # Eager inference (generate) skips the cached op.
    if not compiling and torch.is_inference_mode_enabled():
        return _packed_matmul(
            x,
            packed,
            ggml_type,
            shape,
            inverse,
            bias,
            transposed,
            _inference_ops(packed.device, ggml_type),
        )
    if bias is not None and bias.dtype != x.dtype:
        bias = bias.to(x.dtype)
    x2 = x.reshape(-1, x.shape[-1])
    args = (x2, packed, int(ggml_type), [int(n) for n in shape], inverse, bias, bool(transposed))
    if compiling:
        out = torch.ops.unsloth.gguf_cached_mm(*args)
    else:
        out = _dequant_cache._gguf_mm_impl(*args)
    return out.view(*x.shape[:-1], out.shape[-1])


def _cached_weight(packed, ggml_type, shape, dtype, inverse, rows):
    compiling = torch.compiler.is_compiling()
    if not _gguf_route(packed):
        return _effective_weight(packed, ggml_type, shape, dtype, inverse)
    if not compiling and torch.is_inference_mode_enabled():
        return _effective_weight(
            packed, ggml_type, shape, dtype, inverse, _inference_ops(packed.device, ggml_type)
        )
    args = (packed, int(ggml_type), [int(n) for n in shape], dtype, inverse, rows)
    if compiling:
        return torch.ops.unsloth.gguf_cached_dense(*args)
    return _dequant_cache._gguf_dense_impl(*args)


def _rows(x):
    return x.numel() // x.shape[-1] if x.dim() > 1 and x.shape[-1] else x.numel()


# True while a checkpoint recompute runs: its backward follows at once, so dX can reuse the decoded weight.
_IN_CHECKPOINT_RECOMPUTE = [False]
# Counts recomputes in all threads: they can overlap without nesting, so restoring a saved flag is unsafe.
_RECOMPUTE_DEPTH = [0]
_RECOMPUTE_LOCK = threading.Lock()


# UNSLOTH_GGUF_RECOMPUTE_REUSE=0 decodes again for dX, saving one layer's 16-bit weights of memory.
_RECOMPUTE_REUSE = os.environ.get("UNSLOTH_GGUF_RECOMPUTE_REUSE", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)


def _reuse_recompute_weight():
    return _RECOMPUTE_REUSE and _IN_CHECKPOINT_RECOMPUTE[0]


# Decoded-weight bytes recomputes ever kept, per CUDA device; a tensor, as Dynamo recompiles per new int.
_RECOMPUTE_KEPT_BYTES = {}


def _make_kept_byte_counter():
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        index = torch.cuda.current_device()
        if index not in _RECOMPUTE_KEPT_BYTES:
            _RECOMPUTE_KEPT_BYTES[index] = torch.zeros(
                (), dtype = torch.int64, device = torch.device("cuda", index)
            )


def _count_kept_weight(device, nbytes):
    """Skipped in eager code while the dequant cache holds entries: the weight may be one of them."""
    counter = _RECOMPUTE_KEPT_BYTES.get(device.index) if device.type == "cuda" else None
    if counter is not None and (torch.compiler.is_compiling() or not _dequant_cache.cached_count()):
        counter.add_(nbytes)


def recompute_kept_bytes(device):
    if not _RECOMPUTE_KEPT_BYTES:
        return 0
    index = torch.device(device).index
    counter = _RECOMPUTE_KEPT_BYTES.get(torch.cuda.current_device() if index is None else index)
    return 0 if counter is None else int(counter.item())


# CPU: non-reentrant checkpoint backward uses the recompute's saved tensors, so keeping the weight is free.
_IN_TORCH_CHECKPOINT = [False]
_TORCH_CHECKPOINT_DEPTH = [0]
# Dynamo bakes thread-local reads in, so compiled code uses the global flag.
_TORCH_CHECKPOINT_HERE = threading.local()


def _reuse_torch_checkpoint_weight(x):
    # Only for ctx.save_for_backward: a weight kept on the module would live from the forward to dX.
    return (
        _RECOMPUTE_REUSE
        and _IN_TORCH_CHECKPOINT[0]
        and x.device.type == "cpu"
        and (torch.compiler.is_compiling() or getattr(_TORCH_CHECKPOINT_HERE, "depth", 0) > 0)
    )


def _mirror_torch_checkpoint():
    try:
        from torch.utils import checkpoint as torch_checkpoint
        hooks = (torch_checkpoint._checkpoint_hook, torch_checkpoint._recomputation_hook)
    except Exception:
        return False
    for cls in hooks:
        if cls.__dict__.get("_unsloth_gguf_mirror", False):
            continue

        def __enter__(self, _enter = cls.__enter__):
            with _RECOMPUTE_LOCK:
                _TORCH_CHECKPOINT_DEPTH[0] += 1
                _IN_TORCH_CHECKPOINT[0] = True
            _TORCH_CHECKPOINT_HERE.depth = getattr(_TORCH_CHECKPOINT_HERE, "depth", 0) + 1
            try:
                return _enter(self)
            except BaseException:
                _leave_torch_checkpoint()
                raise

        def __exit__(
            self,
            *exc,
            _exit = cls.__exit__,
        ):
            try:
                return _exit(self, *exc)
            finally:
                _leave_torch_checkpoint()

        cls.__enter__, cls.__exit__ = __enter__, __exit__
        cls._unsloth_gguf_mirror = True
    return True


def _leave_torch_checkpoint():
    _TORCH_CHECKPOINT_HERE.depth = getattr(_TORCH_CHECKPOINT_HERE, "depth", 0) - 1
    with _RECOMPUTE_LOCK:
        _TORCH_CHECKPOINT_DEPTH[0] -= 1
        _IN_TORCH_CHECKPOINT[0] = _TORCH_CHECKPOINT_DEPTH[0] > 0


def _mirror_checkpoint_recompute():
    try:
        from unsloth_zoo import gradient_checkpointing as zoo_gc
    except Exception:
        return False
    original = getattr(zoo_gc, "_gradient_checkpoint_recompute_marker", None)
    if original is None:
        return False
    if getattr(original, "_unsloth_gguf_mirror", False):
        return True

    @contextlib.contextmanager
    def marker(*args, **kwargs):
        _make_kept_byte_counter()
        with _RECOMPUTE_LOCK:
            _RECOMPUTE_DEPTH[0] += 1
            _IN_CHECKPOINT_RECOMPUTE[0] = True
        try:
            with original(*args, **kwargs):
                yield
        finally:
            with _RECOMPUTE_LOCK:
                _RECOMPUTE_DEPTH[0] -= 1
                _IN_CHECKPOINT_RECOMPUTE[0] = _RECOMPUTE_DEPTH[0] > 0

    marker._unsloth_gguf_mirror = True
    marker.__wrapped__ = original
    zoo_gc._gradient_checkpoint_recompute_marker = marker
    return True


# Under torch.compile, a shared-graph Linear passes the ggml type from `_ggml_tag`'s shape to the zoo ops, not as a
# constant. Those ops cost CPU per call (small host-bound models step slower), while every extra mix compiles the block
# again, so "auto" shares above 4 mixes or where per-type graphs would not fit (`choose_shared_graph`); "1" always
# shares, "0" never.
def _shared_graph_mode(raw):
    raw = (raw or "auto").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return "off"
    return "on" if raw in ("1", "true", "yes", "on", "always") else "auto"


_SHARED_GRAPH_MODE = _shared_graph_mode(os.environ.get("UNSLOTH_GGUF_SHARED_GRAPH"))
_SHARED_GRAPH_ENV = _SHARED_GRAPH_MODE != "off"
try:
    _SHARED_GRAPH_MIXES = int(os.environ.get("UNSLOTH_GGUF_SHARED_GRAPH_MIXES", "4"))
except ValueError:
    _SHARED_GRAPH_MIXES = 4
# Per-type graphs per (layer kind, type mix): forward, recompute, grad mode, CUDA graph phase.
_GRAPHS_PER_MIX = 4
SHARED_GRAPH_ACTIVE = [False]
_SHARED_OPS = []


def _shared_graph_ops():
    """Uses the zoo's custom ops even if it can trace its decode: each layer holds a traced decode for backward."""
    if not _SHARED_OPS:
        found = None
        choice = os.environ.get("UNSLOTH_GGUF_KERNELS", "auto").strip().lower()
        if _SHARED_GRAPH_ENV and choice in ("auto", "zoo", ""):
            try:
                import unsloth_zoo.gguf_kernels as zoo_kernels
                if all(callable(getattr(zoo_kernels, name, None)) for name in _REQUIRED_ZOO_OPS):
                    ns = torch.ops.unsloth_zoo
                    zoo_types = getattr(zoo_kernels, "SUPPORTED_TYPES", None)
                    found = types.SimpleNamespace(
                        dequantize = ns.gguf_dequantize.default,
                        linear = ns.gguf_linear.default,
                        linear_backward_input = ns.gguf_linear_backward_input.default,
                        types = None if zoo_types is None else frozenset(int(t) for t in zoo_types),
                    )
            except Exception:
                found = None
        _SHARED_OPS.append(found)
    return _SHARED_OPS[0]


def _compiling():
    try:
        return torch.compiler.is_compiling()
    except Exception:
        return False


def _shared_eligible(module, at_home = False):
    """at_home: blocks in host RAM next to int8 codes count as on their GPU (the shared-graph choice outlives the
    offload; _set_type_tag asks without it, so an offloaded layer runs per-type until its blocks come back)."""
    # The raw ops address rows by row_bytes, not the stride: a strided view keeps the per-type path.
    packed = module._parameters.get("weight_packed")
    if packed is None or packed.dim() != 2 or not packed.is_contiguous():
        return False
    # Must match what _shared_graph_args needs at run time.
    chunk = getattr(packed, _FSDP2_PRELOAD, None)
    rows = packed.shape[0] if chunk is None else chunk["shape"][0]
    on_cuda = packed.is_cuda or (at_home and _packed_home(module).type == "cuda")
    if not on_cuda or rows != module.out_features:
        return False
    routed = _gguf_route(packed) or module._buffers.get("input_permutation") is not None
    if routed and not _dequant_cache.GGUF_OPS_SYMBOLIC:
        return False
    ops = _shared_graph_ops()
    return ops is not None and (ops.types is None or int(module.ggml_type) in ops.types)


def _set_type_tag(module):
    packed = module._parameters.get("weight_packed")
    ggml_type = module.ggml_type
    eligible = _shared_eligible(module)
    module.__dict__["_unsloth_gguf_shared_ok"] = eligible
    shared = eligible and module.__dict__.get(
        "_unsloth_gguf_shared_choice", _SHARED_GRAPH_MODE == "on"
    )
    module.__dict__["_unsloth_gguf_shared"] = shared
    if not shared:
        return
    tag = module._buffers.get("_ggml_tag")
    if tag is None or tag.shape[0] != ggml_type or tag.device != packed.device:
        tag = torch.empty((ggml_type, 0), dtype = torch.uint8, device = packed.device)
        module.register_buffer("_ggml_tag", tag, persistent = False)
    _mark_type_dims(module)
    SHARED_GRAPH_ACTIVE[0] = True


def choose_shared_graph(
    layers,
    budget,
    kind = lambda layer: None,
):
    """In auto mode, shares one graph only above `_SHARED_GRAPH_MIXES` mixes or `budget` per-type graphs."""
    linears = {
        id(layer): [m for m in layer.modules() if isinstance(m, UnslothGGUFLinear)]
        for layer in layers
    }
    experts = {_expert_types(layer) for layer in layers}
    dynamic_experts = len(experts) > 1
    for layer in layers:
        layer.__dict__["_unsloth_gguf_dynamic_experts"] = dynamic_experts
    mixes = {
        (kind(layer), tuple(int(m.ggml_type) for m in linears[id(layer)]))
        for layer in layers
        if linears[id(layer)]
    }
    if _SHARED_GRAPH_MODE == "auto":
        shared = len(mixes) > _SHARED_GRAPH_MIXES or _GRAPHS_PER_MIX * len(mixes) > budget
    else:
        shared = _SHARED_GRAPH_MODE == "on"
    # One eligible Linear is enough for a layer to share; its ineligible Linears keep their per-type path.
    layer_shared = {
        id(layer): shared and any(_shared_eligible(m, at_home = True) for m in linears[id(layer)])
        for layer in layers
    }
    shared = any(layer_shared.values())
    for layer in layers:
        layer.__dict__["_unsloth_gguf_shared_graph"] = layer_shared[id(layer)]
        for module in linears[id(layer)]:
            module.__dict__["_unsloth_gguf_shared_choice"] = layer_shared[id(layer)]
            if "weight_packed" in module._parameters:
                _set_type_tag(module)
    return len(mixes), shared


def _expert_types(layer):
    cls = gguf_expert_param_class()
    if cls is None or not cls.packed_symbolic_ints:
        return ()
    return tuple(
        int(p.ggml_type) for p in layer.parameters() if isinstance(p, cls) and p.data.dim() == 3
    )


def _mark_type_dims(module):
    if not module.__dict__.get("_unsloth_gguf_shared", False):
        return
    packed = module._parameters.get("weight_packed")
    tag = module._buffers.get("_ggml_tag")
    if packed is None or tag is None:
        return
    try:
        torch._dynamo.maybe_mark_dynamic(packed, 1)
        torch._dynamo.maybe_mark_dynamic(tag, 0)
    except Exception:
        pass


def _shared_graph_args(module, inverse = None):
    if not module.__dict__.get("_unsloth_gguf_shared", False):
        return None
    ops = _shared_graph_ops()
    packed = module._parameters.get("weight_packed")
    tag = module._buffers.get("_ggml_tag")
    if ops is None or packed is None or tag is None or not packed.is_cuda:
        return None
    if packed.dim() != 2 or tag.device != packed.device or packed.shape[0] != module.out_features:
        return None
    # Routed (dequant-cache or input-permuted) weights use the SymInt-typed ops; only those take a permutation.
    routed = _gguf_route(packed) or inverse is not None or _keeps_output(module, packed)
    if routed and not _dequant_cache.GGUF_OPS_SYMBOLIC:
        return None
    return ops, packed, tag.shape[0], [module.out_features, module.in_features], inverse, routed


def _shared_matmul(shared, x, bias, transposed):
    # A plain tuple: Dynamo cannot build a SimpleNamespace in a traced forward (a graph break per Linear).
    ops, packed, ggml_type, shape, inverse, routed = shared
    if not routed:
        if transposed:
            return ops.linear_backward_input(x, packed, ggml_type, shape)
        return ops.linear(x, packed, ggml_type, shape, bias)
    x2 = x.reshape(-1, x.shape[-1])
    out = torch.ops.unsloth.gguf_cached_mm(x2, packed, ggml_type, shape, inverse, bias, transposed)
    return out.view(*x.shape[:-1], out.shape[-1])


def _shared_dequantize(shared, dtype):
    ops, packed, ggml_type, shape, inverse, _ = shared
    if inverse is not None:
        return _shared_weight(shared, dtype, 0)
    return ops.dequantize(packed, ggml_type, shape, dtype)


def _shared_weight(shared, dtype, rows):
    ops, packed, ggml_type, shape, inverse, routed = shared
    if not routed:
        return ops.dequantize(packed, ggml_type, shape, dtype)
    return torch.ops.unsloth.gguf_cached_dense(packed, ggml_type, shape, dtype, inverse, rows)


class _GGUFLinearFunction(torch.autograd.Function):
    """Frozen base: dX decodes the blocks again unless `keep_weight` saved the decoded weight for backward."""

    @staticmethod
    def forward(
        ctx,
        x,
        packed,
        bias,
        ggml_type,
        shape,
        inverse,
        keep_weight = False,
        keeps = False,
    ):
        ctx.ggml_type, ctx.shape = ggml_type, shape
        ctx.bias_rows = bias is not None and bias.dim() == 2
        keep_weight = not keeps and (keep_weight or _reuse_torch_checkpoint_weight(x))
        with torch.no_grad():
            if not keep_weight and (keeps or inverse is None or _gguf_route(packed)):
                ctx.save_for_backward(packed, inverse, None)
                return _cached_matmul(x, packed, ggml_type, shape, inverse, bias, False, keeps)
            weight = _cached_weight(packed, ggml_type, shape, x.dtype, inverse, _rows(x))
            ctx.save_for_backward(packed, inverse, weight if keep_weight else None)
            return torch.nn.functional.linear(x, weight, None if bias is None else bias.to(x.dtype))

    @staticmethod
    def backward(ctx, grad_output):
        packed, inverse, weight = ctx.saved_tensors
        grad_x = grad_bias = None
        if ctx.needs_input_grad[0]:
            with torch.no_grad():
                if weight is not None and weight.dtype == grad_output.dtype:
                    grad_x = torch.matmul(grad_output, weight)
                else:
                    grad_x = _cached_matmul(
                        grad_output, packed, ctx.ggml_type, ctx.shape, inverse, None, True
                    )
        if ctx.needs_input_grad[2]:
            grad_bias = grad_output
            if not ctx.bias_rows:
                grad_bias = grad_output.reshape(-1, grad_output.shape[-1]).sum(0)
        return grad_x, None, grad_bias, None, None, None, None, None


class UnslothGGUFLinear(nn.Linear):
    """`weight_packed` is uint8 (out, row_bytes); if input_permutation is set, its argsort reorders decoded columns."""

    # Packed-base protocol of kernels.utils / fast_lora, named for its first user.
    _unsloth_mxfp4_packed_linear = True
    _unsloth_gguf_packed_linear = True
    compute_dtype = torch.bfloat16

    @classmethod
    def from_packed(
        cls,
        packed,
        ggml_type,
        in_features,
        out_features,
        bias = None,
        input_permutation = None,
        compute_dtype = None,
    ):
        module = cls.__new__(cls)
        nn.Module.__init__(module)
        module.in_features = int(in_features)
        module.out_features = int(out_features)
        module.ggml_type = ggml_type
        expected = (module.out_features, _ref.row_bytes(module.ggml_type, module.in_features))
        if packed.dtype != torch.uint8 or tuple(packed.shape) != expected:
            raise ValueError(
                f"Unsloth: GGUF {_ref.GGML_TYPE_NAMES.get(ggml_type, ggml_type)} blocks for a "
                f"{module.out_features} x {module.in_features} Linear must be uint8 {expected}, got "
                f"{packed.dtype} {tuple(packed.shape)}."
            )
        module.weight_packed = nn.Parameter(packed, requires_grad = False)
        if bias is None:
            module.register_parameter("bias", None)
        else:
            module.bias = (
                bias if isinstance(bias, nn.Parameter) else nn.Parameter(bias, requires_grad = False)
            )
        module._set_input_permutation(input_permutation)
        if compute_dtype is not None and compute_dtype.is_floating_point:
            module.compute_dtype = compute_dtype
        gguf_ops()  # resolved before any trace reaches forward
        _set_type_tag(module)
        _mirror_checkpoint_recompute()
        _mirror_torch_checkpoint()
        return module

    def _set_input_permutation(self, permutation):
        self.register_buffer("input_permutation", permutation, persistent = False)
        inverse = None if permutation is None else torch.argsort(permutation)
        self.register_buffer("input_inverse", inverse, persistent = False)
        vars(self)["_unsloth_fixed_buffers"] = {"input_permutation", "input_inverse", "_ggml_tag"}

    # A str: Dynamo specializes it, but turns an int that varies across layers into a SymInt (graph breaks).
    @property
    def ggml_type(self):
        return int(self._ggml_type_key)

    @ggml_type.setter
    def ggml_type(self, value):
        self._ggml_type_key = str(int(value))

    @property
    def shape(self):
        packed = self._parameters["weight_packed"]
        if packed.dim() != 2:
            return (self.out_features, self.in_features)
        block_elems, block_bytes = _ref.GGML_BLOCK[self.ggml_type]
        return (packed.shape[0], packed.shape[1] // block_bytes * block_elems)

    @property
    def ggml_type_name(self):
        return _ref.GGML_TYPE_NAMES.get(self.ggml_type, str(self.ggml_type))

    def _inverse_permutation(self):
        return self.input_inverse

    def dequantize_weight(
        self,
        dtype = None,
        ops = None,
    ):
        return _effective_weight(
            _resident_packed(self),
            self.ggml_type,
            self.shape,
            dtype or self.compute_dtype,
            self._inverse_permutation(),
            ops,
        )

    @property
    def weight(self):
        # A fresh decode per read, never kept: writes are lost (merges densify first).
        packed = self._parameters["weight_packed"]
        home = self.__dict__.get("_unsloth_gguf_packed_home")
        metadata = weight_metadata(packed, self.shape, self.compute_dtype, home)
        if metadata is not None:
            return metadata
        if packed.dim() != 2:
            return torch.empty(self.shape, dtype = self.compute_dtype, device = "meta")
        return self.dequantize_weight()

    def forward(self, x):
        bias = self.bias
        dtype = _compute_dtype(x)
        if x.dtype != dtype:
            x = x.to(dtype)
        # Training only, unless the blocks are offloaded to host RAM: eval and rollouts read the packed blocks.
        if _gguf_int8_wanted(self) and (
            self.training or "_unsloth_gguf_packed_home" in self.__dict__
        ):
            # A LoRA base outside Unsloth's fused kernels (FastModel's PEFT forward, bias = "all", dropout): the
            # same int8 GEMMs, called here.
            y = self._int8_forward(x, bias)
            if y is not None:
                return y
        if "_unsloth_gguf_packed_home" not in self.__dict__:
            y = _token_in_one_launch(self, x, bias)
            if y is not None:
                return y
        return self._packed_forward(x, bias)

    def _unsloth_lora_add(self, x):
        """Returns a function: delta -> delta + this layer's output without its bias, rounded once; None if ineligible."""
        if x.shape[-1] != self.in_features:
            return None
        offloaded = "_unsloth_gguf_packed_home" in self.__dict__
        if _gguf_int8_wanted(self) and (self.training or offloaded):
            state = self.mxfp4_quant_state()
            if isinstance(state, GgufInt8PackedState) and state._int8(x):
                wq, ws = state._codes()
                return lambda delta: _GGUFInt8LinearFunction.apply(x, wq, ws, delta)
        if (
            not self.training
            and x.is_cuda
            and (
                (_ON_ROCM and (_compiling() or not _eval_joins_lora(x.device)))
                or not getattr(gguf_ops(), "fused_bias_per_value", True)
            )
        ):
            return None  # An older zoo unpacks the whole weight for a per-row delta.
        if self.weight_packed.device != x.device:
            return None  # blocks in host RAM next to int8 codes
        inverse = self._inverse_permutation()
        if (
            inverse is None
            or self.training
            or torch.is_grad_enabled()
            or IN_RECORDED_STEP[0]
            or _compiling()
        ):
            return lambda delta: self._packed_forward(x, delta)

        def add(delta):
            weight = _cached_weight(
                self.weight_packed, self.ggml_type, self.shape, x.dtype, inverse, _rows(x)
            )
            return delta.addmm_(x, weight.t())

        return add

    def _packed_forward(self, x, bias):
        """x @ W.T + bias on the blocks. `bias` is the layer's [N], or for x [M, K] one row per row of x."""
        dtype = x.dtype
        offloaded = "_unsloth_gguf_packed_home" in self.__dict__
        packed = self.weight_packed
        if offloaded:
            # Blocks are in host RAM: use a device copy, which backward keeps.
            packed = _resident_packed(self)
        inverse = self._inverse_permutation()
        if (
            IN_RECORDED_STEP[0]
            and inverse is not None
            and not self.training
            and not torch.is_grad_enabled()
            and not _gguf_route(packed)
        ):
            # Reorder the inputs, not the weight, so the packed blocks are never unpacked. Not in training, where a
            # checkpoint's first forward has no gradients either: it must equal the recompute. Not outside a recorded
            # step, where the extra launch costs more than it saves.
            x, inverse = x.index_select(-1, self.input_permutation), None
        if _compiling() and not offloaded:
            shared = _shared_graph_args(self, inverse)
            if shared is not None:
                if bias is not None and bias.dtype != dtype:
                    bias = bias.to(dtype)
                if (
                    torch.is_grad_enabled()
                    and (x.requires_grad or (bias is not None and bias.requires_grad))
                    and _reuse_recompute_weight()
                    and not _keeps_output(self, packed)
                ):
                    # In a checkpoint recompute, autograd keeps the decoded weight for dX.
                    weight = _shared_weight(shared, dtype, _rows(x))
                    _count_kept_weight(x.device, weight.numel() * weight.element_size())
                    return torch.nn.functional.linear(x, weight, bias)
                return _shared_matmul(shared, x, bias, False)
        keeps = _keeps_output(self, packed)
        if torch.is_grad_enabled() and (
            x.requires_grad or (bias is not None and bias.requires_grad)
        ):
            keep_weight = _reuse_recompute_weight() and not keeps
            # Compiled, a decode inside the graph is saved for backward even without a recompute, so it is not counted.
            fused = getattr(gguf_ops(), "fused_linear", None)
            if keep_weight and (
                not torch.compiler.is_compiling()
                or (inverse is None and fused is not None and fused(self.ggml_type, packed))
            ):
                _count_kept_weight(
                    x.device, self.out_features * self.in_features * x.element_size()
                )
            return _GGUFLinearFunction.apply(
                x,
                packed,
                bias,
                self.ggml_type,
                self.shape,
                inverse,
                keep_weight,
                keeps,
            )
        return _cached_matmul(x, packed, self.ggml_type, self.shape, inverse, bias, False, keeps)

    def _int8_forward(self, x, bias):
        """x @ W.T (+ bias) on the int8 codes; None when the int8 kernels decline x."""
        shape = x.shape
        # The kernels would misread wq at a wrong width; self.shape would add a Dynamo guard on the ggml type.
        if not shape or shape[-1] != self.in_features:
            return None
        state = self.mxfp4_quant_state()
        x2 = x.reshape(-1, shape[-1])
        if not isinstance(state, GgufInt8PackedState) or not state._int8(x2):
            return None
        wq, ws = state._codes()
        if torch.is_grad_enabled() and x.requires_grad:
            y = _GGUFInt8LinearFunction.apply(x2, wq, ws)
        else:
            y = _int8_kernels().int8_lora_fwd(x2, wq, ws)
        # Viewed outside the Function: callers (PEFT mixed adapter batches) update the output in place.
        y = y.view(*shape[:-1], y.shape[-1])
        return y if bias is None else y + bias.to(y.dtype)

    def mxfp4_quant_state(self):
        state = self.__dict__.get("_unsloth_packed_state")
        packed = self._parameters["weight_packed"]
        cls = GgufInt8PackedState if _gguf_int8_wanted(self) else GgufPackedState
        if (
            state is None
            or type(state) is not cls
            or state.packed is not packed
            or state.dtype != self.compute_dtype
            or state.input_permutation is not self.input_permutation
        ):
            state = self.__dict__["_unsloth_packed_state"] = cls(self)
        return state

    def reset_parameters(self):
        return

    def _apply(self, fn, *args, **kwargs):
        try:
            dtype = fn(torch.empty(0, dtype = self.compute_dtype)).dtype
        except Exception:
            dtype = self.compute_dtype
        home = self.__dict__.get("_unsloth_gguf_packed_home")
        if home is not None:
            try:
                stays = fn(torch.empty(0, dtype = self.compute_dtype, device = home)).device == home
            except Exception:
                stays = False
            if stays:
                # A move to where the codes already are (Trainer / accelerate placement): the host blocks stay.
                packed = self._parameters.pop("weight_packed")
                try:
                    result = super()._apply(fn, *args, **kwargs)
                finally:
                    self._parameters["weight_packed"] = packed
                if dtype.is_floating_point:
                    self.compute_dtype = dtype
                return result
        packed = self._parameters.get("weight_packed")
        device = home if home is not None else (None if packed is None else packed.device)
        result = super()._apply(fn, *args, **kwargs)
        if home is not None:
            # Cleared only after the move succeeded: a failed move leaves the layer offloaded.
            self.__dict__.pop("_unsloth_gguf_packed_home", None)
            self.__dict__.pop("_unsloth_gguf_packed_host", None)
            _GGUF_OFFLOADED_LAYERS.discard(self)
        if dtype.is_floating_point:
            self.compute_dtype = dtype
        packed = self._parameters.get("weight_packed")
        if packed is None or packed.device != device:
            # int8 codes (UNSLOTH_GGUF_LORA_INT8) and their eligibility follow the packed weight's device.
            self.__dict__.pop("_unsloth_gguf_int8_codes", None)
            if self.__dict__.get("_unsloth_gguf_int8_ok") is True:
                self.__dict__["_unsloth_gguf_int8_ok"] = False
        # Eligibility follows the device, and moved tensors lose the dynamic-dim marks that _set_type_tag re-applies.
        if packed is not None:
            _set_type_tag(self)
        return result

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        if prefix + "weight_packed" in state_dict:
            # The load copies into the device tensor and requantizes from it; prepare_gguf_int8 offloads again.
            _restore_gguf_packed(self)
        codes = self.__dict__.get("_unsloth_gguf_int8_codes")
        before = self._parameters.get("weight_packed")
        version = _packed_version(before)
        result = super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        if codes is None:
            return result
        after = self._parameters.get("weight_packed")
        # Codes still hold if the base was not loaded; inference tensors have no version counter to prove it.
        if prefix + "weight_packed" not in state_dict or (
            after is before and version is not None and _packed_version(after) == version
        ):
            return result
        self.__dict__.pop("_unsloth_gguf_int8_codes", None)
        self.__dict__.pop("_unsloth_packed_state", None)
        if after is None or _gguf_int8_refusal(self) is not None:
            # assign = True with a CPU / meta tensor, or a shape the kernels refuse: the packed path from here.
            self.__dict__["_unsloth_gguf_int8_ok"] = False
            return result
        if _gguf_int8_wanted(self):
            # Compiled layers only read prepared codes: requantize the reloaded weight now, in eager code.
            try:
                self.mxfp4_quant_state()._codes()
            except out_of_memory_errors():
                _drop_gguf_int8([self])
                torch.cuda.empty_cache()
                print(
                    "Unsloth: no GPU memory to requantize a reloaded GGUF LoRA base to int8: it runs packed."
                )
        return result

    def extra_repr(self):
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, ggml_type={self.ggml_type_name}, "
            f"permuted_input={self.input_permutation is not None}"
        )


def _pop_kept_weight(state):
    """Never pops under tracing: torch < 2.13 Dynamo breaks the graph on `__dict__.pop`."""
    if torch.compiler.is_compiling():
        return None
    return state.__dict__.pop("_unsloth_recompute_weight", None)


class GgufPackedState:
    """Quant state for a packed GGUF base in the LoRA kernels: `W` is `weight_packed` (or its `.t()`)."""

    _unsloth_packed_weight_state = True
    # The fused LoRA kernels call lora_first / dgrad / dgrad_accum: base + LoRA is rounded once, as on a dense base.
    _unsloth_fp8_dgrad = True
    _unsloth_gguf_blocks = True  # `packed` is what the GEMMs read

    def __init__(self, module):
        self.module = module
        self.packed = module._parameters["weight_packed"]
        self.dtype = module.compute_dtype
        self.input_permutation = module.input_permutation

    # Read on use, not copied in __init__: under tracing a copy would bake the type in as a graph constant.
    @property
    def ggml_type(self):
        return self.module.ggml_type

    @property
    def shape(self):
        return self.module.shape

    def _decode(self, dtype):
        # dX is eager even under block compile: gguf_ops() is slow there (the unfused reference before torch 2.14).
        eager = not (_compiling() or torch.is_inference_mode_enabled())
        return self.module.dequantize_weight(dtype, gguf_eager_ops() if eager else None)

    def dequantize(
        self,
        W = None,
        dtype = None,
    ):
        dtype = dtype or self.dtype
        inverse = self.module._inverse_permutation()
        shared = _shared_graph_args(self.module, inverse) if _compiling() else None
        if W is not None and _is_transposed(W):
            # Release a replay's kept weight on this dX path too, or it is held until the next forward.
            kept = _pop_kept_weight(self)
            if kept is not None and kept.dtype == dtype:
                return kept.t()
            if shared is not None:
                return _shared_dequantize(shared, dtype).t()
            return self._decode(dtype).t()
        if shared is not None:
            return _shared_dequantize(shared, dtype)
        return self._decode(dtype)

    def matmul(
        self,
        X,
        W,
        out = None,
        delta = None,
    ):
        """`X @ D(W).t()`; `delta` [M, N] is added in the base GEMM's epilogue, so the sum rounds once (forward only)."""
        transposed = W is not None and _is_transposed(W)
        inverse = self.module._inverse_permutation()
        # A replay's forward keeps its decoded weight for the dX that follows, which saves a decode.
        kept = _pop_kept_weight(self)
        shared = _shared_graph_args(self.module, inverse) if _compiling() else None
        if transposed and kept is not None and kept.dtype == X.dtype:
            y = torch.matmul(X, kept)
        elif shared is not None:
            y = _shared_matmul(shared, X, delta, transposed)
        elif (
            not transposed
            and _reuse_recompute_weight()
            and not torch.compiler.is_compiling()
            and not _keeps_output(self.module, self.packed)
        ):
            weight = _cached_weight(
                self.packed, self.ggml_type, self.shape, X.dtype, inverse, _rows(X)
            )
            self.__dict__["_unsloth_recompute_weight"] = weight
            _count_kept_weight(X.device, weight.numel() * weight.element_size())
            y = torch.nn.functional.linear(X, weight, delta)
        else:
            y = _cached_matmul(
                X,
                self.packed,
                self.ggml_type,
                self.shape,
                inverse,
                delta,
                transposed,
                not transposed and _keeps_output(self.module, self.packed),
            )
        if out is not None and out.shape == y.shape:
            return out.copy_(y)
        return y

    def lora_first(
        self,
        X,
        W,
        XA,
        Bt,
        alpha,
        out = None,
    ):
        joins = (
            not self.module.training
            and not (torch.is_grad_enabled() or _compiling())
            and W is not None
            and not _is_transposed(W)
            and _eval_joins_lora(X.device)
        )
        if not self.module.training and not joins:
            return GgufPackedState.matmul(self, X, W, out = out).addmm_(XA, Bt, alpha = alpha)
        delta = X.new_empty((X.shape[0], Bt.shape[1]))
        _int8_kernels_utils().addmm_(delta, XA, Bt, alpha = alpha, beta = 0)
        if joins:
            weight = _cached_weight(
                self.packed,
                self.ggml_type,
                self.shape,
                X.dtype,
                self.module._inverse_permutation(),
                _rows(X),
            )
            result = delta.addmm_(X, weight.t())
        elif W is not None and _is_transposed(W):
            result = self.dgrad_accum(X, W.t(), delta)
        else:
            result = GgufPackedState.matmul(self, X, W, delta = delta)
        return out.copy_(result) if out is not None and out.shape == result.shape else result

    def _dx_weight(self, dY, W):
        kept = _pop_kept_weight(self)
        if kept is not None and kept.dtype == dY.dtype:
            return kept
        if _compiling():
            return self.dequantize(W.t(), dY.dtype).t()
        inverse = self.module._inverse_permutation()
        return _cached_weight(self.packed, self.ggml_type, self.shape, dY.dtype, inverse, _rows(dY))

    def dgrad_accum(self, dY, W, delta):
        """delta += dY @ D(W), rounded once."""
        return _int8_kernels_utils().addmm_(delta, dY, self._dx_weight(dY, W))

    def dgrad(
        self,
        dY,
        W = None,
    ):
        shape = dY.shape
        W = self.packed if W is None else W
        result = self.matmul(dY.reshape(-1, shape[-1]), W.t())
        return result.view(*shape[:-1], result.shape[-1])


# UNSLOTH_GGUF_LORA_INT8: auto = measured GPUs with room, wide models, fused LoRA bases; 1 = any able GPU; 0 = off
def _gguf_int8_mode(value):
    """(may run int8, automatic); anything unrecognised is off."""
    value = (value or "auto").strip().lower()
    if value == "auto":
        return True, True
    return value in ("1", "true", "yes", "on"), False


_GGUF_LORA_INT8, _GGUF_LORA_INT8_AUTO = _gguf_int8_mode(os.environ.get("UNSLOTH_GGUF_LORA_INT8"))
# Classes measured faster at loss parity: True = any card, False = GeForce only, "datacenter" = A100 80GB only
_GGUF_INT8_AUTO_CAPS = {
    (8, 9): True,
    (8, 6): False,
    (8, 0): "datacenter",
    (7, 5): True,
    (12, 0): True,
    (12, 1): True,
}


def _gguf_int8_auto_class_ok(device, model = None):
    try:
        capability = tuple(torch.cuda.get_device_capability(device))
    except Exception:
        return False
    any_card = _GGUF_INT8_AUTO_CAPS.get(capability)
    if any_card is None:
        return False
    if any_card is True:
        return True
    try:
        from .float8_training import _datacenter_entry, _is_geforce

        index = torch.device(device).index or 0
        if any_card == "datacenter":
            from .float8_training import int8_lora_auto_datacenter_refusal

            # Wrappers (DDP, PPO value heads) carry no config of their own.
            config = next(
                (
                    r.config
                    for r in _gguf_int8_roots(model)
                    if getattr(r, "config", None) is not None
                ),
                None,
            )
            return (
                _datacenter_entry(index, capability) is not None
                and int8_lora_auto_datacenter_refusal(config, index) is None
            )
        return bool(_is_geforce(index))
    except Exception:
        return False


def _gguf_int8_auto_hidden_ok(device, model = None):
    """Auto needs a model at least kernels.min_hidden(device) wide; an unknown width is not refused."""
    try:
        from .float8_training import _model_hidden_size
        hidden = next(
            (
                h
                for h in (_model_hidden_size(r) for r in _gguf_int8_roots(model))
                if isinstance(h, int)
            ),
            None,
        )
        return hidden is None or hidden >= _int8_kernels().min_hidden(device)
    except Exception:
        return True


def _gguf_int8_live_mode():
    """(may run int8, automatic), read when preparing: a UNSLOTH_GGUF_LORA_INT8 set after import counts."""
    value = os.environ.get("UNSLOTH_GGUF_LORA_INT8")
    if value is None:
        return _GGUF_LORA_INT8, _GGUF_LORA_INT8_AUTO
    return _gguf_int8_mode(value)


def _gguf_int8_capped_total(device):
    """The card's memory under torch.cuda.set_per_process_memory_fraction."""
    try:
        total = torch.cuda.get_device_properties(device).total_memory
    except Exception:
        return 0
    try:
        from ._utils import _memory_fraction
        fraction = _memory_fraction(device)
    except Exception:
        fraction = 1.0
    return int(total * min(fraction, 1.0))


def _gguf_int8_usable_bytes(device):
    """Bytes this process can still allocate on `device`, under its memory fraction; None if unknown."""
    try:
        from ._utils import usable_cuda_bytes
        return usable_cuda_bytes(device)
    except Exception:
        pass
    try:
        return torch.cuda.mem_get_info(device)[0]
    except Exception:
        return None


def _gguf_int8_auto_margin(device):
    """Free memory auto keeps for activations beyond the codes."""
    return max(4 << 30, _gguf_int8_capped_total(device) // 4)


def _peft_forward_asks_base():
    try:
        from peft.tuners.lora.layer import Linear
        return "_unsloth_fused_lora_forward" in str(Linear.forward.__code__.co_consts)
    except Exception:
        return False


def _swapped_bases(model, modules):
    try:
        from .float8_training import _block_swapped_modules
        return _block_swapped_modules(model, modules)
    except Exception:
        return set()


def mark_gguf_fused_lora(model, modules = None):
    from ..kernels.fast_lora import int8_gguf_lora_forward, packed_gguf_lora_forward

    modules = modules or walk_modules(model)
    mode = os.environ.get("UNSLOTH_GGUF_FUSED_LORA", "auto").strip()
    # In auto mode, swapped layers stay marked (the int8 forward skips them); unmarked ones recompile every graph.
    swapped = _swapped_bases(model, modules) if mode == "1" else ()
    wanted = mode != "0" and _peft_forward_asks_base()
    forward = packed_gguf_lora_forward if mode == "1" else int8_gguf_lora_forward
    marked = 0
    for module in modules:
        base = module._modules.get("base_layer")
        if not isinstance(base, UnslothGGUFLinear) or "lora_A" not in module._modules:
            continue
        if wanted and id(base) not in swapped:
            base.__dict__["_unsloth_fused_lora_forward"] = forward
            marked += 1
        else:
            base.__dict__.pop("_unsloth_fused_lora_forward", None)
    return marked


def _marked_gguf_bases(model, modules = None):
    modules = modules or walk_modules(model)
    marked = {
        id(module)
        for module in modules
        if isinstance(module, UnslothGGUFLinear)
        and "_unsloth_fused_lora_forward" in module.__dict__
    }
    return marked - _swapped_bases(model, modules)  # those never get int8 codes


def _gguf_int8_fused_bases(model, modules = None):
    """Ids of base Linears under the fused LoRA kernels, None if unknown. Auto int8s only these: the others measured less accurate."""
    try:
        from . import llama as _llama
    except Exception:
        return None
    groups = []
    for module in modules or walk_modules(model):
        if getattr(module, "apply_qkv", None) is _llama.apply_lora_qkv:
            groups.append((module, ("q_proj", "k_proj", "v_proj")))
        if getattr(module, "apply_o", None) is _llama.apply_lora_o:
            groups.append((module, ("o_proj",)))
        if _llama._fused_lora_mlp_slot(module) is not None:
            groups.append((module, ("gate_proj", "up_proj", "down_proj")))
    ids = set()
    for module, names in groups:
        for name in names:
            proj = getattr(module, name, None)
            base = getattr(proj, "base_layer", None)
            if base is not None:
                ids.update((id(base), id(_tp_shard(base))))
    return ids


def _tp_shard(base):
    """Under tensor parallel, the Linear over this rank's blocks (tp_native._shard_gguf), else `base` itself."""
    held = base.__dict__.get("_unsloth_tp_local_base")
    return base if held is None else held[0]


def _modules_and_shards(model):
    for module in model.modules():
        yield module
        held = module.__dict__.get("_unsloth_tp_local_base")
        if held is not None:
            yield held[0]


# Packed blocks the int8 GEMMs never read move to host RAM; UNSLOTH_GGUF_LORA_INT8_OFFLOAD=0 keeps them on GPU
def _gguf_offload_wanted():
    if os.environ.get("UNSLOTH_GGUF_LORA_INT8_OFFLOAD", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    # One process owns the weights (FSDP / DDP shard or broadcast the device parameter).
    try:
        if int(os.environ.get("WORLD_SIZE", "1")) > 1:
            return False
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            return False
    except Exception:
        return False
    return True


def _gguf_offload_host_ok(nbytes, quiet = False):
    """Host RAM for the moved blocks: at most half of what is available now (checkpoint staging, block swap and the
    data loader use the rest)."""
    # Capped by the container's cgroup limit: psutil alone reads the whole host inside Docker.
    available = _host_available_bytes()
    if nbytes <= available // 2:
        return True
    if not quiet:
        print(
            f"Unsloth: {nbytes / 2**30:.1f} GiB of packed GGUF blocks would take more than half the free host "
            f"RAM ({available / 2**30:.1f} GiB): they stay on the GPU next to the int8 codes."
        )
    return False


def _packed_home(module):
    """The device the packed blocks belong on: theirs, or where they were before going to host RAM."""
    home = module.__dict__.get("_unsloth_gguf_packed_home")
    return home if home is not None else module._parameters["weight_packed"].device


def _resident_packed(module):
    packed = module._parameters["weight_packed"]
    home = module.__dict__.get("_unsloth_gguf_packed_home")
    return packed if home is None else packed.to(home, non_blocking = True)


def _rekey_codes(module):
    """The version counter survives `.data` replacement: codes older than a write to the blocks are dropped."""
    codes = module.__dict__.get("_unsloth_gguf_int8_codes")
    packed = module._parameters.get("weight_packed")
    if codes is not None and (codes[0] is not packed or codes[1] != _packed_version(packed)):
        module.__dict__.pop("_unsloth_gguf_int8_codes", None)


def _offload_gguf_packed(module):
    """Packed blocks to host RAM, keeping the Parameter object (the codes are keyed on it)."""
    packed = module._parameters.get("weight_packed")
    if (
        packed is None
        or "_unsloth_gguf_packed_home" in module.__dict__
        or not packed.is_cuda
        or packed.is_inference()
        or packed.dim() != 2
    ):
        return False
    home = packed.device
    kept = module.__dict__.pop("_unsloth_gguf_packed_host", None)
    if kept is not None and kept[1] == packed._version and kept[0].shape == packed.shape:
        # Back from a rollout (keep_gguf_int8_codes): the host copy still holds these blocks.
        with torch.no_grad():
            packed.data = kept[0]
    else:
        try:
            host = torch.empty(packed.shape, dtype = packed.dtype, device = "cpu", pin_memory = True)
        except (
            RuntimeError
        ):  # pinned memory exhausted: pageable works, the rare device copies are slower
            host = torch.empty(packed.shape, dtype = packed.dtype, device = "cpu")
        with torch.no_grad():
            host.copy_(packed.detach())
            packed.data = host
    module.__dict__["_unsloth_gguf_packed_home"] = home
    _GGUF_OFFLOADED_LAYERS.add(module)
    _rekey_codes(module)
    _set_type_tag(module)
    return True


def _restore_gguf_packed(module, keep_host = False):
    """keep_host keeps the host copy for the next offload. An out-of-memory error leaves the layer offloaded."""
    home = module.__dict__.get("_unsloth_gguf_packed_home")
    if home is None:
        if not keep_host:
            module.__dict__.pop("_unsloth_gguf_packed_host", None)
        return False
    packed = module._parameters["weight_packed"]
    host = packed.data
    with torch.inference_mode(False), torch.no_grad():
        device_copy = host.to(home, copy = True)
        packed.data = device_copy
    module.__dict__.pop("_unsloth_gguf_packed_home", None)
    _GGUF_OFFLOADED_LAYERS.discard(module)
    if keep_host:
        module.__dict__["_unsloth_gguf_packed_host"] = (host, packed._version)
    else:
        module.__dict__.pop("_unsloth_gguf_packed_host", None)
    _rekey_codes(module)
    _set_type_tag(module)
    return True


# Layers whose blocks are in host RAM; the model is walked only while there are some.
_GGUF_OFFLOADED_LAYERS = weakref.WeakSet()


def restore_offloaded_gguf_packed(model, keep_host = False):
    """Bring every offloaded layer's blocks back; returns those layers."""
    if not _GGUF_OFFLOADED_LAYERS:
        return []
    layers = [m for m in model.modules() if "_unsloth_gguf_packed_home" in m.__dict__]
    for module in layers:
        _restore_gguf_packed(module, keep_host = keep_host)
    return layers


def offload_prepared_gguf_packed(layers):
    """Offload again the layers that still run int8 (after a rollout or a block-swap plan)."""
    if not _gguf_offload_wanted():
        return 0
    layers = [
        m
        for m in layers
        if m.__dict__.get("_unsloth_gguf_int8_ok") is True
        and "_unsloth_gguf_int8_codes" in m.__dict__
    ]
    # Layers without a kept host copy need fresh host RAM, so the host budget applies to them.
    fresh = sum(
        m._parameters["weight_packed"].numel()
        for m in layers
        if "_unsloth_gguf_packed_host" not in m.__dict__
    )
    if fresh and not _gguf_offload_host_ok(fresh, quiet = True):
        layers = [m for m in layers if "_unsloth_gguf_packed_host" in m.__dict__]
    n = sum(_offload_gguf_packed(m) for m in layers)
    if n:
        torch.cuda.empty_cache()
    return n


@contextlib.contextmanager
def gguf_offload_planner_view(model):
    """The block-swap planner skips layers whose first frozen weight is off the GPU: show a stride-0 device view."""
    from ._int8_lora_offload import planner_view

    held = []
    try:
        if _GGUF_OFFLOADED_LAYERS:
            for m in model.modules():
                home = m.__dict__.get("_unsloth_gguf_packed_home")
                if home is None:
                    continue
                packed = m._parameters["weight_packed"]
                host = packed.data
                with torch.no_grad():
                    packed.data = torch.empty(1, dtype = packed.dtype, device = home).expand(
                        packed.shape
                    )
                held.append((packed, host))
        with planner_view(model):
            yield
    finally:
        with torch.no_grad():
            for packed, host in held:
                packed.data = host


def gguf_packed_offloaded_bytes(model):
    return sum(
        m._parameters["weight_packed"].numel()
        for m in model.modules()
        if "_unsloth_gguf_packed_home" in m.__dict__
    )


def _packed_version(packed):
    """None for no weight or an inference tensor, which has no version counter."""
    if packed is None or packed.is_inference():
        return None
    return packed._version


_GGUF_INT8_MARKED = "_unsloth_gguf_int8_marked"


_GGUF_INT8_WRAPPED = (
    "module",
    "_fsdp_wrapped_module",
    "_orig_mod",
    "policy",
    "value_model",
    "pretrained_model",
)


def _gguf_int8_roots(model):
    roots = []
    pending = [model]
    while pending:
        root = pending.pop(0)
        if root is None or any(root is r for r in roots):
            continue
        roots.append(root)
        children = getattr(root, "_modules", None) or {}
        pending.extend(children.get(name) for name in _GGUF_INT8_WRAPPED)
        getter = getattr(root, "get_base_model", None)
        if getattr(root, "peft_config", None) and callable(getter):
            try:
                pending.append(getter())
            except Exception:
                pass
    return roots


def holds_gguf_int8_codes(model):
    return model is not None and any(
        "_unsloth_gguf_int8_codes" in m.__dict__ for m in _modules_and_shards(model)
    )


# In training, generate() / rollouts keep the codes, so they are not rebuilt each time.
_KEEP_GGUF_INT8_CODES = contextvars.ContextVar("unsloth_keep_gguf_int8_codes", default = False)


@contextlib.contextmanager
def keep_gguf_int8_codes(keep = True):
    # Nested scopes only add: generate() inside an RL rollout keeps the rollout's codes.
    token = _KEEP_GGUF_INT8_CODES.set(bool(keep) or _KEEP_GGUF_INT8_CODES.get())
    try:
        yield
    finally:
        _KEEP_GGUF_INT8_CODES.reset(token)


def drop_gguf_int8_codes(model, force = False):
    """Free the int8 codes and eligibility. force: also in keep_gguf_int8_codes, after generate() ran out of memory."""
    if model is not None and _KEEP_GGUF_INT8_CODES.get() and not force:
        # A rollout: the codes stay, but decode reads the packed blocks.
        try:
            restore_offloaded_gguf_packed(model, keep_host = True)
            return
        except out_of_memory_errors():
            pass
        # No room for the blocks beside the kept codes: free the codes; for_training prepares them again.
    if model is None:
        return
    marked = any([root.__dict__.pop(_GGUF_INT8_MARKED, False) for root in _gguf_int8_roots(model)])
    # force (OOM retry) also frees codes under an outer wrapper's mark.
    if not marked and not (force and holds_gguf_int8_codes(model)):
        return
    modules = [
        module
        for module in _modules_and_shards(model)
        if (
            "_unsloth_gguf_int8_ok" in module.__dict__
            or "_unsloth_gguf_int8_codes" in module.__dict__
            or "_unsloth_gguf_packed_home" in module.__dict__
        )
    ]
    # Every layer's codes go first: their bytes make room for the blocks coming back.
    for module in modules:
        module.__dict__.pop("_unsloth_gguf_int8_codes", None)
        module.__dict__.pop("_unsloth_packed_state", None)
    try:
        for module in modules:
            _restore_gguf_packed(module)
            # Eligibility goes only once the blocks are back: the packed path must never run on a host tensor.
            module.__dict__.pop("_unsloth_gguf_int8_ok", None)
            module.__dict__.pop("_unsloth_gguf_int8_auto_refused", None)
    except out_of_memory_errors():
        # No room for the blocks: the layers left in host RAM are brought back by the next call.
        for root in _gguf_int8_roots(model):
            root.__dict__[_GGUF_INT8_MARKED] = True
        raise


def _gguf_int8_wanted(module):
    """Only layers prepare_gguf_int8 accepted run int8; read only, so safe under tracing."""
    return module.__dict__.get("_unsloth_gguf_int8_ok") is True


def _gguf_int8_refusal(module):
    try:
        from ..kernels import int8_lora as _i8
    except Exception as exc:
        return f"int8 kernels unavailable: {exc}"
    packed = module._parameters.get("weight_packed")
    if isinstance(packed, torch.Tensor) and type(packed) not in (torch.Tensor, nn.Parameter):
        # An FSDP2 DTensor shard (or another wrapper subclass): the int8 kernels take plain tensors.
        return f"weight is a {type(packed).__name__}"
    if packed is None or packed.dim() != 2 or not packed.is_cuda:
        return "weight not on a CUDA device"
    if module.input_permutation is not None:
        return "permuted input"
    if module.shape[0] != getattr(module, "out_features", module.shape[0]):
        return "rank-local shard of the weight"
    out_features, in_features = module.shape
    # out_features % 8: the sm_75 path runs cuBLAS torch._int_mm, which needs N % 8 == 0.
    if in_features % _i8.GROUP or out_features < _i8.GROUP or out_features % 8:
        return f"{out_features} x {in_features} does not tile the int8 kernels"
    if max(in_features, out_features) > _i8._INT32_SAFE_REDUCE:
        return "reduction wider than the int32-safe width"
    return _i8.int8_lora_supported(packed.device)


def _int8_kernels():
    from ..kernels import int8_lora
    return int8_lora


def _int8_kernels_utils():
    from ..kernels import utils
    return utils


# Free GPU memory kept beyond the int8 codes when preparing them.
_GGUF_INT8_VRAM_MARGIN = 1 << 30


# Last int8 preparation report; re-preparing after an inference switch must not print it again.
_GGUF_INT8_REPORTED = "_unsloth_gguf_int8_reported"


def _report_gguf_int8(model, lines):
    roots = _gguf_int8_roots(model)
    report = tuple(lines)
    if any(root.__dict__.get(_GGUF_INT8_REPORTED) == report for root in roots):
        return
    for root in roots:
        root.__dict__[_GGUF_INT8_REPORTED] = report
    for line in lines:
        print(line)


_GGUF_INT8_TIGHT = "_unsloth_gguf_int8_tight"
_GGUF_INT8_TIGHT_OK = "_unsloth_gguf_int8_tight_ok"
_GGUF_INT8_LEFT = "_unsloth_gguf_int8_left"


def _trainable_bytes(model, device):
    return sum(
        p.numel() * p.element_size()
        for p in model.parameters()
        if p.requires_grad and p.device == device
    )


_GGUF_INT8_ROLLOUTS = "_unsloth_gguf_int8_rollouts"


def settle_gguf_int8_rollouts(model, rollouts):
    """Int8 gains little when answers are written inside the step: GRPO on Gemma 4 E4B took 4.32 s with it, 4.35 s without, for 3.4 GB more."""
    if model is None or not _gguf_int8_live_mode()[1]:
        return
    roots = _gguf_int8_roots(model)
    if rollouts == any(_GGUF_INT8_ROLLOUTS in root.__dict__ for root in roots):
        return
    ids = _marked_gguf_bases(model) - (_gguf_int8_fused_bases(model) or set())
    bases = [m for m in model.modules() if id(m) in ids]
    if not bases:
        return
    for root in roots:
        if rollouts:
            root.__dict__[_GGUF_INT8_ROLLOUTS] = True
        else:
            root.__dict__.pop(_GGUF_INT8_ROLLOUTS, None)
    held = any("_unsloth_gguf_int8_codes" in base.__dict__ for base in bases)
    for base in bases:
        base.__dict__.pop(_GGUF_INT8_TIGHT, None)
        if not rollouts and base.__dict__.pop("_unsloth_gguf_int8_auto_refused", None):
            base.__dict__.pop("_unsloth_gguf_int8_ok", None)
    prepare_gguf_int8(model)
    if rollouts and held:
        print(
            "Unsloth: this trainer writes its answers inside the step, where int8 saves no time: the packed GGUF base "
            "stays as is (UNSLOTH_GGUF_LORA_INT8=1 forces int8)."
        )


def settle_tight_gguf_int8(model, can_retry):
    if model is None:
        return 0
    roots = _gguf_int8_roots(model)
    # Swapped layers: an accumulated step's micro-batches can interleave, so there is no second try.
    can_retry = can_retry and getattr(model, "_unsloth_block_swap", None) is None
    if not can_retry and any([r.__dict__.pop(_GGUF_INT8_TIGHT_OK, False) for r in roots]):
        bases = automatic_gguf_int8_bases(model)
        for base in bases:
            base.__dict__.pop("_unsloth_gguf_int8_codes", None)
            base.__dict__["_unsloth_gguf_int8_auto_refused"] = True
            base.__dict__[_GGUF_INT8_TIGHT] = True
        _drop_gguf_int8(bases)
    bases = [m for m in model.modules() if _GGUF_INT8_TIGHT in m.__dict__]
    if not bases:
        return 0
    if not can_retry:
        print(
            "Unsloth: the packed GGUF base stays as is: int8 would train faster, but leaves this trainer too little "
            "GPU memory (UNSLOTH_GGUF_LORA_INT8=1 forces it)."
        )
        return 0
    for root in roots:
        root.__dict__[_GGUF_INT8_TIGHT_OK] = True
    for base in bases:
        for name in (_GGUF_INT8_TIGHT, "_unsloth_gguf_int8_ok", "_unsloth_gguf_int8_auto_refused"):
            base.__dict__.pop(name, None)
    return prepare_gguf_int8(model)


def prepare_gguf_int8(model):
    """Quantize every eligible packed LoRA base once, eagerly: compiled layers only read the codes."""
    enabled, auto = _gguf_int8_live_mode()
    if model is None:
        return 0
    modules = walk_modules(model)
    packed = any(isinstance(m._modules.get("base_layer"), UnslothGGUFLinear) for m in modules)
    if packed:
        mark_gguf_fused_lora(model, modules)
    roots = _gguf_int8_roots(model)
    if not enabled or (auto and any(_GGUF_INT8_LEFT in root.__dict__ for root in roots)):
        drop_gguf_int8_codes(model)
        return 0
    if not packed:
        return 0
    from .float8_training import _tensor_parallel_pending, _tensor_parallel_shards

    if _tensor_parallel_pending() and not _tensor_parallel_shards(model):
        return 0  # each rank prepares its own blocks once tensor parallel has cut them
    swapped = _swapped_bases(model, modules)
    bases = []
    returned = []
    marked = False
    fsdp = any(root.__dict__.get(_GGUF_INT8_FSDP) for root in _gguf_int8_roots(model))
    fused = _gguf_int8_fused_bases(model, modules) if auto or fsdp else None
    if fused is not None and not fsdp:
        if not any(_GGUF_INT8_ROLLOUTS in root.__dict__ for root in roots):
            fused = fused | _marked_gguf_bases(model, modules)
    unforced = []
    for module in modules:
        base = module._modules.get("base_layer")
        if not isinstance(base, UnslothGGUFLinear):
            continue
        base = _tp_shard(base)
        decided = base.__dict__.get("_unsloth_gguf_int8_ok")
        if decided is False and "_unsloth_gguf_packed_home" in base.__dict__:
            # A restore that ran out of memory when the layer was turned off: its blocks come back first.
            _restore_gguf_packed(base)
        if decided is True and fused is not None and id(base) not in fused:
            # Accepted under UNSLOTH_GGUF_LORA_INT8=1, but the mode is auto: back to packed.
            base.__dict__["_unsloth_gguf_int8_auto_refused"] = True
            unforced.append(base)
            marked = True
            continue
        if decided is True and "_unsloth_gguf_packed_home" not in base.__dict__:
            # Back from a rollout or a reload: its codes are on the GPU again, so its blocks can leave.
            returned.append(base)
        # An automatic refusal is decided again when UNSLOTH_GGUF_LORA_INT8=1 forces it.
        if decided is not None and not (
            decided is False and not auto and base.__dict__.get("_unsloth_gguf_int8_auto_refused")
        ):
            continue
        base.__dict__.pop("_unsloth_gguf_int8_auto_refused", None)
        base.__dict__.pop(_GGUF_INT8_TIGHT, None)
        # Block-swapped weights leave the GPU between uses; the codes would stay.
        ok = id(base) not in swapped and _gguf_int8_refusal(base) is None
        if ok and fused is not None and id(base) not in fused:
            # Auto or FSDP: int8 only under the fused LoRA kernels.
            ok = False
            base.__dict__["_unsloth_gguf_int8_auto_refused"] = True
        base.__dict__["_unsloth_gguf_int8_ok"] = ok
        marked = True
        if ok:
            bases.append(base)
    if unforced:
        # Every code freed before any block comes back: one layer's blocks can outweigh its codes.
        for base in unforced:
            base.__dict__["_unsloth_gguf_int8_ok"] = False
            base.__dict__.pop("_unsloth_gguf_int8_codes", None)
            base.__dict__.pop("_unsloth_packed_state", None)
        _drop_gguf_int8(unforced)
    if marked:
        for root in _gguf_int8_roots(model):
            root.__dict__[_GGUF_INT8_MARKED] = True
    if returned:
        offload_prepared_gguf_packed(returned)
    if not bases:
        return 0
    if auto:
        measured = []
        for base in bases:
            device = base._parameters["weight_packed"].device
            if _gguf_int8_auto_class_ok(device, model) and _gguf_int8_auto_hidden_ok(device, model):
                measured.append(base)
            else:
                base.__dict__["_unsloth_gguf_int8_ok"] = False
                base.__dict__["_unsloth_gguf_int8_auto_refused"] = True
        bases = measured
        if not bases:
            return 0
    need, peak, leaving = {}, {}, {}
    if auto and _gguf_offload_wanted():
        packed = [b._parameters["weight_packed"] for b in bases]
        if _gguf_offload_host_ok(sum(p.numel() for p in packed), quiet = True):
            for p in packed:
                leaving[p.device] = leaving.get(p.device, 0) + p.numel()
    for base in bases:
        out_features, in_features = base.shape
        device = base._parameters["weight_packed"].device
        # Kept: int8 codes + fp32 row scales. Transient: the largest layer's 16-bit decode + fp32 row chunks.
        need[device] = need.get(device, 0) + out_features * (in_features + 4)
        if getattr(_int8_kernels(), "_CACHE_T", False):
            need[device] += out_features * in_features  # the kept wq.T
        transient = in_features * (2 * out_features + 12 * min(out_features, 4096))
        peak[device] = max(peak.get(device, 0), transient)
    for device, nbytes in need.items():
        free = _gguf_int8_usable_bytes(device)
        margin = _gguf_int8_auto_margin(device) if auto else _GGUF_INT8_VRAM_MARGIN
        needed = nbytes + peak[device] + margin
        # Blocks leaving for host RAM are not counted; a second set of trainable grads must fit.
        tight = max(
            nbytes + peak[device] + _GGUF_INT8_VRAM_MARGIN,
            nbytes - leaving.get(device, 0) + margin + _trainable_bytes(model, device),
        )
        if auto and leaving and free is not None and tight <= free < needed:
            if any(_GGUF_INT8_TIGHT_OK in root.__dict__ for root in roots):
                needed = tight
            else:
                for base in bases:
                    base.__dict__["_unsloth_gguf_int8_auto_refused"] = True
                    base.__dict__[_GGUF_INT8_TIGHT] = True
                _drop_gguf_int8(bases)
                return 0
        if free is None or free < needed:
            have = "unknown" if free is None else f"{free / 2**30:.1f} GiB"
            if auto:
                print(
                    f"Unsloth: the int8 GGUF LoRA base needs {needed / 2**30:.1f} GiB free on {device}, with room to "
                    f"train ({have} free): the packed GGUF base stays as is "
                    "(UNSLOTH_GGUF_LORA_INT8=1 forces it)."
                )
                for base in bases:
                    base.__dict__["_unsloth_gguf_int8_auto_refused"] = True
            else:
                print(
                    f"Unsloth: UNSLOTH_GGUF_LORA_INT8=1 needs {nbytes / 2**30:.1f} GiB more on {device} for the "
                    f"int8 codes ({have} free): the packed GGUF base stays as is."
                )
            _drop_gguf_int8(bases)
            return 0
    from .float8_training import int8_exact_linears, report_int8_exact_linears

    exact = int8_exact_linears(model)
    kept = [base for base in bases if id(base) in exact]
    for base in kept:
        base.__dict__["_unsloth_gguf_int8_ok"] = False
        for name in ("_unsloth_gguf_int8_codes", "_unsloth_packed_state"):
            base.__dict__.pop(name, None)
        out_features, in_features = base.shape
        codes = 2 if getattr(_int8_kernels(), "_CACHE_T", False) else 1
        need[base._parameters["weight_packed"].device] -= out_features * (codes * in_features + 4)
    bases = [base for base in bases if id(base) not in exact]
    if not bases:
        return 0
    try:
        for base in bases:
            base.mxfp4_quant_state()._codes()
    except out_of_memory_errors():
        _drop_gguf_int8(bases)
        torch.cuda.empty_cache()
        print(
            "Unsloth: the int8 GGUF LoRA base ran out of GPU memory while quantizing: the packed GGUF base stays "
            "as is."
        )
        return 0
    total = sum(need.values())
    offloaded = 0
    lines = []
    if _gguf_offload_wanted() and _gguf_offload_host_ok(
        sum(b._parameters["weight_packed"].numel() for b in bases)
    ):
        for base in bases:
            offloaded += _offload_gguf_packed(base)
        if offloaded:
            torch.cuda.empty_cache()
            moved = gguf_packed_offloaded_bytes(model)
            lines.append(
                f"Unsloth: packed GGUF blocks of {offloaded} int8 layers moved to host RAM (-{moved / 2**30:.1f} GiB "
                "on the GPU). UNSLOTH_GGUF_LORA_INT8_OFFLOAD=0 keeps them on the GPU."
            )
            total -= moved
    if auto:
        lines.append(
            f"Unsloth: packed GGUF LoRA base runs as int8 in {len(bases)} layers ({total / 2**30:+.1f} GiB) for "
            "faster training. UNSLOTH_GGUF_LORA_INT8=0 keeps the packed path."
        )
    else:
        lines.append(
            f"Unsloth: packed GGUF LoRA base runs as int8 in {len(bases)} layers ({total / 2**30:+.1f} GiB)."
        )
    _report_gguf_int8(model, lines)
    report_int8_exact_linears(model, [id(base) for base in kept])
    _mark_int8_layer_dims(model)
    return len(bases)


_INT8_LAYER_LINEARS = "_unsloth_gguf_int8_linears"


def _packed_2d(m):
    packed = m._parameters.get("weight_packed")
    return packed if isinstance(packed, torch.Tensor) and packed.dim() == 2 else None


def _mark_int8_layer_dims(model):
    """Mixed-width int8 layers of one class share a compiled block: int8 kernels never read the packed blocks."""
    groups = {}
    for layer in model.modules() if isinstance(model, nn.Module) else model:
        # Compiled decoder layers only; a shared-graph layer already runs with dynamic parameter shapes.
        if layer.__dict__.get("_unsloth_gguf_shared_graph", True):
            continue
        linears = tuple(m for m in layer.modules() if isinstance(m, UnslothGGUFLinear))
        if linears:
            groups.setdefault(type(layer), []).append((layer, linears))
    for group in groups.values():
        if any(_packed_2d(m) is None for _, linears in group for m in linears):
            continue
        widths = {tuple(tuple(_packed_2d(m).shape) for m in linears) for _, linears in group}
        # Only the ggml type may differ: relaxed guards would make other differing shapes dynamic.
        if len(widths) < 2 or len({tuple(m.shape for m in linears) for _, linears in group}) > 1:
            continue
        for layer, linears in group:
            if not all(_gguf_int8_wanted(m) for m in linears):
                continue
            try:
                for m in linears:
                    torch._dynamo.maybe_mark_dynamic(_packed_2d(m), 1)
            except Exception:
                continue
            # Weak: a densified layer must not keep its replaced Linears alive.
            layer.__dict__[_INT8_LAYER_LINEARS] = tuple(weakref.ref(m) for m in linears)


def int8_layer_dynamic(layer):
    refs = layer.__dict__.get(_INT8_LAYER_LINEARS)
    if not refs:
        return False
    for ref in refs:
        m = ref()
        if m is None or not _gguf_int8_wanted(m):
            return False
    return True


# Set on a model FSDP wraps: only bases under the fused LoRA kernels run int8, even if UNSLOTH_GGUF_LORA_INT8=1
_GGUF_INT8_FSDP = "_unsloth_gguf_int8_fsdp"


def mark_gguf_int8_fsdp(model):
    for root in _gguf_int8_roots(model):
        root.__dict__[_GGUF_INT8_FSDP] = True


def drop_gguf_int8_outside_fused(model):
    """Only the fused LoRA kernels gather FSDP shards; other bases would keep full codes on every rank."""
    mark_gguf_int8_fsdp(model)
    fused = _gguf_int8_fused_bases(model)
    if not fused:
        drop_gguf_int8_codes(model)
        return
    _drop_gguf_int8(
        [
            m
            for m in model.modules()
            if isinstance(m, UnslothGGUFLinear) and _gguf_int8_wanted(m) and id(m) not in fused
        ]
    )


def _drop_gguf_int8(bases):
    for base in bases:
        base.__dict__["_unsloth_gguf_int8_ok"] = False
        base.__dict__.pop("_unsloth_gguf_int8_codes", None)
        base.__dict__.pop("_unsloth_packed_state", None)
        _restore_gguf_packed(base)


def automatic_gguf_int8_bases(model):
    if model is None or not _gguf_int8_live_mode()[1]:
        return []
    if not any(root.__dict__.get(_GGUF_INT8_MARKED) for root in _gguf_int8_roots(model)):
        return []
    return [
        m
        for m in model.modules()
        if isinstance(m, UnslothGGUFLinear)
        and m.__dict__.get("_unsloth_gguf_int8_ok") is True
        and "_unsloth_gguf_int8_codes" in m.__dict__
    ]


def leave_gguf_int8(model):
    bases = automatic_gguf_int8_bases(model)
    for root in _gguf_int8_roots(model):
        root.__dict__[_GGUF_INT8_LEFT] = True
    # Every code goes before any block comes back.
    for base in bases:
        base.__dict__["_unsloth_gguf_int8_auto_refused"] = True
        base.__dict__.pop("_unsloth_gguf_int8_codes", None)
    torch.cuda.empty_cache()
    _drop_gguf_int8(bases)
    return len(bases)


def _no_storage(t):
    try:
        t.data_ptr()
    except RuntimeError:
        return True
    return False


class _GGUFInt8LinearFunction(torch.autograd.Function):
    """Frozen GGUF base on its int8 codes, x [M, K]; `delta` [M, N], a LoRA term, is added before the only rounding."""

    @staticmethod
    def forward(
        ctx,
        x,
        wq,
        ws,
        delta = None,
    ):
        ctx.save_for_backward(wq, ws)
        return _int8_kernels().int8_lora_fwd(x, wq, ws, delta)

    @staticmethod
    def backward(ctx, dy):
        wq, ws = ctx.saved_tensors
        i8 = _int8_kernels()
        grad_delta = dy if len(ctx.needs_input_grad) > 3 else None
        if not ctx.needs_input_grad[0]:
            return None, None, None, grad_delta
        if not _compiling() and (_int8_kernels_utils()._shim_rows_declined(dy) or _no_storage(dy)):
            # A batched grad (is_grads_batched) has no storage for raw pointers.
            return (
                dy @ i8.dequantize_weight(wq, ws, dy.dtype, torch_only = True),
                None,
                None,
                grad_delta,
            )
        return i8.int8_lora_dgrad(dy, wq, ws, None, None), None, None, grad_delta


class GgufInt8PackedState(GgufPackedState):
    """Runs the frozen base GEMMs as rotated int8; same interface as kernels.int8_lora.Int8LoRABaseState."""

    _unsloth_fp8_dgrad = True
    _unsloth_gguf_blocks = False

    def __init__(self, module):
        super().__init__(module)
        home = _packed_home(module)
        # T4 has no bf16; a compiled bf16 call there reaches a raw Triton launch.
        self.fp16_only = home.type == "cuda" and tuple(torch.cuda.get_device_capability(home)) == (
            7,
            5,
        )

    def _codes(self):
        """(wq, ws), quantized once by prepare_gguf_int8 or the first eager call; None in traced code before that."""
        codes = self.module.__dict__.get("_unsloth_gguf_int8_codes")
        packed = self.packed
        if _compiling():
            # Identity only: an in-place write outside load_state_dict is seen only in eager calls.
            return None if codes is None or codes[0] is not packed else (codes[2], codes[3])
        # Inference tensors have no version counter: identity and device only.
        version = None if packed.is_inference() else packed._version
        if (
            codes is None
            or codes[0] is not packed
            or codes[1] != version
            or codes[2].device != _packed_home(self.module)
        ):
            self.module.__dict__.pop("_unsloth_gguf_int8_codes", None)
            # The codes outlive the call: an ambient autocast must not change their fp32 rotation and scales.
            with (
                torch.inference_mode(False),
                torch.no_grad(),
                torch.autocast(_packed_home(self.module).type, enabled = False),
            ):
                w = self.module.dequantize_weight(self.dtype)
                i8 = _int8_kernels()
                wq, ws = i8.quantize_weight(w)
                del w
                # UNSLOTH_INT8_LORA_CACHE_T=1 keeps wq.T for the input gradient (+1 byte per weight).
                wqt = i8._fp8.fp8_transpose(wq) if getattr(i8, "_CACHE_T", False) else None
            codes = (packed, version, wq, ws, wqt)
            self.module.__dict__["_unsloth_gguf_int8_codes"] = codes
        return codes[2], codes[3]

    def _codes_t(self):
        """The kept wq.T, else None: dgrad then transposes per call."""
        codes = self.module.__dict__.get("_unsloth_gguf_int8_codes")
        if codes is None or len(codes) < 5 or codes[0] is not self.packed:
            return None
        return codes[4]

    def _int8(self, X):
        if not (
            (X.dtype is torch.float16 or (X.dtype is torch.bfloat16 and not self.fp16_only))
            and X.is_cuda
            # Row floor is eager only: traced, it would specialize the graph on the batch size.
            and (
                _compiling()
                or self.offloaded
                or X.numel() // max(X.shape[-1], 1)
                >= _int8_kernels()._MIN_ROWS * _int8_kernels().JOINED[0]
            )
        ):
            return False
        # make_fx / FakeTensor / vmap / forward AD stay on the packed path: int8 kernels read raw pointers.
        if not _compiling() and _int8_kernels_utils()._shim_rows_declined(X):
            return False
        return self._codes() is not None

    @property
    def offloaded(self):
        return "_unsloth_gguf_packed_home" in self.module.__dict__

    def _packed_matmul(
        self,
        X,
        W,
        out = None,
    ):
        """Blocks in host RAM decode a device copy per call."""
        if not self.offloaded:
            return GgufPackedState.matmul(self, X, W, out = out)
        weight = self.module.dequantize_weight(X.dtype)
        y = torch.matmul(X, weight if W is not None and _is_transposed(W) else weight.t())
        return out.copy_(y) if out is not None and out.shape == y.shape else y

    def dequantize(
        self,
        W = None,
        dtype = None,
    ):
        if not self.offloaded:
            return super().dequantize(W, dtype)
        weight = self.module.dequantize_weight(dtype or self.dtype)
        return weight.t() if W is not None and _is_transposed(W) else weight

    def matmul(
        self,
        X,
        W,
        out = None,
    ):
        if not self._int8(X):
            return self._packed_matmul(X, W, out = out)
        i8 = _int8_kernels()
        shape = X.shape
        X2 = X.reshape(-1, shape[-1])
        wq, ws = self._codes()
        if W is not None and _is_transposed(W):
            y = i8.int8_lora_dgrad(X2, wq, ws, self._codes_t(), None)
        else:
            y = i8.int8_lora_fwd(X2, wq, ws)
        y = y.view(*shape[:-1], y.shape[-1])
        # A misshapen caller buffer (a narrower MLP's scratch) is ignored, as on the packed path.
        return out.copy_(y) if out is not None and out.shape == y.shape else y

    def _packed_lora_first(self, X, W, XA, Bt, alpha, out):
        if not self.offloaded:
            return GgufPackedState.lora_first(self, X, W, XA, Bt, alpha, out = out)
        result = X.new_empty((X.shape[0], Bt.shape[1])).addmm_(XA, Bt, alpha = alpha, beta = 0)
        weight = self.module.dequantize_weight(X.dtype)
        result.addmm_(X, weight if W is not None and _is_transposed(W) else weight.t())
        return out.copy_(result) if out is not None and out.shape == result.shape else result

    def lora_first(
        self,
        X,
        W,
        XA,
        Bt,
        alpha,
        out = None,
    ):
        if self._int8(X):
            delta = X.new_empty((X.shape[0], Bt.shape[1]))
            delta.addmm_(XA, Bt, alpha = alpha, beta = 0)
            i8 = _int8_kernels()
            wq, ws = self._codes()
            if W is not None and _is_transposed(W):
                result = i8.int8_lora_dgrad(X, wq, ws, self._codes_t(), delta)
            else:
                result = i8.int8_lora_fwd(X, wq, ws, delta)
        else:
            return self._packed_lora_first(X, W, XA, Bt, alpha, out)
        return out.copy_(result) if out is not None and out.shape == result.shape else result

    def dgrad_accum(self, dY, W, delta):
        if self._int8(dY):
            wq, ws = self._codes()
            return _int8_kernels().int8_lora_dgrad(dY, wq, ws, self._codes_t(), delta)
        if not self.offloaded:
            return GgufPackedState.dgrad_accum(self, dY, W, delta)
        if _compiling():
            return delta.add_(self._packed_matmul(dY, W.t()))
        return delta.addmm_(dY, self.dequantize(W.t(), dY.dtype).t())

    def dgrad(
        self,
        dY,
        W = None,
    ):
        shape = dY.shape
        dY2 = dY.reshape(-1, shape[-1])
        if W is None:
            W = self.packed
        if self._int8(dY2):
            wq, ws = self._codes()
            result = _int8_kernels().int8_lora_dgrad(dY2, wq, ws, self._codes_t(), None)
        else:
            result = self._packed_matmul(dY2, W.t())
        return result.view(*shape[:-1], result.shape[-1])


def _packed_expert_base():
    try:
        from unsloth_zoo import packed_experts
    except Exception:
        return None, None
    base = getattr(packed_experts, "_PackedExpertParam", None)
    # Only a zoo with this flag routes a packed stack to its own grouped linear.
    if base is None or not getattr(packed_experts, "PACKED_EXPERT_OWN_GROUPED_LINEAR", False):
        return None, None
    return packed_experts, base


def _maybe_mark_dynamic(tensor, dim):
    try:
        torch._dynamo.maybe_mark_dynamic(tensor, dim)
    except Exception:
        pass


def _expert_type_tag(ggml_type, device):
    tag = torch.empty((int(ggml_type), 0), dtype = torch.uint8, device = device)
    _maybe_mark_dynamic(tag, 0)
    return tag


@torch.compiler.disable
def _move_expert_type_tag(param):
    param._ggml_tag = _expert_type_tag(param.ggml_type, param.device)
    return param._ggml_tag


def _zoo_symbolic_op(packed_experts):
    register = getattr(packed_experts, "_register_own_op_v2", None)
    try:
        return register is not None and register() is not None
    except Exception:
        return False


def _gguf_scale_expert_rows(x, factors):
    # Tensor-valued fp32 multipliers promote the arithmetic before the single store cast.
    if (
        x.dtype in (torch.float16, torch.bfloat16)
        and factors.dtype == torch.float32
        and not (torch.is_grad_enabled() and (x.requires_grad or factors.requires_grad))
    ):
        return torch.mul(x, factors[:, None], out = torch.empty_like(x))
    return (x.float() * factors[:, None]).to(x.dtype)


# A gate_up_proj stack joins two GGUF tensors of maybe different types; narrower rows are zero-padded.
_HALVES_TAG = 1 << 16


def _halves_type(first, second):
    return _HALVES_TAG | int(first) << 8 | int(second)


def _type_halves(ggml_type):
    """(gate type, up type) of a stack whose halves differ, else None."""
    ggml_type = int(ggml_type)
    return ((ggml_type >> 8) & 0xFF, ggml_type & 0xFF) if ggml_type & _HALVES_TAG else None


def _stack_types(ggml_type):
    return _type_halves(ggml_type) or (int(ggml_type),)


def _expert_row_bytes(ggml_type, cols):
    return max(_ref.row_bytes(t, cols) for t in _stack_types(ggml_type))


def _expert_type_name(ggml_type):
    return " + ".join(_ref.GGML_TYPE_NAMES.get(t, str(t)) for t in _stack_types(ggml_type))


@functools.lru_cache(maxsize = None)
def gguf_expert_param_class():
    """None when this unsloth_zoo cannot run a packed GGUF expert stack."""
    packed_experts, base = _packed_expert_base()
    if base is None:
        return None

    class GgufExpertParam(base):
        """Frozen GGUF expert stack: uint8 `(E, N, row_bytes)` blocks, rows = output features."""

        packed_format = "gguf"
        packed_symbolic_ints = (
            ("ggml_type",) if _SHARED_GRAPH_ENV and _zoo_symbolic_op(packed_experts) else ()
        )

        def __new__(
            cls,
            data,
            requires_grad = False,
            ggml_type = None,
            packed_cols = None,
            **kwargs,
        ):
            if isinstance(data, GgufExpertParam):
                ggml_type = data.ggml_type if ggml_type is None else ggml_type
                packed_cols = data.packed_cols if packed_cols is None else packed_cols
                kwargs = {**data._init_kwargs(), **kwargs}
                data = data.data
            if ggml_type is None or packed_cols is None:
                raise ValueError(
                    "Unsloth: a GGUF expert stack needs its ggml_type and column count. A device_map that "
                    "offloads packed GGUF experts to disk loses them; load with offload_layers = 'auto' instead."
                )
            if data.dtype != torch.uint8 or data.dim() != 3:
                raise ValueError("Unsloth: a GGUF expert stack must be uint8 (E, N, row_bytes)")
            E, N, nbytes = data.shape
            if nbytes != _expert_row_bytes(ggml_type, int(packed_cols)):
                raise ValueError(
                    f"Unsloth: GGUF {_expert_type_name(ggml_type)} expert rows of "
                    f"{packed_cols} columns take {_expert_row_bytes(ggml_type, int(packed_cols))} bytes, got {nbytes}"
                )
            param = torch.Tensor._make_subclass(cls, data, False)
            param.ggml_type = int(ggml_type)
            param.packed_cols = int(packed_cols)
            # `packed_scales`: the file's optional per-expert scale (llama.cpp `<name>.scale`, fp32 (E,)), else empty.
            scales = kwargs.get("packed_scales")
            if scales is None or scales.numel() == 0:
                scales = torch.empty((0,), dtype = torch.float32, device = data.device)
            elif scales.numel() != E:
                raise ValueError(
                    f"Unsloth: a GGUF expert stack of {E} experts takes {E} weight scales, got {scales.numel()}"
                )
            param.packed_scales = scales.reshape(-1).to(torch.float32)
            param.packed_global = None
            # Logical (E, in, out) is the transpose of the file's (E, out, in) rows.
            param.packed_transposed = bool(kwargs.get("packed_transposed", False))
            param.packed_dtype = kwargs.get("packed_dtype", torch.bfloat16)
            param.packed_global_mode = "divide"
            param._original_shape = torch.Size(
                (E, int(packed_cols), N) if param.packed_transposed else (E, N, int(packed_cols))
            )
            if param.packed_symbolic_ints:
                param._ggml_tag = _expert_type_tag(param.ggml_type, data.device)
                # Ignored under force_parameter_static_shapes; a block of mixed expert types needs it off.
                _maybe_mark_dynamic(param, 2)
            return param

        def packed_symbolic_values(self):
            if not torch.compiler.is_compiling():
                return [self.ggml_type]
            tag = self._ggml_tag
            if tag.device != self.device:
                # offload_layers may move `p.data`; re-create the tag so CUDA graphs never get a host input.
                tag = _move_expert_type_tag(self)
            return [tag.shape[0]]

        def _companions(self):
            tag = self.__dict__.get("_ggml_tag")
            if tag is not None and tag.device != self.device and self.data.dim() == 3:
                self._ggml_tag = _expert_type_tag(self.ggml_type, self.device)
            return super()._companions()

        def packed_dims(self):
            E = self._original_shape[0]
            N = self._original_shape[2 if self.packed_transposed else 1]
            return E, N, self.packed_cols

        def packed_grouped_mm(self, x, counts, transpose_b):
            """The zoo's hook for a stack's own grouped GEMM (frozen base, forward and dX); None declines."""
            # Eager ops cover torch < 2.14 and ROCm torch 2.11, where gguf_ops() is the torch reference.
            grouped = gguf_ops().grouped_mm or gguf_eager_ops().grouped_mm
            if grouped is None:
                return None
            E, N, _ = self.data.shape
            blocks = self.as_subclass(torch.Tensor)
            scales, _ = self._companions()
            shape = (E, N, self.packed_cols)
            if _type_halves(self.ggml_type) is not None:
                if scales.numel():
                    return None
                return self._halves_grouped_mm(grouped, x, blocks, shape, counts, transpose_b)
            if not scales.numel():
                return grouped(x, blocks, self.ggml_type, shape, counts, transpose_b)
            # (s_e x) @ W_e = x @ (s_e W_e) in both directions; scaling the fp16 output could overflow.
            rows = torch.repeat_interleave(
                scales, counts.to(scales.device), output_size = x.shape[0]
            ).to(x.device)
            if x.dtype != torch.float16:
                x = _gguf_scale_expert_rows(x, rows)
                return grouped(x, blocks, self.ggml_type, shape, counts, transpose_b)
            # Scale fp16 rows by 2^-p so |s_e x| < 2^15; lift near-subnormal rows within the L1 bound; undo by 2^p.
            lo, hi = torch.aminmax(x, dim = 1)
            magnitude = torch.maximum(lo.abs(), hi.abs()).float()
            exponent = torch.frexp(magnitude * rows).exponent
            lower = torch.clamp(exponent - 15, min = 0)
            bounds = self._lift_bounds(transpose_b)
            if bounds is None:
                p = lower
            else:
                bound = torch.repeat_interleave(
                    bounds.to(x.device), counts.to(x.device), output_size = x.shape[0]
                )
                target = torch.clamp(32768.0 / bound, max = 2.0**-6)
                lift = torch.clamp(exponent - torch.frexp(target).exponent + 1, max = 0)
                p = torch.where(lower > 0, lower, lift)
            post = torch.ldexp(torch.ones_like(rows), p)
            out = grouped(
                _gguf_scale_expert_rows(x, rows / post),
                blocks,
                self.ggml_type,
                shape,
                counts,
                transpose_b,
            )
            return None if out is None else _gguf_scale_expert_rows(out, post)

        def _halves(self, codes):
            """[(ggml type, that half's own blocks)] of a stack whose gate and up rows differ in type."""
            return [(t, half.contiguous()) for t, half in self._half_views(codes)]

        def _half_views(self, codes):
            """Strided views where the halves lie; gguf_grouped_mm copies if it has to."""
            half = codes.shape[1] // 2
            return [
                (t, codes[:, i * half : (i + 1) * half, : _ref.row_bytes(t, self.packed_cols)])
                for i, t in enumerate(_type_halves(self.ggml_type))
            ]

        def _halves_grouped_mm(self, grouped, x, blocks, shape, counts, transpose_b):
            E, N, K = shape
            # Rows are [gate; up]: x @ W^T (M, N) joins the halves' outputs, x @ W (M, K) sums them.
            parts = []
            for i, (t, half) in enumerate(self._half_views(blocks)):
                inp = x if transpose_b else x[:, i * (N // 2) : (i + 1) * (N // 2)].contiguous()
                out = grouped(inp, half, t, (E, N // 2, K), counts, transpose_b)
                if out is None:
                    return None
                parts.append(out)
            return torch.cat(parts, dim = -1) if transpose_b else parts[0].add_(parts[1])

        def _lift_bounds(self, transpose_b):
            """Per expert, the largest L1 norm of an unscaled reduced row (fp32 (E,)); None during CUDA graph capture."""
            cache = self.__dict__.setdefault("_unsloth_lift_bounds", {})
            if transpose_b in cache:
                return cache[transpose_b]
            if self.is_cuda and torch.cuda.is_current_stream_capturing():
                return None
            E, N, _ = self.data.shape
            codes = self.as_subclass(torch.Tensor)
            rows = torch.empty((E,), dtype = torch.float32, device = self.device)
            cols = torch.empty((E,), dtype = torch.float32, device = self.device)
            for e in range(E):
                w = (
                    gguf_ops()
                    .dequantize(
                        codes[e : e + 1], self.ggml_type, (1, N, self.packed_cols), torch.float32
                    )[0]
                    .abs()
                )
                rows[e] = w.sum(1).max()
                cols[e] = w.sum(0).max()
            cache[True], cache[False] = rows, cols
            return cache[transpose_b]

        def copy_(
            self,
            src,
            non_blocking = False,
        ):
            # Stale bounds would let a lift overflow.
            self.__dict__.pop("_unsloth_lift_bounds", None)
            return super().copy_(src, non_blocking = non_blocking)

        def _init_kwargs(self):
            kwargs = super()._init_kwargs()
            kwargs.update(ggml_type = self.ggml_type, packed_cols = self.packed_cols)
            return kwargs

        def to(self, *args, **kwargs):
            if self.data.numel() == 0:
                # Evicted by offload_layers: the swapper's host copy places it; a rebuild would refuse the placeholder.
                return self
            return super().to(*args, **kwargs)

        def _evicted_shell(self, data):
            # The base class's rebuild would refuse this empty placeholder.
            shell = torch.Tensor._make_subclass(type(self), data, False)
            shell.__dict__.update(self.__dict__)
            return shell

        def detach(self):
            # state_dict detaches every param, so Trainer checkpoints reach evicted stacks.
            if self.data.numel() == 0:
                return self._evicted_shell(torch.Tensor.detach(self))
            return super().detach()

        def __deepcopy__(self, memo):
            if self.data.numel() == 0:
                shell = self._evicted_shell(self.data.clone())
                shell.packed_scales = self.packed_scales.clone()
                if self.packed_global is not None:
                    shell.packed_global = self.packed_global.clone()
                return shell
            return super().__deepcopy__(memo)

        def _decode(
            self,
            codes,
            scales,
            glob,
            dtype,
            transpose,
            token_counts,
            out = None,
        ):
            E, N, _ = codes.shape
            if _type_halves(self.ggml_type) is not None:
                scaled = scales is not None and scales.numel()
                wide = torch.float32 if scaled else dtype
                dense = torch.cat(
                    [
                        gguf_ops().dequantize(half, t, (E, N // 2, self.packed_cols), wide)
                        for t, half in self._halves(codes)
                    ],
                    dim = 1,
                )
                if scaled:
                    dense = (dense * scales.to(dense.device).view(-1, 1, 1)).to(dtype)
            elif scales is not None and scales.numel():
                # The per-expert weight scale, applied in float32 and rounded once.
                dense = gguf_ops().dequantize(
                    codes, self.ggml_type, (E, N, self.packed_cols), torch.float32
                )
                dense = (dense * scales.to(dense.device).view(-1, 1, 1)).to(dtype)
            else:
                dense = gguf_ops().dequantize(
                    codes, self.ggml_type, (E, N, self.packed_cols), dtype
                )
            if transpose:
                dense = dense.transpose(-2, -1).contiguous()
            if out is not None:
                return out.copy_(dense)
            return dense

        def nbytes_packed(self):
            return self.data.numel()

        def __repr__(self):
            return (
                f"GgufExpertParam({_expert_type_name(self.ggml_type)}, "
                f"logical_shape={tuple(self._original_shape)}, device={self.device})"
            )

    # Pickled by reference: name it as the module attribute `__getattr__` serves.
    GgufExpertParam.__module__ = __name__
    GgufExpertParam.__qualname__ = "GgufExpertParam"
    return GgufExpertParam


def __getattr__(name):
    if name == "GgufExpertParam":
        cls = gguf_expert_param_class()
        if cls is not None:
            return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def gguf_packed_requested(kwargs):
    """Pop `gguf_packed` from the from_pretrained kwargs; True when a packed GGUF load is asked for."""
    value = kwargs.pop(GGUF_PACKED_KWARG, None)
    if value is None:
        value = os.environ.get("UNSLOTH_GGUF_PACKED", "0").strip().lower() in ("1", "true", "yes")
    return bool(value) and bool(kwargs.get("gguf_file"))


def gguf_packed_supported():
    """None if this transformers can keep GGUF blocks packed, else the reason it cannot."""
    try:
        import transformers
        from packaging.version import Version

        if Version(transformers.__version__.split("+")[0]) < Version(GGUF_PACKED_MIN_TRANSFORMERS):
            return f"transformers {transformers.__version__} is older than {GGUF_PACKED_MIN_TRANSFORMERS}"
        import transformers.integrations.gguf.utils  # noqa: F401
        import transformers.quantizers.quantizer_gguf  # noqa: F401
    except Exception as error:
        return f"transformers has no GGUF quantizer ({error})"
    return None


def gguf_packed_quantization_config():
    from transformers import GgufConfig

    config = GgufConfig(dequantize = False)
    config._unsloth_gguf_packed = True
    return config


_HUB_OPTIONS = contextvars.ContextVar("_unsloth_gguf_hub_options", default = (False, None))


def check_gguf_packed_request(
    kwargs,
    full_finetuning = False,
    fast_inference = False,
    load_in_fp8 = False,
    qat_scheme = None,
    token = None,
    model_name = None,
    revision = None,
):
    """Validate a `gguf_packed` request; the flag stays in kwargs until `gguf_dequantize_kwargs` converts it."""
    # Every load passes here first: split shard fetches follow its local_files_only and token.
    _HUB_OPTIONS.set((bool(kwargs.get("local_files_only")), token))
    if not kwargs.get(GGUF_PACKED_KWARG):
        kwargs.pop(GGUF_PACKED_KWARG, None)
        return False
    if not kwargs.get("gguf_file"):
        raise ValueError(
            "Unsloth: `gguf_packed = True` keeps a GGUF file's blocks packed; pass the file as `gguf_file = ...`."
        )
    if kwargs.get("quantization_config") is not None:
        raise ValueError(
            "Unsloth: `gguf_packed = True` cannot be combined with a `quantization_config`."
        )
    refused = [
        name
        for name, on in (
            ("full_finetuning", full_finetuning),
            ("fast_inference", fast_inference),
            ("load_in_fp8", load_in_fp8),
            ("qat_scheme", qat_scheme is not None),
        )
        if on
    ]
    if refused:
        raise NotImplementedError(
            f"Unsloth: `gguf_packed = True` trains LoRA on a frozen packed base; it does not support "
            f"{', '.join(refused)}. Load without `gguf_packed` to dequantize the GGUF to 16-bit instead."
        )
    float8_training = kwargs.get("float8_training")
    if float8_training not in (None, False):
        # load_in_8bit = "int8" arrives here as float8_training = "int8_lora"; both need a 16-bit base.
        raise NotImplementedError(
            f"Unsloth: `gguf_packed = True` keeps the GGUF blocks as the frozen LoRA base; float8_training = "
            f"{float8_training!r} (the fp8 / int8 LoRA base, also load_in_8bit = 'int8') re-quantizes a 16-bit base "
            "instead. Drop it to train on the GGUF blocks, or load without `gguf_packed` (the GGUF dequantized to "
            "16-bit) to use it."
        )
    reason = gguf_packed_supported()
    if reason is not None:
        arch = _gguf_header_arch(
            model_name,
            kwargs["gguf_file"],
            token,
            revision,
            kwargs.get("cache_dir"),
            bool(kwargs.get("local_files_only")),
        )
        if arch in ("inkling2", "inkling2_loop"):  # 5.18 cannot load it either, dense or packed
            from ._transformers_minimum import transformers_minimum_error
            raise transformers_minimum_error("Inkling 2", "5.24.0")
        raise RuntimeError(
            f"Unsloth: `gguf_packed = True` needs transformers >= {GGUF_PACKED_MIN_TRANSFORMERS} ({reason}). "
            "Upgrade transformers, or load without `gguf_packed` to dequantize the GGUF to 16-bit."
        )
    return True


def _read_gguf_arch(file):
    # Converters write general.architecture first; older transformers lack a GGUF reader.
    import struct

    if file.read(4) != b"GGUF" or struct.unpack("<I", file.read(4))[0] < 2:
        return None
    _, kv_count = struct.unpack("<QQ", file.read(16))
    scalar = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    for _ in range(min(kv_count, 16)):
        key = file.read(struct.unpack("<Q", file.read(8))[0]).decode("utf-8", "replace")
        kind = struct.unpack("<I", file.read(4))[0]
        if kind == 8:
            value = file.read(struct.unpack("<Q", file.read(8))[0])
            if key == "general.architecture":
                return value.decode("utf-8", "replace")
        elif kind in scalar:
            file.read(scalar[kind])
        else:
            return None
    return None


def _gguf_header_arch(
    model_name,
    gguf_file,
    token = None,
    revision = None,
    cache_dir = None,
    local_files_only = False,
):
    """None when the architecture cannot be read cheaply (fails open)."""
    if not isinstance(model_name, (str, os.PathLike)) or not isinstance(gguf_file, str):
        return None
    try:
        name = os.fspath(model_name)
        path = os.path.join(name, gguf_file)
        if not os.path.isfile(path):
            from huggingface_hub import try_to_load_from_cache
            path = try_to_load_from_cache(name, gguf_file, cache_dir = cache_dir, revision = revision)
        if isinstance(path, str) and os.path.isfile(path):
            with open(path, "rb") as file:
                return _read_gguf_arch(file)
        from huggingface_hub import constants

        if local_files_only or constants.HF_HUB_OFFLINE or os.path.isdir(name):
            return None
        from huggingface_hub import HfFileSystem

        # Ranged reads: only the header leaves the Hub.
        remote = f"{name}@{revision}/{gguf_file}" if revision else f"{name}/{gguf_file}"
        with HfFileSystem(token = token).open(remote, "rb", block_size = 1 << 16) as file:
            return _read_gguf_arch(file)
    except Exception:
        return None


# A dense GGUF load dequantizes every tensor into host RAM before anything reaches the GPU.
_DENSE_HOST_SHARE = 0.9


def _host_available_bytes():
    try:
        from unsloth_zoo.memory_budget import host_memory_bytes
        return int(host_memory_bytes()[1])
    except Exception:
        pass
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:
        return 0


def _dense_gguf_host_bytes(paths, dtype_size = 2):
    """Host RAM bytes of a dense load: every tensor at 16 bits."""
    import math

    with _gguf_reader_types():
        header, _ = _merged_header(paths[0])
    return sum(math.prod(info.shape) for info in header.tensors) * dtype_size


def gguf_dense_load_goes_packed(
    model_name,
    kwargs,
    full_finetuning = False,
    fast_inference = False,
    load_in_fp8 = False,
    qat_scheme = None,
    token = None,
    revision = None,
):
    """Sets `gguf_packed = True` if kwarg and env leave it unset and a dense load would exceed host RAM; True if set."""
    gguf_file = kwargs.get("gguf_file")
    if not gguf_file or GGUF_PACKED_KWARG in kwargs or "UNSLOTH_GGUF_PACKED" in os.environ:
        return False
    if os.environ.get("UNSLOTH_GGUF_AUTO_PACKED", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    if full_finetuning or fast_inference or load_in_fp8 or qat_scheme is not None:
        return False
    if kwargs.get("quantization_config") is not None or kwargs.get("float8_training") not in (
        None,
        False,
    ):
        return False
    if gguf_packed_supported() is not None:
        return False
    available = _host_available_bytes()
    if available <= 0:
        return False
    try:
        # Fetching missing split shards reads these, before check_gguf_packed_request sets them.
        _HUB_OPTIONS.set((bool(kwargs.get("local_files_only")), token))
        hub_kwargs = {"token": token, "revision": revision}
        hub_kwargs.update(
            {k: kwargs.get(k) for k in ("cache_dir", "subfolder", "local_files_only")}
        )
        paths = _gguf_model_paths(model_name, gguf_file, hub_kwargs)
        need = _dense_gguf_host_bytes(paths)
        if need <= _DENSE_HOST_SHARE * available:
            return False
        arch = _gguf_architecture(paths[0])
        with _gguf_packed_patches():
            import transformers.integrations.gguf.gguf_conversion_mapping as mapping_module
            known = set(mapping_module.GGUF_ARCHS)
        if arch not in known:
            return False
    except Exception:
        return False
    kwargs[GGUF_PACKED_KWARG] = True
    print(
        f"Unsloth: dequantizing `{gguf_file}` would hold {need / 2**30:.1f} GiB in host RAM, but only "
        f"{available / 2**30:.1f} GiB is available, so it loads with gguf_packed = True (LoRA on the frozen GGUF "
        "blocks). Pass gguf_packed = False to force the dense load."
    )
    return True


_AUTO_OFFLOAD_VRAM_SHARE = 0.6
# ROCm needs more room per GGUF byte: at 0.6 a 16 GB card can run out of memory in a LoRA step.
_AUTO_OFFLOAD_VRAM_SHARE_ROCM = 0.5
# AMD APUs, listed because some ROCm builds leave is_integrated 0 on Strix Halo.
_ROCM_APU_ARCHS = frozenset(
    (
        "gfx90c",
        "gfx1033",
        "gfx1035",
        "gfx1036",
        "gfx1037",
        "gfx1103",
        "gfx1150",
        "gfx1151",
        "gfx1152",
        "gfx1153",
    )
)


def _rocm_unified_memory_device(device):
    """True when the HIP device shares host RAM (an APU or MI300A), or cannot be read."""
    try:
        props = torch.cuda.get_device_properties(device)
    except Exception:
        return True
    if getattr(props, "is_integrated", 0):
        return True
    arch = str(getattr(props, "gcnArchName", "") or "").split(":")[0].strip().lower()
    if not arch or arch in _ROCM_APU_ARCHS:
        return True
    return "mi300a" in str(getattr(props, "name", "") or "").lower()


def gguf_packed_offload_default(
    model_name,
    kwargs,
    device_map = None,
    full_finetuning = False,
    fast_inference = False,
    use_gradient_checkpointing = "unsloth",
    token = None,
    revision = None,
):
    gguf_file = kwargs.get("gguf_file")
    if not gguf_file or not kwargs.get(GGUF_PACKED_KWARG):
        return False
    if kwargs.get("offload_layers") is not None or kwargs.get("block_swap_layers") is not None:
        return False
    if os.environ.get("UNSLOTH_GGUF_AUTO_OFFLOAD", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    if full_finetuning or fast_inference or not use_gradient_checkpointing:
        return False
    if isinstance(
        use_gradient_checkpointing, str
    ) and use_gradient_checkpointing.strip().lower() in (
        "false",
        "0",
        "no",
        "none",
        "off",
    ):
        return False
    try:
        if int(os.environ.get("WORLD_SIZE", "1")) > 1:
            return False
        from ._utils import block_swap_load_device
        from ._uma_safetensors import is_integrated_unified_memory_gpu

        device = block_swap_load_device(device_map)
        if device is None or is_integrated_unified_memory_gpu():
            return False
        # ROCm APUs share host RAM, so offloading layers frees nothing.
        share = _AUTO_OFFLOAD_VRAM_SHARE
        if getattr(torch.version, "hip", None):
            if _rocm_unified_memory_device(device):
                return False
            share = _AUTO_OFFLOAD_VRAM_SHARE_ROCM
        free = int(torch.cuda.mem_get_info(device)[0])
        hub_kwargs = {"token": token, "revision": revision}
        hub_kwargs.update(
            {k: kwargs.get(k) for k in ("cache_dir", "subfolder", "local_files_only")}
        )
        paths = _gguf_model_paths(model_name, gguf_file, hub_kwargs)
        need = sum(os.path.getsize(path) for path in paths)
    except Exception:
        return False
    if free <= 0 or need <= share * free:
        return False
    kwargs["offload_layers"] = "auto"
    print(
        f"Unsloth: `{gguf_file}` is {need / 2**30:.1f} GiB packed with {free / 2**30:.1f} GiB free on the GPU, so it "
        "loads with offload_layers = 'auto' (layers the GPU cannot hold stream from host RAM). Pass "
        "offload_layers = 0 or set UNSLOTH_GGUF_AUTO_OFFLOAD=0 to turn this off."
    )
    return True


_GGUF_CONFIG_SOURCE = contextvars.ContextVar("_unsloth_gguf_packed_config_source", default = None)
# Depth of open model loads, which may end out of order; tokenizer reads must not scan or fetch split shards.
_SCAN_GGUF_SPLITS = contextvars.ContextVar("_unsloth_scan_gguf_splits", default = 0)


@contextlib.contextmanager
def _scanning_gguf_splits():
    _SCAN_GGUF_SPLITS.set(_SCAN_GGUF_SPLITS.get() + 1)
    try:
        yield
    finally:
        _SCAN_GGUF_SPLITS.set(max(0, _SCAN_GGUF_SPLITS.get() - 1))


_GGUF_METADATA_MEMO = contextvars.ContextVar("_unsloth_gguf_metadata_memo", default = None)
_GGUF_METADATA_HOOKED = []


@contextlib.contextmanager
def _gguf_metadata_memo():
    _install_gguf_metadata_memo()
    _read_every_gguf_part()
    if _GGUF_METADATA_MEMO.get() is not None:
        yield
        return
    token = _GGUF_METADATA_MEMO.set({})
    try:
        yield
    finally:
        _GGUF_METADATA_MEMO.reset(token)


def _install_gguf_metadata_memo():
    if _GGUF_METADATA_HOOKED:
        return
    try:
        import transformers.modeling_gguf_pytorch_utils as module
        original = module.load_gguf_checkpoint
    except Exception:
        _GGUF_METADATA_HOOKED.append(None)
        return
    from .gguf_fast_metadata import (
        _open_reader,
        complete_gguf_config,
        copy_parsed,
        fast_load_gguf_checkpoint,
        fast_read_metadata,
        noting_metadata,
    )

    fast = fast_load_gguf_checkpoint(original) or original

    @functools.wraps(original)
    def load_gguf_checkpoint(
        gguf_checkpoint_path,
        return_tensors = False,
        *args,
        **kwargs,
    ):
        memo = _GGUF_METADATA_MEMO.get()
        if memo is None:
            return original(gguf_checkpoint_path, return_tensors, *args, **kwargs)
        if _SCAN_GGUF_SPLITS.get() and fast is not original:
            # _TensorsOfEveryPart opens the other parts, in the fast reader only.
            gguf_checkpoint_path = _first_gguf_part(gguf_checkpoint_path)
        parts = gguf_checkpoint_path
        if not isinstance(parts, list):
            parts = [parts]
        if return_tensors or args or kwargs:
            return fast(gguf_checkpoint_path, return_tensors, *args, **kwargs)
        try:
            stats = [(os.path.realpath(part), os.stat(part)) for part in parts]
            key = tuple((path, stat.st_size, stat.st_mtime_ns) for path, stat in stats)
        except (OSError, TypeError, ValueError):
            return fast(gguf_checkpoint_path, return_tensors)
        parsed = memo.get(key)
        if parsed is None:
            with noting_metadata() as notes:
                parsed = fast(gguf_checkpoint_path, return_tensors)
                if not notes:  # read by the gguf package's own reader
                    _open_reader(parts[0])
            complete_gguf_config(parsed["config"], notes)
            memo[key] = parsed
        # Callers edit the config dict they get: never hand out the kept one.
        return copy_parsed(parsed)

    module.load_gguf_checkpoint = load_gguf_checkpoint
    # transformers 4.57 binds the name at import: rebind modules that are already loaded.
    for name, other in list(sys.modules.items()):
        if (
            name.startswith("transformers.")
            and getattr(other, "load_gguf_checkpoint", None) is original
        ):
            try:
                other.load_gguf_checkpoint = load_gguf_checkpoint
            except Exception:
                pass
    # transformers >= 5.18 also reads metadata with its own reader.
    try:
        import transformers.integrations.gguf.reader as reader_module
        stock_read = reader_module._read_metadata
        reader_module._GGUF_VERSIONS, reader_module._read_string, reader_module._read_value
    except Exception:
        reader_module = None
    if reader_module is not None and not getattr(stock_read, "_unsloth_fast_gguf", False):
        fast_read = fast_read_metadata(stock_read, reader_module)

        @functools.wraps(stock_read)
        def _read_metadata(*args, **kwargs):
            if _GGUF_METADATA_MEMO.get() is None:
                return stock_read(*args, **kwargs)
            return fast_read(*args, **kwargs)

        _read_metadata._unsloth_fast_gguf = True
        reader_module._read_metadata = _read_metadata
    if reader_module is not None:
        from .gguf_fast_read import install_parallel_gguf_reads
        install_parallel_gguf_reads(reader_module)
    _GGUF_METADATA_HOOKED.append(original)


_AUTOCONFIG_HOOKED = []


def _install_autoconfig_hook():
    """In a GGUF load, AutoConfig reads the GGUF: the repo's config.json may name modules the GGUF lacks."""
    if _AUTOCONFIG_HOOKED:
        return
    from transformers import AutoConfig

    original = AutoConfig.from_pretrained

    @functools.wraps(original)
    def from_pretrained(pretrained_model_name_or_path, *args, **kwargs):
        source = _GGUF_CONFIG_SOURCE.get()
        if (
            source is not None
            and kwargs.get("gguf_file") is None
            and isinstance(pretrained_model_name_or_path, (str, os.PathLike))
            and os.fspath(pretrained_model_name_or_path) in source[0]
        ):
            kwargs["gguf_file"] = source[1]
        config = original(pretrained_model_name_or_path, *args, **kwargs)
        if kwargs.get("gguf_file") is not None:
            from ._utils import flush_gguf_dense_notes
            flush_gguf_dense_notes()
        return config

    AutoConfig.from_pretrained = from_pretrained
    _AUTOCONFIG_HOOKED.append(original)


_UNREADABLE_GGUF_ARCH = re.compile(
    r"GGUF (?:model with )?architecture '?([\w.-]+?)'? is not supported yet"
)


def packed_only_gguf_arch(error, stop = None):
    archs = None
    seen = set()
    # `stop`: the error the caller was already handling when the load began; not this load's.
    while error is not None and error is not stop and id(error) not in seen:
        seen.add(id(error))
        match = _UNREADABLE_GGUF_ARCH.search(str(error))
        if match is not None:
            archs = _packed_config_archs() if archs is None else archs
            if match.group(1) in archs:
                return match.group(1)
        error = error.__cause__ or error.__context__
    return None


def _packed_config_archs():
    try:
        from .gguf_packed_archs import EXTRA_GGUF_CONFIG_ARCHS
        return frozenset(EXTRA_GGUF_CONFIG_ARCHS)
    except Exception:
        pass
    # transformers < 5.18 cannot import the mappings, so read their names from the source.
    try:
        import ast
        with open(
            os.path.join(os.path.dirname(__file__), "gguf_packed_archs.py"), encoding = "utf-8"
        ) as file:
            tree = ast.parse(file.read())
        for node in tree.body:
            if (
                isinstance(node, ast.Assign)
                and any(getattr(t, "id", None) == "EXTRA_GGUF_CONFIG_ARCHS" for t in node.targets)
                and isinstance(node.value, ast.Dict)
            ):
                return frozenset(k.value for k in node.value.keys if isinstance(k, ast.Constant))
    except Exception:
        pass
    return frozenset()


def gguf_packed_retry_kwargs(
    error,
    kwargs,
    stop = None,
):
    if getattr(error, "_unsloth_transformers_minimum", False):
        return None  # the installed transformers lacks the model type: a packed load cannot help
    arch = packed_only_gguf_arch(error, stop)
    if arch is None:
        return None
    if arch.startswith("inkling2"):
        from .inkling2 import raise_if_inkling2_unsupported
        raise_if_inkling2_unsupported()  # a packed load would need transformers 5.24 too
    gguf_file = kwargs.get("gguf_file")
    what = (
        f"Unsloth: `{gguf_file}` is a `{arch}` GGUF. transformers cannot read this architecture's GGUFs, so "
        f"Unsloth loads it only with gguf_packed = True (LoRA on the GGUF's frozen packed blocks)"
    )
    if kwargs.get(GGUF_PACKED_KWARG) is False:
        raise ValueError(f"{what}; drop gguf_packed = False to load it.") from error
    refused = [
        name
        for name in ("full_finetuning", "fast_inference", "load_in_fp8", "qat_scheme")
        if kwargs.get(name) not in (None, False)
    ]
    if refused:
        raise NotImplementedError(
            f"{what}, which does not support {', '.join(refused)}. Train a LoRA without it."
        ) from error
    reason = gguf_packed_supported()
    if reason is not None:
        raise ImportError(
            f"{what}, which needs transformers >= {GGUF_PACKED_MIN_TRANSFORMERS} ({reason}).\n"
            f'Try `pip install --upgrade "transformers>={GGUF_PACKED_MIN_TRANSFORMERS}"`, then restart this session.'
        ) from error
    print(f"{what}: loading it with gguf_packed = True.")
    return {**kwargs, GGUF_PACKED_KWARG: True}


# transformers unpacks these wrongly: gemma4 loses shared KV layers and layer scales, gpt-oss its RoPE.
_MISREAD_UNPACKED_ARCHS = frozenset(("gemma4", "gpt-oss"))


def packed_kwargs_if_misread(
    model_name,
    kwargs,
    where,
    base = None,
):
    """`base` is the adapter's base model, which holds the GGUF: the adapter's revision and subfolder do not apply."""
    if kwargs.get(GGUF_PACKED_KWARG) or gguf_packed_supported() is not None:
        return kwargs
    if base:
        model_name, where = base, {**where, "revision": None, "subfolder": None}
    gguf_file = kwargs.get("gguf_file")
    if where.get("subfolder") and isinstance(gguf_file, str):
        gguf_file = f"{where['subfolder'].strip('/')}/{gguf_file}"
    arch = _gguf_header_arch(
        model_name,
        gguf_file,
        where.get("token"),
        where.get("revision"),
        where.get("cache_dir"),
        bool(where.get("local_files_only")),
    )
    if arch not in _MISREAD_UNPACKED_ARCHS:
        return kwargs
    error = ValueError(f"GGUF model with architecture {arch} is not supported yet.")
    return gguf_packed_retry_kwargs(error, kwargs) or kwargs


def _forget_load_probes():
    try:
        from .loader_utils import _LOAD_PROBE_MEMO
    except Exception:
        return
    memo = _LOAD_PROBE_MEMO.get()
    if memo is not None:
        memo.clear()


def _progress_bars_disabled():
    try:
        from huggingface_hub.utils import are_progress_bars_disabled
        return are_progress_bars_disabled()
    except Exception:
        return True


def _enable_progress_bars():
    try:
        from huggingface_hub.utils import enable_progress_bars
        enable_progress_bars()
    except Exception:
        pass


def _remember_gguf_load(
    model,
    gguf_file,
    subfolder = None,
    name = None,
    where = None,
    tokenizer = None,
    tokenizer_name = None,
):
    """Keep the `gguf_file` on `model`, so adapter saves record it for the reload."""
    try:
        packed = bool(is_gguf_packed_model(model))
        gguf_file = os.fspath(gguf_file)
        _drop_added_endoftext(model, tokenizer)
        if name is not None:
            _remember_gguf_tokenizer_source(
                model, name, gguf_file, where or {}, tokenizer, tokenizer_name or name
            )
        if subfolder:
            # Base-relative: a `subfolder` reload kwarg would also move where PEFT reads the adapter.
            gguf_file = f"{os.fspath(subfolder).replace(os.sep, '/').strip('/')}/{gguf_file}"
        model._unsloth_gguf_load_args = {"gguf_file": gguf_file, "gguf_packed": packed}
        from ._utils import track_added_rows

        track_added_rows(model)
    except Exception:
        return
    _install_adapter_gguf_record()


def _drop_added_endoftext(model, tokenizer):
    """transformers adds `<|endoftext|>` behind the last token of a Llama 3 GGUF, where the model has no row."""
    try:
        rows = model.get_input_embeddings().weight.shape[0]
        size = tokenizer.backend_tokenizer.get_vocab_size(with_added_tokens = False)
        # Only as the sole extra token: the helper drops every one, or leaves a gap that renumbers the rest.
        alone = size == rows and len(tokenizer) == rows + 1
        if alone and tokenizer.convert_ids_to_tokens(rows) == "<|endoftext|>":
            _drop_tokens_outside_the_gguf(tokenizer)
    except Exception:
        pass


def _remember_gguf_tokenizer_source(model, name, gguf_file, where, tokenizer, tokenizer_name):
    try:
        path = _gguf_model_paths(name, gguf_file, {**where, "local_files_only": True})[0]
        model._unsloth_gguf_tokenizer_source = os.path.abspath(os.fspath(path))
        # The tokenizer may come from the base or from an adapter folder saved without tokenizer.model.
        repos = {os.fspath(name), os.fspath(tokenizer_name)}
        _remember_gguf_sentencepiece(tokenizer, repos, path, where)
    except Exception:
        pass


_ADAPTER_GGUF_RECORD = "_unsloth_adapter_gguf_record"


def write_adapter_gguf_record(
    peft_model,
    save_directory,
    selected_adapters = None,
):
    import json

    # A fresh LoRA keeps the record on the base (PeftModel forwards reads), a reloaded adapter on the PeftModel.
    record = getattr(peft_model, "_unsloth_gguf_load_args", None)
    if not record:
        return []
    names = list(selected_adapters) if selected_adapters is not None else None
    if names is None:
        names = list(getattr(peft_model, "peft_config", None) or ()) or ["default"]
    written = []
    for name in names:
        directory = (
            os.fspath(save_directory) if name == "default" else os.path.join(save_directory, name)
        )
        if not os.path.isfile(os.path.join(directory, "adapter_config.json")):
            continue
        path = os.path.join(directory, ADAPTER_GGUF_RECORD)
        try:
            with open(path, "w", encoding = "utf-8") as f:
                json.dump(record, f, indent = 1, sort_keys = True)
            written.append(path)
        except Exception:
            continue
    return written


def _install_adapter_gguf_record():
    try:
        from peft import PeftModel
    except Exception:
        return
    save = PeftModel.save_pretrained
    if getattr(save, _ADAPTER_GGUF_RECORD, False):
        return

    signature = inspect.signature(save)

    @functools.wraps(save)
    def save_pretrained(self, save_directory, *args, **kwargs):
        out = save(self, save_directory, *args, **kwargs)
        given = signature.bind_partial(self, save_directory, *args, **kwargs).arguments
        if given.get("is_main_process", True):
            write_adapter_gguf_record(self, save_directory, given.get("selected_adapters"))
        return out

    setattr(save_pretrained, _ADAPTER_GGUF_RECORD, True)
    PeftModel.save_pretrained = save_pretrained


def gguf_packed_config_scope(fn):
    """Config for `gguf_file` loads comes from the GGUF: GGUF-only repos lack a usable config.json."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        model_name = kwargs.get("model_name", args[0] if args else None)
        if not isinstance(model_name, (str, os.PathLike)):
            return fn(*args, **kwargs)
        handling = sys.exc_info()[1]  # a caller's in-flight error is not this load's
        if not kwargs.get("gguf_file"):
            try:
                return fn(*args, **kwargs)
            except Exception as error:
                # Before the recorded GGUF retry: a failure of the retry would hide this error.
                raise_if_transformers_too_old_in_chain(error, handling)
                # The Hub's repo of the same name can be someone else's.
                if os.environ.get("UNSLOTH_USE_MODELSCOPE", "0") == "1" and not os.path.exists(
                    model_name
                ):
                    raise
                # An adapter trained on a GGUF records the file, as its base may hold only GGUFs.
                retry = recorded_gguf_retry_kwargs(model_name, kwargs)
                if retry is not None:
                    # The failed base config probe is memoized.
                    _forget_load_probes()
                    return wrapper(*args, **retry)
                hint = gguf_only_base_hint(
                    os.fspath(model_name),
                    kwargs.get("token"),
                    kwargs.get("revision"),
                    kwargs.get("cache_dir"),
                    bool(kwargs.get("local_files_only")),
                )
                if hint is None or hint in str(error):
                    raise
                raise ValueError(hint) from error
        # Read before the call: the loaders may change their kwargs.
        where = {
            k: kwargs.get(k)
            for k in ("revision", "token", "cache_dir", "local_files_only", "subfolder")
        }
        gguf_file, name = kwargs["gguf_file"], os.fspath(model_name)
        _install_autoconfig_hook()
        # Before the load: patch_saving_functions captures the bound save_pretrained of an adapter it reloads.
        _install_adapter_gguf_record()
        # A saved adapter loads its base by `base_model_name_or_path`, where the GGUF and its config are.
        names = {name}
        base = adapter_base(
            name,
            where["token"],
            where["revision"],
            where["cache_dir"],
            bool(where["local_files_only"]),
        )
        if base:
            names.add(base)
        kwargs = packed_kwargs_if_misread(name, kwargs, where, base)
        token = _GGUF_CONFIG_SOURCE.set((frozenset(names), gguf_file))
        scan = _scanning_gguf_splits()
        scan.__enter__()
        try:
            if kwargs.get(GGUF_PACKED_KWARG):
                with _extra_gguf_config_archs(), _gguf_metadata_memo():
                    loaded = fn(*args, **kwargs)
            else:
                from ._utils import _GGUF_DENSE_NOTES, flush_gguf_dense_notes

                bars_were_off = _progress_bars_disabled()
                notes = _GGUF_DENSE_NOTES.set([])
                try:
                    # A dense load builds its tokenizer from the same GGUF metadata: same pre-tokenizer splits.
                    with (
                        _extra_gguf_tokenizer_overrides(),
                        _gguf_metadata_memo(),
                        reading_whole_gguf(),
                    ):
                        loaded = fn(*args, **kwargs)
                    flush_gguf_dense_notes()
                except Exception as error:
                    # Name the transformers minimum before any retry.
                    raise_if_transformers_too_old_in_chain(error, handling)
                    packed = gguf_packed_retry_kwargs(error, kwargs, handling)
                    if packed is None:
                        flush_gguf_dense_notes()
                        raise
                    # The failed probe left the loader's progress bars off, and its config errors memoized.
                    if not bars_were_off:
                        _enable_progress_bars()
                    _forget_load_probes()
                    _GGUF_DENSE_NOTES.reset(notes)
                    notes = None
                    with _extra_gguf_config_archs(), _gguf_metadata_memo():
                        loaded = fn(*args, **packed)
                finally:
                    if notes is not None:
                        _GGUF_DENSE_NOTES.reset(notes)
        except Exception as error:
            raise_if_transformers_too_old_in_chain(error, handling)
            raise
        finally:
            scan.__exit__(None, None, None)
            _GGUF_CONFIG_SOURCE.reset(token)
        model, tokenizer = loaded[:2] if isinstance(loaded, tuple) else (loaded, None)
        restore_gguf_rope_freqs(model, name, gguf_file, **where)
        _remember_gguf_load(model, gguf_file, where["subfolder"], name, where, tokenizer)
        return loaded

    return wrapper


def _llama3_rope_factors(
    inv_freq,
    factor,
    low = 1.0,
    high = 4.0,
    context = 8192,
):
    """What llama.cpp's converter stores in `rope_freqs.weight` for Llama 3 scaling, or None without scaling."""
    import math

    factors = []
    for freq in inv_freq.tolist():
        wavelength = 2 * math.pi / freq
        if wavelength < context / high:
            factors.append(1.0)
        elif wavelength > context / low:
            factors.append(factor)
        else:
            smooth = (context / wavelength - low) / (high - low)
            factors.append(1 / ((1 - smooth) / factor + smooth))
    return torch.tensor(factors, dtype = torch.float32, device = "cpu")


def _read_gguf_rope_freqs(path):
    shards = tuple(gguf_split_paths(path))
    key = tuple(
        (os.path.realpath(shard), os.stat(shard).st_size, os.stat(shard).st_mtime_ns)
        for shard in shards
    )
    factors = _read_gguf_rope_freqs_of(key)
    return None if factors is None else factors.clone()


@functools.lru_cache(maxsize = 8)
def _read_gguf_rope_freqs_of(key):
    # transformers' own reader refuses a file with any ggml type it cannot keep packed.
    import numpy as np
    from .gguf_fast_metadata import _open_reader

    for shard, _, _ in key:
        for tensor in _open_reader(shard).tensors:
            if tensor.name == "rope_freqs.weight" and int(tensor.tensor_type) == 0:
                return torch.from_numpy(np.array(tensor.data, dtype = np.float32).reshape(-1))
    return None


def _gguf_llama3_rope(
    model_name,
    gguf_file,
    theta,
    quiet = False,
    **hub_kwargs,
):
    """(factors, unscaled inv_freq, factor) of the Llama 3 scaling in `rope_freqs.weight`, else None."""
    subfolder = hub_kwargs.get("subfolder") or ""
    try:
        path = os.path.join(model_name, subfolder, gguf_file)
        if not os.path.isfile(path):
            from transformers.utils import cached_file
            path = cached_file(model_name, gguf_file, **_pinned_hub_kwargs(model_name, hub_kwargs))
        factors = _read_gguf_rope_freqs(path)
    except Exception as error:
        if not quiet:
            print(f"Unsloth: could not read the RoPE scaling of {gguf_file} ({error}).")
        return None
    if factors is None or bool((factors == 1).all()):
        return None
    dim = 2 * factors.numel()
    base_inv_freq = 1.0 / (
        theta ** (torch.arange(0, dim, 2, dtype = torch.int64, device = "cpu").float() / dim)
    )
    scaling = float(factors.max())
    if not torch.allclose(factors, _llama3_rope_factors(base_inv_freq, scaling), rtol = 1e-3):
        if not quiet:
            print(
                f"Unsloth: {gguf_file} carries RoPE frequency factors that are not Llama 3 scaling; they are not "
                "applied, so this model runs with unscaled RoPE."
            )
        return None
    return factors, base_inv_freq, scaling


def gguf_native_rope_type(config, model_name, gguf_file, **hub_kwargs):
    """Native rope type ("llama3") or None; call before extending the window, which would otherwise pick linear."""
    if not gguf_file or not isinstance(model_name, (str, os.PathLike)):
        return None
    config = config.get_text_config() if hasattr(config, "get_text_config") else config
    if getattr(config, "model_type", None) != "llama":
        return None
    parameters = getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None)
    parameters = parameters if isinstance(parameters, dict) else {}
    if parameters.get("rope_type", parameters.get("type", "default")) != "default":
        return None
    theta = float(parameters.get("rope_theta") or getattr(config, "rope_theta", 10000.0))
    hub_kwargs = {k: v for k, v in hub_kwargs.items() if v is not None}
    # Quiet: restore_gguf_rope_freqs reads the same file after the load and reports any problem once.
    found = _gguf_llama3_rope(os.fspath(model_name), gguf_file, theta, quiet = True, **hub_kwargs)
    return None if found is None else "llama3"


def restore_gguf_rope_freqs(model, model_name, gguf_file, **hub_kwargs):
    """Restore the Llama 3 RoPE scaling a GGUF keeps only in `rope_freqs.weight`, which transformers drops."""
    if model is None or getattr(model, "_unsloth_gguf_rope_restored", False):
        return False
    config = getattr(model, "config", None)
    config = config.get_text_config() if hasattr(config, "get_text_config") else config
    if getattr(config, "model_type", None) != "llama":
        return False
    parameters = getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None)
    parameters = parameters if isinstance(parameters, dict) else {}
    if parameters.get("rope_type", parameters.get("type", "default")) != "default":
        return False  # the repo's own config.json names the scaling
    peft_configs = getattr(model, "peft_config", None)
    if isinstance(peft_configs, dict) and peft_configs:
        # A saved adapter was named: the GGUF sits with its base, and `revision` is the adapter's.
        adapter = next(iter(peft_configs.values()))
        base = getattr(adapter, "base_model_name_or_path", None)
        if base:
            model_name = os.fspath(base)
            hub_kwargs["revision"] = getattr(adapter, "revision", None)
    theta = float(parameters.get("rope_theta") or getattr(config, "rope_theta", 10000.0))
    found = _gguf_llama3_rope(model_name, gguf_file, theta, **hub_kwargs)
    if found is None:
        return False
    factors, base_inv_freq, scaling = found
    llama3 = dict(
        rope_type = "llama3",
        factor = scaling,
        low_freq_factor = 1.0,
        high_freq_factor = 4.0,
        original_max_position_embeddings = 8192,
    )
    if isinstance(getattr(config, "rope_parameters", None), dict):
        config.rope_parameters = {**config.rope_parameters, **llama3}
    else:
        config.rope_scaling = {**parameters, **llama3}
    target = base_inv_freq / factors
    for module in model.modules():
        old = getattr(module, "inv_freq", None)
        if not torch.is_tensor(old) or old.numel() != factors.numel():
            continue
        inv_freq = target
        if hasattr(module, "_unsloth_recompute_inv_freq"):
            # Unsloth's rotary embedding reads the (now llama3) config, and keeps a CPU copy for compiled code.
            inv_freq = module._unsloth_recompute_inv_freq()
            if not torch.allclose(inv_freq.float().cpu(), target, rtol = 1e-5):
                inv_freq = target
            module._unsloth_inv_freq_cpu = inv_freq.detach().float().cpu().clone()
        module.inv_freq = inv_freq.to(device = old.device, dtype = old.dtype)
        if torch.is_tensor(getattr(module, "original_inv_freq", None)):
            module.original_inv_freq = module.inv_freq.clone()
        if hasattr(module, "rope_type"):
            module.rope_type = "llama3"
        for index, cached in enumerate(getattr(module, "multi_gpu_cos_cached", None) or ()):
            if cached is not None:
                module._set_cos_sin_cache(
                    seq_len = module.current_rope_size,
                    device = cached.device,
                    dtype = cached.dtype,
                )
    model._unsloth_gguf_rope_restored = True
    return True


def _shared_patches(install):
    """Installs on first open, restores on last close, so overlapping loads never restore out of order."""
    lock = threading.RLock()
    state = {"open": 0, "installed": None}

    @functools.wraps(install)
    @contextlib.contextmanager
    def shared():
        with lock:
            if state["open"] == 0:
                installed = install()
                installed.__enter__()
                state["installed"] = installed
            state["open"] += 1
        try:
            yield
        finally:
            with lock:
                state["open"] -= 1
                if state["open"] == 0:
                    installed, state["installed"] = state["installed"], None
                    installed.__exit__(None, None, None)

    return shared


@_shared_patches
@contextlib.contextmanager
def _extra_gguf_config_archs():
    """Within: transformers' GGUF config reader also knows EXTRA_GGUF_CONFIG_ARCHS."""
    try:
        import transformers.integrations.gguf.gguf_config_mapping as config_module
        from .gguf_packed_archs import EXTRA_GGUF_CONFIG_ARCHS
        table = config_module.GGUF_CONFIG_ARCHS
    except Exception:
        # transformers without the fast GGUF reader: the request is refused with its own message later.
        yield
        return
    added = [arch for arch in EXTRA_GGUF_CONFIG_ARCHS if arch not in table]
    for arch in added:
        table[arch] = EXTRA_GGUF_CONFIG_ARCHS[arch]
    _split_aware_gguf_metadata()
    try:
        with _extra_gguf_tokenizer_overrides():
            yield
    finally:
        for arch in added:
            table.pop(arch, None)


@_shared_patches
@contextlib.contextmanager
def _extra_gguf_tokenizer_overrides():
    """Within: transformers knows our extra pre-tokenizer splits and keeps raw byte-level special tokens whole."""
    tokenizer_module = _gguf_tokenizer_mapping()
    if tokenizer_module is None:
        yield
        return
    splits = getattr(tokenizer_module, "GGUF_PRE_TOKENIZER_SPLITS", None)
    added_splits, wrapped = [], None
    if splits is not None:
        from .gguf_packed_archs import EXTRA_GGUF_PRE_TOKENIZER_SPLITS

        added_splits = [name for name in EXTRA_GGUF_PRE_TOKENIZER_SPLITS if name not in splits]
        for name in added_splits:
            splits[name] = EXTRA_GGUF_PRE_TOKENIZER_SPLITS[name]
        original = getattr(tokenizer_module, "set_split_regex", None)
        if original is not None and not hasattr(original, "_unsloth_split_regex"):
            wrapped = original
            tokenizer_module.set_split_regex = _with_extra_splits(original, splits)
    restore_source_hooks = _install_gguf_tokenizer_source_hooks(tokenizer_module)
    wrapped_specials = None
    original_specials = getattr(tokenizer_module, "add_gguf_special_tokens", None)
    if original_specials is not None and not hasattr(original_specials, "_unsloth_raw_specials"):
        wrapped_specials = original_specials
        tokenizer_module.add_gguf_special_tokens = _with_raw_special_tokens(original_specials)
    try:
        yield
    finally:
        for name in added_splits:
            splits.pop(name, None)
        if wrapped is not None:
            tokenizer_module.set_split_regex = wrapped
        if wrapped_specials is not None:
            tokenizer_module.add_gguf_special_tokens = wrapped_specials
        restore_source_hooks()


_GGUF_TOKENIZER_HUB = contextvars.ContextVar("_unsloth_gguf_tokenizer_hub", default = None)


@contextlib.contextmanager
def _gguf_tokenizer_hub(
    repo,
    token = None,
    local_files_only = False,
    cache_dir = None,
):
    reset = _GGUF_TOKENIZER_HUB.set(
        {
            "repo": repo,
            "token": token,
            "local_files_only": bool(local_files_only),
            "cache_dir": cache_dir,
        }
    )
    try:
        yield
    finally:
        _GGUF_TOKENIZER_HUB.reset(reset)


def _install_gguf_tokenizer_source_hooks(tokenizer_module):
    package = sys.modules.get(tokenizer_module.__name__.rpartition(".")[0])
    read = getattr(tokenizer_module, "get_gguf_tokenizer", None)
    convert = getattr(tokenizer_module, "convert_gguf_tokenizer", None)
    if package is None or read is None or convert is None or hasattr(convert, "_unsloth_source"):
        return lambda: None

    @functools.wraps(read)
    def get_gguf_tokenizer(gguf_path, *args, **kwargs):
        architecture, tokenizer_dict, config = read(gguf_path, *args, **kwargs)
        tokenizer_dict["_unsloth_gguf_path"] = gguf_path
        return architecture, tokenizer_dict, config

    @functools.wraps(convert)
    def convert_gguf_tokenizer(architecture, tokenizer_dict, *args, **kwargs):
        backend, extra = convert(architecture, tokenizer_dict, *args, **kwargs)
        _apply_gguf_release_text_rules(backend, architecture, tokenizer_dict, tokenizer_module)
        pre = tokenizer_dict.get("pre_tokenizer_type")
        if pre and tokenizer_dict.get("tokenizer_type") == "gpt2":
            extra = {**(extra or {}), "unsloth_gguf_pre": pre}
        return backend, extra

    convert_gguf_tokenizer._unsloth_source = True
    # transformers imports both names from the package at every load.
    saved = [
        (m, getattr(m, "get_gguf_tokenizer"), getattr(m, "convert_gguf_tokenizer"))
        for m in (tokenizer_module, package)
    ]
    for module, _, _ in saved:
        module.get_gguf_tokenizer = get_gguf_tokenizer
        module.convert_gguf_tokenizer = convert_gguf_tokenizer

    def restore():
        for module, old_read, old_convert in saved:
            module.get_gguf_tokenizer, module.convert_gguf_tokenizer = old_read, old_convert

    return restore


def _set_gguf_sentencepiece_source(tokenizer, *sources):
    if _gguf_tokenizer_mapping() is None:
        return  # transformers 4 has no reader for the scores
    tokenizer._unsloth_gguf_sentencepiece_source = tuple(
        os.path.abspath(os.fspath(source)) for source in sources
    )
    _save_gguf_sentencepiece_models()


def _remember_gguf_sentencepiece(tokenizer, repos, gguf_path, where):
    """For a tokenizer read from `repos`, not its GGUF: tokenizer.model there wins over one rebuilt from the GGUF."""
    tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    repo = str(getattr(tokenizer, "name_or_path", ""))
    if hasattr(tokenizer, "_unsloth_gguf_sentencepiece_source") or repo not in repos:
        return
    file = "/".join(filter(None, (where.get("subfolder"), "tokenizer.model")))
    if os.path.isdir(repo):
        # Studio loads an adapter through a temporary folder that is gone at the export; the GGUF is not.
        _set_gguf_sentencepiece_source(tokenizer, os.path.join(repo, file), gguf_path)
        return
    from transformers.utils import has_file

    options = {k: where.get(k) for k in ("revision", "token", "cache_dir")}
    # The export downloads the original of a Hub repo.
    if not has_file(repo, file, local_files_only = bool(where.get("local_files_only")), **options):
        _set_gguf_sentencepiece_source(tokenizer, gguf_path)


def _save_gguf_sentencepiece_models():
    from transformers import PreTrainedTokenizerFast

    original = PreTrainedTokenizerFast._save_pretrained
    if hasattr(original, "_unsloth_gguf_sentencepiece"):
        return

    @functools.wraps(original)
    def _save_pretrained(self, save_directory, *args, **kwargs):
        files = original(self, save_directory, *args, **kwargs)
        path = os.path.join(os.fspath(save_directory), "tokenizer.model")
        try:
            # A file from an earlier save into this folder can belong to another tokenizer.
            if path not in files and write_gguf_sentencepiece_model(self, path + ".tmp"):
                os.replace(path + ".tmp", path)
                files = tuple(files) + (path,)
            if path not in files and _is_rebuilt_for_another_tokenizer(self, path):
                own = os.path.join(self.name_or_path or os.devnull, "tokenizer.model")
                if not os.path.isfile(own):
                    os.remove(path)
                elif not os.path.samefile(own, path):
                    shutil.copyfile(own, path)
        except Exception as error:
            print(
                f"Unsloth: WARNING: tokenizer.model could not be written from the GGUF ({error}); a GGUF exported "
                "from this folder can cut text in other places than the trained model."
            )
        return files

    _save_pretrained._unsloth_gguf_sentencepiece = True
    PreTrainedTokenizerFast._save_pretrained = _save_pretrained


def write_gguf_sentencepiece_model(tokenizer, path):
    """Write tokenizer.model: without it llama.cpp's converter scores all tokens the same, so text is cut wrong."""
    sources = getattr(tokenizer, "_unsloth_gguf_sentencepiece_source", ())
    source = next(filter(os.path.isfile, sources), None)
    if source is None:
        return False
    if os.path.basename(source) == "tokenizer.model":
        shutil.copyfile(source, path)
        return True
    from transformers.integrations.gguf.reader import read_gguf_metadata

    # The reader gives arrays of text as a count unless asked for them; numbers always come whole.
    metadata = read_gguf_metadata(source, ("tokenizer.ggml.tokens",))[0]
    tokens, scores, kinds = (
        metadata.get(f"tokenizer.ggml.{key}") for key in ("tokens", "scores", "token_type")
    )
    if metadata.get("tokenizer.ggml.model") != "llama" or not all(
        isinstance(x, (list, tuple)) for x in (tokens, scores, kinds)
    ):
        return False
    space_prefix = metadata.get("tokenizer.ggml.add_space_prefix") is not False
    if not space_prefix and not _converter_keeps_source_tokenizer():
        return False  # Gemma 2: from tokenizer.model alone the converter cuts runs of spaces differently
    if str(metadata.get("general.architecture")).startswith(("gemma3", "gemma-embedding")):
        return False  # As Gemma 2, but its converter reads tokenizer.json right when there is no tokenizer.model.
    kinds = list(kinds)
    if 2 not in kinds:
        # A GGUF may list the unknown token as control; sentencepiece needs exactly one unknown token.
        unknown = metadata.get("tokenizer.ggml.unknown_token_id")
        if not isinstance(unknown, int) or not 0 <= unknown < len(kinds):
            return False
        kinds[unknown] = 2
    # The converter writes a user-defined token's spaces plain; the sentencepiece model holds them escaped.
    tokens = [t.replace(" ", "\u2581") if kind == 4 else t for t, kind in zip(tokens, kinds)]
    vocab = tokenizer.get_vocab()
    names = {i: t for t, i in vocab.items()}
    for i, (token, kind) in enumerate(zip(tokens, kinds)):
        name = names.get(i, token)
        if kind == 4:
            name = name.replace(" ", "\u2581")
        if name != token:
            if kind == 1 and token in vocab:
                return False  # another tokenizer
            tokens[i] = name  # replaced by the user, as in an EOS remap
    if "" in tokens or len(set(tokens)) != len(tokens) or kinds.count(2) != 1:
        return False
    mark = _rebuilt_sentencepiece_mark(source)
    _write_sentencepiece_model(path, tokens, scores, kinds, space_prefix, mark)
    return True


def _converter_keeps_source_tokenizer():
    try:
        from unsloth_zoo import llama_cpp
    except Exception:
        return False
    return hasattr(llama_cpp, "_patch_source_tokenizer")


def _rebuilt_sentencepiece_mark(source = None):
    import hashlib
    name = b"" if source is None else hashlib.sha256(os.fsencode(source)).hexdigest().encode()
    return b"unsloth_gguf:" + name


def _is_rebuilt_for_another_tokenizer(tokenizer, path):
    if not os.path.isfile(path):
        return False
    with open(path, "rb") as f:
        data = f.read()
    # Its own file stays: with the GGUF gone it is the last copy of the scores.
    sources = getattr(tokenizer, "_unsloth_gguf_sentencepiece_source", ())
    own = any(_rebuilt_sentencepiece_mark(source) in data for source in sources)
    return _rebuilt_sentencepiece_mark() in data and not own


def _write_sentencepiece_model(path, tokens, scores, kinds, add_space_prefix, mark):
    """A sentencepiece `ModelProto` (BPE). GGUF's token types are sentencepiece's own numbers."""
    import struct

    def varint(value):
        out = bytearray()
        while value > 127:
            out.append(value & 127 | 128)
            value >>= 7
        out.append(value)
        return bytes(out)

    def field(number, data):
        return varint(number << 3 | 2) + varint(len(data)) + data

    def number(field_number, value):
        return varint(field_number << 3) + varint(int(value))

    unknown = kinds.index(2)
    # trainer_spec: 2 model_prefix (our mark), 3 model_type BPE, 4 vocab_size, 35 byte_fallback, 40 unk_id.
    trainer = (
        field(2, mark)
        + number(3, 2)
        + number(4, len(tokens))
        + number(35, kinds.count(6) == 256)
        + number(40, unknown)
    )
    normalizer = number(3, add_space_prefix) + number(4, False) + number(5, True)
    with open(path, "wb") as f:
        for token, score, kind in zip(tokens, scores, kinds):
            piece = (
                field(1, token.encode("utf-8"))
                + b"\x15"
                + struct.pack("<f", score)
                + number(3, kind)
            )
            f.write(field(1, piece))
        f.write(field(2, trainer) + field(3, normalizer))


# llama.cpp's converter reads this in the child process unsloth_zoo starts.
GGUF_SOURCE_TOKENIZER_ENV = "UNSLOTH_GGUF_SOURCE_TOKENIZER"


@contextlib.contextmanager
def gguf_source_tokenizer_for_export(model):
    path = getattr(model, "_unsloth_gguf_tokenizer_source", None)
    if not isinstance(path, str) or not os.path.isfile(path):
        yield
        return
    saved = os.environ.get(GGUF_SOURCE_TOKENIZER_ENV)
    os.environ[GGUF_SOURCE_TOKENIZER_ENV] = path
    try:
        yield
    finally:
        if saved is None:
            os.environ.pop(GGUF_SOURCE_TOKENIZER_ENV, None)
        else:
            os.environ[GGUF_SOURCE_TOKENIZER_ENV] = saved


def _apply_gguf_release_text_rules(backend, architecture, tokenizer_dict, tokenizer_module):
    from tokenizers import AddedToken, normalizers

    from .gguf_packed_archs import (
        EXTRA_GGUF_NFC,
        GGUF_PRE_TOKENIZER_CORRECTIONS,
        gguf_stripped_specials,
    )

    tokens = tokenizer_dict.get("tokens") or ()
    stripped, both_sides = gguf_stripped_specials(architecture, tokens)
    changed = [
        AddedToken(
            t.content, normalized = t.normalized, special = t.special, rstrip = True, lstrip = both_sides
        )
        for t in backend.get_added_tokens_decoder().values()
        if t.content in stripped
    ]
    if changed:
        backend.add_tokens(changed)
    if tokenizer_dict.get("tokenizer_type") != "gpt2":
        return
    pre = tokenizer_dict.get("pre_tokenizer_type")
    path = tokenizer_dict.get("_unsloth_gguf_path")
    metadata = _gguf_scalar_metadata(path)
    if backend.normalizer is None and (
        pre in EXTRA_GGUF_NFC or metadata.get("tokenizer.ggml.normalizer.nfc") is True
    ):
        backend.normalizer = normalizers.NFC()
    if not _knows_gguf_pre_tokenizer(pre, tokenizer_module):
        _use_original_text_rules(backend, pre, tokens, metadata, path)
        return
    if pre in GGUF_PRE_TOKENIZER_CORRECTIONS:
        backend.pre_tokenizer = _pre_tokenizer_from_json(GGUF_PRE_TOKENIZER_CORRECTIONS[pre])


def _pre_tokenizer_from_json(steps):
    import json
    from tokenizers import Tokenizer

    state = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": list(steps)},
        "post_processor": None,
        "decoder": None,
        "model": {"type": "BPE", "vocab": {}, "merges": []},
    }
    return Tokenizer.from_str(json.dumps(state)).pre_tokenizer


def _gguf_scalar_metadata(path):
    if not path:
        return {}
    try:
        from transformers.integrations.gguf.reader import read_gguf_metadata
        return read_gguf_metadata(path)[0]
    except Exception:
        return {}


def _original_tokenizer_repos(
    metadata,
    repo,
    path = None,
):
    names = []
    cached = re.search(r"models--([^/\\]+)--([^/\\]+)[/\\]snapshots[/\\]", str(path or ""))
    if cached:
        repo = "/".join(cached.groups())
    if isinstance(repo, str) and repo.count("/") == 1 and not os.path.exists(repo):
        if repo.lower().endswith("-gguf"):
            names.append(repo[: -len("-gguf")])
    match = re.fullmatch(
        r"https://huggingface\.co/([\w.-]+/[\w.-]+?)/?",
        str(metadata.get("general.base_model.0.repo_url") or ""),
    )
    if match and match.group(1) not in names:
        names.append(match.group(1))
    return names


def _original_tokenizers(metadata, path):
    """Yield (repo, its tokenizer.json) for each reachable or cached candidate; no code of the repo runs."""
    from huggingface_hub import hf_hub_download

    hub = _GGUF_TOKENIZER_HUB.get() or {}
    for repo in _original_tokenizer_repos(metadata, hub.get("repo"), path):
        try:
            yield (
                repo,
                hf_hub_download(
                    repo,
                    "tokenizer.json",
                    token = hub.get("token"),
                    cache_dir = hub.get("cache_dir"),
                    local_files_only = hub.get("local_files_only", False),
                ),
            )
        except Exception:
            continue


def _knows_gguf_pre_tokenizer(pre, tokenizer_module):
    from .gguf_packed_archs import (
        EXTRA_GGUF_PRE_TOKENIZER_SPLIT_SEQUENCES,
        EXTRA_GGUF_PRE_TOKENIZER_SPLITS,
        GPT2_SPLIT_GGUF_PRE_TOKENIZERS,
    )
    return any(
        pre in names
        for names in (
            getattr(tokenizer_module, "GGUF_PRE_TOKENIZER_SPLITS", ()),
            EXTRA_GGUF_PRE_TOKENIZER_SPLITS,
            EXTRA_GGUF_PRE_TOKENIZER_SPLIT_SEQUENCES,
            GPT2_SPLIT_GGUF_PRE_TOKENIZERS,
        )
    )


def _cache_original_tokenizer(path, token = None):
    tokenizer_module = _gguf_tokenizer_mapping()
    metadata = _gguf_scalar_metadata(path) if tokenizer_module is not None else {}
    if metadata.get("tokenizer.ggml.model") != "gpt2" or _knows_gguf_pre_tokenizer(
        metadata.get("tokenizer.ggml.pre"), tokenizer_module
    ):
        return
    with _gguf_tokenizer_hub(None, token):
        for _ in _original_tokenizers(metadata, path):
            pass


def _use_original_text_rules(backend, pre, tokens, metadata, path):
    from tokenizers import AddedToken, Tokenizer

    model = metadata.get("general.name") or os.path.basename(str(path or "")) or "this GGUF"
    problem = (
        f"Unsloth does not know its pre-tokenizer `{pre}`"
        if pre
        else "its header names no pre-tokenizer"
    )
    for repo, file in _original_tokenizers(metadata, path):
        try:
            original = Tokenizer.from_file(file)
        except Exception:
            continue
        if not _same_vocabulary(original, tokens):
            continue
        backend.normalizer = original.normalizer
        backend.pre_tokenizer = original.pre_tokenizer
        if hasattr(original.model, "ignore_merges") and hasattr(backend.model, "ignore_merges"):
            backend.model.ignore_merges = original.model.ignore_merges
        ours = {t.content: t for t in backend.get_added_tokens_decoder().values()}
        flagged = [
            AddedToken(
                t.content,
                normalized = ours[t.content].normalized,
                special = ours[t.content].special,
                lstrip = t.lstrip,
                rstrip = t.rstrip,
            )
            for t in original.get_added_tokens_decoder().values()
            if (t.lstrip or t.rstrip) and t.content in ours
        ]
        if flagged:
            backend.add_tokens(flagged)
        print(
            f"Unsloth: {model}: {problem}, so the text split is read from tokenizer.json of {repo}."
        )
        return
    print(
        f"Unsloth: WARNING: {model}: {problem}, and the original model's tokenizer.json could not be read. Text is "
        "split like GPT-2, so some words get other tokens than in the original model. Put the original tokenizer "
        "files in the folder of the GGUF and load that folder."
    )


def _same_vocabulary(original, tokens):
    vocab = original.get_vocab(with_added_tokens = False)
    return 0 < len(vocab) <= len(tokens) and all(
        tokens[i] == t for t, i in vocab.items() if i < len(tokens)
    )


def _gguf_tokenizer_mapping():
    try:
        from transformers.integrations.gguf import gguf_tokenizer_mapping
    except Exception:
        return None
    return gguf_tokenizer_mapping


def _with_raw_special_tokens(add_gguf_special_tokens):
    """Restore raw spelling, at the same id, of byte-level special tokens transformers skips; adds no ids."""

    @functools.wraps(add_gguf_special_tokens)
    def wrapper(tokenizer, tokenizer_dict):
        tokenizer = add_gguf_special_tokens(tokenizer, tokenizer_dict)
        if tokenizer_dict.get("tokenizer_type") == "gpt2":
            _add_raw_special_tokens(tokenizer, tokenizer_dict)
        return tokenizer

    wrapper._unsloth_raw_specials = True
    return wrapper


def _add_raw_special_tokens(tokenizer, tokenizer_dict):
    tokens, kinds = tokenizer_dict.get("tokens"), tokenizer_dict.get("token_type")
    if not isinstance(tokens, (list, tuple)) or not isinstance(kinds, (list, tuple)):
        return
    from transformers.convert_slow_tokenizer import bytes_to_unicode

    spelling = bytes_to_unicode()
    alphabet = set(spelling.values())
    # 3 is CONTROL, 4 is USER_DEFINED.
    raw = [
        (index, token, kind)
        for index, (token, kind) in enumerate(zip(tokens, kinds))
        if kind in (3, 4) and not set(token) <= alphabet
    ]
    if not raw:
        return
    import json
    from tokenizers import AddedToken, Tokenizer

    state = json.loads(tokenizer.backend_tokenizer.to_str())
    model = state.get("model") or {}
    vocab = model.get("vocab")
    if model.get("type") != "BPE" or not isinstance(vocab, dict):
        return
    # Keep a bytes spelling that a merge uses: renaming it would leave that merge without its token.
    produced = set()
    for merge in model.get("merges") or ():
        parts = merge.split(" ") if isinstance(merge, str) else merge
        produced.update(parts)
        produced.add("".join(parts))
    control, user_defined = [], []
    for index, token, kind in raw:
        as_bytes = "".join(spelling[byte] for byte in token.encode("utf-8"))
        if token in vocab or vocab.get(as_bytes) != index or as_bytes in produced:
            continue
        del vocab[as_bytes]
        vocab[token] = index
        (control if kind == 3 else user_defined).append(token)
    if not control and not user_defined:
        return
    tokenizer._tokenizer = Tokenizer.from_str(json.dumps(state))
    if control:
        tokenizer.add_special_tokens(
            {
                "additional_special_tokens": [
                    AddedToken(t, normalized = False, special = True) for t in control
                ]
            },
            replace_extra_special_tokens = False,
        )
    if user_defined:
        tokenizer.add_tokens([AddedToken(t, normalized = False, special = False) for t in user_defined])


def _with_extra_splits(set_split_regex, splits):
    """Adds split sequences and `ignore_merges`, which transformers' one-regex split table cannot hold."""
    from .gguf_packed_archs import (
        EXTRA_GGUF_IGNORE_MERGES,
        EXTRA_GGUF_PRE_TOKENIZER_SPLIT_SEQUENCES,
        EXTRA_GGUF_PREPENDED_BOS,
    )

    @functools.wraps(set_split_regex)
    def wrapper(tokenizer, tokenizer_dict):
        pre = tokenizer_dict.get("pre_tokenizer_type")
        sequence = EXTRA_GGUF_PRE_TOKENIZER_SPLIT_SEQUENCES.get(pre)
        if sequence is None or pre in splits:
            tokenizer = set_split_regex(tokenizer, tokenizer_dict)
        else:
            from tokenizers import Regex, pre_tokenizers
            tokenizer.backend_tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
                [pre_tokenizers.Split(Regex(split), behavior = "isolated") for split in sequence]
                + [pre_tokenizers.ByteLevel(add_prefix_space = False, use_regex = False)]
            )
        if pre in EXTRA_GGUF_IGNORE_MERGES:
            model = tokenizer.backend_tokenizer.model
            if hasattr(model, "ignore_merges"):
                model.ignore_merges = True
        bos = EXTRA_GGUF_PREPENDED_BOS.get(pre)
        bos_id = tokenizer.backend_tokenizer.token_to_id(bos) if bos else None
        if bos_id is not None:
            from tokenizers import processors
            tokenizer.backend_tokenizer.post_processor = processors.TemplateProcessing(
                single = f"{bos} $A", pair = f"{bos} $A $B", special_tokens = [(bos, bos_id)]
            )
        return tokenizer

    wrapper._unsloth_split_regex = True
    return wrapper


def _split_aware_gguf_metadata():
    """List every shard's tensor names, so lfm2moe's tie check sees the whole model. Stays, but acts only within
    `_scanning_gguf_splits`."""
    import sys

    try:
        import transformers.integrations.gguf  # noqa: F401
        package = sys.modules["transformers.integrations.gguf"]
        saved = getattr(package, "read_gguf_metadata")
    except Exception:
        return
    if getattr(saved, "_unsloth_every_part", False):
        return

    def read_gguf_metadata(gguf_path, *args, **kwargs):
        metadata, names = saved(gguf_path, *args, **kwargs)
        if not _SCAN_GGUF_SPLITS.get() or isinstance(gguf_path, list):  # a list names every part
            return metadata, names
        try:
            paths = gguf_split_paths(gguf_path)
        except Exception:
            # A missing shard is reported by the load itself.
            return metadata, names
        if len(paths) < 2 or paths[0] != os.fspath(gguf_path):
            return metadata, names
        # Only native config builders consume these names. The fallback reopens
        # the file with gguf.GGUFReader, which now sees every shard itself.
        archs = getattr(package, "GGUF_CONFIG_ARCHS", None)
        if archs is not None and metadata.get("general.architecture") not in archs:
            return metadata, names
        seen = set(names)
        extra = [
            entry[0]
            for path in paths[1:]
            for entry in _shard_table(path)[1]
            if entry[0] not in seen
        ]
        return metadata, tuple(names) + tuple(extra)

    read_gguf_metadata._unsloth_every_part = True
    setattr(package, "read_gguf_metadata", read_gguf_metadata)


_SPLIT_RE = None


def _first_gguf_part(path):
    """transformers >= 5.28 hands its readers a list with every part of a checkpoint, also for one file."""
    return path[0] if isinstance(path, (list, tuple)) and path else path


def gguf_split_paths(path):
    global _SPLIT_RE
    import re

    path = _first_gguf_part(path)
    if _SPLIT_RE is None:
        _SPLIT_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")
    match = _SPLIT_RE.match(os.fspath(path))
    if match is None:
        return [os.fspath(path)]
    stem, count = match.group(1), int(match.group(3))
    paths = [f"{stem}-{i:05d}-of-{count:05d}.gguf" for i in range(1, count + 1)]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        missing = _parts_not_on_hub(paths[0], missing) or _fetch_hub_snapshot_shards(missing)
    if missing:
        raise _missing_parts_error(path, count, missing)
    return paths


def _missing_parts_error(path, count, missing):
    return FileNotFoundError(
        f"Unsloth: the split GGUF {os.path.basename(os.fspath(path))} needs all {count} shards next to it; "
        f"missing {', '.join(os.path.basename(p) for p in missing[:3])}."
    )


_HUB_SNAPSHOT = r"^((.*)/models--([^/]+)--([^/]+)/snapshots/([^/]+)/)(.+)$"


def _hub_reads_allowed():
    from huggingface_hub.constants import HF_HUB_OFFLINE
    offline = os.environ.get("HF_HUB_OFFLINE", "0").lower() in ("1", "true", "yes", "on")
    return not (_HUB_OPTIONS.get()[0] or HF_HUB_OFFLINE or offline)


def _parts_not_on_hub(first, missing):
    """After a first part without tensors, the big downloads are still to come: ask for their names before them."""
    import struct

    found = re.match(_HUB_SNAPSHOT, os.path.abspath(first).replace("\\", "/"))
    if found is None or len(missing) < 2:  # a single part fails before its own download
        return []
    try:
        with open(first, "rb") as file:
            if struct.unpack("<4sIQ", file.read(16))[2] or not _hub_reads_allowed():
                return []
        from huggingface_hub import HfApi

        snapshot, _, owner, name, revision, _ = found.groups()
        files = {os.path.abspath(p).replace("\\", "/")[len(snapshot) :]: p for p in missing}
        infos = HfApi().get_paths_info(
            f"{owner}/{name}", list(files), revision = revision, token = _HUB_OPTIONS.get()[1]
        )
        there = {info.path for info in infos}
    except Exception:
        return []  # the download itself reports it
    return [path for file, path in files.items() if file not in there]


def _fetch_hub_snapshot_shards(missing):
    """A repo id load downloads only `gguf_file`, the first shard. Returns the shards still missing."""
    found = re.match(_HUB_SNAPSHOT, os.path.abspath(os.fspath(missing[0])).replace("\\", "/"))
    if found is None:
        return missing
    snapshot, cache_dir, owner, name, revision, _ = found.groups()
    try:
        from huggingface_hub import hf_hub_download
        if not _hub_reads_allowed():
            return missing
    except Exception:
        return missing
    token = _HUB_OPTIONS.get()[1]
    print(
        f"Unsloth: fetching {len(missing)} missing shard(s) of a split GGUF from {owner}/{name}: "
        f"{', '.join(os.path.basename(os.fspath(p)) for p in missing[:3])}."
    )
    still = []
    for path in missing:
        filename = os.path.abspath(os.fspath(path)).replace("\\", "/")[len(snapshot) :]
        try:
            hf_hub_download(
                f"{owner}/{name}", filename, revision = revision, cache_dir = cache_dir, token = token
            )
        except Exception as error:
            print(f"Unsloth: could not fetch {filename} ({type(error).__name__}: {error}).")
        if not os.path.exists(path):
            still.append(path)
    return still


def _shard_header(path, architecture):
    """GgufHeader.from_file rejects later split shards: gguf-split writes general.* only into the first."""
    from math import prod

    from transformers.integrations.gguf import reader

    try:
        return reader.GgufHeader.from_file(path)
    except ValueError as error:
        if "general.architecture" not in str(error):
            raise
    metadata, entries, pos = _shard_table(path)
    alignment = metadata.get("general.alignment", 32)
    infos = tuple(
        reader.TensorInfo(
            name, shape, ggml_type, offset, reader._byte_count(ggml_type, prod(shape), path)
        )
        for name, shape, ggml_type, offset in entries
    )
    return reader.GgufHeader(
        path, architecture, infos, (pos + alignment - 1) // alignment * alignment
    )


def _shard_table(path):
    import struct

    from transformers.integrations.gguf import reader

    blob = reader._mapped(path)
    _, tensor_count, kv_count = struct.unpack_from("<IQQ", blob, 4)
    pos, metadata = 24, {}
    for _ in range(kv_count):
        key, pos = reader._read_string(blob, pos)
        (value_type,) = struct.unpack_from("<I", blob, pos)
        metadata[key], pos = reader._read_value(blob, pos + 4, value_type)
    entries, pos = reader._read_tensor_table(blob, tensor_count, pos)
    return metadata, entries, pos


def _gguf_file_identities(path):
    try:
        identities = []
        for shard in gguf_split_paths(path):
            st = os.stat(shard)
            identities.append(
                (os.path.abspath(shard), (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns))
            )
        return identities
    except (OSError, TypeError, ValueError):
        return None


def _record_gguf_base(
    model,
    path,
    fused_rows = None,
    identities_before_load = None,
):
    """The streamed export copies tensors from these files, so they must be unchanged since before the load."""
    import re

    if not path:
        return
    try:
        shards = gguf_split_paths(path)
        identity = {
            "file": os.path.basename(os.fspath(path)),
            "size": sum(os.path.getsize(shard) for shard in shards),
        }
        if fused_rows:
            identity["fused"] = {name: list(rows) for name, rows in fused_rows.items()}
        # A Hub download is a symlink to blobs/<sha256 of the file>: its identity at no cost. Never hash it here.
        real = os.path.realpath(os.fspath(path)).replace("\\", "/")
        blob = real.rsplit("/", 1)[-1]
        if len(shards) == 1 and "/blobs/" in real and re.fullmatch(r"[0-9a-f]{64}", blob):
            identity["sha256"] = blob
    except Exception:
        return
    model._unsloth_gguf_base = identity
    # A file rewritten while it was read could mix two versions, so it is not recorded as a source.
    identities = _gguf_file_identities(path)
    if identities is not None and (
        identities_before_load is None
        or [stat for _, stat in identities] == [stat for _, stat in identities_before_load]
    ):
        model._unsloth_gguf_source = source = os.path.abspath(os.fspath(path))
        own = next((stat for shard, stat in identities if shard == source), identities[0][1])
        model._unsloth_gguf_source_mtime = own[3]
        model._unsloth_gguf_source_identity = own
        if len(identities) > 1:
            model._unsloth_gguf_shard_identities = identities
    try:
        from .gguf_stream_merge import dense_fingerprints
        model._unsloth_gguf_dense_fingerprints = dense_fingerprints(model)
    except Exception as error:
        model.__dict__.pop("_unsloth_gguf_dense_fingerprints", None)
        model._unsloth_gguf_dense_fingerprint_error = f"{type(error).__name__}: {error}"[:300]


def _gguf_field_value(field, gguf):
    kind = gguf.GGUFValueType(int(field.types[0]))
    if kind == gguf.GGUFValueType.STRING:
        return bytes(field.parts[field.data[0]]).decode("utf-8")
    if kind == gguf.GGUFValueType.ARRAY:
        if gguf.GGUFValueType(int(field.types[-1])) == gguf.GGUFValueType.STRING:
            return [bytes(field.parts[i]).decode("utf-8") for i in field.data]
        return [field.parts[i].tolist()[0] for i in field.data]
    return field.parts[field.data[0]].tolist()[0]


def stamp_lora_gguf_base(
    path,
    identity,
    base_model_id = None,
):
    """Name the base GGUF in the LoRA's metadata; returns False, file unchanged, when gguf cannot rewrite it."""
    stem = (
        identity["file"][: -len(".gguf")]
        if identity["file"].lower().endswith(".gguf")
        else identity["file"]
    )
    repo = None
    if (
        isinstance(base_model_id, str)
        and base_model_id.count("/") == 1
        and not os.path.exists(base_model_id)
    ):
        repo = base_model_id
    tmp = None
    try:
        import gguf
        import shutil
        import tempfile

        # Beside `path` so os.replace stays on one filesystem; a fixed name could be owned by another writer.
        fd, tmp = tempfile.mkstemp(
            prefix = "." + os.path.basename(os.fspath(path)) + ".",
            suffix = ".stamp",
            dir = os.path.dirname(os.path.abspath(os.fspath(path))),
        )
        os.close(fd)
        # In its own frame: memory maps of `path` close on return, as Windows needs before the replace.
        _write_stamped_gguf(gguf, path, tmp, identity, stem, repo)
        shutil.copymode(path, tmp)  # mkstemp creates 0600; keep the file's own mode
        os.replace(tmp, path)
        return True
    except Exception as error:
        if tmp is not None:
            try:
                os.remove(tmp)
            except OSError:
                pass
        if identity.get("fused"):
            raise RuntimeError(
                f"Unsloth: {identity['file']} stores fused tensors (attn_qkv_gate, ssm_beta_alpha, ...), so its LoRA "
                f"must target them by those names, and rewriting the LoRA GGUF failed ({type(error).__name__}: {error})."
            ) from error
        print(
            f"Unsloth: could not record the base GGUF in the LoRA GGUF's metadata ({type(error).__name__}: {error})."
        )
        return False


def _write_stamped_gguf(
    gguf,
    path,
    tmp,
    identity,
    stem,
    repo,
    fused = None,
):
    reader = gguf.GGUFReader(path)
    arch = _gguf_field_value(reader.fields["general.architecture"], gguf)
    writer = gguf.GGUFWriter(tmp, arch = arch, endianess = reader.endianess)
    alignment = reader.fields.get("general.alignment")
    if alignment is not None:
        # Writes the key too: without it a reader assumes 32 and misplaces every tensor.
        writer.add_custom_alignment(int(_gguf_field_value(alignment, gguf)))
    for field in reader.fields.values():
        name = field.name
        if name.startswith(
            ("GGUF.",) + (("general.base_model.", "adapter.unsloth.") if identity else ())
        ) or name in (
            "general.architecture",
            "general.alignment",
        ):
            continue
        kind = gguf.GGUFValueType(int(field.types[0]))
        sub_type = (
            gguf.GGUFValueType(int(field.types[-1])) if kind == gguf.GGUFValueType.ARRAY else None
        )
        writer.add_key_value(name, _gguf_field_value(field, gguf), kind, sub_type = sub_type)
    if identity is None:
        _write_lora_tensors(writer, _lora_tensors_on_fused_base(reader, fused, gguf))
        return
    writer.add_uint32("general.base_model.count", 1)
    writer.add_string("general.base_model.0.name", stem)
    if repo is not None:
        writer.add_string("general.base_model.0.repo_url", f"https://huggingface.co/{repo}")
    writer.add_string("adapter.unsloth.base_gguf", identity["file"])
    writer.add_uint64("adapter.unsloth.base_gguf.size", int(identity["size"]))
    if identity.get("sha256"):
        writer.add_string("adapter.unsloth.base_gguf.sha256", identity["sha256"])
    if repo is not None:
        writer.add_string("adapter.unsloth.base_gguf.repo", repo)
    _write_lora_tensors(writer, _lora_tensors_on_fused_base(reader, identity.get("fused"), gguf))


def _write_lora_tensors(writer, tensors):
    for name, data, kind in tensors:
        writer.add_tensor_info(name, data.shape, data.dtype, data.nbytes, kind)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for _, data, _ in tensors:
        # Bytes as stored: the writer swaps non-byte arrays to its order, so a big-endian file would swap twice.
        writer.write_tensor_data(data.reshape(-1).view("uint8"))
    writer.close()


_HF_FUSED_HALVES = {
    "qwen4exp": (
        ("attn_qkv_gate.weight", ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z"), True),
        ("ssm_beta_alpha.weight", ("linear_attn.in_proj_b", "linear_attn.in_proj_a"), True),
        (
            "hc_attn_down_inject.weight",
            (
                "attn_hyper_connection.input_mix_weight_down",
                "attn_hyper_connection.block_inject_weight",
            ),
            False,
        ),
        (
            "hc_ffn_down_inject.weight",
            (
                "mlp_hyper_connection.input_mix_weight_down",
                "mlp_hyper_connection.block_inject_weight",
            ),
            False,
        ),
    ),
    # Fused by llama.cpp converters from 2026-11-12; older published Qwen3.5 GGUFs keep them split.
    "qwen35": (
        ("attn_qkv_gate.weight", ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z"), True),
        ("ssm_beta_alpha.weight", ("linear_attn.in_proj_b", "linear_attn.in_proj_a"), True),
    ),
}
_HF_FUSED_HALVES["qwen35moe"] = _HF_FUSED_HALVES["qwen35"]  # fused by converters from 2026-12-17
_HF_FUSED_SIBLING_ARCHS = frozenset(("qwen35", "qwen35moe"))


def fused_lora_gguf_sibling(path):
    stem, ext = os.path.splitext(os.fspath(path))
    return f"{stem}-fused{ext or '.gguf'}"


def _hf_fused_rows(model, arch):
    import re

    halves = _HF_FUSED_HALVES.get(arch)
    if not halves:
        return {}
    modules = dict(model.named_modules())
    layers = {}
    for name in modules:
        match = re.fullmatch(r"(.*(?:^|\.)layers\.(\d+))", name)
        if match and "visual" not in name and "mtp" not in name:
            layers[int(match.group(2))] = match.group(1)

    def rows(module):
        module = getattr(module, "base_layer", module)
        value = getattr(module, "out_features", None)
        return int(value) if isinstance(value, int) else None

    fused = {}
    for index, prefix in sorted(layers.items()):
        linear = f"{prefix}.linear_attn" in modules
        for leaf, (first, second), linear_only in halves:
            if linear_only and not linear:
                continue
            pair = [rows(modules.get(f"{prefix}.{first}")), rows(modules.get(f"{prefix}.{second}"))]
            if None not in pair:
                fused[f"blk.{index}.{leaf}"] = pair
    return fused


def _gguf_arch_and_tensor_names(gguf, path):
    # Own frame: a field view keeps the file mapped, and Windows refuses os.replace on a mapped file.
    reader = gguf.GGUFReader(path)
    field = reader.fields.get("general.architecture")
    arch = str(_gguf_field_value(field, gguf)) if field is not None else None
    return arch, {str(t.name) for t in reader.tensors}


def fuse_hf_lora_gguf_halves(
    path,
    model,
    sibling = False,
):
    if os.environ.get("UNSLOTH_LORA_GGUF_FUSE", "1") == "0":
        return 0
    import gguf

    arch, names = _gguf_arch_and_tensor_names(gguf, path)
    if (arch in _HF_FUSED_SIBLING_ARCHS) != bool(sibling):
        return 0
    if sibling and any(
        name.split(".lora_")[0].split(".", 2)[-1] in _FUSED_ROW_SPLITS for name in names
    ):
        print(
            "Unsloth: this llama.cpp converter joined the LoRAs of attn_qkv / attn_gate or ssm_beta / ssm_alpha, so the "
            "LoRA GGUF does not load on base GGUFs that store them apart, such as Unsloth's Qwen3.5 GGUFs."
        )
    dest = fused_lora_gguf_sibling(path) if sibling else path
    if sibling:
        # Drop a sibling from an earlier save; it would pair stale weights with this split LoRA.
        try:
            os.remove(dest)
        except FileNotFoundError:
            pass
    fused = _hf_fused_rows(model, arch)
    if not fused:
        return 0

    def adapted(name):
        index, leaf = _block_leaf(name)
        return any(
            f"blk.{index}.{half.partition('.')[0]}.weight.lora_a" in names
            for half in _FUSED_ROW_SPLITS[leaf][:2]
        )

    fused = {name: rows for name, rows in fused.items() if adapted(name)}
    if not fused:
        return 0
    import shutil
    import tempfile

    fd, tmp = tempfile.mkstemp(
        prefix = "." + os.path.basename(os.fspath(dest)) + ".",
        suffix = ".fused",
        dir = os.path.dirname(os.path.abspath(os.fspath(dest))),
    )
    os.close(fd)
    try:
        _write_stamped_gguf(gguf, path, tmp, None, None, None, fused = fused)
        shutil.copymode(path, tmp)
        os.replace(tmp, dest)
    except Exception:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    return len(fused)


def _lora_tensors_on_fused_base(reader, fused, gguf):
    """Merge fused LoRA halves (llama.cpp refuses unknown names): stack A; B block-diagonal times (r1 + r2) / r_i."""
    import numpy as np

    out = [(t.name, t.data, t.tensor_type) for t in reader.tensors]
    if not fused:
        return out
    by_name = {t.name: t for t in reader.tensors}
    field = reader.fields.get("adapter.lora.alpha")
    alpha = float(_gguf_field_value(field, gguf)) if field is not None else 0.0
    merged = {}
    dropped = set()
    for fused_name, rows in fused.items():
        index, leaf = _block_leaf(fused_name)
        split = _FUSED_ROW_SPLITS.get(leaf)
        if split is None or len(rows) != 2:
            continue
        halves = []
        for half, half_rows in zip(split[:2], rows):
            stem = f"blk.{index}.{half.partition('.')[0]}"
            a, b = by_name.get(stem + ".weight.lora_a"), by_name.get(stem + ".weight.lora_b")
            if a is None and b is None:
                halves.append((None, None, half_rows))
                continue
            if a is None or b is None:
                raise ValueError(f"{stem}.weight has only one of lora_a / lora_b")
            factor_a = gguf.quants.dequantize(a.data, a.tensor_type).astype(np.float32)
            factor_b = gguf.quants.dequantize(b.data, b.tensor_type).astype(np.float32)
            if factor_b.shape[0] != half_rows or factor_a.shape[0] != factor_b.shape[1]:
                raise ValueError(
                    f"{stem}.weight LoRA {factor_b.shape} x {factor_a.shape} does not fit {half_rows} rows of {fused_name}"
                )
            halves.append((factor_a, factor_b, half_rows, a, b))
        present = [h for h in halves if h[0] is not None]
        if not present:
            continue
        rank = sum(h[0].shape[0] for h in present)
        factor_a = np.concatenate([h[0] for h in present], axis = 0)
        factor_b = np.zeros((sum(h[2] for h in halves), rank), dtype = np.float32)
        row = column = 0
        for h in halves:
            if h[0] is not None:
                r = h[0].shape[0]
                factor_b[row : row + h[2], column : column + r] = h[1] * (
                    rank / r if alpha else 1.0
                )
                column += r
            row += h[2]
        stem = fused_name[: -len(".weight")]
        first = present[0]
        merged[first[3].name] = [
            (f"{stem}.weight.lora_a",) + _lora_gguf_array(factor_a, first[3].tensor_type, gguf),
            (f"{stem}.weight.lora_b",) + _lora_gguf_array(factor_b, first[4].tensor_type, gguf),
        ]
        dropped.update(t.name for h in present for t in h[3:])
    tensors = []
    for entry in out:
        if entry[0] in merged:
            tensors += merged[entry[0]]
        elif entry[0] not in dropped:
            tensors.append(entry)
    return tensors


def _lora_gguf_array(array, kind, gguf):
    """Falls back to f16 when the factor's rows are not whole blocks."""
    try:
        return gguf.quants.quantize(array, kind), kind
    except Exception:
        kind = gguf.GGMLQuantizationType.F16
        return gguf.quants.quantize(array, kind), kind


def lora_gguf_base_note(identity):
    return (
        f"Unsloth: this LoRA was trained on the packed weights of {identity['file']} (recorded in the LoRA GGUF as "
        "adapter.unsloth.base_gguf). llama.cpp applies it to any GGUF of the same model, other quantizations "
        f"included, but it reproduces training exactly only on {identity['file']}: the LoRA also learned that file's "
        "rounding, so on another quantization expect small differences, and larger ones when either file is below "
        "4 bits."
    )


def _merged_header(path):
    """Offsets stay relative to each shard, so read a tensor through its shard's header."""
    from transformers.integrations.gguf.reader import GgufHeader

    paths = gguf_split_paths(path)
    headers = [GgufHeader.from_file(paths[0])]
    headers += [_shard_header(p, headers[0].architecture) for p in paths[1:]]
    owner = {info.name: header for header in headers for info in header.tensors}
    first = headers[0]
    if len(headers) == 1:
        return first, owner
    tensors = tuple(info for header in headers for info in header.tensors)
    return first._replace(tensors = tensors), owner


def _split_state_dict(owners, header):
    from transformers.integrations.gguf.reader import load_gguf_state_dict

    by_shard = {}
    for info in header.tensors:
        shard = owners[info.name]
        by_shard.setdefault(id(shard), (shard, []))[1].append(info)
    state_dict = {}
    for shard, infos in by_shard.values():
        state_dict.update(load_gguf_state_dict(shard._replace(tensors = tuple(infos))))
    return state_dict


def _arch_parameter_scales(arch):
    try:
        from .gguf_packed_archs import GGUF_ARCH_PARAMETER_SCALES
    except Exception:
        return None
    patterns = GGUF_ARCH_PARAMETER_SCALES.get(arch)
    if not patterns:
        return None
    import re

    return re.compile("|".join(patterns))


_GGML_NVFP4 = 40


def _weight_scale_tensors(header):
    """llama.cpp multiplies the matmul output by `.scale` (per tensor or per expert): effective weight scale * W."""
    by_name = {info.name: info for info in header.tensors}
    parameter_scales = _arch_parameter_scales(getattr(header, "architecture", None))
    scales = {}
    unknown = []
    for name, info in by_name.items():
        suffix = next((s for s in (".scale", ".input_scale") if name.endswith(s)), None)
        if suffix is None:
            continue
        if parameter_scales is not None and parameter_scales.search(name):
            continue
        weight = by_name.get(name[: -len(suffix)] + ".weight")
        if weight is None:
            continue
        if suffix == ".input_scale" and weight.ggml_type == _GGML_NVFP4:
            # ModelOpt's activation range, not a weight scale: llama.cpp ignores it.
            continue
        experts = weight.shape[0] if len(weight.shape) == 3 else 1
        numel = 1
        for dim in info.shape:
            numel *= dim
        if (
            suffix != ".scale"
            or info.ggml_type != 0
            or numel != experts
            or len(weight.shape) not in (2, 3)
        ):
            # llama.cpp applies per-channel and input scales too; skipping one computes a different function.
            unknown.append(f"{name} (shape {list(info.shape)}, ggml type {info.ggml_type})")
            continue
        scales[weight.name] = info
    if unknown:
        raise NotImplementedError(
            f"Unsloth: `gguf_packed = True` cannot apply {len(unknown)} GGUF weight scale tensor(s) of a layout it does "
            f"not know: {', '.join(unknown[:3])}. It folds an F32 scale per tensor or per expert only, and "
            "transformers' 16-bit GGUF load applies none. Load the original checkpoint instead."
        )
    return scales


def _read_scale(header, info):
    import numpy as np
    data = np.memmap(
        header.path,
        dtype = np.float32,
        mode = "r",
        offset = header.data_start + info.offset,
        shape = (info.nbytes // 4,),
    )
    return torch.from_numpy(np.array(data, dtype = np.float32))


def _weight_scale_targets(quantizer):
    """({parameter name: [(weight name, scale info, source pattern)]}, the renaming's converters)."""
    scales = getattr(quantizer, "_unsloth_weight_scales", None)
    if not scales:
        return {}, []
    import copy

    from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key

    mapping = copy.deepcopy(quantizer.mapping)
    renamings = [entry for entry in mapping if isinstance(entry, WeightRenaming)]
    converters = [entry for entry in mapping if isinstance(entry, WeightConverter)]
    targets = {}
    for weight_name, info in scales.items():
        param_name, pattern = rename_source_key(weight_name, renamings, converters)
        targets.setdefault(param_name, []).append((weight_name, info, pattern))
    return targets, converters


def _keep_registered_attention(model, before):
    # transformers caches a hub attention name before its import fails; if unregistered, restore the earlier one.
    after = getattr(getattr(model, "config", None), "_attn_implementation", None)
    if (
        not isinstance(before, str)
        or not isinstance(after, str)
        or after in (before, "eager", "sdpa")
    ):
        return
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    if after not in ALL_ATTENTION_FUNCTIONS:
        model.set_attn_implementation(before)


def _apply_weight_scales(quantizer, model):
    """A packed expert stack keeps its scale beside the blocks; a dense parameter is multiplied in float32."""
    if not getattr(quantizer, "_unsloth_weight_scales", None):
        return 0
    owners = quantizer._unsloth_tensor_owner
    targets, converters = _weight_scale_targets(quantizer)
    applied = 0
    for param_name, sources in targets.items():
        converter = next((c for c in converters if sources[0][2] in c.source_patterns), None)
        if len(sources) != 1 or (converter is not None and len(converter.source_patterns) != 1):
            raise NotImplementedError(
                f"Unsloth: `gguf_packed = True` cannot apply the GGUF weight scales of {param_name}, which is built "
                "from several tensors. Load without `gguf_packed` instead."
            )
        weight_name, info, _ = sources[0]
        scale = _read_scale(owners[info.name], info)
        module_name, _, leaf = param_name.rpartition(".")
        try:
            module = model.get_submodule(module_name)
        except AttributeError:
            continue
        if (
            leaf == "weight"
            and hasattr(module, "ggml_type")
            and module._parameters.get("weight") is not None
            and (module._parameters["weight"].dtype == torch.uint8)
        ):
            # The packed linear kernels carry no scale: this module is made dense below with the scale folded in.
            module._unsloth_gguf_weight_scale_pending = scale
            applied += 1
            continue
        param = module._parameters.get(leaf)
        if param is None:
            continue
        if param.dtype == torch.uint8 and param.dim() == 3:
            # Under expert parallel loading, GgufExpertParam takes the scale of this rank's experts only.
            cut = module.__dict__.get(_EXPERT_CUT, {}).get(leaf)
            if cut is not None:
                scale = scale.reshape(-1)[cut[1] : cut[2]].clone()
            module.__dict__.setdefault("_unsloth_gguf_expert_scales", {})[leaf] = scale
        else:
            view = (
                scale.view(-1, *([1] * (param.dim() - 1)))
                if scale.numel() > 1
                else scale.reshape(())
            )
            with torch.no_grad():
                param.data = (param.data.float() * view.to(param.device)).to(param.dtype)
        applied += 1
    return applied


def _keep_float32_casts(conversions, model, dtype):
    """transformers' GGUF loader casts every tensor, ignoring the model's `_keep_in_fp32_modules_strict`."""
    import transformers.integrations.gguf.gguf_conversion_mapping as mapping_module

    cast_cls = getattr(mapping_module, "Cast", None)
    patterns = set()
    if dtype in (torch.float16, torch.bfloat16):
        patterns |= set(getattr(model, "_keep_in_fp32_modules_strict", None) or ())
    if dtype == torch.float16:
        patterns |= set(getattr(model, "_keep_in_fp32_modules", None) or ())
    if cast_cls is None or not patterns:
        return conversions
    import re

    keep = re.compile("|".join(f"(?:{p.replace('*', '.*')})" for p in sorted(patterns)))

    class _CastKeepFloat32(cast_cls):
        @torch.no_grad
        def convert(
            self,
            input_dict,
            source_patterns,
            target_patterns,
            full_layer_name = None,
            **kwargs,
        ):
            name = full_layer_name if full_layer_name is not None else target_patterns[0]
            tensor = next(iter(input_dict.values()))
            tensor = tensor[0] if isinstance(tensor, list) else tensor
            if tensor.dtype != torch.uint8 and tensor.is_floating_point() and keep.search(name):
                return {name: tensor.to(torch.float32)}
            return super().convert(
                input_dict,
                source_patterns,
                target_patterns,
                full_layer_name = full_layer_name,
                **kwargs,
            )

    for conversion in conversions:
        operations = getattr(conversion, "operations", None)
        if not operations:
            continue
        for i, op in enumerate(operations):
            if type(op) is cast_cls:
                keep_op = _CastKeepFloat32(op.dtype)
                operations[i] = keep_op
    return conversions


class _UnslothGgufKernel:
    """What transformers' GGUF quantizer asks of a kernel at load: which ggml types may stay packed."""

    def supports(self, ggml_type):
        return (
            int(ggml_type) in _ref.GGML_BLOCK
            and int(ggml_type) not in _UNPACKED_TYPES
            and (gguf_ops().supports(int(ggml_type)))
        )


# Value types: a GGUF stores these as plain numbers, never as blocks.
_UNPACKED_TYPES = {0, 1, 30}


_FOLDED_TRANSFORM_PREFIXES = ("prism.hadamard.",)


def _gguf_architecture(path):
    from transformers.integrations.gguf.reader import read_gguf_metadata

    metadata, _ = read_gguf_metadata(_first_gguf_part(path))
    folded = sorted(k for k in metadata if k.startswith(_FOLDED_TRANSFORM_PREFIXES))
    if folded:
        raise NotImplementedError(
            f"Unsloth: `gguf_packed = True` cannot train this GGUF: its weights carry a folded transform "
            f"({', '.join(folded[:3])}) that llama.cpp undoes on the activations at run time, so decoding the "
            "tensors alone gives different base weights. Load the original checkpoint instead."
        )
    return metadata.get("general.architecture")


# Fused leaf name -> (first, second, rows of first); newer llama.cpp converters stack the halves on rows.
def _rows_of_attn_qkv(block, fused_rows):
    # attn_gate is in_proj_z: one row per value element, which ssm_out (out_proj) consumes as its columns.
    out_proj = block.get("ssm_out.weight")
    return None if out_proj is None else fused_rows - out_proj.shape[-1]


def _rows_of_ssm_beta(block, fused_rows):
    # beta and alpha each carry one row per value head.
    return fused_rows // 2 if fused_rows % 2 == 0 else None


def _rows_of_hc_down(up):
    # The low-rank down projection's rows are `{up}`'s columns.
    def rows(block, fused_rows):
        up_proj = block.get(up)
        return None if up_proj is None else up_proj.shape[-1]

    return rows


_FUSED_ROW_SPLITS = {
    "attn_qkv_gate.weight": ("attn_qkv.weight", "attn_gate.weight", _rows_of_attn_qkv),
    "ssm_beta_alpha.weight": ("ssm_beta.weight", "ssm_alpha.weight", _rows_of_ssm_beta),
    "hc_attn_down_inject.weight": (
        "hc_attn_down.weight",
        "hc_attn_inject.weight",
        _rows_of_hc_down("hc_attn_up.weight"),
    ),
    "hc_ffn_down_inject.weight": (
        "hc_ffn_down.weight",
        "hc_ffn_inject.weight",
        _rows_of_hc_down("hc_ffn_up.weight"),
    ),
}


def _block_leaf(name):
    if not name.startswith("blk."):
        return "", ""
    index, _, leaf = name[len("blk.") :].partition(".")
    return index, leaf


def _fused_source_name(name):
    index, leaf = _block_leaf(name)
    stem, _, suffix = leaf.partition(".")
    for fused, (first, second, _) in _FUSED_ROW_SPLITS.items():
        if f"{stem}.weight" in (first, second):
            return f"blk.{index}.{fused.partition('.')[0]}.{suffix}"
    raise KeyError(name)


_FUSED_SCALE_SUFFIXES = (".scale", ".input_scale")


def _split_fused_gguf_tensors(header):
    """Lists each fused tensor as two row slices of the same bytes; GGUF blocks never span rows."""
    if header is None or not any(
        _block_leaf(info.name)[1] in _FUSED_ROW_SPLITS for info in header.tensors
    ):
        return header
    blocks = {}
    for info in header.tensors:
        index, leaf = _block_leaf(info.name)
        if leaf:
            blocks.setdefault(index, {})[leaf] = info
    tensors = []
    for info in header.tensors:
        index, leaf = _block_leaf(info.name)
        stem, _, suffix = leaf.partition(".")
        split = _FUSED_ROW_SPLITS.get(f"{stem}.weight")
        if split is not None and f".{suffix}" in _FUSED_SCALE_SUFFIXES:
            # Per-tensor scales go to both halves; `_weight_scale_tensors` refuses other layouts.
            for half in split[:2]:
                name = f"blk.{index}.{half.partition('.')[0]}.{suffix}"
                tensors.append(info._replace(name = name))
            continue
        split = _FUSED_ROW_SPLITS.get(leaf)
        if split is None:
            tensors.append(info)
            continue
        first, second, first_rows_of = split
        block, rows = blocks[index], int(info.shape[0])
        first_rows = first_rows_of(block, rows) if len(info.shape) == 2 else None
        if (
            first_rows is None
            or not 0 < first_rows < rows
            or info.nbytes % rows
            or first in block
            or second in block
        ):
            raise NotImplementedError(
                f"Unsloth: `gguf_packed = True` cannot split the fused GGUF tensor {info.name} "
                f"{tuple(info.shape)}. Load without `gguf_packed` to use transformers' dense loader."
            )
        row_nbytes = info.nbytes // rows
        for name, start, count in ((first, 0, first_rows), (second, first_rows, rows - first_rows)):
            tensors.append(
                info._replace(
                    name = f"blk.{index}.{name}",
                    shape = (count, *info.shape[1:]),
                    offset = info.offset + start * row_nbytes,
                    nbytes = count * row_nbytes,
                )
            )
    return header._replace(tensors = tuple(tensors))


# Persistent buffers computed from the config, not read from the checkpoint.
_DERIVED_BUFFERS = (r"(^|\.)inv_freq$", r"(^|\.)position_ids$")


def _checkpoint_state(model):
    state = dict(model.named_parameters())
    for module_name, module in model.named_modules():
        skip = getattr(module, "_non_persistent_buffers_set", ())
        for name, buffer in module._buffers.items():
            if buffer is not None and name not in skip:
                state.setdefault(f"{module_name}.{name}" if module_name else name, buffer)
    return state


def _check_every_parameter_fed(quantizer, model):
    """Refuse a load that would leave parameters or persistent buffers at their init."""
    header, mapping = getattr(quantizer, "header", None), getattr(quantizer, "mapping", None)
    if header is None or not mapping:
        return
    import copy

    from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key

    mapping = copy.deepcopy(mapping)
    renamings = [entry for entry in mapping if isinstance(entry, WeightRenaming)]
    converters = [entry for entry in mapping if isinstance(entry, WeightConverter)]
    fed = {rename_source_key(info.name, renamings, converters)[0] for info in header.tensors}
    # An unfilled router score bias buffer stays zero and silently changes the routed top-k.
    params = _checkpoint_state(model)
    hooks = _arch_load_hooks(getattr(header, "architecture", None))
    import re

    skip = list(_DERIVED_BUFFERS) + list(hooks[1] if hooks is not None and hooks[1] else ())
    folded = re.compile("|".join(skip))
    missing = [name for name in params if name not in fed and not folded.search(name)]
    if missing:
        unknown = [
            info.name
            for info in header.tensors
            if rename_source_key(info.name, renamings, converters)[0] not in params
        ]
        raise NotImplementedError(
            f"Unsloth: `gguf_packed = True` cannot map this {header.architecture} GGUF: {len(missing)} model "
            f"parameters or buffers have no tensor in the file (first: {missing[:4]}), and the file holds tensors the "
            f"map does not place (first: {unknown[:4]}). Load without `gguf_packed` to use transformers' dense loader."
        )


def _arch_load_hooks(arch):
    try:
        from .gguf_packed_archs import GGUF_ARCH_LOAD_HOOKS
    except Exception:
        return None
    return GGUF_ARCH_LOAD_HOOKS.get(arch)


def _drop_unmodelled_tensors(header, gguf_file):
    try:
        from .gguf_packed_archs import GGUF_ARCH_DROPPED_TENSORS
    except Exception:
        return header
    dropped_of = GGUF_ARCH_DROPPED_TENSORS.get(getattr(header, "architecture", None))
    if dropped_of is None:
        return header
    from transformers.integrations.gguf.reader import read_gguf_metadata

    metadata = read_gguf_metadata(gguf_split_paths(gguf_file)[0])[0]
    drop = dropped_of(metadata, [info.name for info in header.tensors])
    if not drop:
        return header
    return header._replace(tensors = tuple(i for i in header.tensors if i.name not in drop))


def _finish_arch_tables(quantizer, model, checkpoint_file):
    """Bind frozen tables before transformers' load ends, which refuses unbound ones."""
    header = getattr(quantizer, "header", None)
    hooks = _arch_load_hooks(getattr(header, "architecture", None))
    if hooks is None or hooks[2] is None or getattr(quantizer, "_unsloth_tables_bound", False):
        return
    from transformers.integrations.gguf.reader import read_gguf_metadata

    path = getattr(header, "path", None) or checkpoint_file
    paths = gguf_split_paths(path)
    metadata = read_gguf_metadata(paths[0])[0]
    hooks[2](model, paths, metadata)
    quantizer._unsloth_tables_bound = True


def _ignore_folded_keys(quantizer, model):
    model._keys_to_ignore_on_load_unexpected = set(
        model._keys_to_ignore_on_load_unexpected or ()
    ) | {r"\.input_scale$"}
    hooks = _arch_load_hooks(getattr(getattr(quantizer, "header", None), "architecture", None))
    if hooks is None or not hooks[1]:
        return
    model._keys_to_ignore_on_load_missing = set(model._keys_to_ignore_on_load_missing or ()) | set(
        hooks[1]
    )


@contextlib.contextmanager
def gguf_packed_no_disk_spill(active = True):
    """No disk tier for packed loads: spilled layers come back as placeholders with no disk reference."""
    if not active:
        yield
        return
    key = "UNSLOTH_OFFLOAD_DISK"
    saved = os.environ.get(key)
    os.environ[key] = "0"
    try:
        yield
    finally:
        if saved is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = saved


# Setting this to 0 keeps packed loads off the disk tier: offloaded layers must fit host RAM.
_GGUF_DISK_ENV = "UNSLOTH_GGUF_OFFLOAD_DISK"
# Set while a packed load may put offloaded layers on the disk tier.
_GGUF_DISK_LOAD = contextvars.ContextVar("_unsloth_gguf_disk_load", default = None)


def _scaled_dense_weights(header, scales = None):
    """Names of 2-D blk weights whose GGUF scale the load folds in by making them dense after the load."""
    if scales is None:
        try:
            scales = _weight_scale_tensors(header)
        except NotImplementedError:
            return []
    shapes = {info.name: info.shape for info in header.tensors}
    return [n for n in scales if n.startswith("blk.") and len(shapes.get(n, ())) != 3]


def gguf_packed_disk_reason(paths = None):
    """Why offloaded layers of a packed GGUF load cannot be served from disk, or None."""
    value = os.environ.get(_GGUF_DISK_ENV, "1").strip().lower()
    if value in ("0", "false", "no", "off", "never"):
        return f"{_GGUF_DISK_ENV}=0"
    try:
        from unsloth_zoo import block_swap_disk as disk
    except ImportError:
        return "this unsloth_zoo has no disk tier"
    if not hasattr(disk, "checkpoint_index") or not hasattr(disk, "disk_tier_reason"):
        return "this unsloth_zoo cannot read checkpoint files in place"
    reason = disk.disk_tier_reason()
    if reason is not None:
        return reason
    if paths:
        try:
            with _gguf_reader_types():
                header, _ = _merged_header(paths[0])
        except Exception as error:
            return f"the GGUF header could not be read ({type(error).__name__})"
        scaled = _scaled_dense_weights(header)
        if scaled:
            return f"{scaled[0]} has a GGUF weight scale the load folds in after loading"
    return None


@contextlib.contextmanager
def gguf_packed_offload_disk(active = True):
    """Offloaded layers beyond host RAM are read from the .gguf files; with no disk tier, all must fit host RAM."""
    if not active:
        yield
        return
    if gguf_packed_disk_reason() is not None:
        with gguf_packed_no_disk_spill():
            yield
        return
    key = "UNSLOTH_OFFLOAD_DISK"
    saved = os.environ.get(key)
    token = _GGUF_DISK_LOAD.set({})
    try:
        yield
    finally:
        _GGUF_DISK_LOAD.reset(token)
        # read_header turns the tier off for a file it cannot serve; the caller's setting comes back.
        if saved is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = saved


def _gguf_disk_load_header(header, scales):
    """At read_header: a file whose layers the disk tier cannot serve keeps the whole load off it."""
    state = _GGUF_DISK_LOAD.get()
    if state is None:
        return
    scaled = _scaled_dense_weights(header, scales)
    if scaled:
        state["refused"] = f"{scaled[0]} has a GGUF weight scale the load folds in after loading"
        os.environ["UNSLOTH_OFFLOAD_DISK"] = "0"


def _gguf_disk_load_files(quantizer, model, checkpoint_file):
    """Before the weights load, name the .gguf files on the model so the disk tier reads its layers from them."""
    state = _GGUF_DISK_LOAD.get()
    if (
        state is None
        or state.get("refused")
        or getattr(model, "_unsloth_gguf_load_args", None) is not None
    ):
        return
    path = getattr(getattr(quantizer, "header", None), "path", None)
    path = path or _first_gguf_part(checkpoint_file)
    try:
        path = os.path.abspath(os.fspath(path))
    except TypeError:
        return
    if os.path.isfile(path):
        model._unsloth_gguf_load_args = {"gguf_file": path, "gguf_packed": True}
        state["path"] = path


def gguf_offload_placement_message(state):
    """Where offload_layers put the layers of a load whose host RAM fell short (some on disk), else None."""
    disk = sorted(getattr(state, "disk", ()) or ())
    layers = getattr(state, "layers", None)
    if not disk or layers is None:
        return None
    swapped = list(getattr(state, "indices", ()) or ())
    ram = [i for i in swapped if i not in set(disk)]
    ram_bytes = sum(getattr(state, "done_bytes", ()) or ())
    disk_bytes = sum(getattr(state, "disk_sizes", ()) or ())
    return (
        f"Unsloth: offload_layers keeps {len(layers) - len(swapped)} of {len(layers)} decoder layers on the GPU, "
        f"{len(ram)} in host RAM ({ram_bytes / 2**30:.2f} GiB) and {len(disk)} on disk ({disk_bytes / 2**30:.2f} GiB, "
        "read in place from the GGUF), since host RAM could not hold them all. Each training step reads the disk "
        "layers from the drive, so a fast local SSD matters."
    )


_INPUT_EMBEDDING_ON_HOST = contextvars.ContextVar(
    "_unsloth_gguf_input_embedding_on_host", default = False
)
GGUF_EMBEDDING_HOME = "_unsloth_gguf_embedding_home"


@contextlib.contextmanager
def gguf_input_embedding_on_host(active = True):
    """Decode an untied input embedding into host RAM, so its 16-bit table never sits on the card."""
    token = _INPUT_EMBEDDING_ON_HOST.set(bool(active))
    try:
        yield
    finally:
        _INPUT_EMBEDDING_ON_HOST.reset(token)


def _on_accelerator(tensor):
    return tensor.device.type not in ("cpu", "meta")


def _host_decoded_input_embedding(model, output_embeddings):
    """Embedding to decode on the host, or None: tied (lm_head reads it), split across devices, or already on host."""
    embedding = _untied_input_embedding(model, output_embeddings)
    if embedding is None or not _on_accelerator(embedding.weight):
        return None
    return embedding


def _untied_input_embedding(model, output_embeddings):
    if not _INPUT_EMBEDDING_ON_HOST.get():
        return None
    try:
        embedding = model.get_input_embeddings()
    except Exception:
        return None
    weight = getattr(embedding, "weight", None)
    if weight is None:
        return None
    if getattr(model.config.get_text_config(), "tie_word_embeddings", False):
        return None
    if output_embeddings is not None and getattr(output_embeddings, "weight", None) is weight:
        return None
    device_map = getattr(model, "hf_device_map", None)
    if isinstance(device_map, dict) and len(set(device_map.values())) > 1:
        return None
    return embedding


def _is_host_decoded_table(model, name):
    if model is None or not name or not _INPUT_EMBEDDING_ON_HOST.get():
        return False
    module_name, _, leaf = name.rpartition(".")
    if leaf != "weight":
        return False
    embedding = _untied_input_embedding(model, model.get_output_embeddings())
    try:
        return embedding is not None and model.get_submodule(module_name) is embedding
    except AttributeError:
        return False


def _room_for_whole_table(model, table_bytes, ggml_types, device):
    """Whether the card holds a whole unpacked table (twice, while it is cast) beside every weight still to load."""
    from ._utils import usable_cuda_bytes

    if device.type != "cuda":
        return False
    waiting = 0
    for name, param in model.named_parameters():
        if param.is_meta:
            elements, size = _ref.GGML_BLOCK.get(int(ggml_types.get(name, -1)), (1, 4))
            waiting += param.numel() // elements * size
    return usable_cuda_bytes(device) >= waiting + 2 * table_bytes + (1 << 30)


@functools.lru_cache(maxsize = None)
def _host_table_dequantize_class(base):
    class HostTableDequantize(base):
        # transformers keeps only a plain nn.Embedding packed; a table with its own class is unpacked while loading.
        _unsloth_host_table = True

        @torch.no_grad
        def convert(
            self,
            input_dict,
            source_patterns,
            target_patterns,
            full_layer_name = None,
            **kwargs,
        ):
            model = kwargs.get("model")
            if len(input_dict) == 1 and _is_host_decoded_table(model, full_layer_name):
                blocks = next(iter(input_dict.values()))
                blocks = blocks[0] if isinstance(blocks, list) else blocks
                ggml_type = self.ggml_types.get(full_layer_name)
                if (
                    ggml_type is not None
                    and blocks.dtype == torch.uint8
                    and blocks.dim() == 2
                    and _on_accelerator(blocks)
                    and not _room_for_whole_table(
                        model,
                        blocks.numel()
                        // _ref.GGML_BLOCK[int(ggml_type)][1]
                        * _ref.GGML_BLOCK[int(ggml_type)][0]
                        * self.dtype.itemsize,
                        self.ggml_types,
                        blocks.device,
                    )
                ):
                    block_elements, block_bytes = _ref.GGML_BLOCK[int(ggml_type)]
                    table = _dequantize_gguf_rows(
                        blocks,
                        int(ggml_type),
                        blocks.shape[0],
                        blocks.shape[-1] // block_bytes * block_elements,
                        self.dtype,
                        device = "cpu",
                    )
                    setattr(model, GGUF_EMBEDDING_HOME, blocks.device)
                    return {full_layer_name: table}
            return super().convert(
                input_dict,
                source_patterns,
                target_patterns,
                full_layer_name = full_layer_name,
                **kwargs,
            )

    return HostTableDequantize


def _host_table_dequantize(quantizer, conversions):
    if (
        not _INPUT_EMBEDDING_ON_HOST.get()
        or not getattr(quantizer, "supported", False)
        or not isinstance(conversions, list)
    ):
        return conversions
    from transformers.integrations.gguf.gguf_conversion_mapping import Dequantize

    for op in (op for c in conversions for op in getattr(c, "operations", None) or ()):
        if isinstance(op, Dequantize) and not getattr(op, "_unsloth_host_table", False):
            op.__class__ = _host_table_dequantize_class(type(op))
    return conversions


def _gguf_model_paths(model_name, gguf_file, hub_kwargs):
    try:
        return _gguf_local_paths(model_name, gguf_file, hub_kwargs)
    except Exception:
        from .._gguf_load import adapter_base

        base = adapter_base(
            model_name,
            hub_kwargs.get("token"),
            hub_kwargs.get("revision"),
            hub_kwargs.get("cache_dir"),
            bool(hub_kwargs.get("local_files_only")),
        )
        if not base or base == model_name:
            raise
        # The revision named the adapter, not its base.
        return _gguf_local_paths(base, gguf_file, {**hub_kwargs, "revision": None})


def _pinned_hub_kwargs(model_name, hub_kwargs):
    from .._gguf_load import _gpu_loader_utils

    options = {k: v for k, v in hub_kwargs.items() if v is not None}
    where = [options.get(k) for k in ("revision", "token", "local_files_only", "cache_dir")]
    utils = _gpu_loader_utils()
    revision = None if utils is None else utils._confirmed_revision(model_name, *where)
    return options if revision is None else {**options, "revision": revision}


def _gguf_first_shard(model_name, gguf_file, hub_kwargs):
    """The shard with the metadata; fetches no other shard, since a tokenizer needs none."""
    from transformers.utils import cached_file

    options = _pinned_hub_kwargs(model_name, hub_kwargs)
    gguf_file, folder = os.fspath(gguf_file), options.get("subfolder") or ""
    local = os.path.join(os.fspath(model_name), folder, gguf_file)
    found = next(filter(os.path.isfile, (gguf_file, local)), None)
    return found or cached_file(model_name, gguf_file, **options)


def _gguf_local_paths(model_name, gguf_file, hub_kwargs):
    """Every shard of `gguf_file`, in transformers' order: the path itself, the model folder, the Hub."""
    import re

    gguf_file = os.fspath(gguf_file)
    if os.path.isfile(gguf_file):
        return gguf_split_paths(gguf_file)
    subfolder = hub_kwargs.get("subfolder") or ""
    local = os.path.join(os.fspath(model_name), subfolder, gguf_file)
    if os.path.isfile(local):
        return gguf_split_paths(local)
    from transformers.utils import cached_file

    options = _pinned_hub_kwargs(model_name, hub_kwargs)
    first = cached_file(model_name, gguf_file, **options)
    split = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", gguf_file)
    if split is not None:
        stem, count = split.group(1), split.group(3)
        cached = first[: -len("-00001-of-00001.gguf")]
        paths = [f"{cached}-{i:05d}-of-{count}.gguf" for i in range(1, int(count) + 1)]
        missing = _parts_not_on_hub(paths[0], [p for p in paths if not os.path.exists(p)])
        if missing:
            raise _missing_parts_error(gguf_file, int(count), missing)
        for i in range(1, int(count) + 1):
            shard = f"{stem}-{i:05d}-of-{count}.gguf"
            if shard != gguf_file:
                cached_file(model_name, shard, **options)
    return gguf_split_paths(first)


_READER_TYPES_LOCK = threading.Lock()
_READER_TYPES_STATE = {"depth": 0, "saved": None}


@contextlib.contextmanager
def _gguf_reader_types():
    """Reference counted: overlapping readers restore the registries only when the last one exits."""
    import transformers.integrations.gguf.dequant as dequant_module

    with _READER_TYPES_LOCK:
        if _READER_TYPES_STATE["depth"] == 0:
            _READER_TYPES_STATE["saved"] = (
                dict(dequant_module.GGML_BLOCK),
                dict(dequant_module.GGML_NAME),
            )
            for ggml_type, block in _ref.GGML_BLOCK.items():
                if ggml_type not in _UNPACKED_TYPES:
                    dequant_module.GGML_BLOCK.setdefault(ggml_type, block)
                    dequant_module.GGML_NAME.setdefault(ggml_type, _ref.GGML_TYPE_NAMES[ggml_type])
        _READER_TYPES_STATE["depth"] += 1
    try:
        yield
    finally:
        with _READER_TYPES_LOCK:
            _READER_TYPES_STATE["depth"] -= 1
            if _READER_TYPES_STATE["depth"] == 0:
                saved_block, saved_name = _READER_TYPES_STATE["saved"]
                _READER_TYPES_STATE["saved"] = None
                dequant_module.GGML_BLOCK.clear()
                dequant_module.GGML_BLOCK.update(saved_block)
                dequant_module.GGML_NAME.clear()
                dequant_module.GGML_NAME.update(saved_name)


def _arch_mapping(header, config):
    import transformers.integrations.gguf.gguf_conversion_mapping as mapping_module

    from .gguf_packed_archs import EXTRA_GGUF_ARCHS

    builder = mapping_module.GGUF_ARCHS.get(header.architecture) or EXTRA_GGUF_ARCHS.get(
        header.architecture
    )
    return None if builder is None else builder(config)


def _padded_half_bytes(header, config):
    """Bytes held by expert tensors whose rows are padded to the other half's type."""
    import math

    mapping = None if config is None else _arch_mapping(header, config)
    halves = _packed_halves(_mixed_type_sources(header, mapping), mapping)
    if not halves:
        return {}
    names = _gguf_param_names(header, config)
    return {
        info.name: math.prod(info.shape[:-1])
        * _expert_row_bytes(halves[names[info.name]], info.shape[-1])
        for info in header.tensors
        if names.get(info.name) in halves
    }


def _dequantized_tensor_names(header, config):
    """GGUF tensors the packed load dequantizes because they merge with sources of another quant type."""
    if config is None:
        return set()
    import copy

    from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key

    mapping = _arch_mapping(header, config)
    if mapping is None:
        return set()
    mixed = _mixed_type_sources(header, mapping)
    halves = _packed_halves(mixed, mapping)
    mixed = {param: by for param, by in mixed.items() if param not in halves}
    mapping = copy.deepcopy(mapping)
    renamings = [entry for entry in mapping if isinstance(entry, WeightRenaming)]
    converters = [entry for entry in mapping if isinstance(entry, WeightConverter)]
    by_pattern = {
        pattern: converter for converter in converters for pattern in converter.source_patterns
    }
    out = set()
    for info in header.tensors:
        param, pattern = rename_source_key(info.name, renamings, converters)
        operations = getattr(by_pattern.get(pattern), "operations", ())
        # get_gguf_plan's rule: one conversion op that cannot run on packed bytes unpacks the tensor.
        if param in mixed or (
            int(info.ggml_type) not in _UNPACKED_TYPES
            and not all(getattr(op, "supports_packed", False) for op in operations)
        ):
            out.add(info.name)
    return out


def _gguf_param_names(header, config):
    if config is None:
        return {}
    import copy

    from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key

    mapping = _arch_mapping(header, config)
    if mapping is None:
        return {}
    mapping = copy.deepcopy(mapping)
    renamings = [entry for entry in mapping if isinstance(entry, WeightRenaming)]
    converters = [entry for entry in mapping if isinstance(entry, WeightConverter)]
    return {
        info.name: rename_source_key(info.name, renamings, converters)[0] for info in header.tensors
    }


def _gguf_row_order(header, config, name, rows):
    """order[r]: the file row at model row r; None if rows are kept or not a plain reorder."""
    import copy

    import transformers.integrations.gguf.gguf_conversion_mapping as mapping_module
    from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key

    permute = getattr(mapping_module, "PermuteRows", None)
    mapping = None if permute is None else _arch_mapping(header, config)
    if mapping is None:
        return None
    mapping = copy.deepcopy(mapping)
    renamings = [entry for entry in mapping if isinstance(entry, WeightRenaming)]
    converters = [entry for entry in mapping if isinstance(entry, WeightConverter)]
    pattern = rename_source_key(name, renamings, converters)[1]
    converter = next((c for c in converters if pattern in c.source_patterns), None)
    if converter is None or len(converter.source_patterns) != 1:
        return None
    order = torch.arange(rows, device = "cpu")
    for op in converter.operations:
        if isinstance(op, permute):
            if op.offset + op.permutation.numel() != rows:
                return None
            order = torch.cat([order[: op.offset], order[op.offset :][op.permutation.cpu()]])
    return None if torch.equal(order, torch.arange(rows, device = "cpu")) else order


def _load_holds(model, dtype):
    """Must mirror `_replace_with_packed_modules_factory` and `_keep_float32_casts`; None means unresolved."""
    import re

    modules = dict(model.named_modules())
    by_layer_path = {}
    for name in modules:
        match = re.search(r"\blayers\.\d+\..*", name)
        if match is not None:
            by_layer_path.setdefault(match.group(0), []).append(name)
    patterns = set()
    if dtype in (torch.float16, torch.bfloat16):
        patterns |= set(getattr(model, "_keep_in_fp32_modules_strict", None) or ())
    if dtype == torch.float16:
        patterns |= set(getattr(model, "_keep_in_fp32_modules", None) or ())
    keep = (
        re.compile("|".join(f"(?:{p.replace('*', '.*')})" for p in sorted(patterns)))
        if patterns
        else None
    )
    kernel = _UnslothGgufKernel()
    expert_suffixes = (".experts.gate_up_proj", ".experts.down_proj", ".experts.up_proj")

    def resolve(name):
        if name in modules:
            return name
        match = re.search(r"\blayers\.\d+\..*", name)
        candidates = by_layer_path.get(match.group(0), []) if match is not None else []
        return candidates[0] if len(candidates) == 1 else None

    def holds(param, ggml_type, shape):
        module_name, _, leaf = param.rpartition(".")
        resolved = resolve(module_name)
        if resolved is None or not hasattr(modules[resolved], leaf):
            # The load discards tensors the model lacks (Gemma 4's KV-shared layers have no k/v projections).
            parent = module_name if resolved is not None else module_name.rpartition(".")[0]
            return "discarded" if resolve(parent) is not None else None
        module_name = resolved
        module = modules[module_name]
        full = f"{module_name}.{leaf}"
        if int(ggml_type) in _UNPACKED_TYPES:
            return "float32" if keep is not None and keep.search(full) else "dtype"
        eligible = (
            full.endswith(expert_suffixes) and len(shape) == 3
            if module_name.endswith(".experts")
            else leaf == "weight" and type(module) in (nn.Linear, nn.Embedding)
        )
        try:
            supported = kernel.supports(ggml_type)
        except Exception:
            supported = True
        return "packed" if eligible and supported else "dtype"

    return holds


def gguf_layer_bytes(
    path,
    config = None,
    dtype = torch.bfloat16,
    model = None,
):
    """{layer index: bytes as the packed load holds them}; the meta `model` sizes tensors by receiving module."""
    import math
    import re

    with _gguf_reader_types():
        header, _ = _merged_header(path)
    header = _split_fused_gguf_tensors(header)
    shapes = {info.name: info.shape for info in header.tensors}
    # Scaled 2-D weights are folded dense, except a per-tensor NVFP4 one, which stays packed.
    types_of = {info.name: info.ggml_type for info in header.tensors}
    scaled = {
        name
        for name, info in _weight_scale_tensors(header).items()
        if len(shapes[name]) == 2
        and not (
            int(types_of[name]) == _GGML_NVFP4
            and _native_nvfp4_scale(_GGML_NVFP4, math.prod(info.shape))
        )
    }
    dense = _dequantized_tensor_names(header, config) | scaled
    padded = _padded_half_bytes(header, config)
    dtype_size = torch.empty((), dtype = dtype).element_size()
    params = _gguf_param_names(header, config) if model is not None else {}
    holds = _load_holds(model, dtype) if params else None
    out = {}
    for info in header.tensors:
        match = re.match(r"blk\.(\d+)\.", info.name)
        if match is not None:
            index = int(match.group(1))
            held = (
                None
                if holds is None or info.name not in params
                else holds(params[info.name], info.ggml_type, info.shape)
            )
            if held == "discarded":
                size = 0
            elif info.name in dense or held == "dtype":
                size = math.prod(info.shape) * dtype_size
                if model is not None and info.name in scaled:
                    # The load folds the scale in after the load: the packed source is live until then.
                    size += int(info.nbytes)
            elif held == "float32":
                size = math.prod(info.shape) * 4
            elif held == "packed":
                size = padded.get(info.name, int(info.nbytes))
            elif int(info.ggml_type) in _UNPACKED_TYPES:
                # Cast to the load dtype, except float32-kept modules: the larger of the two.
                size = max(int(info.nbytes), math.prod(info.shape) * dtype_size)
            else:
                size = padded.get(info.name, int(info.nbytes))
            out[index] = out.get(index, 0) + size
    return out


def gguf_packed_head_bytes(path, config):
    """Bytes of `output.weight` when the load keeps it packed (keep_head_packed's rules), else None."""
    if config is None or getattr(config.get_text_config(), "tie_word_embeddings", False):
        return None
    if not _gguf_packed_head().packed_output_head_enabled():
        return None
    with _gguf_reader_types():
        header, _ = _merged_header(path)
    info = next((t for t in header.tensors if t.name == "output.weight"), None)
    if info is None or len(info.shape) != 2 or int(info.ggml_type) in _UNPACKED_TYPES:
        return None
    if "output.weight" in _weight_scale_tensors(header) or any(
        t.name == "output.bias" for t in header.tensors
    ):
        return None
    if "output.weight" in _dequantized_tensor_names(header, config):
        return None
    return int(info.nbytes)


# Elements `_dequantize_gguf_rows` decodes at once; one chunk is live beside the dense table.
_DECODE_CHUNK_ELEMS = 1 << 26


def gguf_packed_embedding_bytes(path, config = None):
    """The packed source stays on the card while the load decodes its dense table; inputs: (name, numel, bytes)."""
    with _gguf_reader_types():
        header, _ = _merged_header(path)
    params = _gguf_param_names(header, config)
    out = {"inputs": []}
    for info in header.tensors:
        if (
            len(info.shape) != 2
            or info.name.startswith("blk.")
            or int(info.ggml_type) in _UNPACKED_TYPES
        ):
            continue
        numel = math.prod(info.shape)
        nbytes = int(info.nbytes)
        if info.name == "output.weight":
            out["output.weight"] = nbytes
        else:
            out["inputs"].append((params.get(info.name), numel, nbytes))
    return out


def _input_table_source_bytes(inputs, module_name, numel):
    leaf = f"{module_name.rpartition('.')[2]}.weight"
    named = [
        n
        for p, _, n in inputs
        if p is not None and p.rpartition(".")[0].rpartition(".")[2] + ".weight" == leaf
    ]
    if len(named) == 1:
        return named[0]
    # Unmatched names: the largest same-sized source, so a collision never undercounts.
    return max((n for _, size, n in inputs if size == numel), default = None)


class GgufPackedPlannerSizes:
    """Quantizer for `compute_module_sizes`: layers cost their GGUF bytes, not dense."""

    # The planner sizes merge transients through param_element_size only for pre-quantized loads.
    pre_quantized = True
    # Read by unsloth_zoo's plan_block_swap: a recompute keeps one layer's 16-bit weights until its backward.
    keeps_decoded_layer = True

    def __init__(
        self,
        model,
        layer_bytes,
        dtype,
        head_bytes = None,
        embedding_bytes = None,
    ):
        import re

        self._layer_re = re.compile(r"^(.*?\blayers\.\d+)\.")
        self._dtype_size = torch.empty((), dtype = dtype).element_size()
        self.per_element = {}
        self.sized_layers = 0
        self.head_weight, self.head_per_element = None, None
        self.embedding_per_element = {}
        try:
            from unsloth_zoo.block_swap import find_decoder_layers
            from unsloth_zoo.device_map_planner import _name_of_module
        except ImportError:
            return
        for index, layer in enumerate(find_decoder_layers(model)):
            name = _name_of_module(model, layer)
            numel = sum(p.numel() for p in layer.parameters())
            if name is None or numel == 0 or index not in layer_bytes:
                continue
            self.per_element[name] = layer_bytes[index] / numel
            self.sized_layers += 1
        head = getattr(model, "get_output_embeddings", lambda: None)()
        weight = getattr(head, "weight", None)
        name = _name_of_module(model, head) if weight is not None and weight.numel() else None
        input_weight = getattr(
            getattr(model, "get_input_embeddings", lambda: None)(), "weight", None
        )
        head_source = (embedding_bytes or {}).get("output.weight")
        if name is not None and head_bytes and getattr(head, "bias", None) is None:
            self.head_weight, self.head_per_element = f"{name}.weight", head_bytes / weight.numel()
        elif name is not None and head_source and weight is not input_weight:
            # A decoded head: its dense table plus the packed source, both on the card during the load.
            self.embedding_per_element[f"{name}.weight"] = (
                self._dtype_size
                + (head_source + 4 * min(weight.numel(), _DECODE_CHUNK_ELEMS)) / weight.numel()
            )
        # Likewise each quantized input embedding.
        for name, module in model.named_modules():
            weight = getattr(module, "weight", None)
            if not isinstance(module, torch.nn.Embedding) or weight is None:
                continue
            if self._layer_re.match(name + ".") or not weight.numel():
                continue
            packed = _input_table_source_bytes(
                (embedding_bytes or {}).get("inputs", ()), name, weight.numel()
            )
            if packed:
                self.embedding_per_element[f"{name}.weight"] = (
                    self._dtype_size
                    + (packed + 4 * min(weight.numel(), _DECODE_CHUNK_ELEMS)) / weight.numel()
                )

    def param_element_size(self, model, param_name, param):
        match = self._layer_re.match(param_name)
        if match is not None and match.group(1) in self.per_element:
            return self.per_element[match.group(1)]
        if param_name == self.head_weight:
            return self.head_per_element
        if param_name in self.embedding_per_element:
            return self.embedding_per_element[param_name]
        return self._dtype_size if param.is_floating_point() else param.element_size()


def gguf_packed_auto_offload_plan(model_name, gguf_file, config, dtype, **hub_kwargs):
    try:
        return (
            gguf_packed_block_swap_plan_kwargs(
                model_name,
                gguf_file,
                config,
                dtype if isinstance(dtype, torch.dtype) else None,
                hub_kwargs,
            ),
            None,
        )
    except Exception as error:
        return {}, (
            f"the GGUF layer sizes could not be read ({type(error).__name__}: {error}); pass a layer count instead"
        )


_PLANNER_DTYPE_LOCK = threading.Lock()


def gguf_packed_planner_inputs(
    model_name,
    gguf_file,
    config,
    dtype,
    hub_kwargs = None,
    for_device_map = True,
):
    """(meta model, sizes, dropped module paths) for the planner; decoder layers cost their GGUF bytes."""
    from unsloth_zoo.device_map_planner import build_meta_model, drop_no_placement_modules

    paths = _gguf_local_paths(model_name, gguf_file, dict(hub_kwargs or {}))
    # The default dtype is process wide: overlapping plans take turns.
    with _PLANNER_DTYPE_LOCK:
        previous = torch.get_default_dtype()
        try:
            if dtype is not None and dtype.is_floating_point:
                torch.set_default_dtype(dtype)
            model, _, _ = build_meta_model(model_name, config = config)
        finally:
            torch.set_default_dtype(previous)
    layer_bytes = gguf_layer_bytes(
        paths[0], config, dtype or torch.bfloat16, model if for_device_map else None
    )
    if not layer_bytes:
        raise ValueError(f"{gguf_file} has no blk.<i> tensors")
    dropped = drop_no_placement_modules(model)
    sizes = GgufPackedPlannerSizes(
        model,
        layer_bytes,
        dtype or torch.bfloat16,
        gguf_packed_head_bytes(paths[0], config),
        gguf_packed_embedding_bytes(paths[0], config) if for_device_map else None,
    )
    if sizes.sized_layers == 0:
        raise ValueError(f"no decoder layer of the model matches a blk.<i> tensor of {gguf_file}")
    return model, sizes, dropped


def gguf_packed_block_swap_plan_kwargs(
    model_name,
    gguf_file,
    config,
    dtype,
    hub_kwargs = None,
):
    model, sizes, _ = gguf_packed_planner_inputs(
        model_name, gguf_file, config, dtype, hub_kwargs, for_device_map = False
    )
    out = {"model": model, "hf_quantizer": sizes}
    if (
        gguf_packed_disk_reason(_gguf_local_paths(model_name, gguf_file, dict(hub_kwargs or {})))
        is None
    ):
        # Layers host RAM cannot hold go to the disk tier at load, so no host RAM cap here.
        return out
    # Without a disk tier, check host RAM at plan time, not halfway through the load.
    try:
        from unsloth_zoo.block_swap import host_offload_budget_bytes
    except ImportError:
        return out
    budget = host_offload_budget_bytes()
    if budget is not None:
        out["max_host_bytes"] = int(budget)
    return out


def _check_architecture(arch, known):
    if arch not in known:
        raise NotImplementedError(
            f"Unsloth: `gguf_packed = True` does not know the GGUF architecture {arch!r} yet "
            f"(known: {', '.join(sorted(known))}). Load without `gguf_packed` to dequantize it to 16-bit instead."
        )


_EXPERT_CUT = "_unsloth_gguf_expert_cut"


def _tp_native():
    """None unless already imported: an expert parallel load imports tp_native first."""
    import sys
    return sys.modules.get(__name__.rpartition(".")[0] + ".tp_native")


def _expert_parallel_cuts(model, experts_plan, kernel):
    """{experts module name: (lo, hi, mark)} for all-packed modules if only this rank's experts are read, else {}."""
    tpn = _tp_native()
    cut_of = getattr(tpn, "ep_gguf_load_cut", None)
    if not callable(cut_of):
        return {}
    stacks = {}
    for name, ggml_type in experts_plan.items():
        module_name, _, param_name = name.rpartition(".")
        stacks.setdefault(module_name, []).append((param_name, ggml_type))
    cuts = {}
    for module_name, planned in stacks.items():
        module = model.get_submodule(module_name)
        # Same packed row length as the packing below: a transposed stack is (E, in, out).
        cols_dim = -2 if getattr(module, "is_transposed", False) else -1
        packable = True
        for param_name, ggml_type in planned:
            param = module._parameters.get(param_name)
            packable = packable and (
                param is not None
                and param.dim() == 3
                and all(
                    kernel.supports(t) and not param.shape[cols_dim] % _ref.GGML_BLOCK[t][0]
                    for t in _stack_types(ggml_type)
                )
            )
        cut = cut_of(model, module) if packable else None
        if cut is not None:
            cuts[module_name] = cut
    return cuts


def _cut_expert_rows(quantizer, model, state_dict):
    """Expert parallel loading: each rank reads only the byte ranges of its own GGUF experts [lo, hi)."""
    targets = {}
    for module_name, module in model.named_modules():
        for leaf, cut in module.__dict__.get(_EXPERT_CUT, {}).items():
            targets[f"{module_name}.{leaf}" if module_name else leaf] = cut
    if not targets or not isinstance(state_dict, dict):
        return state_dict
    import copy

    from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key

    mapping = copy.deepcopy(quantizer.mapping)
    renamings = [entry for entry in mapping if isinstance(entry, WeightRenaming)]
    converters = [entry for entry in mapping if isinstance(entry, WeightConverter)]
    out = dict(state_dict)
    for key, lazy in state_dict.items():
        cut = targets.get(rename_source_key(key, renamings, converters)[0])
        if cut is None:
            continue
        E, lo, hi, _ = cut
        shape, data = tuple(getattr(lazy, "shape", ())), getattr(lazy, "data", None)
        if len(shape) != 3 or shape[0] != E or data is None or data.ndim != 1 or data.shape[0] % E:
            raise RuntimeError(
                f"Unsloth: expert parallel loading cannot read experts [{lo}, {hi}) of the GGUF tensor {key} "
                f"{shape}; load without UNSLOTH_EP_SIZE, or with DDP."
            )
        per = data.shape[0] // E
        rows = copy.copy(lazy)
        rows.data = data[lo * per : hi * per]
        rows.shape = (hi - lo, *shape[1:])
        out[key] = rows
    return out


def _replace_with_packed_modules_factory(original):
    """MoE expert stacks keep their module, so Unsloth's MoE forward and expert LoRA still apply."""

    def replace(
        model,
        plan,
        kernel,
        dtype = None,
    ):
        expert_suffixes = (".experts.gate_up_proj", ".experts.down_proj", ".experts.up_proj")
        experts_plan = {name: t for name, t in plan.items() if name.endswith(expert_suffixes)}
        rest = {name: t for name, t in plan.items() if name not in experts_plan}
        replaced = original(model, rest, kernel, dtype)
        # The file's MTP block maps to a module the model does not have; its tensors are dropped.
        modules = dict(model.named_modules())
        experts_plan = {n: t for n, t in experts_plan.items() if n.rpartition(".")[0] in modules}
        if experts_plan and gguf_expert_param_class() is None:
            print(
                "Unsloth: this unsloth_zoo cannot keep GGUF MoE experts packed, so they are dequantized to 16-bit "
                "at load. Update unsloth_zoo to keep them packed."
            )
        elif experts_plan:
            cuts = _expert_parallel_cuts(model, experts_plan, kernel)
            for name, ggml_type in experts_plan.items():
                if not all(kernel.supports(t) for t in _stack_types(ggml_type)):
                    continue
                module_name, _, param_name = name.rpartition(".")
                module = model.get_submodule(module_name)
                param = module._parameters.get(param_name)
                if param is None or param.dim() != 3:
                    continue
                E, rows, cols = param.shape
                # Keep the file's (E, out, row_bytes) blocks; the stack is marked transposed, not re-laid out.
                transposed = bool(getattr(module, "is_transposed", False))
                if transposed:
                    rows, cols = cols, rows
                if any(cols % _ref.GGML_BLOCK[t][0] for t in _stack_types(ggml_type)):
                    continue
                cut = cuts.get(module_name)
                if cut is not None:
                    module.__dict__.setdefault(_EXPERT_CUT, {})[param_name] = (E, *cut)
                placeholder = torch.empty(
                    (
                        E if cut is None else cut[1] - cut[0],
                        rows,
                        _expert_row_bytes(ggml_type, cols),
                    ),
                    dtype = torch.uint8,
                    device = param.device,
                )
                module._parameters[param_name] = nn.Parameter(placeholder, requires_grad = False)
                module.__dict__.setdefault("_unsloth_gguf_expert_types", {})[param_name] = (
                    int(ggml_type),
                    int(cols),
                    transposed,
                )
                replaced[name] = module
        return replaced

    return replace


def _mixed_type_sources(header, mapping):
    """{param: {source pattern: ggml type}} for params whose GGUF sources differ in ggml type."""
    if header is None or not mapping:
        return {}
    import copy

    from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key

    mapping = copy.deepcopy(mapping)
    renamings = [entry for entry in mapping if isinstance(entry, WeightRenaming)]
    converters = [entry for entry in mapping if isinstance(entry, WeightConverter)]
    sources = {}
    for info in header.tensors:
        param, pattern = rename_source_key(info.name, renamings, converters)
        if pattern is not None:
            sources.setdefault(param, {})[pattern] = int(info.ggml_type)
    # Packed blocks can't join dense rows, so float + packed sources count as mixed.
    return {
        param: by
        for param, by in sources.items()
        if len(set(by.values())) > 1 and not set(by.values()) <= _UNPACKED_TYPES
    }


def _packed_halves(mixed, mapping):
    """{param: type code} of expert stacks joined from two quantized tensors, which stay packed."""
    from transformers.integrations.gguf.gguf_conversion_mapping import ConcatenateRows

    if not mixed or gguf_expert_param_class() is None:
        return {}
    joins = {
        tuple(getattr(entry, "source_patterns", ()))
        for entry in mapping
        if [type(op) for op in getattr(entry, "operations", ())] == [ConcatenateRows]
        and entry.operations[0].dim == 1
    }
    out = {}
    for param, by_source in mixed.items():
        order = next((p for p in joins if len(p) == 2 and set(p) == set(by_source)), None)
        if (
            param.endswith(".experts.gate_up_proj")
            and order is not None
            and not set(by_source.values()) & _UNPACKED_TYPES
        ):
            out[param] = _halves_type(*(by_source[pattern] for pattern in order))
    return out


def _gguf_plan_factory(original):
    def plan(header, mapping):
        quantized, packable, permutations = original(header, mapping)
        mixed = _mixed_type_sources(header, mapping)
        halves = _packed_halves(mixed, mapping)
        for param, code in halves.items():
            if param in packable:
                packable[param] = code
                mixed.pop(param)
        for param in mixed:
            packable.pop(param, None)
            permutations.pop(param, None)
        if mixed:
            print(
                f"Unsloth: {len(mixed)} GGUF weights join tensors of different quant types (first: "
                f"{next(iter(mixed))}); they are dequantized to 16-bit, the rest stays packed."
            )
        return quantized, packable, permutations

    return plan


def _per_source_dequantize(quantizer, conversions):
    if not getattr(quantizer, "supported", False) or not isinstance(conversions, list):
        return conversions
    mixed = _mixed_type_sources(
        getattr(quantizer, "header", None), getattr(quantizer, "mapping", None)
    )
    if not mixed:
        return conversions
    from transformers.core_model_loading import WeightConverter
    from transformers.integrations.gguf.gguf_conversion_mapping import ConcatenateRows, Dequantize

    for converter in conversions:
        if not isinstance(converter, WeightConverter):
            continue
        for op in converter.operations:
            if type(op) is ConcatenateRows and op.dim == 1:
                op.__class__ = _padded_concatenate_class()
            elif type(op) is Dequantize:
                op.__class__ = _per_source_dequantize_class()
                op.per_source = mixed
    return conversions


@functools.lru_cache(maxsize = None)
def _padded_concatenate_class():
    from transformers.integrations.gguf.gguf_conversion_mapping import ConcatenateRows
    class PaddedConcatenateRows(ConcatenateRows):
        """Packed rows of two quant types: the narrower ones are zero-padded to the wider one's bytes."""

        @torch.no_grad
        def convert(self, input_dict, *args, **kwargs):
            tensors = [t for v in input_dict.values() for t in (v if isinstance(v, list) else [v])]
            widths = {t.shape[-1] for t in tensors}
            if len(widths) > 1 and all(t.dtype == torch.uint8 for t in tensors):
                width = max(widths)

                def pad(t):
                    return torch.nn.functional.pad(t, (0, width - t.shape[-1]))

                for key, value in list(input_dict.items()):
                    input_dict[key] = (
                        [pad(t) for t in value] if isinstance(value, list) else pad(value)
                    )
            return super().convert(input_dict, *args, **kwargs)

    return PaddedConcatenateRows


@functools.lru_cache(maxsize = None)
def _per_source_dequantize_class():
    from transformers.integrations.gguf.gguf_conversion_mapping import Dequantize
    class PerSourceDequantize(Dequantize):
        @torch.no_grad
        def convert(
            self,
            input_dict,
            source_patterns,
            target_patterns,
            full_layer_name = None,
            **kwargs,
        ):
            by_source = getattr(self, "per_source", {}).get(full_layer_name)
            # `ggml_types` names only what must unpack; a stack whose halves stay packed is not in it.
            if by_source is None or full_layer_name not in self.ggml_types:
                return super().convert(
                    input_dict,
                    source_patterns,
                    target_patterns,
                    full_layer_name = full_layer_name,
                    **kwargs,
                )
            values = {}
            for key, tensors in input_dict.items():
                blocks = tensors[0] if isinstance(tensors, list) else tensors
                ggml_type = by_source[key]
                if ggml_type in _UNPACKED_TYPES or blocks.dtype != torch.uint8:
                    values[key] = blocks.to(self.dtype)
                    continue
                block_elements, block_bytes = _ref.GGML_BLOCK[ggml_type]
                cols = blocks.shape[-1] // block_bytes * block_elements
                flat = blocks.reshape(-1, blocks.shape[-1])
                values[key] = _ref.dequantize_gguf(
                    flat, ggml_type, (flat.shape[0], cols), self.dtype
                ).reshape(*blocks.shape[:-1], cols)
            return values

    return PerSourceDequantize


def _dequantize_blocks_compat(
    data,
    ggml_type,
    dtype = torch.float32,
):
    """Stands in for transformers' `dequant.dequantize`; returns a flat result."""
    block_elems, block_bytes = _ref.GGML_BLOCK[int(ggml_type)]
    cols = data.shape[-1] // block_bytes * block_elems
    rows = data.numel() // data.shape[-1] if data.dim() else 1
    return _ref.dequantize_gguf(
        data.reshape(rows, -1), int(ggml_type), (rows, cols), dtype
    ).reshape(-1)


@contextlib.contextmanager
def gguf_packed_load(gguf_path = None):
    """Reentrant: overlapping loads share the patches."""
    reason = gguf_packed_supported()
    if reason is not None:
        raise RuntimeError(
            f"Unsloth: `gguf_packed = True` needs transformers >= {GGUF_PACKED_MIN_TRANSFORMERS} ({reason}). "
            "Upgrade transformers, or load without `gguf_packed` to dequantize the GGUF to 16-bit."
        )
    with _scanning_gguf_splits(), _gguf_packed_patches():
        if gguf_path is not None:
            import transformers.integrations.gguf.gguf_conversion_mapping as mapping_module
            _check_architecture(_gguf_architecture(gguf_path), mapping_module.GGUF_ARCHS)
        yield


@contextlib.contextmanager
def reading_whole_gguf():
    """For a dense load: every part of a split file, and the quantization types that transformers lacks (MXFP4)."""
    try:
        import transformers.integrations.gguf.dequant as dequant_module
        import transformers.integrations.gguf.kernels as kernels_module
        known, decode = frozenset(dequant_module._DEQUANT), kernels_module._dequantize_chunk
    except Exception:
        decode = None
    if decode is None:  # an older transformers decodes with the gguf package, which has them
        yield  # not in the except: this error would join the load's own
        return
    if decode.__module__ == kernels_module.__name__:

        @functools.wraps(decode)
        def decode_any(
            weight,
            ggml_type,
            rows,
            cols,
            dtype,
            indices = None,
        ):
            if ggml_type in known:
                return decode(weight, ggml_type, rows, cols, dtype, indices)
            weight = weight if indices is None else weight.index_select(0, indices)
            return _ref.dequantize_gguf(weight.reshape(rows, -1), ggml_type, (rows, cols), dtype)

        decode_any.__module__ = __name__
        kernels_module._dequantize_chunk = decode_any
    with _gguf_reader_types():
        yield


def _read_every_gguf_part():
    """transformers' own readers stop at the first part of a split file, which llama.cpp's
    --no-tensor-first-split leaves without a tensor. Acts only within `_scanning_gguf_splits`."""
    try:
        import transformers.quantizers.quantizer_gguf as quantizer_module
        from transformers.integrations.gguf.reader import GgufHeader  # noqa: F401
        quantizer_cls = quantizer_module.GgufHfQuantizer
    except Exception:
        return  # an older transformers has the legacy reader alone (gguf_fast_metadata.py)

    # Every load comes here before a packed one patches the class, so closing that one restores these.
    with _READER_TYPES_LOCK:
        _split_aware_gguf_metadata()
        read_header, get_state_dict = quantizer_cls.read_header, quantizer_cls.get_state_dict
        if read_header.__module__ != quantizer_module.__name__:
            return

        @functools.wraps(read_header)
        def read_every_header(self, gguf_file):
            dense = self.quantization_config.dequantize
            result = read_header(self, gguf_file)
            if dense and _SCAN_GGUF_SPLITS.get() and getattr(self, "header", None) is not None:
                if len(gguf_split_paths(gguf_file)) > 1:
                    self.header, self._unsloth_part_owner = _merged_header(gguf_file)
            return result

        @functools.wraps(get_state_dict)
        def read_every_tensor(self, checkpoint_file, model):
            owners = getattr(self, "_unsloth_part_owner", None)
            if owners and getattr(self, "supported", False):
                return _split_state_dict(owners, self.header)
            return get_state_dict(self, checkpoint_file, model)

        for wrapper in (read_every_header, read_every_tensor):
            wrapper.__module__ = __name__
        quantizer_cls.read_header = read_every_header
        quantizer_cls.get_state_dict = read_every_tensor


@_shared_patches
@contextlib.contextmanager
def _gguf_packed_patches():
    import transformers.integrations.gguf.gguf_conversion_mapping as mapping_module
    import transformers.integrations.gguf.kernels as kernels_module
    import transformers.quantizers.quantizer_gguf as quantizer_module

    from .gguf_packed_archs import EXTRA_GGUF_ARCHS

    saved_archs = dict(mapping_module.GGUF_ARCHS)
    quantizer_cls = quantizer_module.GgufHfQuantizer
    saved_read_header = quantizer_cls.read_header
    saved_after = quantizer_cls._process_model_after_weight_loading
    saved_update_dtype = quantizer_cls.__dict__.get("update_dtype")
    saved_get_kernel = quantizer_module.get_gguf_kernel
    saved_replace = quantizer_module.replace_with_gguf_modules
    saved_plan = quantizer_module.get_gguf_plan
    saved_kernel_global = kernels_module._gguf_kernel
    saved_dequantize = kernels_module.dequantize
    saved_get_state_dict = quantizer_cls.get_state_dict
    saved_update_conversions = quantizer_cls.__dict__.get("update_weight_conversions")
    config_archs = _extra_gguf_config_archs()
    config_archs.__enter__()
    reader_types = _gguf_reader_types()
    reader_types.__enter__()
    try:
        for arch, builder in EXTRA_GGUF_ARCHS.items():
            mapping_module.GGUF_ARCHS.setdefault(arch, builder)

        def read_header(self, gguf_file):
            # Record file identities before reading, for the export's source check; [] matches none, None would skip it.
            self._unsloth_identities_before_load = _gguf_file_identities(gguf_file) or []
            _check_architecture(_gguf_architecture(gguf_file), mapping_module.GGUF_ARCHS)
            config = self.quantization_config
            asked_dequantize = config.dequantize
            result = saved_read_header(self, gguf_file)
            if getattr(self, "header", None) is not None:
                # Weight scales are kept out of the tensor map and folded into their weights after the load.
                header, owners = _merged_header(gguf_file)
                # Fused attn_qkv_gate / ssm_beta_alpha tensors read as row slices of the same bytes in the same shard.
                header = _split_fused_gguf_tensors(header)
                fused_rows = {}
                for info in header.tensors:
                    if info.name not in owners:
                        source = _fused_source_name(info.name)
                        owners[info.name] = owners[source]
                        if source.endswith(".weight"):
                            fused_rows.setdefault(source, []).append(int(info.shape[0]))
                self._unsloth_fused_rows = fused_rows
                scales = _weight_scale_tensors(header)
                _gguf_disk_load_header(header, scales)
                if scales:
                    drop = {info.name for info in scales.values()}
                    header = header._replace(
                        tensors = tuple(i for i in header.tensors if i.name not in drop)
                    )
                hooks = _arch_load_hooks(header.architecture)
                if hooks is not None and hooks[0]:
                    header = header._replace(
                        tensors = tuple(i for i in header.tensors if i.name not in hooks[0])
                    )
                header = _drop_unmodelled_tensors(header, gguf_file)
                self.header = header
                if getattr(self, "headers", None):  # transformers >= 5.28 reads these
                    self.headers = [header]
                self._unsloth_tensor_owner = owners
                self._unsloth_weight_scales = scales
                if (
                    len(gguf_split_paths(gguf_file)) > 1
                    and config.dequantize
                    and not asked_dequantize
                ):
                    # The first shard of a split file holds metadata only, which read as "nothing quantized".
                    config.dequantize = False
                    self.validate_environment()
            return result

        def get_state_dict(self, checkpoint_file, model):
            _gguf_disk_load_files(self, model, checkpoint_file)
            _finish_arch_tables(self, model, checkpoint_file)
            _ignore_folded_keys(self, model)
            owners = getattr(self, "_unsloth_tensor_owner", None)
            # Tensors outside the merged header's own file need the owner-aware reader, even if one shard holds all.
            if (
                getattr(self, "supported", False)
                and owners
                and any(h.path != self.header.path for h in owners.values())
            ):
                return _cut_expert_rows(self, model, _split_state_dict(owners, self.header))
            state_dict = saved_get_state_dict(self, checkpoint_file, model)
            scales = getattr(self, "_unsloth_weight_scales", None)
            if scales and isinstance(state_dict, dict):
                drop = {info.name for info in scales.values()}
                state_dict = {k: v for k, v in state_dict.items() if k not in drop}
            return _cut_expert_rows(self, model, state_dict)

        def after_weight_loading(self, model, **kwargs):
            _check_every_parameter_fed(self, model)
            hooks = _arch_load_hooks(getattr(getattr(self, "header", None), "architecture", None))
            if hooks is not None and hooks[3] is not None:
                hooks[3](model)
            _apply_weight_scales(self, model)
            attention = getattr(getattr(model, "config", None), "_attn_implementation", None)
            model = saved_after(self, model, **kwargs)
            _keep_registered_attention(model, attention)
            convert_gguf_packed_model(model, self.dtype)
            _record_gguf_base(
                model,
                getattr(getattr(self, "header", None), "path", None),
                getattr(self, "_unsloth_fused_rows", None),
                getattr(self, "_unsloth_identities_before_load", None),
            )
            return model

        def update_dtype(self, dtype):
            # transformers advises float32 for its own kernels; Unsloth's dequantize into the compute dtype.
            config = self.quantization_config
            dequantize = config.dequantize
            config.dequantize = True
            try:
                return saved_update_dtype(self, dtype)
            finally:
                config.dequantize = dequantize

        def update_weight_conversions(
            self,
            weight_conversions,
            model = None,
        ):
            # transformers before 5.24 passes no model.
            if model is None:
                return _host_table_dequantize(
                    self,
                    _per_source_dequantize(
                        self, saved_update_conversions(self, weight_conversions)
                    ),
                )
            conversions = saved_update_conversions(self, weight_conversions, model)
            if getattr(self, "supported", False) and isinstance(conversions, list):
                conversions = _keep_float32_casts(conversions, model, self.dtype)
            return _host_table_dequantize(self, _per_source_dequantize(self, conversions))

        quantizer_cls.read_header = read_header
        quantizer_cls.get_state_dict = get_state_dict
        if saved_update_conversions is not None:
            quantizer_cls.update_weight_conversions = update_weight_conversions
        quantizer_cls._process_model_after_weight_loading = after_weight_loading
        if saved_update_dtype is not None:
            quantizer_cls.update_dtype = update_dtype
        quantizer_module.get_gguf_kernel = _UnslothGgufKernel
        quantizer_module.replace_with_gguf_modules = _replace_with_packed_modules_factory(
            saved_replace
        )
        quantizer_module.get_gguf_plan = _gguf_plan_factory(saved_plan)
        # Unpacking runs the reference on any device and never reaches for the hub kernel.
        kernels_module._gguf_kernel = False
        kernels_module.dequantize = _dequantize_blocks_compat
        yield
    finally:
        reader_types.__exit__(None, None, None)
        mapping_module.GGUF_ARCHS.clear()
        mapping_module.GGUF_ARCHS.update(saved_archs)
        quantizer_cls.read_header = saved_read_header
        quantizer_cls.get_state_dict = saved_get_state_dict
        if saved_update_conversions is not None:
            quantizer_cls.update_weight_conversions = saved_update_conversions
        config_archs.__exit__(None, None, None)
        quantizer_cls._process_model_after_weight_loading = saved_after
        if saved_update_dtype is not None:
            quantizer_cls.update_dtype = saved_update_dtype
        quantizer_module.get_gguf_kernel = saved_get_kernel
        quantizer_module.replace_with_gguf_modules = saved_replace
        quantizer_module.get_gguf_plan = saved_plan
        kernels_module._gguf_kernel = saved_kernel_global
        kernels_module.dequantize = saved_dequantize


def _dense_parameter(weight, dtype):
    return nn.Parameter(weight.to(dtype), requires_grad = False)


def _dequantize_gguf_rows(
    packed,
    ggml_type,
    rows,
    cols,
    dtype,
    chunk_elems = 1 << 26,
    device = None,
    scale = None,
):
    # Chunks decode where the blocks are, then copy into `device`: only one decoded chunk is on the card at a time.
    out = torch.empty((rows, cols), dtype = dtype, device = packed.device if device is None else device)
    if scale is not None:
        scale = scale.to(packed.device).reshape(())
    step = max(1, chunk_elems // max(cols, 1))
    for start in range(0, rows, step):
        stop = min(rows, start + step)
        chunk = gguf_ops().dequantize(
            packed[start:stop],
            ggml_type,
            (stop - start, cols),
            dtype if scale is None else torch.float32,
        )
        if scale is not None:
            chunk.mul_(scale)
        out[start:stop] = chunk
        # Freed before the next decode allocates, so two chunks are never live.
        del chunk
    return out


def _gguf_packed_head():
    from . import gguf_packed_head
    return gguf_packed_head


# fsdp2_load._PRELOAD: a parameter native FSDP2 sharded loading holds as this rank's dim-0 chunk.
_FSDP2_PRELOAD = "_unsloth_fsdp2_preload"


# What tp_native._load_gguf_slices leaves on the slice of a weight it read for this tensor parallel rank.
_TP_SLICE_MARKS = ("_unsloth_tp_preloaded", "_unsloth_tp_full_shape", "_unsloth_tp_preload_ranks")


def _packed_linear_of(weight, ggml_type, in_features, out_features, **kwargs):
    """A sharded row chunk stays the chunk; the module keeps the whole shape."""
    chunk = getattr(weight, _FSDP2_PRELOAD, None)
    tp_slice = {k: v for k, v in weight.__dict__.items() if k in _TP_SLICE_MARKS}
    if chunk is None and not tp_slice:
        return UnslothGGUFLinear.from_packed(
            weight.data, ggml_type, in_features, out_features, **kwargs
        )
    shape = tp_slice["_unsloth_tp_full_shape"] if chunk is None else chunk["shape"]
    whole = torch.empty(tuple(shape), dtype = weight.dtype, device = "meta")
    module = UnslothGGUFLinear.from_packed(whole, ggml_type, in_features, out_features, **kwargs)
    packed = nn.Parameter(weight.data, requires_grad = False)
    if chunk is not None:
        setattr(packed, _FSDP2_PRELOAD, chunk)
    packed.__dict__.update(tp_slice)
    module.weight_packed = packed
    _set_type_tag(module)
    return module


def _disk_backed(param):
    return param is not None and getattr(param, "_unsloth_disk", None) is not None


def _refuse_disk_backed(param, name):
    """A disk-tier weight's data is a placeholder, so the conversion cannot read it."""
    if _disk_backed(param):
        raise RuntimeError(
            f"Unsloth: {name} was put on disk by offload_layers while loading, but the packed GGUF load must convert "
            "it. Set UNSLOTH_GGUF_OFFLOAD_DISK=0 (the offloaded layers must then fit host RAM)."
        )


def _carry_disk_ref(old, new):
    """Keeps the DiskRef on the new parameter, so the offload swap still reads the weight from disk."""
    if _disk_backed(old) and new is not None:
        if (
            new.data.data_ptr() != old.data.data_ptr()
            or new.shape != old.shape
            or new.dtype != old.dtype
        ):
            raise RuntimeError(
                "Unsloth: a GGUF weight offload_layers put on disk while loading was changed by the packed "
                "conversion. Set UNSLOTH_GGUF_OFFLOAD_DISK=0 (the offloaded layers must then fit host RAM)."
            )
        new._unsloth_disk = old._unsloth_disk
    return new


def _native_nvfp4_scale(ggml_type, scale_numel):
    return int(ggml_type) == _GGML_NVFP4 and int(scale_numel) == 1


def _nvfp4_layout_of_gguf(packed):
    """64-value block: 4 scale bytes, then 4 groups of 8 bytes (low nibbles values 0-7, high nibbles 8-15)."""
    rows = packed.shape[0]
    blocks = packed.reshape(rows, -1, 36)
    scale = blocks[:, :, :4].reshape(rows, -1)
    if bool((scale == 0xFF).any()):
        return None  # 0xFF is 480 to ggml, which E4M3 cannot hold
    # ggml reads 0x7F as 0, E4M3 as NaN; it ignores the top bit.
    scale = torch.where(scale == 0x7F, torch.zeros_like(scale), scale & 0x7F)
    scale = scale.view(torch.float8_e4m3fn)
    groups = blocks[:, :, 4:].reshape(rows, -1, 8)
    low, high = groups & 0x0F, groups >> 4
    even = torch.cat([low[..., 0::2], high[..., 0::2]], dim = -1)
    odd = torch.cat([low[..., 1::2], high[..., 1::2]], dim = -1)
    return (even | (odd << 4)).reshape(rows, -1).contiguous(), scale.contiguous()


def _is_native_nvfp4(module):
    return (
        module.__dict__.get("_unsloth_gguf_native_nvfp4", False)
        and module._parameters.get("weight_packed") is not None
    )


def _native_nvfp4_under_lora(module):
    """The 16-bit base under a LoRA, even once merged, exists only in memory, so exports must write it."""
    base = module._modules.get("base_layer")
    return base is not None and base.__dict__.get("_unsloth_gguf_native_nvfp4", False)


def _dense_native_nvfp4(module, dtype):
    from ..kernels.nvfp4 import nvfp4_dequantize
    with torch.no_grad():
        # The int8 LoRA base keeps the codes in host RAM while it trains; the scales stay on the GPU.
        return nvfp4_dequantize(
            module.weight_packed.to(module.weight_scale.device),
            module.weight_scale,
            module.weight_global_scale,
            dtype or module._unsloth_nvfp4_dtype,
        )


def _native_nvfp4_linear(module, weight_scale, bias, dtype):
    """Uses Unsloth's NVFP4 kernels because the GGUF ones drop the per-tensor scale; None means stay dense."""
    weight = module.weight
    if (
        weight_scale is None
        or not _native_nvfp4_scale(module.ggml_type, weight_scale.numel())
        or module.input_permutation is not None
        or _disk_backed(weight)
    ):
        return None
    factor = float(weight_scale.reshape(-1)[0])
    if not (math.isfinite(factor) and factor > 0):
        return None
    layout = _nvfp4_layout_of_gguf(weight.data)
    if layout is None:
        return None
    codes, scale = layout
    from .onthefly_quant import _dense_state_dict_hook, _dequantize_onthefly_, _routed_linear_parts

    cls, _, forward = _routed_linear_parts()
    new = cls(module.in_features, module.out_features, bias = False, device = "meta")
    del new._parameters["weight"]
    # The kernels divide by the per-tensor scale (compressed-tensors' convention).
    divisor = torch.tensor([1.0 / factor], dtype = torch.float32, device = codes.device)
    for name, value in (
        ("weight_packed", codes),
        ("weight_scale", scale),
        ("weight_global_scale", divisor),
    ):
        new.register_parameter(name, nn.Parameter(value, requires_grad = False))
    if bias is not None:
        new.bias = nn.Parameter(bias.detach().to(dtype), requires_grad = False)
    # Matches `load_in_4bit = "nvfp4"` layers: merges, DoRA and saves decode with Unsloth's own kernels.
    new._unsloth_nvfp4_dtype = dtype
    new.forward = forward.__get__(new)
    new.dequantize_ = _dequantize_onthefly_.__get__(new)
    new._unsloth_onthefly_fp4 = True
    new._unsloth_gguf_native_nvfp4 = True
    new._register_state_dict_hook(_dense_state_dict_hook)
    return new


def convert_gguf_packed_model(model, dtype = None):
    """Swap transformers' GGUF modules for Unsloth's trainable ones; returns a census dict."""
    from transformers.integrations.gguf.utils import GgufEmbedding, GgufExperts, GgufLinear

    if dtype is None:
        dtype = getattr(model.config, "torch_dtype", None) or getattr(model.config, "dtype", None)
        if not isinstance(dtype, torch.dtype):
            dtype = torch.bfloat16
    census = {"packed_linear": 0, "packed_experts": 0, "dequantized": [], "types": {}}
    dense_of = {}
    output_embeddings = model.get_output_embeddings()
    host_embedding = _host_decoded_input_embedding(model, output_embeddings)
    if getattr(model, GGUF_EMBEDDING_HOME, None) is not None:
        table = model.get_input_embeddings()
        if table.weight.device.type == "cpu":
            census["embedding_on_host"] = next(n for n, m in model.named_modules() if m is table)
    for name, module in list(model.named_modules()):
        if isinstance(module, GgufEmbedding):
            key = module.weight
            _refuse_disk_backed(key, name)
            weight_scale = module.__dict__.pop("_unsloth_gguf_weight_scale_pending", None)
            on_host = module is host_embedding
            if key not in dense_of:
                table = _dequantize_gguf_rows(
                    module.weight,
                    module.ggml_type,
                    module.num_embeddings,
                    module.embedding_dim,
                    dtype,
                    device = "cpu" if on_host else None,
                    scale = weight_scale,
                )
                dense_of[key] = _dense_parameter(table, dtype)
            dense = nn.Embedding(
                module.num_embeddings, module.embedding_dim, device = "meta", dtype = dtype
            )
            dense.weight = dense_of[key]
            if on_host:
                # On the model too: FastLanguageModel's post_patch rebuilds the embedding module over this table.
                setattr(dense, GGUF_EMBEDDING_HOME, key.device)
                setattr(model, GGUF_EMBEDDING_HOME, key.device)
                census["embedding_on_host"] = name
            model.set_submodule(name, dense)
            census["dequantized"].append(name)
        elif isinstance(module, GgufLinear):
            in_features, out_features = module.in_features, module.out_features
            weight_scale = module.__dict__.pop("_unsloth_gguf_weight_scale_pending", None)
            if _gguf_packed_head().keep_head_packed(
                model, module, name, output_embeddings, weight_scale
            ):
                head = _gguf_packed_head().UnslothGGUFOutputHead.from_packed(
                    module.weight.data,
                    module.ggml_type,
                    in_features,
                    out_features,
                    compute_dtype = dtype,
                )
                model.set_submodule(name, head)
                census["packed_head"] = name
                census["types"][head.ggml_type_name] = (
                    census["types"].get(head.ggml_type_name, 0) + 1
                )
                continue
            is_head = module is output_embeddings or name.endswith("lm_head")
            native = (
                None if is_head else _native_nvfp4_linear(module, weight_scale, module.bias, dtype)
            )
            if native is not None:
                model.set_submodule(name, native)
                module.weight = None  # the blocks go now, not when the whole model is converted
                census["native_nvfp4"] = census.get("native_nvfp4", 0) + 1
                census["types"]["NVFP4"] = census["types"].get("NVFP4", 0) + 1
                continue
            if is_head or weight_scale is not None:
                _refuse_disk_backed(module.weight, name)
                # lm_head stays 16-bit; a weight with a GGUF weight scale is dense too, the scale folded in float32.
                key = module.weight
                if key not in dense_of and key.dtype != torch.uint8 and weight_scale is None:
                    # Tied to an already dense input embedding: share the table, cast in place so the tie holds.
                    if key.dtype != dtype:
                        key.data = key.data.to(dtype)
                    dense_of[key] = key
                if key not in dense_of:
                    weight = _dequantize_gguf_rows(
                        module.weight,
                        module.ggml_type,
                        out_features,
                        in_features,
                        dtype,
                        scale = weight_scale,
                    )
                    if module.input_permutation is not None:
                        weight = weight.index_select(1, torch.argsort(module.input_permutation))
                    dense_of[key] = _dense_parameter(weight, dtype)
                dense = nn.Linear(
                    in_features, out_features, bias = module.bias is not None, device = "meta"
                )
                dense.weight = dense_of[key]
                if module.bias is not None:
                    dense.bias = nn.Parameter(module.bias.detach().to(dtype), requires_grad = False)
                model.set_submodule(name, dense)
                census["dequantized"].append(name)
                continue
            bias = module.bias
            if bias is not None:
                if _disk_backed(bias) and bias.dtype != dtype:
                    _refuse_disk_backed(bias, f"{name}.bias")
                bias = _carry_disk_ref(
                    module.bias, nn.Parameter(bias.detach().to(dtype), requires_grad = False)
                )
            new = _packed_linear_of(
                module.weight,
                module.ggml_type,
                in_features,
                out_features,
                bias = bias,
                input_permutation = module.input_permutation,
                compute_dtype = dtype,
            )
            _carry_disk_ref(module.weight, new.weight_packed)
            model.set_submodule(name, new)
            census["packed_linear"] += 1
            census["types"][new.ggml_type_name] = census["types"].get(new.ggml_type_name, 0) + 1
        elif isinstance(module, GgufExperts):
            # Experts unpacked by transformers' own module have no LoRA path, so refuse.
            raise RuntimeError(
                "Unsloth: this unsloth_zoo cannot keep GGUF MoE experts packed. Update unsloth_zoo, or load "
                "without `gguf_packed`."
            )
        else:
            types_of = module.__dict__.pop("_unsloth_gguf_expert_types", None)
            expert_scales = module.__dict__.pop("_unsloth_gguf_expert_scales", {})
            cuts = module.__dict__.pop(_EXPERT_CUT, {})
            if not types_of:
                continue
            cls = gguf_expert_param_class()
            for param_name, (ggml_type, cols, transposed) in types_of.items():
                param = module._parameters[param_name]
                scale = expert_scales.get(param_name)
                new = cls(
                    param.data,
                    ggml_type = ggml_type,
                    packed_cols = cols,
                    packed_transposed = transposed,
                    packed_dtype = dtype,
                    packed_scales = None if scale is None else scale.to(param.device),
                )
                chunk = getattr(param, _FSDP2_PRELOAD, None)
                if chunk is not None:
                    # Logical shape stays the whole stack; shard_model makes the chunk this rank's shard.
                    if scale is not None:
                        raise RuntimeError(
                            "Unsloth: native FSDP2 sharded loading cut a GGUF expert stack that has a weight "
                            "scale; load it in full (UNSLOTH_FSDP2_GGUF_SHARDED_LOAD=0)."
                        )
                    new._original_shape = torch.Size(
                        (chunk["shape"][0],) + tuple(new._original_shape)[1:]
                    )
                    setattr(new, _FSDP2_PRELOAD, chunk)
                cut = cuts.get(param_name)
                if cut is not None:
                    # Logical shape stays the whole stack: PEFT sizes the expert LoRA for every expert.
                    E, lo, hi, mark = cut
                    tpn = _tp_native()
                    new._original_shape = torch.Size((E,) + tuple(new._original_shape)[1:])
                    setattr(new, tpn._EXPERT_PRELOAD, mark)
                    kept = new.numel() * new.element_size()
                    tpn.ep_packed_load_count(kept * E // (hi - lo), kept)
                module._parameters[param_name] = _carry_disk_ref(param, new)
                if scale is not None:
                    census["scaled_experts"] = census.get("scaled_experts", 0) + 1
                census["packed_experts"] += 1
                type_name = _expert_type_name(ggml_type)
                census["types"][type_name] = census["types"].get(type_name, 0) + 1
    if getattr(model.config.get_text_config(), "tie_word_embeddings", False):
        try:
            model.tie_weights()
        except Exception:
            pass
    if census.get("native_nvfp4"):
        from transformers.modeling_utils import PreTrainedModel
        from .onthefly_quant import _install_save_hook, _routed_linear_parts

        _routed_linear_parts()[1]()
        # A plain save_pretrained decodes these layers too: nothing reads their packed tensors back.
        _install_save_hook(PreTrainedModel)
        model._unsloth_onthefly_fp4 = census["native_nvfp4"]
    _warn_float32_packed_experts(dtype, census["packed_experts"])
    _drop_gguf_quantizer(model)
    if not getattr(model.config, "architectures", None):
        # GGUF metadata names no class, but llama.cpp's converter and vLLM pick the model by it.
        model.config.architectures = [type(model).__name__]
    model._unsloth_gguf_packed = True
    model.config.unsloth_gguf_packed = True
    model._unsloth_gguf_packed_census = census
    return census


_FLOAT32_EXPERTS_WARNED = [False]


def _cpu_experts_compute_float32():
    try:
        from ..device_type import DEVICE_TYPE

        if DEVICE_TYPE != "cpu":
            return False
        # zoo's helper reads the runtime only once it is loaded.
        import unsloth_zoo.cpu.runtime  # noqa: F401
        from unsloth_zoo.temporary_patches.moe_utils import _cpu_float32_experts
    except Exception:
        return False
    try:
        return bool(_cpu_float32_experts())
    except Exception:
        return False


def _warn_float32_packed_experts(dtype, packed_experts):
    if dtype != torch.float32 or not packed_experts or _FLOAT32_EXPERTS_WARNED[0]:
        return
    if _cpu_experts_compute_float32():
        return
    _FLOAT32_EXPERTS_WARNED[0] = True
    warnings.warn(
        f"Unsloth: dtype=torch.float32 was requested, but this GGUF's {packed_experts} MoE expert stacks are "
        "quantized and stay packed, and unsloth_zoo computes quantized experts in bfloat16 (float16 on GPUs "
        "without bfloat16) for speed. Attention, dense layers and the LoRA weights stay float32, but the routed "
        "expert matmuls and their LoRA gradients are 16-bit, so they can differ by a few percent from a full "
        "float32 run. Load with dtype=torch.bfloat16 to match the experts' precision.",
        stacklevel = 3,
    )


def _drop_gguf_quantizer(model):
    """transformers marks a GGUF quantizer `is_trainable = False`, so Trainer would refuse the LoRA."""
    for owner in (model, getattr(model, "model", None)):
        if owner is None:
            continue
        if getattr(owner, "hf_quantizer", None) is not None:
            owner.hf_quantizer = None
        if getattr(owner, "is_quantized", False):
            owner.is_quantized = False
    config = model.config
    for cfg in {
        id(config): config,
        id(config.get_text_config()): config.get_text_config(),
    }.values():
        if hasattr(cfg, "quantization_config"):
            try:
                delattr(cfg, "quantization_config")
            except Exception:
                cfg.quantization_config = None


def is_gguf_packed_model(model):
    if not isinstance(model, nn.Module):
        return False
    return (
        bool(_merge_densified_bases(model))
        or bool(_merge_densified_expert_params(model))
        or any(
            isinstance(module, UnslothGGUFLinear)
            or _is_native_nvfp4(module)
            or _native_nvfp4_under_lora(module)
            or any(getattr(p, "packed_format", None) == "gguf" for p in module._parameters.values())
            for module in model.modules()
        )
    )


def densify_gguf_packed_model(model, dtype = None):
    """Replace packed GGUF weights with their 16-bit values in place; returns the count."""
    _refuse_densify_offloaded(model)
    count = 0
    for name, module in list(model.named_modules()):
        if isinstance(module, UnslothGGUFLinear):
            weight = module.dequantize_weight(dtype or module.compute_dtype)
            dense = nn.Linear(
                module.in_features, module.out_features, bias = module.bias is not None, device = "meta"
            )
            dense.weight = nn.Parameter(weight, requires_grad = False)
            if module.bias is not None:
                dense.bias = module.bias
            model.set_submodule(name, dense)
            count += 1
            continue
        if _is_native_nvfp4(module):
            weight = _dense_native_nvfp4(module, dtype)
            module.dequantize_()
            module.weight = nn.Parameter(weight, requires_grad = False)
            module._unsloth_gguf_native_nvfp4 = False
            count += 1
            continue
        for param_name, param in list(module._parameters.items()):
            if getattr(param, "packed_format", None) == "gguf":
                module._parameters[param_name] = nn.Parameter(
                    param.dequantize(dtype = dtype or param.packed_dtype), requires_grad = False
                )
                count += 1
    return count


_GGUF_PACKED_STATE = "_unsloth_gguf_packed_state"


def _swap_class(module, cls):
    # accelerate keeps the wrapped forward as `_old_forward`; it must follow the class.
    old = module.__dict__.get("_old_forward")
    hooked = old is not None and getattr(old, "__func__", None) is type(module).forward
    module.__class__ = cls
    if hooked:
        module._old_forward = types.MethodType(cls.forward, module)


def _carry_fsdp2_chunk(packed, dense):
    """Carry the FSDP2 row tag to `dense`, or shard_model reads the chunk as a whole weight."""
    chunk = getattr(packed, _FSDP2_PRELOAD, None)
    if chunk is None or dense.dim() == 0:
        return dense
    start, stop = chunk["rows"]
    if dense.shape[0] != stop - start:
        return dense
    setattr(
        dense,
        _FSDP2_PRELOAD,
        dict(chunk, shape = (chunk["shape"][0],) + tuple(dense.shape[1:]), packed = False),
    )
    return dense


def _densify_in_place(module, stash_packed = True):
    module.__dict__.pop("_unsloth_gguf_int8_codes", None)
    _restore_gguf_packed(module)
    weight = module.dequantize_weight()
    packed = module._parameters.pop("weight_packed")
    permutation = module._buffers.pop("input_permutation", None)
    module._buffers.pop("input_inverse", None)
    module.__dict__.pop("_unsloth_packed_state", None)
    module.__dict__.pop("_unsloth_gguf_int8_codes", None)
    module.__dict__.pop("_unsloth_gguf_int8_ok", None)
    module._buffers.pop("_ggml_tag", None)
    module.__dict__.pop("_unsloth_gguf_shared", None)
    if stash_packed:
        module.__dict__[_GGUF_PACKED_STATE] = (packed, permutation, module.compute_dtype)
    _swap_class(module, nn.Linear)
    module.weight = _carry_fsdp2_chunk(packed, nn.Parameter(weight, requires_grad = False))


def _densify_packed_for_training(module):
    """Densifies in place with no packed-state stash, for PEFT wrappers."""
    if not isinstance(module, nn.Module):
        return 0
    has_packed = any(
        isinstance(sub, UnslothGGUFLinear)
        or _is_native_nvfp4(sub)
        or any(getattr(p, "packed_format", None) == "gguf" for p in sub._parameters.values())
        for sub in module.modules()
    )
    if not has_packed:
        return 0
    _refuse_densify_offloaded(module)
    count = 0
    for sub in module.modules():
        if isinstance(sub, UnslothGGUFLinear):
            if getattr(sub, "_unsloth_packed_lm_head", False):
                _gguf_packed_head().densify_packed_output_head(sub)
            else:
                _densify_in_place(sub, stash_packed = False)
            count += 1
            continue
        if _is_native_nvfp4(sub):
            sub.dequantize_()
            count += 1
            continue
        for param_name, param in list(sub._parameters.items()):
            if getattr(param, "packed_format", None) == "gguf":
                sub._parameters[param_name] = _carry_fsdp2_chunk(
                    param,
                    nn.Parameter(param.dequantize(dtype = param.packed_dtype), requires_grad = False),
                )
                count += 1
    return count


def _merge_densified_bases(model):
    """merge_adapter() bases: the dense weight is base + delta, the kept GGUF blocks are the base."""
    found = {}
    for module in model.modules():
        base = module._modules.get("base_layer")
        if base is not None and _GGUF_PACKED_STATE in base.__dict__:
            found[id(base)] = base
    return found


def is_gguf_dense_load(model):
    """gguf_packed = False loads hold 16-bit weights only in memory, so a merge must write them out."""
    record = getattr(model, "_unsloth_gguf_load_args", None)
    return isinstance(record, dict) and record.get("gguf_packed") is False


def _merged_dense_bases(model):
    """Bases merge_adapter() left merged hold base + delta, so a written base must subtract the delta."""
    found = {}
    for module in model.modules():
        base = module._modules.get("base_layer")
        merged = getattr(module, "merged_adapters", None)
        if (
            base is None
            or not merged
            or _GGUF_PACKED_STATE in base.__dict__
            or not isinstance(getattr(base, "weight", None), torch.Tensor)
            or not callable(getattr(module, "get_delta_weight", None))
        ):
            continue
        found[id(base)] = module
    return found


def _merge_densified_expert_params(model):
    """GGUF expert stacks that merge_adapter() densified under a live ParamWrapper."""
    found = {}
    for module in model.modules():
        stashed = module.__dict__.get("_unsloth_mxfp4_packed")
        if not isinstance(stashed, dict) or not stashed:
            continue
        getter = getattr(module, "get_base_layer", None)
        base = getter() if callable(getter) else module._modules.get("base_layer")
        if base is None:
            continue
        for param_name, packed in stashed.items():
            if getattr(packed, "packed_format", None) == "gguf":
                found[(id(base), param_name)] = packed
    return found


def _unmerged_packed_weight(module, dtype = None):
    """The base weight, without the adapter delta, of a Linear that a PEFT merge densified in place."""
    packed, permutation, compute_dtype = module.__dict__[_GGUF_PACKED_STATE]
    shape = (module.out_features, module.in_features)
    inverse = None if permutation is None else torch.argsort(permutation)
    ggml_type = int(module.__dict__["_ggml_type_key"])
    return _effective_weight(packed, ggml_type, shape, dtype or compute_dtype, inverse)


def _restore_packed_in_place(module):
    packed, permutation, _ = module.__dict__.pop(_GGUF_PACKED_STATE)
    device, dtype = module.weight.device, module.weight.dtype
    del module._parameters["weight"]
    _swap_class(module, UnslothGGUFLinear)
    module.compute_dtype = dtype
    if packed.device != device:
        packed = nn.Parameter(packed.data.to(device), requires_grad = False)
    module.register_parameter("weight_packed", packed)
    module._set_input_permutation(None if permutation is None else permutation.to(device))
    _set_type_tag(module)


def patch_peft_for_gguf_packed_linears():
    try:
        from peft.tuners.lora.layer import Linear as LoraLinear, LoraLayer
    except Exception:
        return False
    if not getattr(LoraLinear.merge, "_unsloth_gguf_patched", False):
        original_merge, original_unmerge = LoraLinear.merge, LoraLinear.unmerge

        def merge(self, *args, **kwargs):
            base = self.get_base_layer()
            if not isinstance(base, UnslothGGUFLinear):
                return original_merge(self, *args, **kwargs)
            _densify_in_place(base)
            try:
                # From the outermost patch again: lora_merge's rounding, which keeps a small LoRA, needs a dense base.
                return LoraLinear.merge(self, *args, **kwargs)
            finally:
                if not self.merged_adapters:
                    _restore_packed_in_place(base)

        def unmerge(self, *args, **kwargs):
            result = original_unmerge(self, *args, **kwargs)
            base = self.get_base_layer()
            if _GGUF_PACKED_STATE in base.__dict__ and not self.merged_adapters:
                _restore_packed_in_place(base)
            return result

        merge._unsloth_gguf_patched = unmerge._unsloth_gguf_patched = True
        LoraLinear.merge, LoraLinear.unmerge = merge, unmerge
    try:
        from peft.tuners.tuners_utils import BaseTuner
    except Exception:
        BaseTuner = None
    original_unload = getattr(BaseTuner, "_unload_and_optionally_merge", None)
    if original_unload is not None and not getattr(original_unload, "_unsloth_gguf_patched", False):

        @functools.wraps(original_unload)
        def _unload_and_optionally_merge(self, *args, **kwargs):
            model = original_unload(self, *args, **kwargs)
            # Unloaded, the merge is permanent: drop the kept GGUF blocks, or a later LoRA reads them as its base.
            for module in model.modules():
                module.__dict__.pop(_GGUF_PACKED_STATE, None)
            return model

        _unload_and_optionally_merge._unsloth_gguf_patched = True
        BaseTuner._unload_and_optionally_merge = _unload_and_optionally_merge

    def refuse(original):
        @functools.wraps(original)
        def init(self, *args, **kwargs):
            if isinstance(self.get_base_layer(), UnslothGGUFLinear):
                raise NotImplementedError(
                    f"Unsloth: `{original.__name__}` rewrites the base weight, which stays packed in its GGUF "
                    "blocks here and cannot be written. Use the default LoRA initialisation."
                )
            return original(self, *args, **kwargs)

        init._unsloth_gguf_patched = True
        return init

    for name in ("pissa_init", "olora_init", "corda_init", "loftq_init", "lora_ga_init"):
        original = getattr(LoraLayer, name, None)
        if original is not None and not getattr(original, "_unsloth_gguf_patched", False):
            setattr(LoraLayer, name, refuse(original))
    try:
        from peft.utils.other import ModulesToSaveWrapper
    except Exception:
        ModulesToSaveWrapper = None
    if ModulesToSaveWrapper is not None:
        original_mts_init = ModulesToSaveWrapper.__init__
        if not getattr(original_mts_init, "_unsloth_gguf_patched", False):

            def _mts_init(self, module_to_save, *args, **kwargs):
                _densify_packed_for_training(module_to_save)
                return original_mts_init(self, module_to_save, *args, **kwargs)

            _mts_init._unsloth_gguf_patched = True
            ModulesToSaveWrapper.__init__ = _mts_init
    try:
        from peft.utils.other import TrainableTokensWrapper
    except Exception:
        TrainableTokensWrapper = None
    if TrainableTokensWrapper is not None:
        original_ttw_init = TrainableTokensWrapper.__init__
        if not getattr(original_ttw_init, "_unsloth_gguf_patched", False):

            def _ttw_init(self, module_to_save, *args, **kwargs):
                _densify_packed_for_training(module_to_save)
                return original_ttw_init(self, module_to_save, *args, **kwargs)

            _ttw_init._unsloth_gguf_patched = True
            TrainableTokensWrapper.__init__ = _ttw_init
    try:
        from peft.tuners.trainable_tokens.layer import TrainableTokensLayer
    except Exception:
        TrainableTokensLayer = None
    if TrainableTokensLayer is not None:
        original_ttl_init = TrainableTokensLayer.__init__
        if not getattr(original_ttl_init, "_unsloth_gguf_patched", False):

            def _ttl_init(self, base_layer, *args, **kwargs):
                _densify_packed_for_training(base_layer)
                return original_ttl_init(self, base_layer, *args, **kwargs)

            _ttl_init._unsloth_gguf_patched = True
            TrainableTokensLayer.__init__ = _ttl_init
    return True


patch_peft_for_gguf_packed_linears()


def _swapped_weights_resident():
    try:
        from unsloth_zoo.block_swap import offload_active, swapped_weights_resident
    except Exception:
        return None
    try:
        return swapped_weights_resident if offload_active() else None
    except Exception:
        return None


def _deferred_swapped_reads():
    try:
        from unsloth_zoo.block_swap import deferred_swapped_state_dict
    except Exception:
        return contextlib.nullcontext(None)
    return (
        deferred_swapped_state_dict()
        if _swapped_weights_resident() is not None
        else contextlib.nullcontext(None)
    )


class _ResidentLayers:
    """Keeps the layer being read resident, so each offloaded layer is fetched once, not per tensor."""

    def __init__(self, model):
        self.enter = _swapped_weights_resident()
        self.stack, self.current = None, None
        if self.enter is None:
            return
        self.modules = dict(model.named_modules())
        entries = {
            f"{name}.{child}" if name else child
            for name, module in self.modules.items()
            if isinstance(module, nn.ModuleList)
            for child in module._modules
        }
        # Outermost entries only: a ModuleList inside a decoder layer (per-expert lists) must not hide the layer.
        self.layers = {
            n
            for n in entries
            if not any(".".join(n.split(".")[:k]) in entries for k in range(1, n.count(".") + 1))
        }
        # A module holding whole layers (the ModuleList, the decoder) is never fetched at once.
        self.above = {
            ".".join(n.split(".")[:k]) for n in self.layers for k in range(n.count(".") + 1)
        }

    def hold(self, owner_name):
        if self.enter is None:
            return False
        parts = owner_name.split(".") if owner_name else []
        anchor = next(
            (
                ".".join(parts[: k + 1])
                for k in range(len(parts))
                if ".".join(parts[: k + 1]) in self.layers
            ),
            owner_name,
        )
        if anchor != self.current:
            self.close()
            module = self.modules.get(anchor)
            if module is not None and anchor not in self.above:
                self.stack = contextlib.ExitStack()
                self.stack.enter_context(self.enter(module))
            self.current = anchor
        # Only swapped layers read from a reused slot; embeddings / lm_head stay put (no VRAM clone).
        return anchor in self.layers

    def close(self):
        stack, self.stack, self.current = self.stack, None, None
        if stack is not None:
            stack.close()


def _refuse_densify_offloaded(model):
    # BlockSwap refuses a swapped weight rebound to another shape or dtype, after half the model changed.
    if _swapped_weights_resident() is None:
        return
    packed = [
        p
        for m in model.modules()
        for p in m._parameters.values()
        if getattr(p, "packed_format", None) == "gguf"
        or isinstance(m, UnslothGGUFLinear)
        or _is_native_nvfp4(m)
    ]
    try:
        from unsloth_zoo.block_swap import _swapped_blocks_of
        swapped = bool(_swapped_blocks_of(packed))
    except Exception:
        swapped = bool(packed)
    if swapped:
        raise ValueError(
            "Unsloth: cannot densify a packed GGUF model while offload_layers keeps its layers in host memory. "
            "Remove the offload first (unsloth_zoo.block_swap.remove_block_swaps(model)) or load without "
            "offload_layers."
        )


# None: the written base is exact. Else the largest grid step, a share of the RMS, that `keep_lora_for_requant` moves.
_REQUANT_STEP = contextvars.ContextVar("unsloth_gguf_requant_step", default = None)


@contextlib.contextmanager
def lora_survives_requant(largest_step):
    token = _REQUANT_STEP.set(largest_step)
    try:
        yield
    finally:
        _REQUANT_STEP.reset(token)


def _adapted_weights(base):
    found = {}
    for module in base.modules():
        if "base_layer" in module._modules and getattr(module, "scaling", None):
            name = getattr(module, "parameter_name", None) or "weight"
            found[id(module.get_base_layer()), name] = module
    return found


def _lora_delta_rows(layer, value, stack):
    active = [a for a in layer.active_adapters if a in getattr(layer, "lora_A", ())]
    if len(active) != 1 or getattr(layer, "fan_in_fan_out", False):
        return None
    adapter = active[0]
    if adapter in (getattr(layer, "lora_variant", None) or ()) or layer.use_dora.get(adapter):
        return None
    if stack is not None:
        from .gguf_stream_merge import _add_expert_lora_delta, _expert_lora_factors

        experts, rows, cols = stack.packed_dims()
        factors, _ = _expert_lora_factors(layer, stack, [adapter], experts, rows, cols)
        if factors is None:
            return None

        def expert_rows(start, stop):
            delta = torch.zeros(stop - start, cols, device = value.device)
            _add_expert_lora_delta(delta, factors, value.device, start, rows, len(delta))
            return delta

        return expert_rows
    A, B = (x[adapter].weight.detach() for x in (layer.lora_A, layer.lora_B))
    if A.dim() != 2 or (B.shape[0], A.shape[1]) != tuple(value.shape):
        return None
    A, B = (x.to(value.device, torch.float32) for x in (A, B))
    scale = float(layer.scaling[adapter])
    return lambda start, stop: (B[start:stop] @ A).mul_(scale)


def _moved_for_requant(value, layer, tensor, name):
    from .lora_rounding import keep_lora_for_requant

    if value.dim() not in (2, 3) or not value.is_floating_point():
        return value
    stack = tensor if hasattr(tensor, "packed_dims") else None
    transposed = stack is not None and stack.packed_transposed
    if transposed:
        value = value.transpose(1, 2)
    value = keep_lora_for_requant(
        value, _lora_delta_rows(layer, value, stack), name, _REQUANT_STEP.get()
    )
    return value.transpose(1, 2) if transposed else value


def _checkpoint_tensors(folder):
    import glob
    import json

    kinds = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
    found = {}
    folder = glob.escape(os.fspath(folder))
    # Only the files the merge wrote: a copy the user keeps beside them stays as it is.
    for path in (
        path
        for name in ("model.safetensors", "model-*.safetensors")
        for path in glob.glob(os.path.join(folder, name))
    ):
        with open(path, "rb") as file:
            size = int.from_bytes(file.read(8), "little")
            header = json.loads(file.read(size))
        for name, info in header.items():
            start, stop = info.get("data_offsets", (0, 0))
            if info.get("dtype") in kinds and stop > start:
                where = path, 8 + size + start, stop - start
                found[name] = *where, kinds[info["dtype"]], tuple(info["shape"])
    return found


@torch.no_grad()
def keep_lora_in_merged_files(model, folder):
    """`lora_survives_requant` for the CPU export, which merges from the live weights: moves the merged ones."""
    import numpy as np

    from .lora_rounding import _checkpoint_key

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    names = {id(module): name.replace(".base_layer", "") for name, module in base.named_modules()}
    files, missing = _checkpoint_tensors(folder), []
    for (owner, field), layer in _adapted_weights(base).items():
        name, module = names[owner], layer.get_base_layer()
        key = _checkpoint_key(name, files) if field == "weight" else f"{name}.{field}"
        if isinstance(module, UnslothGGUFLinear):
            tensor, value = None, module.dequantize_weight(torch.float32)
        else:
            tensor = value = module._parameters.get(field)
            if hasattr(tensor, "packed_dims"):
                value = tensor.dequantize(dtype = torch.float32)
        path, offset, size, dtype, shape = files.get(key, (None, 0, 0, None, None))
        if value is None or shape != tuple(value.shape) or layer.merged_adapters:
            missing.append(name)
            continue
        value = value.detach()
        moved = _moved_for_requant(value, layer, tensor, name)
        if moved is value:
            continue
        with open(path, "r+b") as file:
            file.seek(offset)
            merged = torch.from_numpy(np.fromfile(file, np.uint8, size)).view(dtype).view(shape)
            merged = merged.float().add_(moved.float()).sub_(value.float()).to(dtype)
            file.seek(offset)
            file.write(memoryview(merged.view(-1).view(torch.uint8).numpy()))
    return missing


def _base_state_items(
    model,
    dtype,
    stream_to = None,
):
    """(checkpoint name, tensor) of every base weight: LoRA wrappers stripped, GGUF blocks dequantized."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    resident = _ResidentLayers(base)
    try:
        items = _base_state_items_of(base, dtype, resident)
        yield from _with_frozen_tables(base, dtype, stream_to, items)
    finally:
        resident.close()


_FROZEN_EXPORT_TILE_BYTES = 4 << 20
_FROZEN_STREAM_BYTES = 256 << 20
_STREAM_DTYPES = {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32"}


def _frozen_tiles(module, dtype, row_bytes, start, stop):
    chunk = max(1, min(1 << 20, _FROZEN_EXPORT_TILE_BYTES // max(1, row_bytes)))
    for lo in range(start, stop, chunk):
        ids = torch.arange(lo, min(lo + chunk, stop))
        yield lo, module.frozen_table_store.gather(ids, dtype = dtype).detach().cpu()


def _with_frozen_tables(base, dtype, stream_to, items):
    # Before any dequantizing: a table that cannot fit should fail now, not after the whole base is written.
    tables = _frozen_tables(base, dtype)
    direct, buffered = set(), []
    for name, module, out_dtype, nbytes in tables:
        if stream_to is not None and nbytes > _FROZEN_STREAM_BYTES and out_dtype in _STREAM_DTYPES:
            direct.add(name)
        else:
            _check_host_room(name, out_dtype, nbytes)
            buffered.append(nbytes)
    if direct:
        need, free = sum(nbytes for *_, nbytes in tables), shutil.disk_usage(stream_to[0]).free
        if free < need:
            raise RuntimeError(
                f"Unsloth: the decoded lookup tables of the 16-bit base need {need / 2**30:.1f} GiB of free disk space in "
                f"{stream_to[0]}, and {free / 2**30:.1f} GiB are free. Save the LoRA adapter instead, or save to a larger disk."
            )
    _check_disk_room(buffered)
    seen = set()
    for name, value in items:
        if name not in seen:
            seen.add(name)
            yield name, value
        del value
    # state_dict() omits these tables outside a full save_pretrained, so without their decoded rows the reload is random.
    for name, module, out_dtype, nbytes in tables:
        if name in seen:
            continue
        seen.add(name)
        if name in direct:
            stream_to[1].append((name, module, out_dtype, nbytes))
            continue
        _check_host_room(name, out_dtype, nbytes)
        value = _decoded_table_buffer((module.num_embeddings, *module.row_shape), out_dtype)
        row_bytes = math.prod(module.row_shape) * value.element_size()
        for lo, tile in _frozen_tiles(module, out_dtype, row_bytes, 0, module.num_embeddings):
            value[lo : lo + len(tile)] = tile
            del tile
        # A tensor over a mapped file cannot be resized, one in RAM can.
        value._unsloth_in_file = not value.untyped_storage().resizable()
        yield name, value
        del value


def _base_state_items_of(base, dtype, resident):
    modules = dict(base.named_modules())
    densified = _merge_densified_bases(base)
    densified_experts = _merge_densified_expert_params(base)
    merged_dense = _merged_dense_bases(base)
    adapted = _adapted_weights(base) if _REQUANT_STEP.get() is not None else {}
    # Disk/compressed swapped weights are stand-ins read per layer: a plain state_dict() would host-copy them all.
    with _deferred_swapped_reads() as resolve:
        state = base.state_dict(keep_vars = True)
    for key, tensor in state.items():
        if "lora_" in key or "lora_magnitude_vector" in key:
            continue
        # Base weights live at original_module or token_adapter.base_layer; the renames below strip those.
        if (
            ".modules_to_save." in key
            or ".trainable_tokens_delta" in key
            or ".trainable_tokens_original" in key
        ):
            continue
        name = (
            key.replace(".token_adapter", "")
            .replace(".base_layer", "")
            .replace(".original_module", "")
        )
        owner_name, _, leaf = key.rpartition(".")
        owner = modules.get(owner_name)
        offloaded = resident.hold(owner_name)
        deferred = resolve(tensor) if resolve is not None else None
        if deferred is not None:
            tensor = deferred
        if offloaded and owner is not None:
            # BlockSwap's state_dict hook returns plain host bytes for swapped weights, so read the live one.
            live = owner._parameters.get(leaf)
            if getattr(live, "packed_format", None) == "gguf":
                tensor = live
        if leaf == "weight_packed" and isinstance(owner, UnslothGGUFLinear):
            name, value = name[: -len("_packed")], owner.dequantize_weight(dtype)
        elif owner is not None and _is_native_nvfp4(owner) and leaf != "bias":
            if leaf != "weight_packed":
                continue  # the scales are part of the decoded weight
            name, value = name[: -len("_packed")], _dense_native_nvfp4(owner, dtype)
        elif leaf == "weight" and id(owner) in densified:
            # merge_adapter() densified this base: the merge adds the adapter itself, so write the base.
            value = _unmerged_packed_weight(owner, dtype)
        elif leaf == "weight" and id(owner) in merged_dense:
            # Dense GGUF load after merge_adapter(): the merge adds the adapters itself, so write the base.
            layer = merged_dense[id(owner)]
            value = tensor.detach().float()
            for adapter in layer.merged_adapters:
                value = value - layer.get_delta_weight(adapter).float().to(value.device)
            value = value.to(tensor.dtype)
        elif (id(owner), leaf) in densified_experts:
            # Expert stack: the merge adds the expert delta itself, so write the dequantized base.
            value = densified_experts[(id(owner), leaf)].dequantize(dtype = dtype)
        elif getattr(tensor, "packed_format", None) == "gguf":
            value = tensor.dequantize(dtype = dtype)
        else:
            # Unpacked tensors keep their dtype (A_log / dt_bias stay float32); only a float32 export widens them.
            value = tensor.detach()
            if deferred is not None:
                # A view of the offload slot, which the next layer's fetch overwrites.
                value = value.to("cpu", copy = True)
            if value.is_floating_point() and dtype == torch.float32 and value.dtype != dtype:
                value = value.to(dtype)
            elif offloaded and deferred is None:
                # Possibly a view of the offload slot, which the next layer's fetch overwrites.
                value = value.clone()
        layer = adapted.get((id(owner), leaf.removesuffix("_packed")))
        if layer is not None:
            value = _moved_for_requant(value, layer, tensor, name)
        yield name, value
        del value


def _frozen_tables(base, dtype):
    try:
        from unsloth_zoo.frozen_table_store import _decoded_export_name, iter_frozen_table_modules
    except ImportError:
        return []
    tables = []
    for module_name, module in iter_frozen_table_modules(base):
        suffix = _decoded_export_name(module)
        if not suffix or module.frozen_table_store is None:
            continue
        name = f"{module_name}.{suffix}" if module_name else suffix
        name = name.replace(".base_layer", "").replace(".original_module", "")
        out_dtype = (
            dtype
            if dtype is not None and module.table_dtype.is_floating_point
            else module.table_dtype
        )
        nbytes = (
            module.num_embeddings
            * math.prod(module.row_shape)
            * torch.empty((), dtype = out_dtype).element_size()
        )
        tables.append((name, module, out_dtype, nbytes))
    return tables


def _check_disk_room(sizes):
    """unsloth_zoo checks the disk one table at a time: refuse here when all together do not fit."""
    try:
        from unsloth_zoo.frozen_table_store import _available_host_bytes, _decoded_table_folder
    except ImportError:
        return
    in_files = [(n, folder) for n in sizes if (folder := _decoded_table_folder(n)) is not None]
    if not in_files:
        return
    import shutil

    largest, folder = max(in_files)
    # unsloth_zoo keeps a table that fits in RAM there when the disk has no room for its temporary copy.
    temporary = largest if largest > 0.9 * _available_host_bytes() else 0
    need, free = sum(sizes) + temporary, shutil.disk_usage(folder).free
    if free < need:
        raise RuntimeError(
            f"Unsloth: the 16-bit base holds {len(sizes)} decoded lookup tables, which need {need / 2**30:.1f} GiB of "
            f"free disk space in {folder} ({temporary / 2**30:.1f} GiB of it only during the save), and "
            f"{free / 2**30:.1f} GiB are free. Save the LoRA adapter instead, or save to a larger disk."
        )


def _decoded_table_buffer(shape, dtype):
    try:
        from unsloth_zoo.frozen_table_store import decoded_table_buffer
    except ImportError:
        return torch.empty(shape, dtype = dtype)
    return decoded_table_buffer(shape, dtype)


def _decoded_tables_beside(directory):
    try:
        from unsloth_zoo.frozen_table_store import decoded_tables_beside
    except ImportError:
        return contextlib.nullcontext()
    return decoded_tables_beside(directory)


def _check_host_room(name, out_dtype, nbytes):
    try:
        from unsloth_zoo.frozen_table_store import _available_host_bytes
    except ImportError:
        return
    try:
        from unsloth_zoo.frozen_table_store import _decoded_table_folder
    except ImportError:
        pass
    else:
        if _decoded_table_folder(nbytes) is not None:
            return
    available = _available_host_bytes()
    if available and nbytes > 0.9 * available:
        raise RuntimeError(
            f"Unsloth: the 16-bit base needs the decoded frozen table {name} ({nbytes / 2**30:.1f} GiB in "
            f"{out_dtype}), more than the {available / 2**30:.1f} GiB of free host RAM. Save the LoRA adapter "
            "instead, or merge on a machine with more RAM."
        )


_NGRAM_TABLE_SUFFIX = ".ple_embedding.ngram_embedding.weight"


def _ngram_table_shards(name, value, parts):
    """llama.cpp's qwen4exp converter needs the Qwen4 n-gram table as row chunks `shard_<i>` (#22973)."""
    if not name.endswith(_NGRAM_TABLE_SUFFIX):
        yield name, value.cpu()
        return
    prefix = name[: -len("weight")]
    # Views, since the table may exceed RAM; safetensors refuses views sharing one storage.
    for i, chunk in enumerate(torch.chunk(value.detach(), max(1, int(parts)), dim = 0)):
        own = torch.from_numpy(chunk.cpu().view(torch.uint8).numpy()).view(chunk.dtype)
        yield f"{prefix}shard_{i}.weight", own


# Per-expert release names (gate, up, down) that llama.cpp and transformers 4 read.
_PER_EXPERT_RELEASES = {
    "qwen2_moe": ("gate_proj", "up_proj", "down_proj"),
    "qwen3_moe": ("gate_proj", "up_proj", "down_proj"),
    "glm5_next_text": ("gate_proj", "up_proj", "down_proj"),
    "lfm2_moe": ("w1", "w3", "w2"),
    "minimax_m2": ("w1", "w3", "w2"),
}


def _release_tensors(name, value, model_type):
    experts = _PER_EXPERT_RELEASES.get(model_type)
    if experts is None:
        return [(name, value)]
    if model_type == "glm5_next_text":
        name = re.sub(r"\.(attn|ffn)_hc\.(fn|base|scale)$", r".hc_\1_\2", name)
        name = name.replace(".self_attn.forget_gate.", ".self_attn.")
        name = name.replace(".indexer.selector.", ".indexer.")
        if name.endswith(".self_attn.conv1d.weight"):
            prefix = name[: -len("conv1d.weight")]
            return [(f"{prefix}{p}_conv1d.weight", v) for p, v in zip("qkv", value.chunk(3))]
    elif model_type == "minimax_m2":
        name = name.replace(".mlp.", ".block_sparse_moe.")
    prefix, _, stack = name.rpartition(".")
    if not prefix.endswith(".experts") or stack not in ("gate_up_proj", "down_proj"):
        return [(name, value)]
    gate, up, down = experts
    if stack == "down_proj":
        return [(f"{prefix}.{e}.{down}.weight", v) for e, v in enumerate(value)]
    return [
        (f"{prefix}.{e}.{leaf}.weight", half)
        for e, v in enumerate(value)
        for leaf, half in zip((gate, up), v.chunk(2))
    ]


def _set_ngram_parts(config, parts):
    holders = [config]
    if isinstance(config.get("text_config"), dict):
        holders.append(config["text_config"])
    declared = [h for h in holders if "split_ngram_parts" in h or h.get("ple_layer_ids")]
    for holder in declared or holders[:1]:
        holder["split_ngram_parts"] = parts


_CHECKPOINT_FILES = (
    "model.safetensors",
    "model-*.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
    "pytorch_model-*.bin",
    "pytorch_model.bin.index.json",
)


def _write_frozen_shards(directory, shards, weight_map, name, module, dtype, nbytes, parts, limit):
    import json

    rows = module.num_embeddings
    row_bytes = nbytes // rows
    split = name.endswith(_NGRAM_TABLE_SUFFIX)
    prefix = name.removesuffix("weight")
    # torch.chunk uses ceil division and can return fewer than the requested number of pieces.
    count = max(1, int(parts)) if split else 1
    step = (rows + count - 1) // count
    part = row = 0
    while row < rows:
        start, offset, entries = row, 0, {}
        while row < rows:
            length = min(step, rows - row)
            size = length * row_bytes
            if offset and offset + size > limit:
                break
            key = f"{prefix}shard_{part}.weight" if split else name
            entries[key] = dict(
                dtype = _STREAM_DTYPES[dtype],
                shape = [length, *module.row_shape],
                data_offsets = [offset, offset + size],
            )
            offset += size
            row += length
            part += 1
        header = json.dumps(
            {"__metadata__": {"format": "pt"}, **entries}, separators = (",", ":")
        ).encode()
        header += b" " * (-len(header) % 8)
        file = f"model-{len(shards) + 1:05d}.safetensors"
        path = os.path.join(directory, file)
        with open(path, "xb") as out:
            out.write(len(header).to_bytes(8, "little"))
            out.write(header)
            for _, tile in _frozen_tiles(module, dtype, row_bytes, start, row):
                out.write(memoryview(tile.contiguous().view(torch.uint8).numpy()).cast("B"))
                del tile
            if out.tell() != 8 + len(header) + offset:
                raise RuntimeError(f"Unsloth: decoded size mismatch for {name}")
        shards.append(file)
        weight_map.update(dict.fromkeys(entries, file))
    return part


def _dense_shard_bytes():
    """RAM a temporary shard may fill: 4 GiB, or down to 128 MiB when less than 16 GiB are available."""
    available = _host_available_bytes()
    if available <= 0 or os.environ.get("UNSLOTH_GGUF_ADAPTIVE_SHARDS", "1") == "0":
        return 4 << 30
    return min(4 << 30, max(128 << 20, available // 4))


def write_gguf_dense_base(
    model,
    directory,
    dtype = None,
    max_shard_bytes = None,
):
    """Write the dequantized base (safetensors shards, index, config.json); returns `directory`."""
    if max_shard_bytes is None:
        max_shard_bytes = _dense_shard_bytes()
    with _decoded_tables_beside(directory):
        return _write_gguf_dense_base(model, directory, dtype, max_shard_bytes)


def _write_gguf_dense_base(
    model,
    directory,
    dtype = None,
    max_shard_bytes = 4 << 30,
    state_items = None,
):
    import json

    if _REQUANT_STEP.get() is not None and not is_gguf_packed_model(model):
        max_shard_bytes = min(max_shard_bytes, 512 << 20)

    from safetensors.torch import save_file

    import glob

    os.makedirs(directory, exist_ok = True)
    # A stale checkpoint would shadow this one: transformers prefers model.safetensors over a sharded index.
    for pattern in _CHECKPOINT_FILES:
        for stale in glob.glob(os.path.join(glob.escape(str(directory)), pattern)):
            os.remove(stale)
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if dtype is None:
        dtype = (
            next(
                (m.compute_dtype for m in base.modules() if isinstance(m, UnslothGGUFLinear)),
                None,
            )
            or next(
                (
                    m._unsloth_nvfp4_dtype
                    for m in base.modules()
                    if m.__dict__.get("_unsloth_gguf_native_nvfp4", False)
                ),
                None,
            )
            or next(
                (m.__dict__[_GGUF_PACKED_STATE][2] for m in _merge_densified_bases(base).values()),
                None,
            )
            or next(
                (p.dtype for p in base.parameters() if p.is_floating_point()),
                torch.bfloat16,
            )
        )
    tied = bool(getattr(base.config.get_text_config(), "tie_word_embeddings", False))
    from .inkling2 import inkling2_release_dtype, is_inkling2_config

    # transformers keeps some Inkling 2 weights in float32 that the release stores in 16-bit; vLLM refuses that.
    release_dtypes = dtype != torch.float32 and is_inkling2_config(base.config)
    # Only the shard being filled is held in host memory.
    shards, shard, size, weight_map, total = [], {}, 0, {}, 0
    storages = set()
    ngram_parts = getattr(base.config.get_text_config(), "split_ngram_parts", None) or 1
    ngram_written = None
    model_type = getattr(base.config, "model_type", None)

    def flush():
        nonlocal shard, size
        if shard:
            file = f"model-{len(shards) + 1:05d}.safetensors"
            save_file(shard, os.path.join(directory, file), metadata = {"format": "pt"})
            shards.append(file)
            for name in shard:
                weight_map[name] = file
        shard, size = {}, 0
        storages.clear()

    deferred = []
    stream_to = None
    if (
        not release_dtypes
        and sys.byteorder == "little"
        and os.environ.get("UNSLOTH_GGUF_STREAM_TABLES", "1") != "0"
    ):
        stream_to = (directory, deferred)
    if state_items is None:
        state_items = _base_state_items(model, dtype, stream_to)
    else:
        state_items = _with_frozen_tables(base, dtype, stream_to, state_items)
    for name, value in state_items:
        if tied and name == "lm_head.weight":
            continue
        if release_dtypes and value.is_floating_point():
            value = value.to(inkling2_release_dtype(name, dtype))
        in_file = getattr(value, "_unsloth_in_file", False)
        nbytes = value.numel() * value.element_size()
        if size and size + nbytes > max_shard_bytes:
            # Flush before the host copy: a decoded GPU weight never sits in host RAM beside a full shard.
            flush()
        for written, (piece, value) in enumerate(
            _ngram_table_shards(name, value.contiguous(), ngram_parts), 1
        ):
            nbytes = value.numel() * value.element_size()
            # Safetensors cannot store aliases (e.g. T5's shared embeddings) in the same shard.
            storage = value.untyped_storage().data_ptr()
            if size and (size + nbytes > max_shard_bytes or storage in storages):
                flush()
            storages.add(storage)
            # Together in one shard: a shard holding part of a stack would keep all of it in host memory.
            shard.update(_release_tensors(piece, value, model_type))
            size += nbytes
            total += nbytes
        del value
        if in_file:
            # `_check_disk_room` counts one temporary file: free it before the next table is decoded.
            flush()
        if piece != name:
            ngram_written = written
    flush()
    for name, module, out_dtype, nbytes in deferred:
        written = _write_frozen_shards(
            directory,
            shards,
            weight_map,
            name,
            module,
            out_dtype,
            nbytes,
            ngram_parts,
            max_shard_bytes,
        )
        if name.endswith(_NGRAM_TABLE_SUFFIX):
            ngram_written = written
        total += nbytes
    count = len(shards)
    renamed = {}
    for index, _ in enumerate(shards, start = 1):
        old = os.path.join(directory, f"model-{index:05d}.safetensors")
        new = f"model-{index:05d}-of-{count:05d}.safetensors"
        os.replace(old, os.path.join(directory, new))
        renamed[f"model-{index:05d}.safetensors"] = new
    weight_map = {name: renamed[file] for name, file in weight_map.items()}
    with open(os.path.join(directory, "model.safetensors.index.json"), "w", encoding = "utf-8") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f, indent = 2)
    config = base.config.to_dict()
    config.pop("quantization_config", None)
    config.pop("unsloth_gguf_packed", None)
    if not config.get("architectures"):
        # A config read from GGUF metadata names no class; the converter and vLLM pick the model by it.
        config["architectures"] = [type(base).__name__]
    config["torch_dtype"] = config["dtype"] = str(dtype).replace("torch.", "")
    if ngram_written is not None:
        _set_ngram_parts(config, ngram_written)
    with open(os.path.join(directory, "config.json"), "w", encoding = "utf-8") as f:
        json.dump(config, f, indent = 2, default = str)
    return directory


_MERGE_BASE_PREFIX = ".unsloth_gguf_dense_base_"
_IN_USE = "in_use"


def _lock_merge_base(handle):
    try:
        try:
            import fcntl
        except ImportError:
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _this_machine():
    import platform

    boot = ""
    with contextlib.suppress(OSError):
        with open("/proc/sys/kernel/random/boot_id", encoding = "ascii") as file:
            boot = file.read().strip()
    return f"{platform.node()} {boot}\n".encode()


def _lock_excludes_others(path):
    """Some network drives grant every lock, also one that is held."""
    try:
        with open(path, "r+b", buffering = 0) as second:
            return not _lock_merge_base(second)
    except OSError:
        return False


def _hold_merge_base(root):
    handle = open(os.path.join(root, _IN_USE), "w+b", buffering = 0)
    if _lock_merge_base(handle) and _lock_excludes_others(handle.name):
        handle.write(_this_machine())
        return handle
    handle.close()
    # Without a mark no later export removes this copy. Windows may refuse to delete a mark another export reads.
    with contextlib.suppress(OSError):
        os.remove(handle.name)
    return None


def _remove_killed_merge_bases(parent):
    import shutil
    try:
        names = os.listdir(parent)
    except OSError:
        return
    for name in names:
        if not name.startswith(_MERGE_BASE_PREFIX):
            continue
        root = os.path.join(parent, name)
        # Never through a link or a Windows junction.
        if os.path.realpath(root) != os.path.join(os.path.realpath(parent), name):
            continue
        try:
            with open(os.path.join(root, _IN_USE), "r+b", buffering = 0) as handle:
                if not _lock_merge_base(handle):
                    continue
                handle.seek(0)
                if handle.read() != _this_machine():
                    continue
        except OSError:
            continue
        model = os.path.join(root, "model")
        shutil.rmtree(model, ignore_errors = True)
        if os.path.lexists(model):
            continue
        shutil.rmtree(root, ignore_errors = True)
        if os.path.exists(root):
            continue
        print(f"Unsloth: removed the temporary 16-bit model of a stopped export: `{root}`")


@contextlib.contextmanager
def gguf_dense_base_for_merge(
    model,
    save_directory,
    dtype = None,
):
    """Yields a merge-base resolver for a temporary 16-bit copy, or None when the base's checkpoint holds its weights."""
    from ..save import base_changed_since_load, write_changed_base

    dense = not is_gguf_packed_model(model)
    changed = dense and not is_gguf_dense_load(model)
    if changed and not base_changed_since_load(model):
        yield None
        return
    import shutil
    import tempfile

    parent = os.path.dirname(os.path.abspath(os.fspath(save_directory))) or "."
    os.makedirs(parent, exist_ok = True)
    _remove_killed_merge_bases(parent)
    root = tempfile.mkdtemp(prefix = _MERGE_BASE_PREFIX, dir = parent)
    directory = os.path.join(root, "model")
    in_use = None
    try:
        in_use = _hold_merge_base(root)
        os.mkdir(directory)
        print(
            "Unsloth: the base changed since it was loaded, so its current weights are written for the merge..."
            if changed
            else "Unsloth: writing the GGUF-loaded 16-bit base for the merge..."
            if dense
            else "Unsloth: dequantizing the packed GGUF base to 16-bit for the merge..."
        )
        (write_changed_base if changed else write_gguf_dense_base)(model, directory, dtype = dtype)

        def resolver(
            model_name = None,
            *args,
            **kwargs,
        ):
            return directory

        # unsloth_zoo then asks for disk space for one shard when it merges into this folder.
        resolver.is_temporary_copy = True
        yield resolver
    finally:
        if in_use is not None:
            in_use.close()
        shutil.rmtree(root, ignore_errors = True)
