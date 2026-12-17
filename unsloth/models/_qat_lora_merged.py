# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""QAT with LoRA on the merged weight: fake quantize Q(W + s * B @ A), not the frozen base alone.

Base-only QAT trains Q(W) x + s * B A x: the adapter runs unquantized beside a fake quantized base, and the export
merges W + s * B A in 16 bits and then quantizes it, so the exported model is not the model that was trained (a
LoRA update smaller than a quantization step can vanish from the export entirely).

get_peft_model(..., qat_scheme = ...) therefore trains every LoRA Linear over a torchao QAT base on
Q(W + s * B @ A) x by default (qat_lora_mode = "auto"; UNSLOTH_QAT_LORA_MODE sets the default): the weight the
torchao export writes, so the exported checkpoint is the trained model. "auto" falls back to base-only QAT, with a
warning, for adapters that cannot be merged (lora_dropout > 0, DoRA, ...); qat_lora_mode = "merged" raises
instead. qat_lora_mode = "base" keeps base-only QAT, the right mode for serving the quantized base with the
16-bit adapter left unmerged (vLLM --enable-lora): there the base is what gets quantized, not the merge.

The gradient uses the straight-through estimator through Q: dL/dA and dL/dB are exactly the ordinary LoRA
formulas (s * (G B)^T X and s * G^T (X A^T)), and dL/dX = G Q(W + s B A). So the backward costs what LoRA
costs; the forward adds one merge and one fake quantization of the weight per layer and optimizer step.

How: for weight-only recipes the base layer's weight fake quantizer returns the residual R = Q(W + s B A) - s B A
(no grad), so the unchanged LoRA forward (PEFT's, or Unsloth's fused LoRA kernels, which read the base weight
through that same quantizer) computes R x + s B A x = Q(W + s B A) x up to 16-bit rounding of R. Activation
quantized bases (int8 / fp8 activations) never take the fused kernels, and torchao's NVFP4 / MX linears quantize
inside forward(): there the LoRA layer runs the base forward on Q(W + s B A), bit for bit the exported layer (the
activation quantizer would amplify any rounding difference), and adds its adapter branch with value exactly 0 on
a detached input to carry the gradients. Live memory: one weight-sized tensor per layer while autograd holds it
(freed by gradient checkpointing, exactly like base-only QAT without the in-place rounding). It is computed
once per optimizer step and layer and cached (see _cached), so gradient accumulation micro batches and
checkpoint replays, compiled or not, reuse it until the adapter changes.

The merge is the one save.py's _merge_lora writes (fp32 W^T + s A^T B^T, cast back), shared through
qat_lora_merged_weight, so the exported 16-bit weights are bitwise the weights fake quantized in training.
int4, int8 / cactus and fp8-int4 on NVIDIA run the step after the merge as one bitwise-equal Triton pass
(kernels/qat_int4.py); UNSLOTH_QAT_LORA_FUSED=0 turns it off.
Disabled adapters, merged adapters and disabled quantizers (QAD teacher) fall back to the base-only behaviour.
Not mergeable: lora_dropout > 0 (the dropped input cannot be merged), DoRA and other LoRA variants, lora_bias,
fake quantized adapters (UNSLOTH_QAT_FAKE_QUANTIZE_LORA=1), static or learned scales, non-plain base weights and
more than one adapter on a layer."""

import contextlib
import copy
import functools
import os
import types
import warnings
import weakref

import torch
import torch.nn.functional as F

__all__ = [
    "resolve_qat_lora_mode",
    "qat_lora_merged_weight",
    "install_qat_lora_merged",
    "is_qat_lora_merged",
    "base_only_qat_lora_layers",
    "warn_base_only_qat_export",
    "qat_lora_merged_stats",
    "nearest_merge_rounding",
    "clear_merged_weight_cache",
    "merged_weight_cache_stats",
    "fused_stats",
]

_ENV = "UNSLOTH_QAT_LORA_MODE"
_LEGACY_ENV = "UNSLOTH_QAT_LORA_MERGED"
_FLAG = "_unsloth_qat_lora_merged"
_TEACHER = "_unsloth_qat_teacher"
_CHECKED = "_unsloth_qat_merged_checked"
_MERGE_ROUNDING_ENV = "UNSLOTH_MERGE_ROUNDING"
_COMPILE_ENV = "UNSLOTH_QAT_LORA_MERGED_COMPILE"
_STATS = {"layers": 0, "microscaling": 0, "calls": 0}
_TRUE = ("1", "true", "yes", "on")


_MODES = ("merged", "base", "auto")


def qat_lora_mode_from_legacy(mode = None, merged = None):
    """The earlier opt-in spelling: qat_lora_merged = True / False is qat_lora_mode = "merged" / "base"."""
    if merged is None:
        return mode
    if not isinstance(merged, bool):
        raise TypeError(f"Unsloth: qat_lora_merged must be True, False or None, got {merged!r}.")
    legacy = "merged" if merged else "base"
    if mode is not None and resolve_qat_lora_mode(mode) != legacy:
        raise ValueError(
            f"Unsloth: qat_lora_merged = {merged} conflicts with qat_lora_mode = {mode!r}; pass qat_lora_mode only."
        )
    return legacy


def resolve_qat_lora_mode(value = None, default = "auto"):
    """`qat_lora_mode` for QAT + LoRA: "merged" (train Q(W + s B A); refuses adapters that cannot be merged),
    "base" (fake quantize the frozen base only, for serving a quantized base with an unmerged 16-bit adapter,
    e.g. vLLM --enable-lora), or "auto" (merged, falling back to base with a warning when the adapters cannot be
    merged). None reads UNSLOTH_QAT_LORA_MODE (or the earlier UNSLOTH_QAT_LORA_MERGED=1 / 0), else `default`."""
    if value is None:
        value = os.environ.get(_ENV, "").strip().lower()
        legacy = os.environ.get(_LEGACY_ENV, "").strip().lower()
        if not value and legacy:
            value = "merged" if legacy in _TRUE else "base"
        value = value or default
    if not isinstance(value, str) or value.strip().lower() not in _MODES:
        raise ValueError(f"Unsloth: qat_lora_mode must be one of {_MODES} or None, got {value!r}.")
    return value.strip().lower()


@contextlib.contextmanager
def nearest_merge_rounding(model):
    """Round the 16-bit LoRA merge to nearest while exporting a merged QAT-LoRA model.

    unsloth_zoo's merge may round stochastically (UNSLOTH_MERGE_ROUNDING), which keeps sub-ulp LoRA updates in a
    16-bit export on average but moves about a quarter of the merged weights by one ulp, and so across
    quantization steps: the quantized export would no longer be the trained model. Other models: unchanged."""
    if not any(is_qat_lora_merged(m) for m in model.modules()):
        yield
        return
    previous = os.environ.get(_MERGE_ROUNDING_ENV)
    os.environ[_MERGE_ROUNDING_ENV] = "nearest"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(_MERGE_ROUNDING_ENV, None)
        else:
            os.environ[_MERGE_ROUNDING_ENV] = previous


def qat_lora_merged_stats():
    return dict(_STATS)


def is_qat_lora_merged(module):
    return bool(module.__dict__.get(_FLAG, False))


def _merged_fp32(W, A, B, scale):
    """fp32 (W + s * B @ A) laid out as save.py's _merge_lora computes it: W^T.addmm_(A^T, B^T, alpha = s)."""
    Wt = W.to(torch.float32, copy = True).t()
    Wt.addmm_(A.t().to(torch.float32), B.t().to(torch.float32), alpha = scale)
    return Wt.t()


def qat_lora_merged_weight(
    W,
    A,
    B,
    scale,
    dtype = None,
):
    """The merged 16-bit weight that training fake quantizes and the export writes."""
    with torch.no_grad():
        return _merged_fp32(W, A, B, scale).to(W.dtype if dtype is None else dtype)


# Opaque custom ops, so a torch.compile region runs these eagerly, bit for bit what the export computes:
# inductor otherwise fuses the 16-bit cast of the merged weight into the quantizer and skips its rounding
# (torch._inductor.config.emulate_precision_casts is off), which moves weights across quantization steps.
# Compile caches key on the op name: bump the suffix on schema changes.
_QUANTIZERS = {}
_QUANTIZER_KEYS = {}


def _quantizer_key(quantizer):
    """One registry entry per (class, config). The entry is a private copy, never a model's own module: a
    model's quantizer carries runtime state (`enabled`, a QAD teacher's pass-through) that must not reach another
    layer or model through the shared entry. Each wrapper checks its own quantizer's state before the op."""
    cls = type(quantizer)
    signature = (cls.__module__, cls.__qualname__, repr(getattr(quantizer, "config", None)))
    key = _QUANTIZER_KEYS.get(signature)
    if key is None:
        canonical = copy.deepcopy(quantizer)
        canonical.__dict__.pop("forward", None)
        if "enabled" in vars(canonical):
            canonical.enabled = True
        canonical.requires_grad_(False)
        _drop_qparams(canonical)
        _export_numerics(canonical)
        key = _QUANTIZER_KEYS[signature] = len(_QUANTIZERS)
        _QUANTIZERS[key] = canonical
    return key


def _residual_tail(merged, W, quantizer):
    quantized = quantizer(merged.to(W.dtype))
    # R = Q(W + s B A) - s B A, in fp32 before the one rounding to the weight dtype.
    return (quantized.to(torch.float32) - (merged - W.to(torch.float32))).to(quantized.dtype)


_COMPILED_TAILS = {}


def _compiled_tail(key, quantizer):
    """UNSLOTH_QAT_LORA_MERGED_COMPILE=1: the quantize + residual step as one inductor kernel per recipe, about
    3x less memory traffic. Triton's default fp32 division is not correctly rounded (about 1e-4 of the weights
    land one quantization step away from the export), so inductor's correctly rounded division is requested where
    this torch has it (eager_numerics.division_rounding). Off by default; int4 takes the fused kernel first."""
    if os.environ.get(_COMPILE_ENV, "0").strip().lower() not in _TRUE:
        return None
    fn = _COMPILED_TAILS.get(key)
    if fn is None:
        options = {"emulate_precision_casts": True}
        try:
            from torch._inductor import config as inductor_config
            if hasattr(getattr(inductor_config, "eager_numerics", None), "division_rounding"):
                options["eager_numerics.division_rounding"] = True
        except Exception:
            pass
        fn = _COMPILED_TAILS[key] = torch.compile(
            functools.partial(_residual_tail, quantizer = quantizer),
            dynamic = True,
            options = options,
        )
    return fn or None


def _int4_export_numerics(self, w):
    """torchao's Int4WeightFakeQuantizer (bf16 activations) as the export stores it: the same integer codes, with
    the group scale and zero point rounded to the weight dtype (Int4Tensor.from_hp keeps them in w.dtype). torchao's
    fake quantizer dequantizes with fp32 scales, about a third of the bf16 weights one rounding away from the
    checkpoint; this is bitwise its dequantized codes."""
    # torchao 0.17's Int4WeightFakeQuantizer has no `enabled` (0.18 added it, default True).
    if not getattr(self, "enabled", True):
        return w
    group_size = self.config.group_size
    grouped = w.to(torch.float32).view(w.shape[0], -1, group_size)
    max_val = torch.amax(grouped, dim = -1, keepdim = True)
    min_val = torch.amin(grouped, dim = -1, keepdim = True)
    scale = torch.clamp(max_val - min_val, min = 1e-6) / 15
    zero_point = min_val + scale * 8
    codes = torch.round((grouped - min_val) / scale).clamp(0, 15) - 8
    out = codes * scale.to(w.dtype).to(torch.float32) + zero_point.to(w.dtype).to(torch.float32)
    return out.view(w.shape).to(w.dtype)


def _export_numerics(quantizer):
    """Swap in export-exact numerics where torchao's fake quantizer and its real quantization differ."""
    config = getattr(quantizer, "config", None)
    if (
        type(quantizer).__name__ == "Int4WeightFakeQuantizer"
        and getattr(config, "activation_dtype", None) == torch.bfloat16
        and isinstance(getattr(config, "group_size", None), int)
    ):
        quantizer.forward = types.MethodType(_int4_export_numerics, quantizer)


def export_matched_config(model, base_config):
    """The torchao config a merged QAT-LoRA model exports with: its training config, except that fp8 weight +
    activation recipes quantize with torch's kernels (kernel_preference TORCH) instead of AUTO. AUTO picks MSLK's
    row quantize kernel when mslk is installed on sm90+, which rounds about 19% of the weights differently from
    the QAT fake quantizer (and the activations at serving time); torch's path is the fake quantizer bit for bit.
    Base-only models and other configs: unchanged."""
    if not any(is_qat_lora_merged(m) for m in model.modules()):
        return base_config
    if type(base_config).__name__ != "Float8DynamicActivationFloat8WeightConfig":
        return base_config
    try:
        import dataclasses
        from torchao.quantization.quantize_.common import KernelPreference
    except Exception:
        return base_config
    if getattr(base_config, "kernel_preference", None) != KernelPreference.AUTO:
        return base_config
    return dataclasses.replace(base_config, kernel_preference = KernelPreference.TORCH)


def _drop_qparams(quantizer):
    """torchao's Intx quantizer keeps its last scale / zero point as attributes. These are dynamic recipes, so drop
    them: the shared registry entry must not hold one layer's tensors (nor a CUDA graph pool's) after the op."""
    for name in ("scale", "zero_point"):
        value = quantizer.__dict__.get(name)
        if isinstance(value, torch.Tensor) and not isinstance(value, torch.nn.Parameter):
            quantizer.__dict__[name] = None


_FUSED_ENV = "UNSLOTH_QAT_LORA_FUSED"
_FUSED = {"calls": 0, "fallbacks": 0, "off": False}


def fused_stats():
    return dict(_FUSED)


def _int4_group_size(quantizer):
    """The group size when `quantizer` runs _int4_export_numerics (the int4 recipe), else None."""
    forward = quantizer.__dict__.get("forward")
    if getattr(forward, "__func__", None) is not _int4_export_numerics or not getattr(
        quantizer, "enabled", True
    ):
        return None
    return getattr(getattr(quantizer, "config", None), "group_size", None)


def _intx_symmetric_group_size(quantizer, dtype = None):
    """(group size, low precision scale, bits) of a symmetric int4 / int8 quantizer, else None; group 0 = PerAxis(0)."""
    if "forward" in quantizer.__dict__ or not getattr(quantizer, "enabled", True):
        return None
    config = getattr(quantizer, "config", None)
    try:
        from torchao.quantization.granularity import PerAxis, PerGroup
        from torchao.quantization.qat.fake_quantizer import IntxFakeQuantizer
        from torchao.quantization.quant_primitives import MappingType, ZeroPointDomain

        if not isinstance(quantizer, IntxFakeQuantizer):
            return None
        mro = type(quantizer).__mro__
        for name in ("forward", "_per_channel_or_group_forward"):
            if next(c for c in mro if name in c.__dict__) is not IntxFakeQuantizer:
                return None
        granularity = getattr(config, "granularity", None)
        bits = {torch.int4: 4, torch.int8: 8}.get(getattr(config, "dtype", None))
        ok = (
            bits is not None
            and getattr(config, "mapping_type", None) == MappingType.SYMMETRIC
            and (
                type(granularity) is PerGroup
                or (type(granularity) is PerAxis and getattr(granularity, "axis", None) == 0)
            )
            and getattr(config, "scale_precision", 0) in (None, torch.float32, dtype)
            and getattr(config, "zero_point_domain", None) == ZeroPointDomain.INT
            and getattr(config, "is_dynamic", False) is True
            and not getattr(config, "range_learning", True)
            and getattr(config, "eps", 0) is None
        )
    except Exception:
        return None
    if not ok:
        return None
    group_size = granularity.group_size if type(granularity) is PerGroup else 0
    return group_size, config.scale_precision in (None, dtype), bits


def _fp8_int4_group_size(quantizer):
    if (
        "forward" in quantizer.__dict__
        or "_fp8_activations_forward" in quantizer.__dict__
        or not getattr(quantizer, "enabled", True)
    ):
        return None
    config = getattr(quantizer, "config", None)
    group_size = getattr(config, "group_size", None)
    if getattr(config, "activation_dtype", None) != torch.float8_e4m3fn or not isinstance(
        group_size, int
    ):
        return None
    try:
        from torchao.quantization.qat.fake_quantizer import Int4WeightFakeQuantizer

        from ._qat_fp8_ste import _int4_fp8_activations_forward
    except Exception:
        return None
    if not isinstance(quantizer, Int4WeightFakeQuantizer):
        return None
    mro = type(quantizer).__mro__
    for name in ("forward", "_fp8_activations_forward"):
        if next(c for c in mro if name in c.__dict__) is not Int4WeightFakeQuantizer:
            return None
    if (
        Int4WeightFakeQuantizer.__dict__["_fp8_activations_forward"]
        is not _int4_fp8_activations_forward
    ):
        return None  # UNSLOTH_QAT_FP8_STE=0: torchao's own stage (zero row scales give NaN there)
    forward = Int4WeightFakeQuantizer.__dict__["forward"]
    while getattr(forward, "_unsloth_qat_weight_memo", False):
        forward = forward.__wrapped__
    if not getattr(forward, "__module__", "").startswith("torchao."):
        return None
    return group_size


@functools.lru_cache(maxsize = None)
def _intx_default_eps(dtype):
    """torchao's default group-scale eps in `dtype`: finfo.eps up to torchao 0.17, smallest_normal from 0.18."""
    from torchao.quantization.utils import get_group_qparams_symmetric

    scale, _ = get_group_qparams_symmetric(torch.zeros(1, 32, dtype = dtype), 4, 32, None)
    return float(scale.reshape(-1)[0])


def _fused_tail(
    merged,
    W,
    quantizer,
    quantized = False,
):
    if _FUSED["off"] or not W.is_cuda:
        return None
    group_size = _int4_group_size(quantizer)
    symmetric = None
    fp8_int4 = False
    if group_size is None:
        symmetric = _intx_symmetric_group_size(quantizer, W.dtype)
        if symmetric is not None:
            group_size, lowp_scale, bits = symmetric
        elif quantized:
            group_size = _fp8_int4_group_size(quantizer)
            fp8_int4 = group_size is not None
    if group_size is None or os.environ.get(_FUSED_ENV, "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return None
    try:
        from ..kernels import qat_int4
    except Exception:
        _FUSED["off"] = True
        return None
    if not qat_int4.supported(merged, W, group_size):
        _FUSED["fallbacks"] += 1
        return None
    try:
        if fp8_int4:
            out = qat_int4.fp8_int4_quantized(merged, W, group_size)
        elif symmetric is not None:
            eps = _intx_default_eps(W.dtype)
            out = qat_int4.intx_symmetric(
                merged, W, group_size, lowp_scale, eps, bits, quantized = quantized
            )
        else:
            out = qat_int4.int4_residual(merged, W, group_size, quantized = quantized)
    except torch.OutOfMemoryError:
        raise
    except Exception as exc:
        if type(exc).__module__.startswith("torch._dynamo"):
            raise
        _FUSED["off"] = True  # this Triton cannot build it: the eager path from now on
        warnings.warn(
            f"Unsloth: the fused int4 QAT-LoRA kernel failed ({exc!r}); using the eager path."
        )
        return None
    _FUSED["calls"] += 1
    return out


def _residual_eager(
    W,
    A,
    B,
    scale,
    quantizer,
    key = None,
):
    merged = _merged_fp32(W, A, B, scale)
    out = _fused_tail(merged, W, quantizer)
    if out is not None:
        return out
    fn = _compiled_tail(key, quantizer) if key is not None and W.is_cuda else None
    if fn is not None:
        try:
            return fn(merged, W)
        except Exception:
            _COMPILED_TAILS[key] = False  # this recipe does not compile here: eager from now on
    quantized = quantizer(merged.to(W.dtype))
    # In place, one fp32 weight-sized buffer; the same values as _residual_tail.
    return merged.sub_(W).neg_().add_(quantized).to(quantized.dtype)


# Per optimizer step cache of the merged weight, inside the opaque ops so compiled regions use it too: the
# adapter changes only at the optimizer step, so gradient accumulation micro batches and gradient checkpointing
# replays reuse one result per layer instead of re-merging and re-quantizing the weight each call. Keyed on the
# storage and version counters of W, A and B (an optimizer step bumps A and B). Each call returns a clone, so
# autograd and the compiler never hold the cached buffer itself: one weight-sized temporary per layer, plus the
# cached copy. Nothing is cached before the first optimizer step (it shows the run's own peak memory), nor past
# 90% of the device (the first step's peak plus the cache), nor while a CUDA graph is captured or a cudagraph tree
# warms up. A CUDA out of memory error turns it off. UNSLOTH_QAT_WEIGHT_MEMO=0 turns it off, =1 lifts the memory limit.
_CACHE = {}
_CACHE_STATE = {
    "steps": 0,
    "hook": False,
    "off": False,
    "bytes": {},
    "hits": 0,
    "stores": 0,
    "skips": 0,
    "computes": 0,
    "resharded": 0,
}
_CACHE_DEVICE_FRACTION = 0.90
# FSDP2 re-gathers freed base weights at new addresses with no version bump, so their cached merges never hit.
_RESHARDED = weakref.WeakSet()
_ADDRESSES = weakref.WeakKeyDictionary()


def _mark_resharded(storage):
    _RESHARDED.add(storage)
    for slot, entry in list(_CACHE.items()):
        if entry[3][0]() is storage:
            clear_merged_weight_cache_slot(slot)


def _memo_mode():
    return os.environ.get("UNSLOTH_QAT_WEIGHT_MEMO", "auto").strip().lower()


def _on_optimizer_step(optimizer, args, kwargs):
    _CACHE_STATE["steps"] += 1
    for entry in list(_CACHE.values()):
        storage = entry[3][0]()
        if storage is not None and storage.nbytes() == 0:
            _mark_resharded(storage)


def _install_cache_hook():
    if _CACHE_STATE["hook"]:
        return
    try:
        from torch.optim.optimizer import register_optimizer_step_post_hook
        register_optimizer_step_post_hook(_on_optimizer_step)
        _CACHE_STATE["hook"] = True
    except Exception:
        pass


def clear_merged_weight_cache(weight = None):
    """Drop every cached merged weight, or only those of the base weight `weight`."""
    for slot in list(_CACHE):
        if weight is None or slot[2] == weight.data_ptr():
            entry = _CACHE.pop(slot)
            device = slot[3]
            _CACHE_STATE["bytes"][device] = _CACHE_STATE["bytes"].get(device, 0) - entry[2]


def _armed():
    try:
        from ._qat_weight_memo import _steps_before_arming
        needed = _steps_before_arming()
    except Exception:
        needed = 1
    return _CACHE_STATE["steps"] >= needed


def _cache_usable(W):
    mode = _memo_mode()
    if mode in ("0", "false", "off") or _CACHE_STATE["off"]:
        if _CACHE:
            clear_merged_weight_cache()
        return False
    if W.device.type == "cuda":
        from ..kernels.dequant_cache import on_graph_tree_stream
        index = W.device.index if W.device.index is not None else torch.cuda.current_device()
        # A tree warmup allocates into the tree's private pool, which may hold only graph outputs.
        if torch.cuda.is_current_stream_capturing() or on_graph_tree_stream(index):
            return False
    return mode in ("1", "true", "on") or _armed()


_BUDGET = {}  # device -> [optimizer step, free bytes, total bytes, peak reserved, bytes stored since]


def _cache_fits(device, nbytes):
    """Whether one more cached weight fits. The device is queried once per optimizer step, not per store:
    cudaMemGetInfo costs about 1 ms (20 ms on a busy multi-process GPU), and every layer stores once per step."""
    if _memo_mode() in ("1", "true", "on") or device.type != "cuda":
        return True
    step = _CACHE_STATE["steps"]
    budget = _BUDGET.get(device)
    if budget is None or budget[0] != step:
        try:
            total = torch.cuda.get_device_properties(device).total_memory
            free, _ = torch.cuda.mem_get_info(device)
            # Plus what the caching allocator holds unused: last step's entries, freed at this step, sit there.
            free += torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
            peak = torch.cuda.max_memory_reserved(device)
        except Exception:
            return False
        budget = _BUDGET[device] = [step, free, total, peak, 0]
    _, free, total, peak, since = budget
    used = _CACHE_STATE["bytes"].get(device, 0)
    if peak + used + nbytes <= _CACHE_DEVICE_FRACTION * total and nbytes + since < free:
        budget[4] += nbytes
        return True
    return False


def _cached(kind, key, W, A, B, scale, compute_fn):
    def compute():
        _CACHE_STATE["computes"] += 1
        return compute_fn()

    if not _cache_usable(W):
        return compute()
    slot = (kind, key, W.data_ptr(), W.device, tuple(W.shape), W.dtype)
    # The optimizer step count too: an optimizer may update an adapter through .data (same storage, no version
    # bump; e.g. Q-GaLore's p.data = saved.add_(update)), so any step invalidates every entry.
    tag = (
        _CACHE_STATE["steps"],
        W._version,
        A.data_ptr(),
        A._version,
        B.data_ptr(),
        B._version,
        float(scale),
    )
    storages = (W.untyped_storage(), A.untyped_storage(), B.untyped_storage())
    if storages[0] in _RESHARDED:
        _CACHE_STATE["resharded"] += 1
        return compute()
    entry = out = None
    try:
        entry = _CACHE.get(slot)
        # Same storages, not only the same addresses: a freed model's memory may come back at the same pointers.
        if (
            entry is not None
            and entry[0] == tag
            and all(r() is t for r, t in zip(entry[3], storages))
        ):
            _CACHE_STATE["hits"] += 1
            return entry[1].clone()
        if entry is not None:
            clear_merged_weight_cache_slot(slot)
            evicted = entry[3][0]()
            if evicted is not None and evicted is not storages[0] and evicted.nbytes() == 0:
                _mark_resharded(evicted)
        address = _ADDRESSES.get(storages[0])
        if address is not None and address != storages[0].data_ptr():
            _mark_resharded(storages[0])
            _CACHE_STATE["resharded"] += 1
            return compute()
        out = compute()
        nbytes = out.untyped_storage().nbytes()
        if _cache_fits(W.device, nbytes):
            # The base weight's storage going away (model deleted) frees its cached copy at once.
            refs = (
                weakref.ref(storages[0], functools.partial(_storage_freed, slot)),
                weakref.ref(storages[1]),
                weakref.ref(storages[2]),
            )
            _CACHE[slot] = (tag, out, nbytes, refs)
            _ADDRESSES[storages[0]] = storages[0].data_ptr()
            _CACHE_STATE["bytes"][W.device] = _CACHE_STATE["bytes"].get(W.device, 0) + nbytes
            _CACHE_STATE["stores"] += 1
            return out.clone()
        _CACHE_STATE["skips"] += 1
        return out
    except torch.OutOfMemoryError:
        _CACHE_STATE["off"] = True
        # Drop this frame's references too, or the weight-sized buffers the cache held stay alive.
        entry = None
        clear_merged_weight_cache()
        if out is not None:
            return out  # computed; only its cached copy failed, and it is out of the cache now
        return compute()


def _storage_freed(slot, ref):
    entry = _CACHE.get(slot)
    if entry is not None and entry[3][0] is ref:
        clear_merged_weight_cache_slot(slot)


def clear_merged_weight_cache_slot(slot):
    entry = _CACHE.pop(slot, None)
    if entry is not None:
        _CACHE_STATE["bytes"][slot[3]] = _CACHE_STATE["bytes"].get(slot[3], 0) - entry[2]


def merged_weight_cache_stats():
    return {
        "entries": len(_CACHE),
        "bytes": sum(_CACHE_STATE["bytes"].values()),
        **{
            k: _CACHE_STATE[k]
            for k in ("computes", "hits", "stores", "skips", "resharded", "steps", "off")
        },
    }


def _no_autocast(W):
    """fp16 autocast runs torchao's int4 reciprocal in fp32: eager weights moved off the fused kernels and export."""
    device_type = W.device.type
    available = getattr(torch.amp, "is_autocast_available", None)
    if device_type not in ("cuda", "cpu", "xpu") and (
        available is None or not available(device_type)
    ):
        return contextlib.nullcontext()
    return torch.autocast(device_type, enabled = False)


@torch.library.custom_op("unsloth::qat_lora_merged_residual_v1", mutates_args = ())
def _residual_op(
    W: torch.Tensor, A: torch.Tensor, B: torch.Tensor, scale: float, key: int
) -> torch.Tensor:
    quantizer = _QUANTIZERS[key]

    def compute():
        try:
            with torch.no_grad(), _no_autocast(W):
                return _residual_eager(W, A, B, scale, quantizer, key)
        finally:
            _drop_qparams(quantizer)

    return _cached("residual", key, W, A, B, scale, compute)


@_residual_op.register_fake
def _(W, A, B, scale, key):
    return torch.empty_like(W)


@torch.library.custom_op("unsloth::qat_lora_merged_quantized_v1", mutates_args = ())
def _quantized_op(
    W: torch.Tensor, A: torch.Tensor, B: torch.Tensor, scale: float, key: int
) -> torch.Tensor:
    quantizer = _QUANTIZERS[key]

    def compute():
        try:
            with torch.no_grad(), _no_autocast(W):
                merged = _merged_fp32(W, A, B, scale)
                out = _fused_tail(merged, W, quantizer, quantized = True)
                if out is not None:
                    return out
                merged = merged.to(W.dtype)
                return quantizer(merged)
        finally:
            _drop_qparams(quantizer)

    return _cached("quantized", key, W, A, B, scale, compute)


@_quantized_op.register_fake
def _(W, A, B, scale, key):
    return torch.empty_like(W)


@torch.library.custom_op("unsloth::qat_lora_merged_weight_v1", mutates_args = ())
def _merged_weight_op(
    W: torch.Tensor, A: torch.Tensor, B: torch.Tensor, scale: float
) -> torch.Tensor:
    return _cached("merged", -1, W, A, B, scale, lambda: qat_lora_merged_weight(W, A, B, scale))


@_merged_weight_op.register_fake
def _(W, A, B, scale):
    return torch.empty_like(W)


def _active_adapter(layer):
    """(A, B, scale) of the single active adapter, or None when the base alone runs."""
    if layer.disable_adapters or layer.merged:
        return None
    active = [adapter for adapter in layer.active_adapters if adapter in layer.lora_A]
    if not active:
        return None
    if len(active) > 1:
        raise RuntimeError(
            f"Unsloth: merged QAT-LoRA trains one adapter per layer, but {len(active)} are active "
            f"({', '.join(map(str, active))}). Activate one adapter at a time."
        )
    adapter = active[0]
    # add_adapter skips the install check. Eval dropout is the identity, so only training refuses it.
    # The verdict lives on lora_A so a deleted and re-added adapter of the same name is checked again.
    factor = layer.lora_A[adapter]
    key = layer.training
    checked = factor.__dict__.get(_CHECKED)
    if checked is None or key not in checked:
        reason = _adapter_refusal(layer, adapter, dropout_counts = layer.training)
        if reason is not None:
            raise RuntimeError(
                f"Unsloth: merged QAT-LoRA cannot run adapter {adapter!r}: it {reason}. Train it with "
                "qat_lora_mode = 'base', or add a plain LoRA adapter (lora_dropout = 0, no DoRA, no lora_bias)."
            )
        if not torch.compiler.is_compiling():
            factor.__dict__.setdefault(_CHECKED, set()).add(key)
    return (
        factor.weight,
        layer.lora_B[adapter].weight,
        layer.scaling[adapter],
    )


def _plain_kwargs(kwargs):
    """Drop an explicit adapter_names=None: PEFT's forward would add the adapter on top of Q(W + s B A)."""
    if "adapter_names" in kwargs and kwargs["adapter_names"] is None:
        kwargs = {k: v for k, v in kwargs.items() if k != "adapter_names"}
    return kwargs


class MergedLoRAWeightFakeQuantizer(torch.nn.Module):
    """Stands in for a QAT base layer's weight_fake_quantizer: returns Q(W + s B A) - s B A while the adapter is
    active, so base + LoRA computes Q(W + s B A) x. The wrapped torchao quantizer stays a child (`inner`)."""

    def __init__(self, inner, layer):
        super().__init__()
        self.inner = inner
        # Not a child module: the LoRA layer owns this quantizer, a child link would make a module cycle.
        self.__dict__["_lora_layer"] = layer
        self.__dict__["_key"] = _quantizer_key(inner)

    @property
    def enabled(self):
        return getattr(self.inner, "enabled", True)

    @enabled.setter
    def enabled(self, value):
        self.inner.enabled = value

    @property
    def config(self):
        return getattr(self.inner, "config", None)

    def extra_repr(self):
        return "merged LoRA: Q(W + s * B @ A) - s * B @ A"

    def forward(self, W):
        inner = self.inner
        if not getattr(inner, "enabled", True):
            return W
        adapter = _active_adapter(self.__dict__["_lora_layer"])
        if adapter is None:
            return inner(W)
        A, B, scale = adapter
        if not torch.compiler.is_compiling():
            _STATS["calls"] += 1
        if self.__dict__.get(
            "_full", False
        ):  # the LoRA layer adds a zero-valued adapter branch itself
            return _quantized_op(
                W.detach(), A.detach(), B.detach(), float(scale), self.__dict__["_key"]
            )
        return _residual_op(W.detach(), A.detach(), B.detach(), float(scale), self.__dict__["_key"])


class _MergedAdapterGrad(torch.autograd.Function):
    """The merged base already includes B. Only the two derivatives of B(z) are needed."""

    @staticmethod
    def forward(ctx, out, z, weight, scale):
        ctx.save_for_backward(z, weight)
        ctx.scale = scale
        # The old `out + 0`: a fresh tensor (in-place consumers) and -0.0 becomes +0.0, bitwise.
        return out + 0.0

    @staticmethod
    def backward(ctx, grad):
        z, weight = ctx.saved_tensors
        g = grad.to(z.dtype).reshape(-1, weight.shape[0])
        if ctx.scale != 1:
            g = g * ctx.scale
        dz = (g @ weight).view_as(z) if ctx.needs_input_grad[1] else None
        dw = g.t() @ z.reshape(-1, z.shape[-1]) if ctx.needs_input_grad[2] else None
        return grad, dz, dw, None


def _exact_lora_forward(self, x, *args, **kwargs):
    """LoRA Linear over an activation quantized base (fake quant int8 / fp8 activations): the base forward, whose
    weight quantizer returns Q(W + s B A) here, is bit for bit the exported layer; the adapter branch is added with
    value exactly 0 to carry the straight-through LoRA gradients, on a detached input so dX comes from the base."""
    base = self.get_base_layer()
    kwargs = _plain_kwargs(kwargs)
    quantizer = base._modules.get("weight_fake_quantizer")
    # Quantizer off: the export strips it, so plain LoRA (any adapter count) is the exported model.
    if args or kwargs or quantizer is None or not quantizer.enabled:
        return type(self).forward(self, x, *args, **kwargs)
    adapter = _active_adapter(self)
    if adapter is None:
        return type(self).forward(self, x, *args, **kwargs)
    A, _, scale = adapter
    out = base(x)
    name = next(a for a in self.active_adapters if a in self.lora_A)
    proj = self.lora_B[name]
    z = self.lora_A[name](x.detach().to(A.dtype))
    # Keep module calls for customized or instrumented adapters. Preserve FP16
    # overflow behavior and leave sharded weights to their normal dispatch.
    hooks = torch.nn.modules.module
    if (
        type(proj) is torch.nn.Linear
        and "forward" not in proj.__dict__
        and type(proj.weight) is torch.nn.Parameter
        and proj.bias is None
        and proj.weight.device == z.device
        and type(scale) in (int, float)
        and z.dtype in (torch.float32, torch.bfloat16)
        and (
            torch.get_autocast_dtype(z.device.type) == z.dtype
            if torch.is_autocast_enabled(z.device.type)
            else proj.weight.dtype == z.dtype
        )
        and not (
            proj._forward_hooks
            or proj._forward_pre_hooks
            or proj._backward_hooks
            or proj._backward_pre_hooks
            or hooks._global_forward_hooks
            or hooks._global_forward_pre_hooks
            or hooks._global_backward_hooks
            or hooks._global_backward_pre_hooks
        )
    ):
        return _MergedAdapterGrad.apply(out, z, proj.weight.to(z.dtype), scale)
    lora = proj(z) * scale
    return out + (lora - lora.detach()).to(out.dtype)


def _clearing(method):
    def wrapper(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        finally:
            clear_merged_weight_cache(self.get_base_layer().weight)

    return wrapper


def _unwrap_merged_quantizers(model):
    live_layers = {m for m in model.modules() if hasattr(m, "base_layer")}
    for module in model.modules():
        quantizer = module._modules.get("weight_fake_quantizer")
        if (
            isinstance(quantizer, MergedLoRAWeightFakeQuantizer)
            and quantizer.__dict__.get("_lora_layer") not in live_layers
        ):
            module.weight_fake_quantizer = quantizer.inner
            weight = module._parameters.get("weight")
            if weight is not None:
                clear_merged_weight_cache(weight)


def _patch_peft_unload():
    try:
        from peft.tuners.tuners_utils import BaseTuner
    except Exception:
        return False
    original_unload = BaseTuner._unload_and_optionally_merge
    if getattr(original_unload, "_unsloth_qat_lora_merged_unload", False):
        return True

    @functools.wraps(original_unload)
    def _unload_and_optionally_merge(self, *args, **kwargs):
        model = original_unload(self, *args, **kwargs)
        _unwrap_merged_quantizers(model)
        return model

    _unload_and_optionally_merge._unsloth_qat_lora_merged_unload = True
    BaseTuner._unload_and_optionally_merge = _unload_and_optionally_merge
    return True


def _refuse_mixed_batch(self, *args, **kwargs):
    base = self.get_base_layer()
    if base._modules.get("weight_fake_quantizer") is None and "weight_config" not in base.__dict__:
        return type(self)._mixed_batch_forward(
            self, *args, **kwargs
        )  # QAT stripped: plain LoRA again
    raise NotImplementedError(
        "Unsloth: merged QAT-LoRA layers compute the base and the adapter as one merged weight, so a batch that "
        "mixes adapters per row (adapter_names = ...) cannot run on them. Run one adapter per batch."
    )


def _microscaling_weight_forward(base):
    """The NVFP4 / MX QAT forward of `base` on an explicit weight, or None for other classes."""
    from . import _utils

    try:
        from torchao.prototype import qat as prototype_qat
    except Exception:
        return None
    nvfp4 = getattr(prototype_qat, "NVFP4FakeQuantizedLinear", None)
    mx = getattr(prototype_qat, "MXFakeQuantizedLinear", None)
    if isinstance(nvfp4, type) and isinstance(base, nvfp4):
        return _utils._nvfp4_any_rank_forward
    if isinstance(mx, type) and isinstance(base, mx):
        return _utils._mx_autocast_forward
    return None


def _merged_microscaling_forward(self, x, *args, **kwargs):
    """LoRA Linear over an NVFP4 / MX QAT base: the base's own low-precision forward on W + s B A, bit for bit
    the exported layer (W4A4 / W8A8 amplify any rounding difference through the activation quantizer), plus
    the adapter branch with value exactly 0 that carries the straight-through LoRA gradients. The adapter reads
    a detached input, so dX = G Q(W + s B A) comes from the base alone."""
    base = self.get_base_layer()
    kwargs = _plain_kwargs(kwargs)
    # "weight_config": still a torchao NVFP4 / MX QAT linear (an export strips it to nn.Linear).
    if args or kwargs or "weight_config" not in base.__dict__ or base.__dict__.get(_TEACHER, False):
        return type(self).forward(self, x, *args, **kwargs)
    adapter = _active_adapter(self)
    if adapter is None:
        return type(self).forward(self, x, *args, **kwargs)
    A, B, scale = adapter
    if not torch.compiler.is_compiling():
        _STATS["calls"] += 1
    merged = _merged_weight_op(base.weight.detach(), A.detach(), B.detach(), float(scale))
    out = self.__dict__["_unsloth_qat_lora_weight_forward"](base, x, weight = merged)
    adapter_name = next(a for a in self.active_adapters if a in self.lora_A)
    lora = self.lora_B[adapter_name](self.lora_A[adapter_name](x.detach().to(A.dtype))) * scale
    return out + (lora - lora.detach()).to(out.dtype)


def _adapter_refusal(
    layer,
    adapter,
    dropout_counts = True,
):
    """Why `adapter` of `layer` cannot be merged into Q(W + s B A), or None."""
    dropout = (
        layer.lora_dropout[adapter] if dropout_counts and adapter in layer.lora_dropout else None
    )
    if dropout is not None and not isinstance(dropout, torch.nn.Identity):
        if float(getattr(dropout, "p", 0.0)) > 0.0:
            return f"uses lora_dropout = {dropout.p}; merged QAT-LoRA needs lora_dropout = 0"
    if adapter in (getattr(layer, "lora_variant", None) or {}) or (
        getattr(layer, "use_dora", None) or {}
    ).get(adapter, False):
        return "uses DoRA or another LoRA variant; merged QAT-LoRA supports plain LoRA"
    for factor in (layer.lora_A[adapter], layer.lora_B[adapter]):
        if getattr(factor, "bias", None) is not None:
            return "uses lora_bias; merged QAT-LoRA supports adapters without a bias"
        if factor._modules.get("weight_fake_quantizer") is not None:
            return "fake quantizes its adapter weights (UNSLOTH_QAT_FAKE_QUANTIZE_LORA=1)"
    return None


def _refusal(layer, name):
    if len(layer.lora_A) != 1:
        return f"{name} has {len(layer.lora_A)} adapters; merged QAT-LoRA trains one"
    reason = _adapter_refusal(layer, next(iter(layer.lora_A)))
    if reason is not None:
        return f"{name} {reason}"
    base = layer.get_base_layer()
    weight = base._parameters.get("weight")
    if weight is None or type(weight.data) is not torch.Tensor or weight.device.type == "meta":
        return f"{name} has no plain base weight (sharded, offloaded or a tensor subclass)"
    config = getattr(base._modules.get("weight_fake_quantizer"), "config", None)
    if getattr(config, "range_learning", False) or not getattr(config, "is_dynamic", True):
        return f"{name} uses a static or learned weight scale; merged QAT-LoRA needs dynamic scales"
    return None


def base_only_qat_lora_layers(model):
    """LoRA Linears over a torchao QAT base that train base-only, Q(W) x + s B A x."""
    try:
        from peft.tuners.lora import Linear as LoraLinear
    except Exception:
        return 0
    count = 0
    for layer in model.modules():
        if not isinstance(layer, LoraLinear) or is_qat_lora_merged(layer):
            continue
        base = layer.get_base_layer()
        if (
            base._modules.get("weight_fake_quantizer") is not None
            or _microscaling_weight_forward(base) is not None
        ):
            count += 1
    return count


def warn_base_only_qat_export(model):
    """Qwen3-0.6B int4, 60 steps: KLD(trained || export) 0.083 vs 0.0018 untrained; scale dtype is 0.0001 of it."""
    count = base_only_qat_lora_layers(model)
    if count:
        warnings.warn(
            f"Unsloth: {count} LoRA layers trained base-only QAT (qat_lora_mode = 'base'), Q(W) x + s * B @ A x. "
            "This export merges W + s * B @ A and then quantizes it, which training never saw, so the exported "
            "model differs from the trained one (Qwen3-0.6B int4 after 60 steps: KLD 0.08 per token). Train with "
            "qat_lora_mode = 'merged' (the default) for an export equal to training, or serve the quantized base "
            "with the 16-bit adapter left unmerged.",
            stacklevel = 3,
        )
    return count


def install_qat_lora_merged(model, strict = True):
    """Switch every LoRA Linear over a torchao QAT base to Q(W + s B A). Idempotent; returns the layer count.
    A layer that cannot be merged raises when `strict`, else leaves the whole model in base-only QAT (warning)."""
    try:
        from peft.tuners.lora import Linear as LoraLinear
    except Exception:
        return 0
    layers = []
    for name, layer in model.named_modules():
        if not isinstance(layer, LoraLinear):
            continue
        base = layer.get_base_layer()
        quantizer = base._modules.get("weight_fake_quantizer")
        weight_forward = None if quantizer is not None else _microscaling_weight_forward(base)
        if quantizer is None and weight_forward is None:
            continue
        reason = _refusal(layer, name)
        if reason is not None:
            if strict:
                raise ValueError(
                    "Unsloth: qat_lora_mode = 'merged' cannot train this model: " + reason + ". "
                    "Pass qat_lora_mode = 'base' to fake quantize the frozen base only."
                )
            warnings.warn(
                "Unsloth: QAT + LoRA trains the merged weight Q(W + s * B @ A) by default, but "
                + reason
                + ", so this model uses base-only QAT (qat_lora_mode = 'base'): its quantized merged export "
                "will differ from the trained model.",
                stacklevel = 3,
            )
            return 0
        layers.append((layer, base, quantizer, weight_forward))
    count = microscaling = 0
    for layer, base, quantizer, weight_forward in layers:
        if quantizer is not None:
            if isinstance(quantizer, MergedLoRAWeightFakeQuantizer):
                if quantizer.__dict__.get("_lora_layer") is not layer:
                    base.weight_fake_quantizer = MergedLoRAWeightFakeQuantizer(
                        quantizer.inner, layer
                    )
            else:
                base.weight_fake_quantizer = MergedLoRAWeightFakeQuantizer(quantizer, layer)
            if base._modules.get("activation_fake_quantizer") is not None:
                # Never on the fused LoRA kernels (they skip activation quantized layers): exact path.
                base.weight_fake_quantizer.__dict__["_full"] = True
                if "_unsloth_qat_lora_exact" not in layer.__dict__:
                    layer.__dict__["_unsloth_qat_lora_exact"] = True
                    layer.forward = types.MethodType(_exact_lora_forward, layer)
        else:
            if "_unsloth_qat_lora_weight_forward" not in layer.__dict__:
                layer.__dict__["_unsloth_qat_lora_weight_forward"] = weight_forward
                layer.forward = types.MethodType(_merged_microscaling_forward, layer)
            microscaling += 1
        # PEFT merge / unmerge rewrite the base weight through .data (no version bump): drop its cache.
        for name in ("merge", "unmerge"):
            if name not in layer.__dict__:
                setattr(layer, name, types.MethodType(_clearing(getattr(type(layer), name)), layer))
        # PEFT's per-row adapter selection would split what the merged weight fuses: refuse it.
        layer._mixed_batch_forward = types.MethodType(_refuse_mixed_batch, layer)
        layer.__dict__[_FLAG] = True
        count += 1
    _STATS["layers"] = count
    _STATS["microscaling"] = microscaling
    if count:
        _patch_peft_unload()
        _install_cache_hook()
        _CACHE_STATE["steps"] = 0  # a new model profiles its own first step uncached
    if count:
        try:
            from ..precision import record
            record(model, "qat_lora_merged", count)
        except Exception:
            pass
    return count
