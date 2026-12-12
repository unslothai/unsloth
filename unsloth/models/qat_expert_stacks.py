# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""QAT weight fake quantization for packed 3-D expert stacks (transformers 5.x MoE, gpt-oss).

torchao's QAT prepare swaps only nn.Linear / nn.Embedding, so packed (E, N, K) expert parameters are never fake
quantized. Every weight scheme Unsloth ships quantizes along the reduction dim K in rows or blocks, so the whole
stack is fake quantized in one call on the (E * N, K) view, bit-identical to quantizing each expert alone. The
only cross-row statistic, NVFP4's per-tensor scale, is taken per expert (torchao's own 3-D per-expert form)."""

import contextlib
import functools
import threading

import torch

__all__ = [
    "fake_quantize_expert_stack",
    "fake_quantize_expert_stack_per_expert",
    "ExpertStackFakeQuantize",
    "expert_stack_weight_fake_quantizer",
    "prepare_expert_stacks_for_qat",
    "bake_trainable_expert_stacks",
    "qat_expert_stack_stats",
    "raise_if_export_cannot_use_trained_stacks",
    "release_export_caches",
    "EXPERT_STACKS_ENV",
]


def _reduction_last(weight, transposed):
    # transposed: (E, K, N) storage used as x @ W[e] (gpt-oss); quantize along K like nn.Linear's in_features.
    return weight.transpose(1, 2) if transposed else weight


class _STE(torch.autograd.Function):
    """Forward the quantized stack, pass the gradient straight through (as torchao's QAT backward does)."""

    @staticmethod
    def forward(ctx, weight, quantized):
        return quantized

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def nvfp4_nonzero_per_tensor_scale(scale):
    return torch.where(scale == 0, torch.ones_like(scale), scale)


@functools.lru_cache(maxsize = 1)
def _torchao_rejects_3d_scale():
    try:
        import torchao
        from packaging.version import Version
        return Version(torchao.__version__.split("+")[0]) < Version("0.18.0")
    except Exception:
        return False


def _qdq_2d_or_3d(w, quantizer):
    """Fake quantize `w` (2-D (N, K) or 3-D (E, N, K), K last; contiguous unless NVFP4) with a torchao quantizer."""
    from torchao.quantization.qat.fake_quantizer import FakeQuantizerBase

    if isinstance(quantizer, FakeQuantizerBase):
        if w.dim() == 2:
            return quantizer(w)
        E, N, K = w.shape
        return quantizer(w.reshape(E * N, K)).view(E, N, K)
    name = type(quantizer).__name__
    if name == "NVFP4FakeQuantizeConfig":
        from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor, per_tensor_amax_to_scale

        try:  # also loads standalone (no package), where the kernels may not import
            from ..kernels.nvfp4_fused_quant import (
                nvfp4_expert_amax,
                nvfp4_fake_quantize_fused,
                to_nvfp4_fused,
            )
        except ImportError:
            nvfp4_expert_amax = nvfp4_fake_quantize_fused = to_nvfp4_fused = None
        scale = None
        if quantizer.use_per_tensor_scale:
            if nvfp4_expert_amax is not None:
                from ..kernels.nvfp4_amax_cache import cached_weight_amax

                # Weights change only at optimizer.step(): micro batches and recomputes reuse the amax.
                amax = cached_weight_amax(w, nvfp4_expert_amax)
            elif w.dim() == 3:
                amax = torch.amax(torch.abs(w), dim = (1, 2), keepdim = True)
            else:
                amax = torch.max(torch.abs(w))
            scale = nvfp4_nonzero_per_tensor_scale(per_tensor_amax_to_scale(amax))
        if nvfp4_fake_quantize_fused is not None:
            # One pass, any strides: no packed codes, scales or float32 dequantize temporaries.
            out = nvfp4_fake_quantize_fused(w, scale)
            if out is not None:
                return out
        w = w.contiguous()
        q = to_nvfp4_fused(w, scale) if to_nvfp4_fused is not None else None
        if q is None and w.dim() == 3 and _torchao_rejects_3d_scale():
            # torchao < 0.18 rejects a 3-D (E, 1, 1) scale; torch.compile traces this loop (expert count is static).
            return torch.stack(
                [
                    NVFP4Tensor.to_nvfp4(
                        w[e], per_tensor_scale = None if scale is None else scale[e].reshape(())
                    ).dequantize(w.dtype)
                    for e in range(w.shape[0])
                ]
            )
        if q is None:
            q = NVFP4Tensor.to_nvfp4(w, per_tensor_scale = scale)
        return q.dequantize(w.dtype)
    if name == "MXFakeQuantizeConfig":
        from torchao.prototype.mx_formats.mx_tensor import MXTensor

        shape = w.shape
        q = MXTensor.to_mx(
            w.reshape(-1, shape[-1]).contiguous(),
            elem_dtype = quantizer.dtype,
            block_size = quantizer.block_size,
            scaling_mode = quantizer.scaling_mode,
            kernel_preference = quantizer.kernel_preference,
        )
        return q.dequantize(w.dtype).view(shape)
    raise TypeError(f"Unsloth: no expert-stack fake quantization for {name}")


def _check_batchable(quantizer):
    """Raise for quantizer states whose statistics are not independent per row / K block."""
    cfg = getattr(quantizer, "config", None)
    gran = type(getattr(cfg, "granularity", None)).__name__
    if gran == "PerTensor":
        raise ValueError("Unsloth: a per-tensor scale spans one expert; use the per-expert path")
    if gran == "PerToken":
        raise ValueError(
            "Unsloth: per-token fake quantization is for activations, not expert weights"
        )
    if getattr(cfg, "range_learning", False):
        raise ValueError("Unsloth: range-learning QAT keeps one learned scale set per weight")


def fake_quantize_expert_stack(
    weight,
    quantizer,
    transposed = False,
):
    """One fake-quant call over a packed (E, N, K) expert stack (or (E, K, N) with transposed=True).

    `quantizer` is what the scheme puts on an nn.Linear weight: a torchao FakeQuantizer module (int4, int8,
    fp8-int4, fp8-fp8, int8-int4, cactus) or an NVFP4 / MX FakeQuantizeConfig (nvfp4, mxfp8). Gradient: straight
    through to `weight`."""
    assert weight.dim() == 3, f"expected a 3-D expert stack, got {tuple(weight.shape)}"
    _check_batchable(quantizer)
    w = _reduction_last(weight, transposed)
    # NVFP4 reads any strides (its fused kernel, else a copy inside _qdq_2d_or_3d).
    if not w.is_contiguous() and type(quantizer).__name__ != "NVFP4FakeQuantizeConfig":
        w = w.contiguous()
    if type(quantizer).__name__ in ("NVFP4FakeQuantizeConfig", "MXFakeQuantizeConfig"):
        with torch.no_grad():
            q = _qdq_2d_or_3d(w, quantizer)
        q = _STE.apply(w, q)
    else:
        q = _qdq_2d_or_3d(w, quantizer)
    return _reduction_last(q, transposed)


def fake_quantize_expert_stack_per_expert(
    weight,
    quantizer,
    transposed = False,
):
    """Reference: the same fake quantization one expert at a time (what per-expert nn.Linear QAT computes)."""
    out = []
    for e in range(weight.shape[0]):
        w = weight[e].t() if transposed else weight[e]
        w = w.contiguous()
        if type(quantizer).__name__ in ("NVFP4FakeQuantizeConfig", "MXFakeQuantizeConfig"):
            with torch.no_grad():
                q = _qdq_2d_or_3d(w, quantizer)
            q = _STE.apply(w, q)
        else:
            q = _qdq_2d_or_3d(w, quantizer)
        out.append(q.t() if transposed else q)
    return torch.stack(out, 0)


def expert_stack_weight_fake_quantizer(base_config):
    """The weight quantizer (module or config) torchao's QAT prepare would attach to an nn.Linear for
    `base_config`; None when the scheme has no weight fake quantization."""
    from torchao.quantization.qat.fake_quantize_config import _infer_fake_quantize_configs
    from torchao.quantization.qat.fake_quantizer import FakeQuantizerBase

    _, weight_config = _infer_fake_quantize_configs(base_config)
    if weight_config is None:
        return None
    if type(weight_config).__name__ in ("NVFP4FakeQuantizeConfig", "MXFakeQuantizeConfig"):
        return weight_config
    quantizer = FakeQuantizerBase.from_config(weight_config)
    _int4_export_value(quantizer)
    return quantizer


def _int4_export_values(w, group_size):
    # _qat_lora_merged._int4_export_numerics: torchao's integer codes, scale and zero point rounded to w.dtype.
    # This value path runs without gradients. Own the scratch even for FP32
    # masters so the quantizer never writes through a view of the model.
    grouped = w.to(torch.float32, copy = True).view(w.shape[0], -1, group_size)
    max_val = torch.amax(grouped, dim = -1, keepdim = True)
    min_val = torch.amin(grouped, dim = -1, keepdim = True)
    scale = torch.clamp(max_val - min_val, min = 1e-6) / 15
    zero_point = min_val + scale * 8
    codes = grouped.sub_(min_val).div_(scale).round_().clamp_(0, 15).sub_(8)
    out = codes.mul_(_round_to(scale, w.dtype)).add_(_round_to(zero_point, w.dtype))
    return out.view(w.shape).to(w.dtype)


def _round_to(x, dtype):
    """fp32 x rounded to dtype, kept fp32. Inductor drops a .to(bf16).to(fp32) pair unless emulate_precision_casts,
    so bf16 rounds to nearest even on the bits."""
    if dtype != torch.bfloat16:
        return x.to(dtype).to(torch.float32)
    b = x.view(torch.int32)
    b = (b + (0x7FFF + ((b >> 16) & 1))) & -65536
    return b.view(torch.float32)


def _int4_export_value(quantizer):
    """torchao's int4 (bf16 activation) fake quantizer dequantizes with fp32 scales, the export with bf16 ones
    (about a third of bf16 weights one rounding step apart): forward the export's values, keep torchao's gradient."""
    import types

    config = getattr(quantizer, "config", None)
    if not (
        type(quantizer).__name__ == "Int4WeightFakeQuantizer"
        and getattr(config, "activation_dtype", None) == torch.bfloat16
        and isinstance(getattr(config, "group_size", None), int)
        and hasattr(quantizer, "_bf16_activations_forward")
    ):
        return

    def forward(self, w):
        if not getattr(self, "enabled", True):
            return w
        if not (torch.is_grad_enabled() and w.requires_grad):
            return _int4_export_values(w, self.config.group_size)
        # Traceable (no autograd.grad in a backward): torchao's graph carries the gradient.
        ref = self._bf16_activations_forward(w)
        with torch.no_grad():
            value = _int4_export_values(w, self.config.group_size)
        return _STE.apply(ref, value)

    quantizer.forward = types.MethodType(forward, quantizer)


class ExpertStackFakeQuantize(torch.nn.Module):
    """A `torch.nn.utils.parametrize` parametrization: reading `experts.gate_up_proj` returns its fake-quantized
    stack, one quantizer call per read (wrap a forward in `parametrize.cached()` for one per step)."""

    def __init__(
        self,
        quantizer,
        transposed = False,
    ):
        super().__init__()
        self.quantizer = quantizer if isinstance(quantizer, torch.nn.Module) else None
        self._config = None if isinstance(quantizer, torch.nn.Module) else quantizer
        self.transposed = transposed

    def forward(self, weight):
        q = self.quantizer if self.quantizer is not None else self._config
        return fake_quantize_expert_stack(weight, q, self.transposed)


# ---- wiring into qat_scheme prepare -----------------------------------------------------------------------------

EXPERT_STACKS_ENV = (
    "UNSLOTH_QAT_EXPERT_STACKS"  # 0 = leave packed expert stacks unquantized (the old behaviour)
)
_STACK_NAMES = (("gate_up_proj", "gate_up"), ("down_proj", "down"))
_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_HOOKS = "_unsloth_qat_expert_hooks"
_ROUNDED = "_unsloth_qat_expert_rounded"
_INCOMING = "_unsloth_qat_expert_incoming"
_MERGE_BASE_HOOK = "_unsloth_merge_base"  # unsloth_zoo.saving_utils.MERGE_BASE_HOOK: the LoRA export merges onto this
_META = "unsloth_qat_expert_rounded"  # state dict metadata: fingerprints of this module's rounded stacks
_STATS = {"fake_quantized": 0, "rounded": 0, "skipped": {}}


def qat_expert_stack_stats():
    return {
        "fake_quantized": _STATS["fake_quantized"],
        "rounded": _STATS["rounded"],
        "skipped": dict(_STATS["skipped"]),
    }


def _enabled():
    import os
    return os.environ.get(EXPERT_STACKS_ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def _transposed(owner, attr, proj):
    """True for (E, K, N) storage (gpt-oss), False for (E, N, K) (F.linear layout), None when unknown."""
    try:
        from unsloth_zoo.packed_experts import stack_rows_are_transposed
        return stack_rows_are_transposed(owner, attr, proj)
    except Exception:
        pass
    name = type(owner).__name__
    if "GptOss" in name:
        return True
    if name.endswith("Experts"):
        return False
    return None


def _expert_stacks(model):
    """(qualified name, owner module, attribute, proj type, parameter) for every 16-bit 3-D routed-expert stack,
    including stacks a LoRA wrapper keeps under `base_layer`."""
    try:
        from ._utils import _is_lora_adapter_name
    except Exception:
        _is_lora_adapter_name = lambda fqn: any(p.startswith("lora_") for p in fqn.split("."))
    out = []
    for name, owner in model.named_modules():
        if _is_lora_adapter_name(name):
            continue
        params = owner._parameters
        for attr, proj in _STACK_NAMES:
            p = params.get(attr)
            if p is None or p.dim() != 3:
                continue
            fqn = f"{name}.{attr}" if name else attr
            out.append((fqn, owner, attr, proj, p))
    return out


def _swapped_out_stacks(model):
    from ._qat_lora_merged_experts import swapped_blocks_of

    out = []
    for name, owner in model.named_modules():
        for attr, _ in _STACK_NAMES:
            p = owner._parameters.get(attr)
            if p is not None and p.dim() != 3 and p.numel() == 0:
                if swapped_blocks_of([p]):
                    out.append(f"{name}.{attr}" if name else attr)
    return out


def _skip(reason, fqn, skipped):
    _STATS["skipped"][reason] = _STATS["skipped"].get(reason, 0) + 1
    skipped.append((fqn, reason))


def _linear_weight_quantizer(torchao_config, fqn, param, transposed, cache):
    """The weight quantizer of the recipe whose filter takes one expert of this stack as a Linear: a stand-in
    nn.Linear(K, N) on the meta device goes through the (config, filter) pairs in order, as torchao's prepare
    walks them, so embedding-only recipes (int8-int4's int8 embeddings), group-size and name filters apply.
    Filters run for every stack (they may read the name); only the quantizer built per recipe is cached."""
    _, A, B = param.shape
    K, N = (A, B) if transposed else (B, A)
    probe = torch.nn.Linear(K, N, bias = False, device = "meta", dtype = param.dtype)
    for base_config, filter_fn in torchao_config.base_config_and_filter_fns:
        try:
            taken = filter_fn is None or bool(filter_fn(probe, fqn))
        except Exception:
            taken = False
        if taken:
            if id(base_config) not in cache:
                try:
                    cache[id(base_config)] = expert_stack_weight_fake_quantizer(base_config)
                except Exception:
                    cache[id(base_config)] = None
            return cache[id(base_config)]
    return None


def _quantize_stack(param, quantizer, transposed):
    try:
        q = fake_quantize_expert_stack(param, quantizer, transposed)
    except ValueError:  # per-tensor statistics: one call per expert
        q = fake_quantize_expert_stack_per_expert(param, quantizer, transposed)
    # Same memory layout as the parameter, so the expert matmuls see what a rounded stack would hold.
    return q.contiguous()


_CHUNK = 1 << 22


def _fingerprint(t):
    """Order-sensitive identity of a stack's values, in bounded float64 chunks: (sum, sum of squares, index-weighted
    sum). Plain floats, so it also travels in state dict metadata."""
    flat = t.detach().reshape(-1)
    total = squares = weighted = 0.0
    for i in range(0, flat.numel(), _CHUNK):
        x = flat[i : i + _CHUNK].double()
        w = (torch.arange(i, i + x.numel(), device = x.device, dtype = torch.float64) % 997) + 1
        total += float(x.sum())
        squares += float((x * x).sum())
        weighted += float((x * w).sum())
        del x, w
    return (total, squares, weighted)


def _recipe(quantizer, transposed):
    """A stable description of the grid a stack is rounded onto (quantizer type, its config, layout)."""
    config = getattr(quantizer, "config", quantizer)
    return f"{type(quantizer).__name__}|{config!r}|transposed={bool(transposed)}"


def _round_stack(owner, attr, quantizer, transposed):
    """Write fake_quant(stack) into the frozen stack once, and keep it rounded across load_state_dict. A load that
    brings rounded values back (this model's own state dict, or another prepared model's, whose state dict marks
    its rounded stacks and their recipe in the metadata, when that recipe matches) is kept as is, so nothing is
    quantized twice (int8 / cactus fake quant is
    not idempotent); any other values (an unrounded checkpoint) are rounded again."""
    p = owner._parameters[attr]
    with torch.no_grad():
        p.data.copy_(_quantize_stack(p.detach(), quantizer, transposed))
    plan = owner.__dict__.setdefault(_ROUNDED, {})
    first = not plan
    plan[attr] = (quantizer, transposed, _fingerprint(p))
    if not first:
        return
    owner.__dict__[_MERGE_BASE_HOOK] = _MergeBaseHook(owner)

    def mark(module, state_dict, prefix, local_metadata):
        rounded = module.__dict__.get(_ROUNDED, {})
        local_metadata[_META] = {name: [*fp, _recipe(q, t)] for name, (q, t, fp) in rounded.items()}

    def before_load(module, state_dict, prefix, local_metadata, *args):
        module.__dict__[_INCOMING] = dict(local_metadata.get(_META) or {})

    def after_load(module, incompatible_keys):
        rounded = module.__dict__.get(_ROUNDED, {})
        incoming = module.__dict__.pop(_INCOMING, None) or {}
        for name, (q, t, own) in list(rounded.items()):
            w = module._parameters.get(name)
            if w is None or w.dim() != 3 or w.requires_grad:
                continue
            fp = _fingerprint(w)
            theirs = incoming.get(name)
            same_recipe = theirs is not None and len(theirs) == 4 and theirs[3] == _recipe(q, t)
            if fp == own or (same_recipe and fp == tuple(theirs[:3])):
                rounded[name] = (q, t, fp)
                continue
            with torch.no_grad():
                w.data.copy_(_quantize_stack(w.detach(), q, t))
            rounded[name] = (q, t, _fingerprint(w))

    owner._register_state_dict_hook(mark)
    owner._register_load_state_dict_pre_hook(before_load, with_module = True)
    owner.register_load_state_dict_post_hook(after_load)


# A merged weight further than this from the checkpoint tensor it replaces is a layout mismatch, not rounding: every
# weight scheme moves a weight by at most about half a quantization step (relative error <= ~0.2 for 4-bit grids).
_LAYOUT_GUARD = 0.5


_GUARD_CHUNK = (
    1 << 22
)  # elements per step of the layout check: bounded float32 temporaries on the stack's device


def _far_apart(base, W):
    """True when ||base - W|| > _LAYOUT_GUARD * ||W||. Computed in bounded chunks on base's device, so a fused
    stack on the GPU never needs full-stack float32 copies of the checkpoint tensor and of the difference."""
    a, b = base.detach().reshape(-1), W.detach().reshape(-1)
    diff = ref = 0.0
    for start in range(0, a.numel(), _GUARD_CHUNK):
        x = a[start : start + _GUARD_CHUNK].float()
        y = b[start : start + _GUARD_CHUNK].to(x.device, torch.float32)
        diff += float(torch.sum((x - y) ** 2))
        ref += float(torch.sum(y * y))
    return diff > (_LAYOUT_GUARD**2) * ref


def _stack_in_checkpoint_layout(stack, transposed, W, role, expert_idx, parameter_name):
    """`stack` (E, ., .) in the layout of the checkpoint tensor `W`: the fused stack itself, or one expert's
    (out, in) gate / up / down weight, like nn.Linear."""
    if W.dim() == 3:
        return stack
    if expert_idx is None or not 0 <= expert_idx < stack.shape[0]:
        raise RuntimeError(
            f"Unsloth: cannot place expert {expert_idx} of the QAT-rounded {parameter_name} stack "
            f"({stack.shape[0]} experts) in the export."
        )
    linear = stack[expert_idx].t() if transposed else stack[expert_idx]  # (out, in), like nn.Linear
    rows = W.shape[0]
    if role == "gate":
        return linear[:rows]
    if role == "up":
        return linear[linear.shape[0] - rows :]  # gate_up holds gate then up; ungated: up alone
    return linear


def _layout_mismatch(base, W):
    """True when `base` cannot stand in for the checkpoint tensor `W`: another shape, or further from it than
    rounding moves a weight."""
    return tuple(base.shape) != tuple(W.shape) or _far_apart(base, W)


_UNMERGED = {}  # the one stack (minus merged adapter deltas) the export is merging now; see _MergeBaseHook


def release_export_caches():
    """Drop the float32 stack copy a merge after `merge_adapter()` holds; called when the export ends."""
    _UNMERGED.clear()
    import sys

    merged = sys.modules.get(__name__.rpartition(".")[0] + "._qat_lora_merged_experts")
    if merged is not None:
        merged.release_export_cache()


class _MergeBaseHook:
    """The rounded stacks as the base the LoRA export merges onto (unsloth_zoo.saving_utils._trained_merge_base).

    The export reads the downloaded checkpoint, which holds W; the adapter trained on Q(W), so merging onto W
    would write W + delta, neither the trained model nor on the grid. For `parameter_name`, return the rounded
    stack in the layout of the checkpoint tensor `W`: the fused stack itself, or one expert's (out, in) gate / up /
    down weight. Raises when the stack cannot be mapped onto `W` (the export is then refused). A class, not a
    closure, so a deep copy or a pickle of the model carries a hook bound to its own copy of the experts module."""

    def __init__(self, owner):
        self.owner = owner
        self.wrappers = {}  # parameter name -> PEFT ParamWrappers over this stack (set by _attach_wrappers)

    def _trained_stack(self, parameter_name, live):
        """The rounded stack the adapter trained on. After `merge_adapter()` the parameter holds Q(W) + delta,
        while the export still adds every adapter's delta: subtract the merged ones (export time only)."""
        merged = [
            (w, a)
            for w in self.wrappers.get(parameter_name, ())
            for a in (getattr(w, "merged_adapters", None) or ())
            if a in w.lora_A
        ]
        if not merged:
            return live
        key = (
            id(self),
            parameter_name,
            live.data_ptr(),
            live._version,
            tuple((id(w), a) for w, a in merged),
        )
        cached = _UNMERGED.get("stack")
        if cached is not None and cached[0] == key:
            return cached[1]
        _UNMERGED.clear()  # one stack across the whole export, not one per experts module
        with torch.no_grad():
            base = live.to(
                torch.float32, copy = True
            )  # never the live tensor: it is updated in place below
            for w, a in merged:
                delta = w.get_delta_weight(a).detach().to(base.device, torch.float32)
                if delta.shape != base.shape:
                    delta = delta.transpose(-2, -1)
                base -= delta
        _UNMERGED["stack"] = (key, base)
        return base

    def __call__(
        self,
        parameter_name,
        W,
        role,
        expert_idx = None,
    ):
        owner = self.owner
        rounded = owner.__dict__.get(_ROUNDED) or {}
        if parameter_name not in rounded:
            return None
        live = owner._parameters.get(parameter_name)
        if live is None or live.dim() != 3:
            return None
        _, transposed, _ = rounded[parameter_name]
        live = self._trained_stack(parameter_name, live.detach())
        base = _stack_in_checkpoint_layout(live, transposed, W, role, expert_idx, parameter_name)
        if _layout_mismatch(base, W):
            raise RuntimeError(
                f"Unsloth: QAT rounded the frozen {parameter_name} expert stack onto the quantization grid and "
                "the LoRA adapter trained on that rounded stack, but the checkpoint stores these experts in a "
                f"layout this export cannot match it to (checkpoint {tuple(W.shape)}, stack {tuple(live.shape)}, "
                f"{role}). Merging onto the checkpoint would export weights the model never trained on, so the "
                "export was stopped. Set UNSLOTH_QAT_EXPERT_STACKS=0 before preparing the model to train on the "
                "unrounded experts instead."
            )
        return base


def _attach_wrappers(model):
    """Point every rounded stack's merge-base hook at the PEFT ParamWrappers over it (for merged adapters)."""
    modules = getattr(model, "modules", None)
    if not callable(modules):
        return
    found = {}
    for m in modules():
        name = getattr(m, "parameter_name", None)
        if name is None or not hasattr(m, "lora_A"):
            continue
        inner = m
        while hasattr(inner, "base_layer"):
            inner = inner.base_layer
        found.setdefault((id(inner), name), []).append(m)
    for m in modules():
        hook = vars(m).get(_MERGE_BASE_HOOK)
        if isinstance(hook, _MergeBaseHook):
            hook.wrappers = {
                attr: found.get((id(m), attr), []) for attr in (m.__dict__.get(_ROUNDED) or {})
            }


def _rounded_stacks_by_adapter(model):
    """(rounded stacks a LoRA adapter trains on, rounded stacks without one), as "module.attr" names."""
    modules = getattr(model, "named_modules", None)
    if not callable(modules):
        return [], []
    named = list(modules())
    adapted = set()
    for _, m in named:
        name = getattr(m, "parameter_name", None)
        if name is None or not hasattr(m, "lora_A") or not len(m.lora_A):
            continue
        inner = m
        while hasattr(inner, "base_layer"):
            inner = inner.base_layer
        adapted.add((id(inner), name))
    with_lora, without = [], []
    for path, m in named:
        if _MERGE_BASE_HOOK not in vars(m):
            continue
        for attr in m.__dict__.get(_ROUNDED) or {}:
            label = f"{path.replace('.base_layer', '')}.{attr}"
            (with_lora if (id(m), attr) in adapted else without).append(label)
    return with_lora, without


def raise_if_export_cannot_use_trained_stacks(model):
    """Before a LoRA merge export of a model with QAT-rounded expert stacks.

    Stacks an adapter trained on are merged onto their rounded values by the unsloth_zoo merge; an unsloth_zoo
    without that hook would merge onto the downloaded experts, so the export is refused. Rounded stacks without an
    adapter are copied from the downloaded checkpoint, i.e. written as W, not the Q(W) the model trained with:
    warned, since re-quantizing the export onto the same grid restores Q(W)."""
    from ._qat_lora_merged_experts import MERGED_WEIGHT_HOOK

    modules = getattr(model, "modules", None)
    if callable(modules) and any(MERGED_WEIGHT_HOOK in vars(m) for m in modules()):
        try:
            import unsloth_zoo.saving_utils as saving_utils
        except Exception:
            saving_utils = None
        if getattr(saving_utils, "MERGED_WEIGHT_HOOK", None) != MERGED_WEIGHT_HOOK:
            raise RuntimeError(
                "Unsloth: merged QAT-LoRA trained this model's MoE expert stacks as Q(W + LoRA delta), but the "
                "installed unsloth_zoo cannot write those trained stacks in the export, so it would not be the "
                "trained model. Update via `pip install --upgrade --no-cache-dir unsloth_zoo`."
            )
    _attach_wrappers(model)
    with_lora, without = _rounded_stacks_by_adapter(model)
    if with_lora:
        try:
            import unsloth_zoo.saving_utils as saving_utils
        except Exception:
            saving_utils = None
        if getattr(saving_utils, "MERGE_BASE_HOOK", None) != _MERGE_BASE_HOOK:
            raise RuntimeError(
                "Unsloth: this model's MoE expert stacks were rounded onto the QAT grid and its LoRA adapter trained "
                "on them, but the installed unsloth_zoo merges the adapter onto the downloaded experts, so the "
                "export would not be the trained model. Update via `pip install --upgrade --no-cache-dir unsloth_zoo`."
            )
    if without:
        import warnings
        preview = ", ".join(without[:4]) + (
            f", ... ({len(without) - 4} more)" if len(without) > 4 else ""
        )
        warnings.warn(
            f"Unsloth: {len(without)} MoE expert stack(s) trained on their QAT-rounded values without a LoRA adapter "
            f"({preview}). The merged export copies them from the downloaded checkpoint, so they are written as the "
            "16-bit originals, not the rounded values; quantizing the export with the same scheme restores them.",
            stacklevel = 3,
        )


try:
    from torch.distributed.tensor import DTensor as _DTensor
except Exception:
    _DTensor = None


class _BakeOutOfPlace(threading.local):
    """Writer exports (fsdp2_save, tp_replica) bake into copies; per thread so other threads' bakes stay in place."""

    def __init__(self):
        self.depth = 0


_BAKE_OUT_OF_PLACE = _BakeOutOfPlace()


@contextlib.contextmanager
def bake_out_of_place():
    _BAKE_OUT_OF_PLACE.depth += 1
    try:
        yield
    finally:
        _BAKE_OUT_OF_PLACE.depth -= 1


def _is_dtensor(t):
    return _DTensor is not None and isinstance(t, _DTensor)


def _install_hooks(owner, attr, quantizer, transposed):
    """Per forward: reads of `owner.<attr>` inside the forward return the fake-quantized stack (straight-through
    gradient to the parameter). The parameter itself stays in `_parameters`, so state dicts, optimizers and
    named_parameters see the 16-bit master weight."""
    plan = owner.__dict__.setdefault(_HOOKS, {})
    if attr in plan:
        return
    plan[attr] = (quantizer, transposed)
    if len(plan) > 1:
        return

    def pre(module, args):
        for name, (q, t) in module.__dict__[_HOOKS].items():
            p = module._parameters.get(name)
            # Shadowing a DTensor stack breaks the local matmul; tp_native._expert_locals quantizes its experts.
            if p is not None and not _is_dtensor(p):
                module.__dict__[name] = _quantize_stack(p, q, t)

    def post(module, args, output):
        for name in module.__dict__[_HOOKS]:
            module.__dict__.pop(name, None)
        return output

    owner.register_forward_pre_hook(pre)
    owner.register_forward_hook(post, always_call = True)


def _stack_quantizer(torchao_config, fqn, owner, attr, proj, p, cache):
    """(quantizer, transposed, None) for a stack QAT fake quantizes, else (None, None, why it stays as stored)."""
    if type(p) is not torch.nn.Parameter or p.dtype not in _FLOAT_DTYPES:
        return None, None, "packed_or_quantized"  # NF4 / NVFP4 / FP8 packed stacks stay as stored.
    if p.device.type == "meta":
        return None, None, "meta"
    transposed = _transposed(owner, attr, proj)
    if transposed is None:
        return None, None, "unknown_layout"
    quantizer = _linear_weight_quantizer(torchao_config, fqn, p, transposed, cache)
    if quantizer is None:
        # No recipe's filter takes these experts as Linears (embedding-only recipe, group size, ...).
        return None, None, "no_linear_recipe"
    try:
        with torch.no_grad():
            _quantize_stack(p[:1], quantizer, transposed)  # shape / group-size check on one expert
    except Exception:
        return None, None, "unsupported_shape"
    return quantizer, transposed, None


def _merged_stack_plan(model, torchao_config, stacks):
    """(refusal or None, {stack key: (wrapper, outermost)}) for merged QAT-LoRA over the stacks QAT quantizes:
    a stack the recipe leaves unquantized keeps its adapter as is, so it is never refused."""
    from ._qat_lora_merged_experts import expert_stack_lora_wrappers, merged_expert_stack_refusal

    lora = expert_stack_lora_wrappers(model)
    plan, cache = {}, {}
    for fqn, owner, attr, proj, p in stacks:
        entry = lora.get((id(owner), attr))
        if (
            entry is None
            or _stack_quantizer(torchao_config, fqn, owner, attr, proj, p, cache)[0] is None
        ):
            continue
        reason = merged_expert_stack_refusal(entry[0], p, fqn)
        if reason is not None:
            return reason, {}
        plan[(id(owner), attr)] = (entry[0][0], entry[1])
    return None, plan


def merged_expert_stacks_refusal(model, torchao_config):
    """Why merged QAT-LoRA cannot train this model's quantized expert stacks, or None (also with no stacks)."""
    if not _enabled():
        return None
    stacks = _expert_stacks(model)
    return _merged_stack_plan(model, torchao_config, stacks)[0] if stacks else None


def prepare_expert_stacks_for_qat(
    model,
    torchao_config,
    lora_merged = False,
    refuse_rounding = None,
):
    """Weight fake quantization for packed 3-D expert stacks, which torchao's Linear-only prepare skips.

    Frozen stacks (LoRA, including LoRA on the stacks themselves) are rounded onto the grid once, in place: equal
    to fake quantizing them every forward, and the only form a PEFT ParamWrapper (which parametrizes the stack
    during its forward) keeps. Trainable stacks (full finetuning) are fake quantized on every forward with a
    straight-through gradient. Expert activations are not quantized. Returns the number
    of stacks covered; warns once listing stacks that stay unquantized.

    lora_merged (merged QAT-LoRA): a frozen stack under a PEFT `target_parameters` LoRA adapter trains on
    Q(W + delta) instead (models/_qat_lora_merged_experts.py); one that cannot raises ValueError before any stack
    changes. Stacks without an adapter are rounded as above."""
    if not _enabled():
        return 0
    swapped_out = _swapped_out_stacks(model)
    if swapped_out:
        import warnings
        warnings.warn(
            f"Unsloth: offload_layers swapped {len(swapped_out)} MoE expert weight stack(s) to host memory before QAT "
            f"was applied ({swapped_out[0]}, ...), so QAT leaves them unquantized and the quantized export of those "
            "experts is not what training saw. Pass offload_layers to get_peft_model instead of from_pretrained.",
            stacklevel = 3,
        )
    stacks = _expert_stacks(model)
    if not stacks:
        return 0
    scheme = getattr(torchao_config, "qat_scheme", None)
    scheme = scheme if isinstance(scheme, str) else "custom"
    merged_stacks = {}
    if lora_merged:
        reason, merged_stacks = _merged_stack_plan(model, torchao_config, stacks)
        if reason is not None:
            raise ValueError(
                "Unsloth: qat_lora_mode = 'merged' cannot train this model: " + reason + ". "
                "Pass qat_lora_mode = 'base' to fake quantize the frozen base only."
            )
        if merged_stacks and refuse_rounding:
            # The merged stacks replace the 16-bit weights with Q(W + delta) - delta: checked before any changes.
            raise ValueError(
                f"Unsloth: {refuse_rounding} needs the frozen 16-bit weights, but merged QAT-LoRA trains "
                f"{len(merged_stacks)} MoE expert stack(s) on Q(W + delta) in place of them. Pass "
                "qat_lora_mode = 'base' and set "
                f"{EXPERT_STACKS_ENV}=0 to leave the expert stacks unquantized, or train without it."
            )
    merged_count = merged_bytes = host_bytes = 0
    skipped, covered, cache, to_round = [], 0, {}, []
    auto_host = False
    if merged_stacks:
        from ._qat_lora_merged_experts import auto_masters_on_host

        # One decision over every stack, before any is released: per-stack calls would count only their own bytes.
        auto_host = auto_masters_on_host(
            [p for _, owner, attr, _, p in stacks if (id(owner), attr) in merged_stacks]
        )
    for i, (fqn, owner, attr, proj, p) in enumerate(stacks):
        quantizer, transposed, why = _stack_quantizer(
            torchao_config, fqn, owner, attr, proj, p, cache
        )
        if quantizer is None:
            _skip(why, fqn, skipped)
            continue
        if (id(owner), attr) in merged_stacks:
            from ._qat_lora_merged_experts import install_merged_expert_stack, is_master_on_host

            # Release the old stack first, or each stack is held twice on the GPU.
            stacks[i] = p = None

            wrapper, outermost = merged_stacks[(id(owner), attr)]
            nbytes = install_merged_expert_stack(
                owner, attr, wrapper, outermost, quantizer, transposed, auto_host = auto_host
            )
            merged_bytes += nbytes
            host_bytes += nbytes if is_master_on_host(owner, attr) else 0
            merged_count += 1
        elif not p.requires_grad:
            to_round.append((owner, attr, quantizer, transposed, fqn))
        else:
            _install_hooks(owner, attr, quantizer, transposed)
            _STATS["fake_quantized"] += 1
        covered += 1
    if to_round and refuse_rounding:
        # Checked before any stack is rounded: in-place rounding cannot be undone.
        raise ValueError(
            f"Unsloth: {refuse_rounding} needs the frozen 16-bit weights, but QAT rounds frozen packed MoE expert "
            f"stacks onto the quantization grid in place ({to_round[0][4]}, {len(to_round)} stack(s)). Set "
            f"{EXPERT_STACKS_ENV}=0 to leave the expert stacks unquantized, or train without it."
        )
    for owner, attr, quantizer, transposed, _ in to_round:
        _round_stack(owner, attr, quantizer, transposed)
        _STATS["rounded"] += 1
    if skipped:
        import warnings

        preview = ", ".join(f"{n} ({r})" for n, r in skipped[:6])
        more = f", ... ({len(skipped) - 6} more)" if len(skipped) > 6 else ""
        warnings.warn(
            f"Unsloth: qat_scheme='{scheme}' leaves {len(skipped)} MoE expert weight stack(s) unquantized: "
            f"{preview}{more}",
            stacklevel = 3,
        )
    if covered and any(
        getattr(b, "act_mapping_type", None) is not None or "Activation" in type(b).__name__
        for b, _ in torchao_config.base_config_and_filter_fns
    ):
        import warnings
        warnings.warn(
            f"Unsloth: qat_scheme='{scheme}' fake quantizes the MoE expert weights only; expert activations "
            "stay in 16 bit.",
            stacklevel = 3,
        )
    if merged_count:
        from ._qat_lora_merged_experts import warn_master_memory
        warn_master_memory(merged_count, merged_bytes, host_bytes)
    _attach_wrappers(model)
    return covered


def bake_trainable_expert_stacks(model):
    """QAT convert / export: write fake_quant(W) into every trainable stack that was fake quantized per forward and
    turn its hooks off, so the saved checkpoint holds the expert weights training used (torchao's convert has no
    path for 3-D stacks, so they are saved on the quantization grid in 16 bit). Returns the number of stacks."""
    baked = 0
    for owner in model.modules():
        plan = owner.__dict__.get(_HOOKS)
        if not plan:
            continue
        for name, (q, t) in list(plan.items()):
            p = owner._parameters.get(name)
            if p is None:
                continue
            with torch.no_grad():
                baked_value = _quantize_stack(p.detach(), q, t)
                if _BAKE_OUT_OF_PLACE.depth:
                    # FSDP2 writer export: the live parameter may be the rank's own replicated or aliased storage;
                    # put the baked copy in the slot, the caller puts the original back.
                    owner._parameters[name] = torch.nn.Parameter(
                        baked_value, requires_grad = p.requires_grad
                    )
                else:
                    p.data.copy_(baked_value)
            baked += 1
        plan.clear()  # the forward hooks read this plan: empty = no-ops
    return baked
