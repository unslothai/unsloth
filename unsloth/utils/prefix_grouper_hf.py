# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""PrefixGrouper on transformers-native attention modules (FastModel families).

With ``prefix_seg_info`` present, each wrapped attention module's interface lookup is pointed at
the shared-prefix flex kernel for that call; HF still computes q / k / v. The wrapper raises if the
kernel was not reached, so callers fall back instead of leaking across suffixes. MoE families also
need ``UNSLOTH_GRPO_PREFIX_GROUPER_MOE=1``.
"""

from __future__ import annotations

import functools
import os
from typing import Optional

import torch

PG_ATTN_IMPL = "unsloth_prefix_grouper"
# Eligibility is per module config, not attention_dispatch's class-level APPLIES_PREFIX_SEG_INFO.
_WRAPPED = "_unsloth_pg_hf_wrapper"
_ORIGINAL = "_unsloth_pg_hf_original_forward"


GDN_ENV = "UNSLOTH_GRPO_PREFIX_GROUPER_GDN"
# LFM2 (attention + short convolution hybrid): opt-in until a GRPO step-time A/B shows a win.
LFM2_ENV = "UNSLOTH_GRPO_PREFIX_GROUPER_LFM2"

# Opt-in until a GRPO step-time A/B shows a win: UNSLOTH_GRPO_PREFIX_GROUPER_MOE=1.
MOE_ENV = "UNSLOTH_GRPO_PREFIX_GROUPER_MOE"
# Set once every decoder layer routes prefix_seg_info; lifts the GRPO gates' MoE exclusion.
MOE_OK_ATTR = "_unsloth_prefix_grouper_moe_ok"


def moe_opt_in() -> bool:
    return os.environ.get(MOE_ENV, "0").lower() not in ("0", "false", "no", "off", "")


def lfm2_opt_in() -> bool:
    return os.environ.get(LFM2_ENV, "0").lower() not in ("0", "false", "no", "off", "")


def _routing_replay_requested() -> bool:
    # Routing replay keys on position_ids resets, which the shared stream lacks per suffix.
    return os.environ.get("UNSLOTH_GRPO_ROUTING_REPLAY", "0") == "1"


def _qwen3_moe_text_ok(module) -> bool:
    # Per-token MoE routing, so deduplicating the prompt does not change routing.
    config = getattr(module, "config", None)
    return (
        getattr(config, "model_type", None) == "qwen3_moe"
        and getattr(module, "is_causal", True)
        and not getattr(config, "attention_dropout", 0)
        and not getattr(config, "output_router_logits", False)
        and moe_opt_in()
        and not _routing_replay_requested()
    )


def _gdn_hybrid_attention_ok(module) -> bool:
    config = getattr(module, "config", None)
    return (
        getattr(config, "model_type", None) in _GDN_HYBRID_TEXT_TYPES
        and getattr(module, "is_causal", True)
        and not getattr(config, "attention_dropout", 0)
    )


def _lfm2_attention_ok(module) -> bool:
    config = getattr(module, "config", None)
    return (
        getattr(config, "model_type", None) in _SHORT_CONV_TEXT_TYPES
        and getattr(module, "is_causal", True)
        and not getattr(config, "attention_dropout", 0)
        and lfm2_opt_in()
    )


# Attention class -> per-module eligibility. Verified: Qwen3-MoE text (transformers 4.57 / 5.x), Qwen3.5 text (5.18).
# Gemma-3 (head_dim 256) is correct but about 2x slower on L4, so it is not listed.
_FAMILIES = {
    "Qwen3MoeAttention": _qwen3_moe_text_ok,
    "Qwen3_5Attention": _gdn_hybrid_attention_ok,
    "Lfm2Attention": _lfm2_attention_ok,
}
_MOE_FAMILIES = frozenset(("Qwen3MoeAttention",))
_REQUIRED_ATTRS = ("q_proj", "k_proj", "v_proj", "o_proj", "scaling", "config", "layer_idx")
_FAMILY_REQUIRED_ATTRS = {
    "Lfm2Attention": ("q_proj", "k_proj", "v_proj", "out_proj", "scaling", "config", "layer_idx"),
}

_GDN_HYBRID_TEXT_TYPES = frozenset(("qwen3_5_text",))
# GDN mixers run a PrefixGrouper row as a depth-2 tree: completions fork from the prompt's final state and conv tail.
_GDN_FAMILIES = frozenset(("Qwen3_5GatedDeltaNet",))
_GDN_REQUIRED_ATTRS = ("conv1d", "A_log", "dt_bias", "layer_idx", "in_proj_qkv")
_GDN_OP_NAMES = ("causal_conv1d_fn", "torch_chunk_gated_delta_rule")
_GDN_WRAPPED = "_unsloth_pg_gdn_wrapper"
_TREE_KEY = "_unsloth_pg_tree_kwargs"

# LFM2 short convolutions run a PrefixGrouper row as a depth-2 tree too: a completion's first taps read its prompt's
# tail. Their decoder layer hands them the table (transformers 4.57 - 5.18 do not pass it on), and they run the same
# in_proj -> B * x -> depthwise causal conv -> C * conv -> out_proj as transformers, with the conv on the tree.
_SHORT_CONV_TEXT_TYPES = frozenset(("lfm2",))
_SHORT_CONV_FAMILIES = frozenset(("Lfm2ShortConv",))
_SHORT_CONV_REQUIRED_ATTRS = ("conv", "in_proj", "out_proj", "layer_idx")
_SHORT_CONV_SEG = "_unsloth_pg_short_conv_seg"
_SHORT_CONV_WRAPPED = "_unsloth_pg_short_conv_wrapper"
# Tree short convolutions run, for tests and logs.
SHORT_CONV_TREE_CALLS = {"count": 0}


def _seg_max_span(seg) -> Optional[int]:
    """Longest prefix + suffix span in the table, from its host-side signature (no device sync)."""
    sig = getattr(seg, "signature", None)
    try:
        if sig[0] == "multi":
            return max(P + max(Rs) for P, Rs in sig[2])
        if sig[0] == "single":
            return sig[2] + max(e - s for s, e in sig[3])
    except Exception:
        pass
    return None


def prefix_grouper_attention(
    module,
    query,
    key,
    value,
    attention_mask,
    dropout = 0.0,
    scaling = None,
    sliding_window = None,
    softcap = None,
    **kwargs,
):
    """HF attention-interface entry: q [1, H, T, D], k / v [1, Hkv, T, D] -> ([1, T, H, D], None)."""
    seg = kwargs.get("prefix_seg_info", None)
    if seg is None or not hasattr(seg, "T_pad") or not hasattr(seg, "signature"):
        raise RuntimeError("PrefixGrouper: attention called without a prefix_seg_info table.")
    if dropout:
        raise RuntimeError("PrefixGrouper: attention dropout is not supported.")
    if softcap or getattr(module, "attn_logit_softcapping", None):
        raise RuntimeError("PrefixGrouper: attention logit softcapping is not supported.")
    if query.shape[0] != 1:
        raise RuntimeError(f"PrefixGrouper: expected one flat stream, got batch {query.shape[0]}.")
    if sliding_window is not None:
        span = _seg_max_span(seg)
        # The kernel is plain causal inside a segment, equal to the window only when the span fits.
        if span is None or span > int(sliding_window):
            raise RuntimeError(
                f"PrefixGrouper: segment span {span} exceeds sliding_window {sliding_window}."
            )
    if scaling is None:
        scaling = query.shape[-1] ** -0.5
    from .prefix_grouper_kernel import flex_shared_prefix_attention

    out = flex_shared_prefix_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        seg,
        scale = float(scaling),
    )
    module.__dict__["_unsloth_pg_hf_hit"] = True
    return out, None


class _ConfigView:
    """Read-through view of a config whose attention implementation is the PrefixGrouper kernel."""

    __slots__ = ("_unsloth_base",)

    def __init__(self, base):
        object.__setattr__(self, "_unsloth_base", base)

    @property
    def _attn_implementation(self):
        return PG_ATTN_IMPL

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_unsloth_base"), name)


def _wrap_forward(original):
    @functools.wraps(original)
    def forward(self, *args, **kwargs):
        seg = kwargs.get("prefix_seg_info", None)
        if seg is None:
            return original(self, *args, **kwargs)
        check = _FAMILIES.get(type(self).__name__)
        if check is None or not check(self):
            raise RuntimeError(
                f"PrefixGrouper: {type(self).__name__} with this config does not support prefix_seg_info."
            )
        if (
            kwargs.get("past_key_values", None) is not None
            or kwargs.get("past_key_value", None) is not None
            or kwargs.get("cache", None) is not None
        ):
            raise RuntimeError("PrefixGrouper: prefix_seg_info requires prefill with no KV cache.")
        base = self.__dict__.get("config", None)
        self.__dict__["config"] = _ConfigView(base)
        self.__dict__["_unsloth_pg_hf_hit"] = False
        try:
            out = original(self, *args, **kwargs)
        finally:
            self.__dict__["config"] = base
        if not self.__dict__.pop("_unsloth_pg_hf_hit", False):
            raise RuntimeError(
                f"PrefixGrouper: {type(self).__name__}.forward did not dispatch through the "
                "attention interface, so prefix_seg_info was not applied."
            )
        return out

    setattr(forward, _WRAPPED, True)
    setattr(forward, _ORIGINAL, original)
    return forward


def _tree_kwargs(seg, device):
    """Depth-2 tree of a PrefixGrouper row as TRL tree-kernel kwargs, from the host signature (no sync)."""
    cached = getattr(seg, _TREE_KEY, None)
    if cached is not None and cached[0] == device:
        return cached[1]
    sig = seg.signature
    if sig[0] == "multi":
        groups = [(int(P), [int(r) for r in Rs]) for P, Rs in sig[2]]
    elif sig[0] == "single":
        groups = [(int(sig[2]), [int(e) - int(s) for s, e in sig[3]])]
    else:
        raise RuntimeError(f"PrefixGrouper: no tree for a {sig[0]!r} segment table.")
    lengths, parents, depths = [], [], []
    for P, Rs in groups:
        root = -1
        if P > 0:
            root = len(lengths)
            lengths.append(P)
            parents.append(-1)
            depths.append(0)
        for r in Rs:
            if r > 0:
                lengths.append(r)
                parents.append(root)
                depths.append(0 if root < 0 else 1)
    if sum(lengths) != int(seg.T):
        raise RuntimeError(
            f"PrefixGrouper: tree covers {sum(lengths)} tokens, the stream has {seg.T}."
        )
    level_sizes = [depths.count(0)] + ([depths.count(1)] if depths.count(1) else [])
    offsets = [0]
    for n in lengths:
        offsets.append(offsets[-1] + n)
    tree = {
        "tree_cu_seqlens_q": torch.tensor(offsets, dtype = torch.int32, device = device),
        "tree_segment_parents": torch.tensor(parents, dtype = torch.int32, device = device),
        "tree_segment_depths": torch.tensor(depths, dtype = torch.int32, device = device),
        "tree_level_sizes": level_sizes,
        "tree_n_chunks": sum(-(-n // 64) for n in lengths),
    }
    try:
        setattr(seg, _TREE_KEY, (device, tree))
    except Exception:
        pass
    return tree


_TREE_KWARGS = (
    "tree_cu_seqlens_q",
    "tree_segment_parents",
    "tree_segment_depths",
    "tree_level_sizes",
    "tree_n_chunks",
)


def _tree_segments(tree):
    offsets = [int(x) for x in tree["tree_cu_seqlens_q"].tolist()]
    parents = [int(x) for x in tree["tree_segment_parents"].tolist()]
    return offsets, parents


def torch_tree_causal_conv1d(
    conv,
    hidden_states,
    weight,
    bias = None,
    activation = None,
    **tree,
):
    """Depthwise causal conv over a tree-packed [1, C, T] row: a completion's first tokens read their prompt's tail."""
    offsets, parents = _tree_segments(tree)
    T, width = hidden_states.shape[-1], weight.shape[-1]
    previous = list(range(-1, T - 1))
    for s, p in enumerate(parents):
        previous[offsets[s]] = offsets[p + 1] - 1 if p >= 0 else -1
    previous = torch.tensor(previous, dtype = torch.long, device = hidden_states.device)
    x = hidden_states.to(weight.dtype)
    source = torch.arange(T, device = hidden_states.device)
    out = x * weight[:, width - 1, None]
    for j in range(1, width):
        source = torch.where(source >= 0, previous[source.clamp(min = 0)], source)
        tap = x.index_select(-1, source.clamp(min = 0)) * (source >= 0).to(x.dtype)
        out = out + tap * weight[:, width - 1 - j, None]
    if bias is not None:
        out = out + bias[:, None]
    if activation in ("silu", "swish"):
        out = torch.nn.functional.silu(out)
    elif activation is not None:
        raise RuntimeError(f"PrefixGrouper: tree conv activation {activation!r} is not supported.")
    return out.to(hidden_states.dtype)


def torch_tree_chunk_gated_delta_rule(
    chunk,
    query,
    key,
    value,
    g,
    beta,
    use_qk_l2norm_in_kernel = False,
    **tree,
):
    offsets, parents = _tree_segments(tree)
    outs, states = [], []
    for s, p in enumerate(parents):
        a, b = offsets[s], offsets[s + 1]
        out, state = chunk(
            query[:, a:b],
            key[:, a:b],
            value[:, a:b],
            g = g[:, a:b],
            beta = beta[:, a:b],
            initial_state = states[p] if p >= 0 else None,
            output_final_state = True,
            use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel,
        )
        outs.append(out)
        states.append(state)
    return torch.cat(outs, dim = 1), None


@functools.lru_cache(maxsize = None)
def _trl_tree_ops():
    try:
        import inspect

        from trl.kernels.tree_gated_delta_rule import (
            tree_causal_conv1d,
            tree_chunk_gated_delta_rule,
        )
        first = [
            next(iter(inspect.signature(f).parameters))
            for f in (tree_causal_conv1d, tree_chunk_gated_delta_rule)
        ]
    except Exception:
        return None
    # TRL < 1.19 takes (hidden_states, ..., tree, conv), not the stock op first: use the torch tree there.
    if first != ["conv", "chunk"]:
        return None
    return tree_causal_conv1d, tree_chunk_gated_delta_rule


def _use_trl_kernel(tensor):
    # TRL's Triton kernels only for 16-bit CUDA: its fp32 delta rule is ~1e-3 off the exact recurrence (fla: 4e-6; B200, TRL 1.19).
    return tensor.is_cuda and tensor.dtype in (torch.float16, torch.bfloat16)


@functools.lru_cache(maxsize = None)
def _trl_delta_rule_backward_broken(device_index) -> bool:
    # TRL's chunk_bwd_dqkwg raises on the builds flagged here (fla #640), so backward fails after a good forward.
    try:
        import triton
        from packaging.version import Version

        major = torch.cuda.get_device_capability(device_index)[0]
        version = Version(triton.__version__)
    except Exception:
        return False
    return major == 9 and Version("3.4.0") <= version < Version("3.7.1")


def tree_conv_op(conv, hidden_states, *args, **kwargs):
    ops = _trl_tree_ops()
    if ops is not None and _use_trl_kernel(hidden_states):
        return ops[0](conv, hidden_states, *args, **kwargs)
    return torch_tree_causal_conv1d(conv, hidden_states, *args, **kwargs)


def tree_chunk_op(chunk, query, *args, **kwargs):
    ops = _trl_tree_ops()
    if (
        ops is not None
        and _use_trl_kernel(query)
        and not _trl_delta_rule_backward_broken(query.device.index)
    ):
        return ops[1](chunk, query, *args, **kwargs)
    return torch_tree_chunk_gated_delta_rule(chunk, query, *args, **kwargs)


def _gdn_tree_ready(model, gdns) -> bool:
    if not gdns:
        return False
    if any(
        name in m.__dict__ for m in gdns for name in _GDN_OP_NAMES + ("chunk_gated_delta_rule",)
    ):
        # transformers < 5.16 binds its kernels on the instance; that forward drops tree kwargs.
        return False
    if any(getattr(m, "_unsloth_varlen_wrapped", False) and not _gdn_kwargs_mode(m) for m in gdns):
        return False
    try:
        from ..models.rl import _patch_tree_recurrent_namespace, _tree_gdn_plan
    except Exception:
        return False
    plan = _tree_gdn_plan(model, (_GDN_OP_NAMES,))
    if not plan:
        return False
    ops = {"causal_conv1d_fn": tree_conv_op, "torch_chunk_gated_delta_rule": tree_chunk_op}
    return all(
        _patch_tree_recurrent_namespace(space, {name: ops[name] for name in names})
        for space, names in plan
    )


def _gdn_kwargs_mode(module) -> bool:
    return bool(getattr(module, "_unsloth_varlen_kwargs_mode", False))


def _tree_counts():
    try:
        from ..models.rl import _ASYNC_GRPO_TREE_RECURRENT_COUNTS as counts
    except Exception:
        return None
    return counts


def _gdn_pre_hook(module, args, kwargs):
    """Pre-hook, not a forward wrapper: an instance-level forward (packing's kwargs-mode wrapper) cannot bypass it."""
    # Undecorated so plain calls stay fullgraph-traceable; the disabled tree path is in _gdn_tree_pre_hook.
    if kwargs.get("prefix_seg_info", None) is None:
        return None
    return _gdn_tree_pre_hook(module, args, kwargs)


@torch.compiler.disable
def _gdn_tree_pre_hook(module, args, kwargs):
    seg = kwargs["prefix_seg_info"]
    if kwargs.get("cache_params", None) is not None or len(args) > 1:
        raise RuntimeError(
            "PrefixGrouper: prefix_seg_info requires prefill with no recurrent cache."
        )
    hidden = kwargs.get("hidden_states", args[0] if args else None)
    if not isinstance(hidden, torch.Tensor) or hidden.dim() != 3 or hidden.shape[0] != 1:
        raise RuntimeError("PrefixGrouper: expected one flat [1, T, H] stream.")
    if hidden.shape[1] != int(seg.T):
        raise RuntimeError(f"PrefixGrouper: stream of {hidden.shape[1]} tokens, table of {seg.T}.")
    counts = _tree_counts()
    if counts is None:
        raise RuntimeError("PrefixGrouper: the tree-kernel dispatch counters are unavailable.")
    kwargs = {k: v for k, v in kwargs.items() if k != "prefix_seg_info" and k not in _TREE_KWARGS}
    kwargs.update(_tree_kwargs(seg, hidden.device))
    # One slot, not a stack: non-reentrant checkpoint recompute can skip the post-hook, so a stack would grow.
    module.__dict__["_unsloth_pg_tree_before"] = tuple(counts[n] for n in _GDN_OP_NAMES)
    return args, kwargs


def _gdn_post_hook(module, args, kwargs, output):
    if "tree_segment_parents" not in kwargs:
        return None
    return _gdn_tree_post_hook(module, args, kwargs, output)


@torch.compiler.disable
def _gdn_tree_post_hook(module, args, kwargs, output):
    before = module.__dict__.pop("_unsloth_pg_tree_before", None)
    if before is None:
        return None
    counts = _tree_counts()
    if any(counts[n] - b < 1 for n, b in zip(_GDN_OP_NAMES, before)):
        raise RuntimeError(
            f"PrefixGrouper: {type(module).__name__} did not run its conv and delta rule through the tree "
            "kernels, so its recurrent state would cross completions."
        )
    return None


def _short_conv_ok(module) -> bool:
    conv = getattr(module, "conv", None)
    # A plain depthwise causal Conv1d: a PEFT-wrapped conv would carry an adapter this forward does not apply.
    return (
        type(conv) is torch.nn.Conv1d
        and conv.weight.dim() == 3
        and conv.groups == conv.in_channels == conv.out_channels
        and conv.weight.shape[1] == 1
        and tuple(conv.padding) == (conv.weight.shape[-1] - 1,)
        and tuple(conv.stride) == (1,)
        and tuple(conv.dilation) == (1,)
    )


def _short_conv_children(layer):
    return [m for m in layer.children() if type(m).__name__ in _SHORT_CONV_FAMILIES]


def _wrap_short_conv_layer(original):
    @functools.wraps(original)
    def forward(self, *args, **kwargs):
        if kwargs.get("prefix_seg_info", None) is None:
            return original(self, *args, **kwargs)
        return _short_conv_layer_call(original, self, args, kwargs)

    setattr(forward, _SHORT_CONV_WRAPPED, True)
    setattr(forward, _ORIGINAL, original)
    return forward


@torch.compiler.disable
def _short_conv_layer_call(original, layer, args, kwargs):
    seg = kwargs["prefix_seg_info"]
    convs = _short_conv_children(layer)
    for conv in convs:
        conv.__dict__[_SHORT_CONV_SEG] = seg
    try:
        out = original(layer, *args, **kwargs)
    finally:
        missed = [conv for conv in convs if conv.__dict__.pop(_SHORT_CONV_SEG, None) is not None]
    if missed:
        raise RuntimeError(
            f"PrefixGrouper: {type(layer).__name__} did not run its short convolution, so the table was not applied."
        )
    return out


def _wrap_short_conv(original):
    @functools.wraps(original)
    def forward(self, *args, **kwargs):
        if self.__dict__.get(_SHORT_CONV_SEG, None) is None:
            return original(self, *args, **kwargs)
        return _short_conv_tree_forward(self, args, kwargs)

    setattr(forward, _SHORT_CONV_WRAPPED, True)
    setattr(forward, _ORIGINAL, original)
    return forward


def _stock_causal_conv1d(
    hidden_states,
    weight,
    bias = None,
    activation = None,
    **kwargs,
):
    width = weight.shape[-1]
    out = torch.nn.functional.conv1d(
        hidden_states.to(weight.dtype),
        weight.unsqueeze(1),
        bias,
        padding = width - 1,
        groups = weight.shape[0],
    )[..., : hidden_states.shape[-1]]
    if activation in ("silu", "swish"):
        out = torch.nn.functional.silu(out)
    return out.to(hidden_states.dtype)


@torch.compiler.disable
def _short_conv_tree_forward(module, args, kwargs):
    seg = module.__dict__.pop(_SHORT_CONV_SEG)
    if len(args) > 1 or any(
        kwargs.get(name, None) is not None
        for name in ("past_key_values", "past_key_value", "cache", "cache_params")
    ):
        raise RuntimeError(
            "PrefixGrouper: prefix_seg_info requires prefill with no convolution cache."
        )
    hidden = kwargs.get("hidden_states", args[0] if args else None)
    if not isinstance(hidden, torch.Tensor) or hidden.dim() != 3 or hidden.shape[0] != 1:
        raise RuntimeError("PrefixGrouper: expected one flat [1, T, H] stream.")
    if hidden.shape[1] != int(seg.T):
        raise RuntimeError(f"PrefixGrouper: stream of {hidden.shape[1]} tokens, table of {seg.T}.")
    if not _short_conv_ok(module):
        raise RuntimeError(
            f"PrefixGrouper: {type(module).__name__} is not a plain depthwise causal convolution."
        )
    B, C, x = module.in_proj(hidden).transpose(-1, -2).chunk(3, dim = -2)
    conv = module.conv
    out = tree_conv_op(
        _stock_causal_conv1d,
        B * x,
        conv.weight.squeeze(1),
        conv.bias,
        None,
        **_tree_kwargs(seg, hidden.device),
    )
    SHORT_CONV_TREE_CALLS["count"] += 1
    return module.out_proj((C * out).transpose(-1, -2).contiguous())


def _register_interface() -> bool:
    try:
        from transformers.modeling_utils import AttentionInterface
    except Exception:
        return False
    try:
        AttentionInterface.register(PG_ATTN_IMPL, prefix_grouper_attention)
    except Exception:
        return False
    return True


# Composite configs verified text-only (the GRPO gate excludes pixel_values / token_type_ids).
# Qwen3.5 checkpoints ship image-text; GRPO runs them text-only.
_COMPOSITE_MODEL_TYPES = ("qwen3_5",)


def _text_config_of(config):
    """The config the decoder attention reads, or None for unsupported top-level configs."""
    if config is None or getattr(config, "is_encoder_decoder", False):
        return None
    get_text_config = getattr(config, "get_text_config", None)
    text_config = config
    if callable(get_text_config):
        try:
            text_config = get_text_config()
        except Exception:
            return None
    if text_config is config:
        return None if getattr(config, "vision_config", None) is not None else config
    if getattr(config, "model_type", None) in _COMPOSITE_MODEL_TYPES:
        return text_config
    return None


_ATTENTION_CONFIG_FIELDS = (
    "model_type",
    "sliding_window",
    "use_sliding_window",
    "max_window_layers",
    "layer_types",
    "attention_dropout",
    "output_router_logits",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "num_hidden_layers",
)
_MISSING = object()


def _same_attention_config(config, text_config) -> bool:
    # Not identity: the vLLM rebuild (copy_attributes) deepcopies config per module.
    if config is text_config:
        return True
    if config is None or type(config) is not type(text_config):
        return False
    try:
        return all(
            getattr(config, name, _MISSING) == getattr(text_config, name, _MISSING)
            for name in _ATTENTION_CONFIG_FIELDS
        )
    except Exception:
        return False


def enable_hf_prefix_seg_info(model, num_layers) -> bool:
    """Route prefix_seg_info through the flex kernel on every eligible HF attention module of model.

    True only when all ``num_layers`` decoder layers have an eligible attention module reading the
    model's text config (callers cap the segment span at that config's ``sliding_window``).
    Nothing is patched unless the whole model qualifies.
    """
    if not isinstance(num_layers, int) or num_layers <= 0:
        return False
    text_config = _text_config_of(getattr(model, "config", None))
    if text_config is None:
        return False
    found = []
    gdns = []
    short_convs = []
    for module in model.modules():
        name = type(module).__name__
        if name in _SHORT_CONV_FAMILIES:
            if (
                getattr(text_config, "model_type", None) not in _SHORT_CONV_TEXT_TYPES
                or not lfm2_opt_in()
                or not all(hasattr(module, a) for a in _SHORT_CONV_REQUIRED_ATTRS)
                or not _short_conv_ok(module)
            ):
                return False
            short_convs.append(module)
            continue
        if name in _GDN_FAMILIES:
            if getattr(text_config, "model_type", None) not in _GDN_HYBRID_TEXT_TYPES or not all(
                hasattr(module, a) for a in _GDN_REQUIRED_ATTRS
            ):
                return False
            forward = getattr(type(module), "forward", None)
            if not callable(forward) or getattr(forward, "_unsloth_gated", False):
                return False
            gdns.append(module)
            continue
        check = _FAMILIES.get(name)
        if check is None:
            continue
        required = _FAMILY_REQUIRED_ATTRS.get(name, _REQUIRED_ATTRS)
        if not all(hasattr(module, a) for a in required) or not check(module):
            return False
        if not _same_attention_config(module.config, text_config):
            return False
        forward = getattr(type(module), "forward", None)
        if not callable(forward) or getattr(forward, "_unsloth_gated", False):
            return False
        found.append(module)
    mixers = found + gdns + short_convs
    if len({id(m) for m in mixers}) < num_layers or len({m.layer_idx for m in mixers}) < num_layers:
        return False
    # Each short convolution's decoder layer: the module whose direct child it is, one per convolution.
    conv_layers = []
    if short_convs:
        ids = {id(m) for m in short_convs}
        for module in model.modules():
            if any(id(child) in ids for child in module.children()):
                conv_layers.append(module)
        if sum(len(_short_conv_children(m)) for m in conv_layers) != len(short_convs):
            return False
        # An instance-level forward would skip the class wrappers that route the table.
        if any("forward" in m.__dict__ for m in conv_layers + short_convs):
            return False
        for cls in {type(m) for m in conv_layers} | {type(m) for m in short_convs}:
            forward = cls.__dict__.get("forward", None) or cls.forward
            if not callable(forward) or getattr(forward, "_unsloth_gated", False):
                return False
    if gdns and os.environ.get(GDN_ENV, "1").lower() in ("0", "false", "no", "off", ""):
        return False
    if gdns and not _gdn_tree_ready(model, gdns):
        return False
    if not _register_interface():
        return False
    for module in gdns:
        if not module.__dict__.get(_GDN_WRAPPED, False):
            module.register_forward_pre_hook(_gdn_pre_hook, with_kwargs = True)
            module.register_forward_hook(_gdn_post_hook, with_kwargs = True)
            module.__dict__[_GDN_WRAPPED] = True
    for cls in {type(m) for m in found}:
        forward = cls.__dict__.get("forward", None) or cls.forward
        if not getattr(forward, _WRAPPED, False):
            cls.forward = _wrap_forward(forward)
    for classes, wrap in (
        ({type(m) for m in conv_layers}, _wrap_short_conv_layer),
        ({type(m) for m in short_convs}, _wrap_short_conv),
    ):
        for cls in classes:
            forward = cls.__dict__.get("forward", None) or cls.forward
            if not getattr(forward, _SHORT_CONV_WRAPPED, False):
                cls.forward = wrap(forward)
    if any(type(m).__name__ in _MOE_FAMILIES for m in found):
        try:
            setattr(model, MOE_OK_ATTR, True)
        except Exception:
            pass
    return True


__all__ = [
    "GDN_ENV",
    "LFM2_ENV",
    "SHORT_CONV_TREE_CALLS",
    "lfm2_opt_in",
    "MOE_ENV",
    "MOE_OK_ATTR",
    "moe_opt_in",
    "PG_ATTN_IMPL",
    "enable_hf_prefix_seg_info",
    "prefix_grouper_attention",
]
