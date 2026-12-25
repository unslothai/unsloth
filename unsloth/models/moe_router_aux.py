# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""MoE load-balancing aux loss from per-expert statistics (pp_native's), not transformers < 5.16's one_hot over all
layers' router logits ([layers * tokens, top_k, E] int64: 1.5 GiB for Qwen3-30B-A3B at 4096 tokens). Sums are float32:
transformers' padded path divides by an int64 count that is inf in float16 past 65504 rows, giving 0.
transformers >= 5.16 loops over the layers instead: compiled, that loop is one graph that grows with the model (15 s
for 8 layers of Qwen4 on an RTX 4090) and runs once per step. So the statistics form replaces it too, uncompiled.
UNSLOTH_MOE_AUX_STATISTICS=0 turns it off.

Packed (padding-free) rows carry no attention_mask, so a pad_to_multiple_of filler tail after the last document
would enter the load-balancing loss. install_packed_router_aux_mask hands the loss each layer's router logits cut
to the real-token prefix (sum of packed_seq_lengths) when such a tail exists. UNSLOTH_MOE_AUX_PACKED_MASK=0 turns it off."""

from __future__ import annotations

import functools
import inspect
import os
import threading

import torch

__all__ = ["install_statistics_load_balancing_loss", "install_packed_router_aux_mask"]


def _enabled() -> bool:
    return os.environ.get("UNSLOTH_MOE_AUX_STATISTICS", "1") != "0"


# Router probabilities taken at once (64 MiB as float32): a short step handles all layers in a few operations.
_CHUNK_ELEMENTS = 1 << 24


def _layer_chunks(gates):
    size = max(1, _CHUNK_ELEMENTS // max(gates[0].numel(), 1))
    return [gates[i : i + size] for i in range(0, len(gates), size)]


class _RouterStatistics(torch.autograd.Function):
    """pp_native._router_statistics for router logits of one shape, layers stacked. Keeps no activation for the
    backward but the router logits, which the layers hold anyway: the probabilities are computed again."""

    @staticmethod
    def forward(ctx, flat, num_experts, top_k, *gates):
        ctx.num_experts = num_experts
        ctx.save_for_backward(flat, *gates)
        out = torch.zeros(2 * num_experts + 1, dtype = torch.float32, device = gates[0].device)
        counts, probs = out[:num_experts], out[num_experts : 2 * num_experts]
        for chunk in _layer_chunks(gates):
            weights = torch.stack(chunk).softmax(dim = -1)
            index = torch.topk(weights, top_k, dim = -1).indices
            if flat is None:
                ones = torch.ones((), dtype = torch.float32, device = out.device)
                counts.scatter_add_(0, index.reshape(-1), ones.expand(index.numel()))
                probs += weights.sum(dim = (0, 1), dtype = torch.float32)
            else:
                taken = flat.view(1, -1, 1).expand(index.shape)
                counts.scatter_add_(0, index.reshape(-1), taken.reshape(-1))
                # sum over the layers first: one tensor of [tokens, E] is weighted, not one per layer
                probs += flat @ weights.sum(dim = 0, dtype = torch.float32)
        out[-1] = len(gates) * gates[0].shape[0] if flat is None else len(gates) * flat.sum()
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        flat, *gates = ctx.saved_tensors
        slope = grad[
            ctx.num_experts : 2 * ctx.num_experts
        ]  # the counts and the row count carry no gradient
        out = []
        for chunk in _layer_chunks(gates):
            weights = torch.stack(chunk).softmax(dim = -1).float()
            weights *= slope - (weights @ slope).unsqueeze(-1)
            if flat is not None:
                weights *= flat.unsqueeze(-1)
            out.extend(layer.to(gates[0].dtype) for layer in weights.unbind(0))
        return None, None, None, *out


def _fast_router_statistics(gates, num_experts, top_k, attention_mask):
    first = gates[0]
    if any(
        g.shape != first.shape or g.dtype != first.dtype or g.device != first.device for g in gates
    ):
        from .pp_native import _router_statistics  # layers on several devices
        return _router_statistics(gates, num_experts, top_k, attention_mask)
    flat = None
    if attention_mask is not None:
        flat = attention_mask.reshape(-1).to(device = first.device, dtype = torch.float32)
    return _RouterStatistics.apply(flat, num_experts, top_k, *gates)


def _statistics_load_balancing_loss(original):
    from .pp_native import _load_balancing_from_statistics

    @functools.wraps(original)
    def load_balancing_loss_func(
        gate_logits,
        num_experts = None,
        top_k = 2,
        attention_mask = None,
    ):
        if (
            not isinstance(gate_logits, tuple)
            or not gate_logits
            or not isinstance(num_experts, int)
            or not isinstance(top_k, int)
            or any(not torch.is_tensor(g) or g.dim() != 2 for g in gate_logits)
        ):
            return original(gate_logits, num_experts, top_k, attention_mask)
        rows = gate_logits[0].shape[0]
        if attention_mask is not None and (
            not torch.is_tensor(attention_mask)
            or attention_mask.dim() != 2
            or attention_mask.numel() != rows
            or any(g.shape[0] != rows for g in gate_logits)
        ):
            # Hybrid models hand a dict of masks, packed batches other shapes: keep transformers' handling.
            return original(gate_logits, num_experts, top_k, attention_mask)
        if torch.compiler.is_compiling() or gate_logits[0].shape[-1] != num_experts:
            return original(gate_logits, num_experts, top_k, attention_mask)
        stats = _fast_router_statistics(gate_logits, num_experts, top_k, attention_mask)
        return _load_balancing_from_statistics(stats, num_experts)

    load_balancing_loss_func._unsloth_statistics_original = original
    return load_balancing_loss_func


def _statistics_match(reference, num_experts, top_k) -> bool:
    from .pp_native import _statistics_match_transformers
    return _statistics_match_transformers(None, num_experts, top_k, reference = reference)


def _expert_setting(inner, *names):
    config = getattr(inner, "config", None)
    for source in (inner, getattr(config, "text_config", None), config):
        for name in names:
            value = getattr(source, name, None)
            if isinstance(value, int) and not isinstance(value, bool):
                return value
    return None


def install_statistics_load_balancing_loss(model) -> bool:
    """Swap the CausalLM forward's load_balancing_loss_func for the statistics form when it gives the same loss
    on this model's num_experts / top_k. True when installed (or already installed)."""
    if not _enabled():
        return False
    try:
        from ..context_parallel import _forward_globals

        inner = _router_loss_owner(model)
        if inner is None:
            return False
        scope = _forward_globals(inner)
        if scope is None:
            return False
        current = scope.get("load_balancing_loss_func")
        if getattr(current, "_unsloth_cp_original", None) is not None:
            return False  # context parallel's reduction owns the chain
        # Packing may have wrapped it already (another model of the class): swap underneath, keep the wrap.
        packed = getattr(current, "_unsloth_packed_mask_original", None)
        if packed is not None:
            current = packed
        if getattr(current, "_unsloth_statistics_original", None) is not None:
            return True
        # Families with other arguments (Doge: num_keys) keep their own loss.
        if not _takes_standard_arguments(current):
            return False
        num_experts = _expert_setting(inner, "num_experts", "num_local_experts")
        top_k = _expert_setting(inner, "num_experts_per_tok")
        if num_experts is None or top_k is None:
            return False
        # The uncompiled function: Zoo's module holds it wrapped in torch.compile, which a check at load would start.
        if not _statistics_match(inspect.unwrap(current), num_experts, top_k):
            return False
        replacement = _statistics_load_balancing_loss(current)
        if packed is not None:
            replacement = _packed_mask_load_balancing_loss(replacement)
        scope["load_balancing_loss_func"] = replacement
        return True
    except Exception:
        return False  # never block loading on a memory saving


def _packed_mask_enabled() -> bool:
    return os.environ.get("UNSLOTH_MOE_AUX_PACKED_MASK", "1") != "0"


# (real tokens, row tokens) of the packed row the decoder last ran on in this thread, or None.
_PACKED_ROWS = threading.local()
_LOSS_PARAMETERS = ("gate_logits", "num_experts", "top_k", "attention_mask")


def _packed_real_tokens(lengths):
    host = getattr(lengths, "_unsloth_lengths_tuple", None)
    if isinstance(host, tuple) and len(host) == lengths.numel():
        return sum(host)
    if lengths.device.type == "cpu":
        return int(lengths.sum())
    return int(lengths.sum().item())  # one scalar read per forward, only with router logits on


def _cp_active() -> bool:
    try:
        from ..context_parallel import get_cp_manager
        return getattr(get_cp_manager(), "size", 1) > 1
    except Exception:
        return False


def _enter_packed_scope(inner, module, args, kwargs):
    # The model / CausalLM forward (TRL's fused head included) opens the scope the decoder may record in; a
    # bare decoder call outside it records nothing, so it can never hand a row to another model's loss.
    depth = getattr(_PACKED_ROWS, "depth", 0)
    _PACKED_ROWS.depth = depth + 1
    if depth == 0:
        _PACKED_ROWS.value = None
        _PACKED_ROWS.decided = False
    return _record_packed_rows(inner, module, args, kwargs)


def _exit_packed_scope(*_args, **_kwargs):
    # always_call: runs when the forward raised too.
    depth = max(getattr(_PACKED_ROWS, "depth", 0) - 1, 0)
    _PACKED_ROWS.depth = depth
    if depth == 0:
        _PACKED_ROWS.value = None
        _PACKED_ROWS.owner = None  # a strong reference would keep a deleted model's weights alive
        _PACKED_ROWS.decided = False
        _PACKED_ROWS.claimed = []


_TAG = "_unsloth_packed_rows"
# Set by _block_compile.bucket_training_inputs on a row it padded: the real token count.
ROUTER_REAL_KEY = "_unsloth_router_real_tokens"


def _tag_router_logits(inner, module, args, output):
    if torch.compiler.is_compiling():
        return None  # nothing claimed while tracing: a Python row count would specialize on every split
    claimed = getattr(_PACKED_ROWS, "claimed", None)
    rows = claimed.pop() if claimed else None
    logits = getattr(output, "router_logits", None)
    if logits is None and isinstance(output, tuple) and output and isinstance(output[-1], tuple):
        # return_dict=False decoders (GraniteMoeHybrid on 4.x): router logits come last.
        logits = output[-1]
    if rows is None or not isinstance(logits, tuple):
        return None
    for g in logits:
        if torch.is_tensor(g):
            setattr(g, _TAG, rows)
    return None


def _claim_packed_rows(inner, module, args, kwargs):
    # The first decoder call of the model that recorded the row takes it; any later or nested call in the
    # same forward (a reference pass, adapters disabled) and other models' decoders get none.
    if torch.compiler.is_compiling():
        return None
    rows = None
    if getattr(_PACKED_ROWS, "depth", 0) > 0:
        _record_packed_rows(inner, module, args, kwargs)
        if getattr(_PACKED_ROWS, "owner", None) is inner:
            rows = getattr(_PACKED_ROWS, "value", None)
        _PACKED_ROWS.value = None
    if not isinstance(getattr(_PACKED_ROWS, "claimed", None), list):
        _PACKED_ROWS.claimed = []
    _PACKED_ROWS.claimed.append(rows)
    return None


def _record_packed_rows(inner, module, args, kwargs):
    # Several modules record (the outer model, the CausalLM, its decoder): forwards that drop **kwargs before
    # self.model (Qwen2-MoE, OLMoE on transformers 4.x) and PEFT's hook-less inner call each miss one of them.
    # One without packed_seq_lengths keeps what an outer one recorded; the always-call post hooks clear it.
    lengths = kwargs.get("packed_seq_lengths")
    mask = kwargs.pop("_unsloth_router_mask", None)
    real = kwargs.pop(ROUTER_REAL_KEY, None)
    if mask is None and (not torch.is_tensor(lengths) or lengths.dim() != 1 or not lengths.numel()):
        return None
    # The outermost module seeing the lengths decides: inner ones may see rows PEFT prompt tuning prepended.
    if getattr(_PACKED_ROWS, "decided", False):
        return None
    _PACKED_ROWS.decided = True
    _PACKED_ROWS.value = None
    if not _packed_mask_enabled():
        return None  # read per forward: a later trainer's UNSLOTH_MOE_AUX_PACKED_MASK=0 reaches existing hooks
    if mask is None and _cp_active():
        return None  # shards hold global lengths: context parallel's own loss masks the tail
    if torch.compiler.is_compiling():
        return None  # whole-model compile: the host branch below would break a fullgraph trace
    wants = kwargs.get("output_router_logits")
    if wants is None:
        config = getattr(inner, "config", None)
        wants = getattr(
            getattr(config, "text_config", None) or config, "output_router_logits", False
        )
    if not wants:
        return None
    ids = kwargs.get("input_ids", args[0] if args else None)
    if not torch.is_tensor(ids):
        ids = kwargs.get("inputs_embeds")
    if not torch.is_tensor(ids) or ids.dim() < 2:
        return None
    if mask is not None:
        if torch.is_tensor(mask) and mask.device.type == "cpu" and mask.shape == ids.shape[:2]:
            keep = mask.flatten().nonzero().flatten()
            if 0 < keep.numel() < mask.numel():
                selection = keep.numel() if int(keep[-1]) + 1 == keep.numel() else keep
                _PACKED_ROWS.value = (selection, mask.numel())
                _PACKED_ROWS.owner = inner
        return None
    if ids.shape[0] != 1:
        return None
    total = int(ids.shape[1])
    if not isinstance(real, int) or isinstance(real, bool):
        real = _packed_real_tokens(lengths)
    if 0 < real < total:
        _PACKED_ROWS.value = (real, total)
        _PACKED_ROWS.owner = inner
    return None


def packed_real_prefix(gate_logits):
    """Real tokens of a tagged packed batch (prefix, or indices for ragged CPU rows); untagged logits pass through."""
    if not isinstance(gate_logits, (tuple, list)) or not gate_logits:
        return gate_logits
    rows = getattr(gate_logits[0], _TAG, None)
    if rows is None or not all(
        torch.is_tensor(g) and g.dim() == 2 and g.shape[0] == rows[1] for g in gate_logits
    ):
        return gate_logits
    if torch.is_tensor(rows[0]):
        return tuple(g.index_select(0, rows[0]) for g in gate_logits)
    return tuple(g[: rows[0]] for g in gate_logits)


def _packed_mask_load_balancing_loss(original):
    @functools.wraps(original)
    def load_balancing_loss_func(
        gate_logits,
        num_experts = None,
        top_k = 2,
        attention_mask = None,
    ):
        if attention_mask is None:
            # Slicing (not a mask) keeps transformers < 5.16's unmasked float32 reduction (its masked one
            # divides by a float16-overflowing count).
            gate_logits = packed_real_prefix(gate_logits)
        return original(gate_logits, num_experts, top_k, attention_mask)

    load_balancing_loss_func._unsloth_packed_mask_original = original
    return load_balancing_loss_func


def _takes_standard_arguments(fn) -> bool:
    try:
        parameters = tuple(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        return False
    return tuple(p.name for p in parameters) == _LOSS_PARAMETERS and all(
        p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in parameters
    )


def _decoder_of(owner):
    """The backbone the owner's forward calls: .model, else Hugging Face's base_model (DBRX: transformer)."""
    decoder = getattr(owner, "model", None)
    if not isinstance(decoder, torch.nn.Module):
        decoder = getattr(owner, "base_model", None)
    return decoder if isinstance(decoder, torch.nn.Module) and decoder is not owner else None


def _router_loss_owner(model):
    """The module whose forward calls load_balancing_loss_func: the CausalLM, or one reading the coefficient
    from its (text) config (Qwen3.5 MoE) or naming it aux_loss_coef (JetMoE)."""
    from ..context_parallel import _causal_lm, _forward_globals

    inner = _causal_lm(model)
    if inner is not None or not isinstance(model, torch.nn.Module):
        return inner
    for module in model.modules():
        config = getattr(module, "config", None)
        text = getattr(config, "text_config", None) or config
        if all(
            getattr(text, name, None) is None for name in ("router_aux_loss_coef", "aux_loss_coef")
        ):
            continue
        if _decoder_of(module) is not None and _forward_globals(module) is not None:
            return module
    return None


def _wrap_packed_mask(scope) -> bool:
    current = scope.get("load_balancing_loss_func")
    if getattr(current, "_unsloth_packed_mask_original", None) is not None:
        return True
    if not callable(current) or not _takes_standard_arguments(current):
        return False
    scope["load_balancing_loss_func"] = _packed_mask_load_balancing_loss(current)
    return True


def install_packed_router_aux_mask(model, *, cpu = False) -> bool:
    """Exclude a packed row's filler tail from the MoE load-balancing loss. True when installed."""
    if not _packed_mask_enabled():
        return False
    try:
        if cpu:
            # Avoid importing context_parallel and the GPU model stack on CPU-only installations.
            inner = model.get_base_model() if hasattr(model, "get_base_model") else model
            scope = vars(inspect.getmodule(type(inner)))
        else:
            from ..context_parallel import _forward_globals
            inner = _router_loss_owner(model)
            scope = _forward_globals(inner) if inner is not None else None
        decoder = _decoder_of(inner) if inner is not None else None
        if not isinstance(decoder, torch.nn.Module):
            return False
        if scope is None:
            return False
        # Families with other arguments (Doge: num_keys) keep their own loss.
        if not _wrap_packed_mask(scope):
            return False
        try:
            # TRL's fused LM head (loss_type="dft") imports Mixtral's loss at call time, past the forward's.
            from transformers.models.mixtral import modeling_mixtral
            _wrap_packed_mask(vars(modeling_mixtral))
        except Exception:
            pass
        for module, fn in ((model, _enter_packed_scope), (inner, _enter_packed_scope)):
            # Own __dict__ (read and write): PeftModel / torch.compile wrappers delegate attributes to the wrapped model.
            if isinstance(module, torch.nn.Module) and not module.__dict__.get(
                "_unsloth_packed_rows_hook", False
            ):
                module.register_forward_pre_hook(functools.partial(fn, inner), with_kwargs = True)
                module.register_forward_hook(_exit_packed_scope, always_call = True)
                module.__dict__["_unsloth_packed_rows_hook"] = True
        if not decoder.__dict__.get("_unsloth_packed_rows_hook", False):
            decoder.register_forward_pre_hook(
                functools.partial(_claim_packed_rows, inner), with_kwargs = True
            )
            decoder.register_forward_hook(functools.partial(_tag_router_logits, inner))
            decoder.__dict__["_unsloth_packed_rows_hook"] = True
        return True
    except Exception:
        return False
