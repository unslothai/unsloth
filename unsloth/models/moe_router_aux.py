# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""MoE load-balancing aux loss from per-expert statistics (pp_native's), not transformers < 5.16's one_hot over all
layers' router logits ([layers * tokens, top_k, E] int64: 1.5 GiB for Qwen3-30B-A3B at 4096 tokens). Sums are float32:
transformers' padded path divides by an int64 count that is inf in float16 past 65504 rows, giving 0.
UNSLOTH_MOE_AUX_STATISTICS=0 turns it off."""

from __future__ import annotations

import functools
import os

import torch

__all__ = ["install_statistics_load_balancing_loss"]


def _enabled() -> bool:
    return os.environ.get("UNSLOTH_MOE_AUX_STATISTICS", "1") != "0"


def _statistics_load_balancing_loss(original):
    from .pp_native import _load_balancing_from_statistics, _router_statistics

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
        stats = _router_statistics(gate_logits, num_experts, top_k, attention_mask)
        return _load_balancing_from_statistics(stats, num_experts)

    load_balancing_loss_func._unsloth_statistics_original = original
    return load_balancing_loss_func


def _statistics_match(reference, num_experts, top_k) -> bool:
    from .pp_native import _statistics_match_transformers
    return _statistics_match_transformers(None, num_experts, top_k, reference = reference)


def install_statistics_load_balancing_loss(model) -> bool:
    """Swap the CausalLM forward's one_hot load_balancing_loss_func for the statistics form when it gives the
    same loss on this model's num_experts / top_k. True when installed (or already installed)."""
    if not _enabled():
        return False
    try:
        from ..context_parallel import _causal_lm, _forward_globals

        inner = _causal_lm(model)
        if inner is None:
            return False
        scope = _forward_globals(inner)
        if scope is None:
            return False
        current = scope.get("load_balancing_loss_func")
        if getattr(current, "_unsloth_statistics_original", None) is not None:
            return True
        code = getattr(getattr(current, "__func__", current), "__code__", None)
        # transformers >= 5.16 already accumulates per layer; context parallel's wrapper owns its own path.
        if code is None or "one_hot" not in code.co_names:
            return False
        num_experts = getattr(inner, "num_experts", None)
        top_k = getattr(inner, "num_experts_per_tok", None)
        if not isinstance(num_experts, int) or not isinstance(top_k, int):
            return False
        if not _statistics_match(current, num_experts, top_k):
            return False
        scope["load_balancing_loss_func"] = _statistics_load_balancing_loss(current)
        return True
    except Exception:
        return False  # never block loading on a memory saving
