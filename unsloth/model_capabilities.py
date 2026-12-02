# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""What Unsloth Core can do with a checkpoint, answered from its config.json alone.

Studio, Desktop and the CLI ask here instead of keeping their own per-model lists, so an architecture Core
trains needs no separate Studio change. A new architecture gets the generic answer; only facts Core really
owns (an expert loading path it validated) are keyed by model type, and they live here, next to Core.

Stdlib only and no package-relative imports: callers load this file by path without importing unsloth
(which patches torch)."""

from __future__ import annotations

__all__ = [
    "EXPERT_4BIT_MODEL_TYPES",
    "model_types",
    "num_experts",
    "is_prequantized_bnb",
    "four_bit_load",
    "capabilities",
]

# MoE model types whose routed experts Core loads through its own path (dequantize, then bitsandbytes per
# expert), so a 4-bit load never hands transformers' grouped-expert kernels packed uint8 weights. The PR that
# adds such a path for a new MoE adds its types here; Studio needs no change.
EXPERT_4BIT_MODEL_TYPES = frozenset(
    {
        "inkling2",
        "inkling2_text",
        "inkling2_loop",
        "inkling2_loop_text",
    }
)

_EXPERT_COUNT_KEYS = (
    "num_experts",
    "num_local_experts",
    "n_routed_experts",
    "moe_num_experts",
    "num_routed_experts",
)


def _sub_configs(config: dict):
    """The config and every nested dict config (text_config, vision_config, ...), each once."""
    seen = set()
    stack = [config]
    while stack:
        cfg = stack.pop()
        if not isinstance(cfg, dict) or id(cfg) in seen:
            continue
        seen.add(id(cfg))
        yield cfg
        stack.extend(v for v in cfg.values() if isinstance(v, dict))


def model_types(config: dict) -> list[str]:
    """Every model_type in the config, top level first."""
    out: list[str] = []
    for cfg in _sub_configs(config):
        value = cfg.get("model_type")
        if isinstance(value, str) and value and value not in out:
            out.append(value)
    return out


def num_experts(config: dict) -> int | None:
    """Routed expert count from any (nested) config, None for a dense model."""
    for cfg in _sub_configs(config):
        for key in _EXPERT_COUNT_KEYS:
            value = cfg.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value > 1:
                return value
    return None


def is_prequantized_bnb(config: dict) -> bool:
    quant = config.get("quantization_config") if isinstance(config, dict) else None
    return isinstance(quant, dict) and str(quant.get("quant_method", "")).lower() == "bitsandbytes"


def four_bit_load(config) -> tuple[bool, str]:
    """(a bitsandbytes 4-bit load is supported, why), for any architecture including ones Core has never seen.

    Dense models take the generic path: bitsandbytes quantizes their Linear layers, which is what every
    Unsloth 4-bit load does. An MoE stores its experts as stacked 3D parameters; transformers' grouped-expert
    kernels cannot take them packed to uint8, so 4-bit needs a Core expert path (EXPERT_4BIT_MODEL_TYPES) or
    a checkpoint that is already bitsandbytes-quantized. An unreadable config, or one naming no
    model_type, answers False."""
    if not isinstance(config, dict):
        return False, "the model config could not be read"
    if is_prequantized_bnb(config):
        return True, "pre-quantized bitsandbytes checkpoint"
    types = model_types(config)
    if not types:
        return False, "the model config names no model_type"
    validated = [t for t in types if t in EXPERT_4BIT_MODEL_TYPES]
    if validated:
        return True, f"Unsloth loads {validated[0]} experts in 4-bit itself"
    if num_experts(config) is None:
        return True, "dense model: bitsandbytes 4-bit on its Linear layers"
    return False, (
        "Mixture-of-Experts model without an Unsloth 4-bit expert path: "
        "its experts would reach transformers' grouped kernels packed to uint8"
    )


def capabilities(config) -> dict:
    """One answer per question Studio asks; add a key here rather than a model list in Studio."""
    four_bit, four_bit_reason = four_bit_load(config)
    cfg = config if isinstance(config, dict) else {}
    return {
        "model_types": model_types(cfg),
        "num_experts": num_experts(cfg),
        "four_bit": four_bit,
        "four_bit_reason": four_bit_reason,
    }
