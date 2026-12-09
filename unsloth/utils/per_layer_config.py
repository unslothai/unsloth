# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Config reads of per-layer fields (head_dim, num_key_value_heads) that also work on heterogeneous configs.

transformers >= 5.15 builds Gemma 4 (the 12B / unified family included) with a per_layer_config: a global read of a
per-layer field raises AmbiguousGlobalPerLayerAttributeError, a RuntimeError, so a getattr default does not catch it.
Homogeneous and older configs take the plain getattr, unchanged. Load / plan time only, never per step."""

__all__ = [
    "per_layer_values",
    "config_value",
    "kv_heads_and_head_dim",
]


def per_layer_values(config, name):
    """`name` on every layer of a per-layer config, in layer order (None where a layer has none); [] without one."""
    try:
        layers = getattr(config, "per_layer_config", None)
        return [getattr(layer, name, None) for layer in layers] if layers is not None else []
    except Exception:
        return []


def config_value(
    config,
    name,
    default = None,
):
    """getattr(config, name, default); a per-layer field of a heterogeneous config gives its largest layer's value."""
    try:
        return getattr(config, name, default)
    except Exception:
        values = [v for v in per_layer_values(config, name) if v is not None]
        try:
            return max(values) if values else default
        except TypeError:
            return default


def kv_heads_and_head_dim(config, heads, hidden):
    """(num_key_value_heads or heads, head_dim or hidden // heads). On a heterogeneous config: the pair of the layer
    with the widest K / V row (kv heads x head_dim), so a memory estimate stays an upper bound."""
    try:
        return (
            getattr(config, "num_key_value_heads", None) or heads,
            getattr(config, "head_dim", None) or hidden // heads,
        )
    except Exception:
        pairs = [
            (kv or heads, dim or hidden // heads)
            for kv, dim in zip(
                per_layer_values(config, "num_key_value_heads"),
                per_layer_values(config, "head_dim"),
            )
        ]
        if not pairs:
            return heads, hidden // heads
        return max(pairs, key = lambda pair: pair[0] * pair[1])
