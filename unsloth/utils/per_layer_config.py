# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Per-layer reads for heterogeneous configs: a global read raises, which getattr defaults miss. Plan time only."""

__all__ = [
    "per_layer_values",
    "config_value",
    "kv_heads_and_head_dim",
]


def per_layer_values(config, name):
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
    try:
        return getattr(config, name, default)
    except Exception:
        values = [v for v in per_layer_values(config, name) if v is not None]
        try:
            return max(values) if values else default
        except TypeError:
            return default


def kv_heads_and_head_dim(config, heads, hidden):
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
