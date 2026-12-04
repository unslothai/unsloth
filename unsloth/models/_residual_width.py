# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Width of the hidden states between decoder layers: hidden_size, or hidden_size * hc_count for Qwen4 / Qwen4-MoE /
Qwen4Exp, whose hyper-connection streams are flattened on the last dim before the first layer."""

from __future__ import annotations

__all__ = ["residual_stream_width"]

_STREAM_FAMILIES = ("qwen4",)


def residual_stream_width(config, hidden = None):
    """`hidden` overrides config.hidden_size."""
    if hidden is None:
        hidden = getattr(config, "hidden_size", None)
    if hidden is None:
        return None
    model_type = str(getattr(config, "model_type", "") or "")
    streams = getattr(config, "hc_count", None)
    if (
        model_type.startswith(_STREAM_FAMILIES)
        and isinstance(streams, int)
        and not isinstance(streams, bool)
        and streams > 1
    ):
        return int(hidden) * streams
    return int(hidden)
