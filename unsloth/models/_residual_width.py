# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Width of the hidden states between decoder layers: hidden_size, or hidden_size * streams for models with
hyper-connection residual streams: hc_count for Qwen4 / Qwen4-MoE / Qwen4Exp (flattened on the last dim before the
first layer), hc_mult for DeepSeek-V4.1 (its layers take and return [batch, seq, hc_mult, hidden])."""

from __future__ import annotations

__all__ = ["residual_stream_width"]

# model_type prefix -> config attribute holding the number of residual streams
_STREAM_FAMILIES = (("qwen4", "hc_count"), ("deepseek_v41", "hc_mult"))


def residual_stream_width(config, hidden = None):
    """`hidden` overrides config.hidden_size."""
    if hidden is None:
        hidden = getattr(config, "hidden_size", None)
    if hidden is None:
        return None
    model_type = str(getattr(config, "model_type", "") or "")
    key = next((attr for prefix, attr in _STREAM_FAMILIES if model_type.startswith(prefix)), None)
    streams = getattr(config, key, None) if key is not None else None
    if isinstance(streams, int) and not isinstance(streams, bool) and streams > 1:
        return int(hidden) * streams
    return int(hidden)
