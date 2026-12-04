# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Width of the hidden states that travel between decoder layers.

Usually hidden_size. Qwen4 / Qwen4-MoE / Qwen4Exp hyper-connections carry `hc_count` residual streams flattened on the
last dim (`hidden_states.repeat(1, 1, hc_count)` before the first layer), so every layer input and output is
hidden_size * hc_count wide. Memory planners that size layer boundaries (pipeline stage sends, layer-major gradient
accumulation windows) must use this width, not hidden_size."""

from __future__ import annotations

__all__ = ["residual_stream_width"]

_STREAM_FAMILIES = ("qwen4",)  # qwen4, qwen4_moe, qwen4_exp and their *_text configs


def residual_stream_width(config, hidden = None):
    """hidden_size, or hidden_size * hc_count for the hyper-connection families above. `hidden` overrides the
    config's hidden_size (callers that already resolved it)."""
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
