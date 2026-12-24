# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Width of the hidden states between decoder layers: hidden_size, or hidden_size * streams for hyper-connection
models (Qwen4 hc_count, flattened; DeepSeek-V4 / V4.1, GLM-5.3-Flash, HY-V4 hc_mult, [batch, seq, hc_mult, hidden]).
Unlisted families count hc_mult / hc_count only beside another hyper-connection field: a lone hc_count may mean
something else."""

from __future__ import annotations

__all__ = ["residual_stream_width"]

_STREAM_FAMILIES = (
    ("qwen4", "hc_count"),
    ("deepseek_v41", "hc_mult"),
    ("glm5_next", "hc_mult"),
    ("nemochonk", "num_residual_streams"),
)
_STREAM_ATTRS = ("hc_mult", "hc_count")
_HYPER_CONNECTION_MARKERS = ("hc_eps", "hc_sinkhorn_iters", "hc_lowrank")


def residual_stream_width(config, hidden = None):
    """`hidden` overrides config.hidden_size."""
    if hidden is None:
        hidden = getattr(config, "hidden_size", None)
    if hidden is None:
        return None
    model_type = str(getattr(config, "model_type", "") or "")
    attrs = [attr for prefix, attr in _STREAM_FAMILIES if model_type.startswith(prefix)][:1]
    if not attrs and any(getattr(config, m, None) is not None for m in _HYPER_CONNECTION_MARKERS):
        attrs = _STREAM_ATTRS
    streams = next((getattr(config, a) for a in attrs if _is_count(getattr(config, a, None))), None)
    if _is_count(streams):
        return int(hidden) * streams
    return int(hidden)


def _is_count(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 1
