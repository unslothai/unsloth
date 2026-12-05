# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Width of the hidden states between decoder layers: hidden_size, or hidden_size * streams for models with
hyper-connection residual streams: hc_count for Qwen4 / Qwen4-MoE / Qwen4Exp (flattened on the last dim before the
first layer), hc_mult for DeepSeek-V4.1 and GLM-5.3-Flash (their layers take and return [batch, seq, hc_mult, hidden]).
Other families are read the same way when their config carries a stream count next to another hyper-connection field
(hc_eps, hc_sinkhorn_iters, hc_lowrank), so a new hyper-connection family is not priced at one stream."""

from __future__ import annotations

__all__ = ["residual_stream_width"]

# model_type prefix -> config attribute holding the number of residual streams
_STREAM_FAMILIES = (("qwen4", "hc_count"), ("deepseek_v41", "hc_mult"), ("glm5_next", "hc_mult"))
# Unknown families: a stream count counts only beside one of these (a lone `hc_count` may mean something else).
_STREAM_ATTRS = ("hc_mult", "hc_count")
_HYPER_CONNECTION_MARKERS = ("hc_eps", "hc_sinkhorn_iters", "hc_lowrank")


def residual_stream_width(config, hidden = None):
    """`hidden` overrides config.hidden_size."""
    if hidden is None:
        hidden = getattr(config, "hidden_size", None)
    if hidden is None:
        return None
    model_type = str(getattr(config, "model_type", "") or "")
    known = [attr for prefix, attr in _STREAM_FAMILIES if model_type.startswith(prefix)]
    if known:
        streams = getattr(config, known[0], None)
    elif any(getattr(config, m, None) is not None for m in _HYPER_CONNECTION_MARKERS):
        streams = next(
            (getattr(config, a) for a in _STREAM_ATTRS if _is_count(getattr(config, a, None))), None
        )
    else:
        streams = None
    if _is_count(streams):
        return int(hidden) * streams
    return int(hidden)


def _is_count(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 1
