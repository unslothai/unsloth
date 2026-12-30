# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Load settings that the native engine (stable-diffusion.cpp) accepts and never reads, in one list for both media pages."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any, Optional

from .diffusion_auto_policy import RESOLVED_UNSUPPORTED

UNUSED_REASON = "the native engine (sd.cpp) does not use this setting"

# Values that describe what the native engine does anyway ("off") are not listed.
_VALUES: dict[str, tuple[str, ...]] = {
    "text_encoder_quant": ("none", "fp8", "fp8_dynamic", "int8", "nvfp4"),
    "attention_backend": ("native", "cudnn", "flash3", "sage"),
    "int8_attention": ("on",),
    "transformer_cache": ("fbcache", "static"),
    "lora_fuse": ("on", "off"),
}
IMAGE_SPEEDS = ("eager",)
VIDEO_SPEEDS = ("eager", "default", "max")
# Speed Max picks SageAttention there.
H3_SPEEDS = ("eager", "default")


def unused_settings(speeds: Collection[str]) -> dict[str, dict[str, str]]:
    """Setting -> value -> why it does nothing, in the shape of ``text_encoder_options``."""
    reason = UNUSED_REASON[0].upper() + UNUSED_REASON[1:] + "."
    listed = {"speed_mode": tuple(speeds), **_VALUES}
    return {name: dict.fromkeys(values, reason) for name, values in listed.items()}


def unused_record(requested: Mapping[str, Any], speeds: Collection[str]) -> dict[str, tuple]:
    """``build_resolved_record`` entries for the requested values that this load does not use."""
    listed = {"speed_mode": tuple(speeds), **_VALUES}
    out: dict[str, tuple] = {}
    for name, value in requested.items():
        value = getattr(value, "request", value)  # Video passes INT8 attention as a policy
        text = str(value or "").strip().lower()
        # Aliases ("sage_hub") are requests too; "none" is a request only for the text encoder (Dense).
        asks_nothing = text in ("", "auto", "off") or (
            text == "none" and name != "text_encoder_quant"
        )
        if name not in listed or asks_nothing:
            continue
        if name == "speed_mode" and text not in listed[name]:
            continue
        # No attention value: the pages would show it as the attention that runs.
        engaged: Optional[str] = None if name == "attention_backend" else "off"
        out[name] = (value, engaged, UNUSED_REASON, RESOLVED_UNSUPPORTED)
    return out
