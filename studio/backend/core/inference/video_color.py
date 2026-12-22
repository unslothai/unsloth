# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Read and copy clips by their BT.709 tag (MiniMax-H3 exports, most phone and camera video)."""

from __future__ import annotations

import os
from typing import Any

# Kill switch: "0" reads every clip with swscale's default (BT.601) matrix again.
DECODE_BT709_ENV = "UNSLOTH_VIDEO_DECODE_BT709"
_BT709 = 1
_RANGE_JPEG = 2


def tagged_rgb_kwargs(frame: Any) -> dict:
    """Arguments for ``frame.to_image`` / ``frame.reformat`` to RGB. The pinned PyAV 15.1 ignores a frame's matrix tag
    unless both matrices are named, so BT.709 is read as BT.601. Empty for every other frame: those decode as before."""
    if os.environ.get(DECODE_BT709_ENV, "").strip().lower() in ("0", "false", "no", "off"):
        return {}
    try:
        name = frame.format.name
        if not name.startswith("yuv") or int(frame.colorspace) != _BT709:
            return {}
        full = name.startswith("yuvj") or int(frame.color_range) == _RANGE_JPEG
    except (AttributeError, TypeError, ValueError):
        return {}
    return {
        "src_colorspace": "ITU709",
        "dst_colorspace": "DEFAULT",
        "src_color_range": "JPEG" if full else "MPEG",
        "dst_color_range": "JPEG",
    }


def copy_color_tags(source: Any, target: Any) -> None:
    """Copy the colour tags between codec contexts when the pixels are re-encoded without a matrix change."""
    if not str(getattr(source, "pix_fmt", None) or "").startswith("yuv"):
        return  # RGB-coded clip: its "gbr" matrix label on yuv420p breaks the VP9 encoder
    names = ["color_primaries", "color_trc", "colorspace"]
    # PyAV 15.1 turns full-range yuvj into limited range on the way to yuv420p, so "full" could be a wrong label.
    if getattr(source, "color_range", None) != _RANGE_JPEG:
        names.append("color_range")
    for name in names:
        try:
            setattr(target, name, getattr(source, name))
        except (AttributeError, TypeError, ValueError):
            pass
