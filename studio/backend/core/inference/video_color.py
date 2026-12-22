# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Read and copy clips by their BT.709 tag (MiniMax-H3 exports, most phone and camera video)."""

from __future__ import annotations

import os
from typing import Any

# "0" restores swscale's default (BT.601) matrix.
DECODE_BT709_ENV = "UNSLOTH_VIDEO_DECODE_BT709"
_BT709 = 1
_RANGE_JPEG = 2


def tagged_rgb_kwargs(frame: Any) -> dict:
    """``to_image`` / ``reformat`` arguments for a BT.709 frame, else empty. PyAV < 17 ignores the matrix tag unless
    both matrices are named."""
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
