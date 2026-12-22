# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
from typing import Any

DECODE_BT709_ENV = "UNSLOTH_VIDEO_DECODE_BT709"
# BT.709, unspecified, BT.601 (two), SMPTE 240M, BT.2020 (two)
_MATRICES = (1, 2, 5, 6, 7, 9, 10)
_RANGE_JPEG = 2


def tagged_rgb_kwargs(frame: Any) -> dict:
    """PyAV < 17 ignores a frame's matrix and range tags unless it is given two different ranges.

    RGB output is full range either way. ``UNSLOTH_VIDEO_DECODE_BT709=0`` leaves every matrix to PyAV."""
    if os.environ.get(DECODE_BT709_ENV, "").strip().lower() in ("0", "false", "no", "off"):
        return {}
    try:
        name = frame.format.name
        if not name.startswith("yuv") or int(frame.colorspace) not in _MATRICES:
            return {}
        full = name.startswith("yuvj") or int(frame.color_range) == _RANGE_JPEG
    except (AttributeError, TypeError, ValueError):
        return {}
    if full:
        return {"src_color_range": "JPEG"}
    return {"src_color_range": "MPEG", "dst_color_range": "JPEG"}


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
