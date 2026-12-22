# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import functools
import os
from typing import Any

DECODE_BT709_ENV = "UNSLOTH_VIDEO_DECODE_BT709"
# BT.709, unspecified, BT.601 (two), SMPTE 240M, BT.2020 (two)
_MATRICES = (1, 2, 5, 6, 7, 9, 10)
_RANGE_JPEG = 2
# "0" leaves HLG and PQ clips in their coded values, which look flat and grey as SDR.
HDR_TO_SDR_ENV = "UNSLOTH_VIDEO_HDR_TO_SDR"
_PQ, _HLG = 16, 18
_PEAK = 1000 / 203  # peak over reference white, in nits


def tagged_rgb_kwargs(frame: Any) -> dict:
    """PyAV < 17 ignores a frame's matrix and range tags unless given two different ranges."""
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


@functools.lru_cache(maxsize = 2)
def _hdr_table(transfer: int) -> Any:
    """SDR colours for a 64-step grid of HLG or PQ code values, laid out as the picture FFmpeg's haldclut takes."""
    import numpy as np

    code = np.arange(64) / 63
    if transfer == _HLG:
        a, b, c = 0.17883277, 0.28466892, 0.55991073
        light = np.where(code <= 0.5, code**2 / 3, (np.exp((code - c) / a) + b) / 12) * _PEAK
    else:
        p = code ** (32 / 2523)
        light = (np.maximum(p - 0.8359375, 0) / (18.8515625 - 18.6875 * p)) ** (16384 / 2610)
        light = np.minimum(light * 10000 / 203, _PEAK)
    blue, green, red = np.meshgrid(light, light, light, indexing = "ij")
    rgb = np.stack([red, green, blue], -1)
    if transfer == _HLG:  # the BT.2100 system gamma at 1000 nits
        luma = rgb @ [0.2627, 0.6780, 0.0593]
        rgb *= np.maximum(luma / _PEAK, 1e-9)[..., None] ** 0.2
    # Reference White Tone Mapping (SMPTE ST 2094-50 annex C) for a 1000 nit clip on an SDR screen, as Chrome draws
    # HDR video: half light up to reference white, then a smooth shoulder that reaches white at the peak.
    peak = rgb.max(-1, keepdims = True)
    t = np.sqrt(1.69 + 4 * (_PEAK - 2.3) * np.maximum(peak - 1, 0)) - 1.3
    t = np.minimum(t / (2 * (_PEAK - 2.3)), 1)
    rgb *= np.where(peak <= 1, 0.5, (0.5 + t * (0.65 - 0.15 * t)) / np.maximum(peak, 1))
    rgb = np.clip(
        rgb
        @ [
            [1.660491, -0.124550, -0.018151],
            [-0.587641, 1.132900, -0.100579],
            [-0.072850, -0.008349, 1.118730],
        ],
        0,
        1,
    )
    rgb = np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - 0.055)
    return np.rint(rgb * 65535).astype(np.uint16).reshape(512, 512, 3)


def hdr_transfer(stream: Any) -> int:
    """The HLG or PQ tag of a clip whose frames ``sdr_image`` converts, else 0."""
    if os.environ.get(HDR_TO_SDR_ENV, "").strip().lower() in ("0", "false", "no", "off"):
        return 0
    try:
        context = stream.codec_context
        transfer, primaries = int(context.color_trc), int(context.color_primaries)
    except (AttributeError, TypeError, ValueError):
        return 0
    # BT.2020 or untagged primaries
    return transfer if transfer in (_PQ, _HLG) and primaries in (2, 9) else 0


def sdr_image(image: Any, stream: Any) -> Any:
    """An RGB frame of an HLG or PQ clip as SDR; any other clip's frame is returned as is. Cheapest after a downscale."""
    transfer = hdr_transfer(stream)
    if not transfer:
        return image
    from fractions import Fraction

    import av
    import av.filter

    frames = (
        av.VideoFrame.from_image(image.convert("RGB")),
        av.VideoFrame.from_ndarray(_hdr_table(transfer), format = "rgb48le"),
    )
    graph = av.filter.Graph()
    mapped, sink = graph.add("haldclut"), graph.add("buffersink")
    mapped.link_to(sink)
    sources = []
    for index, frame in enumerate(frames):
        frame.pts, frame.time_base = 0, Fraction(1, 24)
        source = graph.add_buffer(
            width = frame.width,
            height = frame.height,
            format = frame.format.name,
            time_base = frame.time_base,
        )
        source.link_to(mapped, 0, index)
        sources.append(source)
    graph.configure()
    for source, frame in zip(sources, frames):
        source.push(frame)
        source.push(None)
    return sink.pull().to_image()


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
