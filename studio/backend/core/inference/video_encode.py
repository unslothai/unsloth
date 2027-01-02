# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Frame-threaded x264 encode, tagged BT.709 / sRGB (UNSLOTH_STUDIO_VIDEO_BT709=0 off, H3 excepted)."""

from __future__ import annotations

import functools
import os
import platform
from fractions import Fraction
from typing import Any, Union

from utils.audio_resampler import AudioResampler, free_resampler

from .stop_pacing import StopRequested, check_export_stop

FRAME_THREADS_ENV = "UNSLOTH_STUDIO_VIDEO_FRAME_THREADS"
X264_ASM_CAP_ENV = "UNSLOTH_STUDIO_VIDEO_X264_ASM_CAP"
BT709_ENV = "UNSLOTH_STUDIO_VIDEO_BT709"


def bt709_export_enabled() -> bool:
    return os.environ.get(BT709_ENV, "").strip().lower() not in ("0", "false", "no", "off")


def frame_threads_enabled() -> bool:
    return os.environ.get(FRAME_THREADS_ENV, "").strip().lower() not in ("0", "false", "no", "off")


@functools.lru_cache(maxsize = 1)
def _cpu_runs_x264_avx512() -> bool:
    if platform.machine().lower() not in ("x86_64", "amd64", "x64"):
        return False
    try:
        import numpy as np
        core = getattr(np, "_core", None) or getattr(np, "core")
        features = core._multiarray_umath.__cpu_features__
    except Exception:  # noqa: BLE001 - unknown CPU: keep libx264's own dispatch
        return False
    return all(features.get(name) for name in ("AVX512_SKX", "AVX2", "FMA3"))


def x264_options() -> dict:
    """Cap x264 at AVX2: its AVX-512 kernels (core 165, PyAV) read uninitialised heap, breaking reproducibility."""
    if os.environ.get(X264_ASM_CAP_ENV, "").strip().lower() in ("0", "false", "no", "off"):
        return {}
    return {"x264-params": "asm=AVX2"} if _cpu_runs_x264_avx512() else {}


REFERENCE_X264_CRF = 18
_BT709 = 1
_TRC_SRGB = 13
_RANGE_MPEG = 1


def _tag_bt709(target: Any) -> None:
    # PyAV 15 frames carry only colorspace / color_range.
    for name, value in (
        ("color_primaries", _BT709),
        ("color_trc", _TRC_SRGB),
        ("colorspace", _BT709),
        ("color_range", _RANGE_MPEG),
    ):
        try:
            setattr(target, name, value)
        except AttributeError:
            pass


def add_x264_stream(
    container: Any,
    fps: Union[int, Fraction],
    width: int,
    height: int,
    *,
    reference: bool = False,
    reference_color: bool = False,
) -> Any:
    options = dict(x264_options())
    if reference:
        options["crf"] = str(REFERENCE_X264_CRF)
    rate = fps if isinstance(fps, Fraction) else int(fps)
    stream = container.add_stream("libx264", rate = rate, options = options or None)
    stream.width = int(width)
    stream.height = int(height)
    stream.pix_fmt = "yuv420p"
    stream.codec_context.thread_type = "FRAME"
    if reference or reference_color:
        _tag_bt709(stream.codec_context)
    return stream


def x264_reformatter(av: Any, *, reference: bool = False) -> Any:
    """A per-frame reformat with a colorspace rebuilds the swscale context every frame."""
    if not reference:
        return None
    from av.video.reformatter import VideoReformatter

    return VideoReformatter()


def x264_frame(
    av: Any,
    rgb: Any,
    *,
    reference: bool = False,
    reformatter: Any = None,
) -> Any:
    """reference: convert to BT.709 yuv420p and tag; left to the encoder, swscale uses untagged BT.601."""
    frame = av.VideoFrame.from_ndarray(rgb, format = "rgb24")
    if not reference:
        return frame
    return reference_x264_frame(frame, reformatter)


def reference_x264_frame(frame: Any, reformatter: Any) -> Any:
    if reformatter is None:
        frame = frame.reformat(format = "yuv420p", dst_colorspace = _BT709)
    else:
        frame = reformatter.reformat(frame, format = "yuv420p", dst_colorspace = _BT709)
    _tag_bt709(frame)
    return frame


def write_reference_audio(
    container: Any, stream: Any, samples: Any, sample_rate: int, av: Any
) -> None:
    import torch

    wave = torch.as_tensor(samples).detach().float().cpu()
    if wave.ndim == 1:
        wave = wave[None]
    if wave.shape[0] not in (1, 2) and wave.shape[-1] in (1, 2):
        wave = wave.T
    if wave.shape[0] == 1:
        wave = wave.expand(2, -1)
    frame = av.AudioFrame.from_ndarray(wave.contiguous().numpy(), format = "fltp", layout = "stereo")
    frame.sample_rate = int(sample_rate)
    frame.pts = 0
    for packet in stream.encode(frame):
        container.mux(packet)
    for packet in stream.encode(None):
        container.mux(packet)


def write_audio(
    container: Any,
    stream: Any,
    samples: Any,
    sample_rate: int,
    av: Any,
    *,
    reference: bool = False,
) -> None:
    from types import SimpleNamespace as Module

    from diffusers.utils.export_utils import _write_audio

    write = write_reference_audio if reference else _write_audio
    resampler = Module(AudioResampler = functools.partial(AudioResampler, av))
    freed = Module(AudioFrame = av.AudioFrame, audio = Module(resampler = resampler))
    try:
        write(container, stream, samples, sample_rate, freed)
    finally:
        free_resampler(stream.codec_context)


def encode_x264(
    video: Any,
    fps: int,
    path: str,
    audio: Any = None,
    audio_sample_rate: Any = None,
    *,
    reference: bool = False,
) -> bool:
    if not frame_threads_enabled():
        return False
    from .video_nvenc import _uint8_frames

    frames = _uint8_frames(video)
    if frames is None or frames.ndim != 4 or frames.shape[-1] != 3 or len(frames) == 0:
        return False
    if audio is not None and audio_sample_rate is None:
        return False
    color = reference or bt709_export_enabled()
    try:
        import av
        from diffusers.utils.export_utils import _prepare_audio_stream, _write_audio  # noqa: F401
    except Exception:  # noqa: BLE001 - no PyAV or an older diffusers: the stock exporter decides
        return False
    try:
        with av.open(path, mode = "w", format = "mp4") as container:
            stream = add_x264_stream(
                container,
                fps,
                frames.shape[2],
                frames.shape[1],
                reference = reference,
                reference_color = color,
            )
            audio_stream = (
                _prepare_audio_stream(container, audio_sample_rate) if audio is not None else None
            )
            reformatter = x264_reformatter(av, reference = color)
            for frame in frames:
                check_export_stop()
                for packet in stream.encode(
                    x264_frame(av, frame, reference = color, reformatter = reformatter)
                ):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
            check_export_stop()
            if audio_stream is not None:
                write_audio(
                    container, audio_stream, audio, audio_sample_rate, av, reference = reference
                )
        return True
    except StopRequested:
        raise
    except Exception:  # noqa: BLE001 - a partial file is overwritten by the stock exporter
        return False
