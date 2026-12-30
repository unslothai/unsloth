# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import collections
import contextlib
import contextvars
import functools
import os
from typing import Any, Callable, Iterator, Optional

_SLICE_BYTES = 64 << 20
# Elements per finiteness slice: the bool temporary stays 16 MiB for any clip length.
_FINITE_SLICE_ELEMS = 16 << 20
NONFINITE_CHECK_ENV = "UNSLOTH_VIDEO_NONFINITE_CHECK"
PIXEL_ASPECT_ENV = "UNSLOTH_VIDEO_PIXEL_ASPECT"
_WIDEN_MAX = 4096
DECODE_THREADS_ENV = "UNSLOTH_VIDEO_DECODE_THREADS"
_DECODE_THREADS_MAX = 8
_DECODE_THREADS_MAX_PIXELS = 5120 * 2880
# Not HEVC: a damaged clip then gives other pixels, and FFmpeg reports nothing.
_FRAME_THREADED_CODECS = frozenset(("h264", "vp9"))
_DAMAGED = "damaged clip, decoding it again without frame threads"


class _ThreadedDecode:
    def __init__(self) -> None:
        from utils.cpu_threads import _usable_cpus

        self.threads = min(_usable_cpus(), _DECODE_THREADS_MAX)
        self.engaged = False
        self.damaged = False
        self.restart()

    def restart(self) -> None:
        self.started = False
        self.packets = 0
        self.waiting: collections.deque = collections.deque(maxlen = 64)


_threaded_decode: contextvars.ContextVar[Optional[_ThreadedDecode]] = contextvars.ContextVar(
    "video_threaded_decode", default = None
)


def decoded_frames(container: Any, stream: Any) -> Iterator[Any]:
    state = _threaded_decode.get()
    if state is None:
        yield from container.decode(stream)
        return
    state.restart()
    packets = container.demux(stream)
    while True:
        try:
            packet = next(packets)
        except StopIteration:
            return
        except Exception:
            state.damaged = True
            raise
        yield from packet_frames(packet)


def packet_frames(packet: Any) -> Iterator[Any]:
    state = _threaded_decode.get()
    codec = packet.stream.codec_context
    if state is None or codec is None:
        yield from packet.decode()
        return
    if not codec.is_open:
        state.engaged = (
            state.threads > 1
            and packet.is_keyframe
            and codec.name in _FRAME_THREADED_CODECS
            and codec.width * codec.height <= _DECODE_THREADS_MAX_PIXELS
        )
    if not state.engaged:
        yield from packet.decode()
        return
    from av.error import FFmpegError

    if not codec.is_open:
        codec.thread_type = "AUTO"
        codec.thread_count = state.threads
        # Errors a plain decode hides must end this one: the hidden pixels differ.
        codec.options = {**(codec.options or {}), "err_detect": "explode"}
    # A read starting between keyframes begins on made-up pictures.
    if getattr(packet, "is_corrupt", False) or not (state.started or packet.is_keyframe):
        state.damaged = True
        raise RuntimeError(_DAMAGED)
    state.started = True
    last = not packet.size
    if not last and not getattr(packet, "is_discard", False):
        state.packets += 1
        state.waiting.append((state.packets, packet.pts))
    try:
        frames = packet.decode()
    except (FFmpegError, MemoryError):
        state.damaged = True
        raise
    for frame in frames:
        if frame.is_corrupt:
            state.damaged = True
            raise RuntimeError(_DAMAGED)
        for index, (_, pts) in enumerate(state.waiting):
            if pts == frame.pts:
                del state.waiting[index]
                break
        yield frame
    # FFmpeg drops errors of packets still in a frame thread at the end.
    if last and any(n > state.packets - state.threads for n, _ in state.waiting):
        state.damaged = True
        raise RuntimeError(_DAMAGED)


def frame_threads_first(fn: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(fn)
    def run(*args: Any, **kwargs: Any) -> Any:
        if os.environ.get(DECODE_THREADS_ENV, "1") == "0":
            return fn(*args, **kwargs)
        state = _ThreadedDecode()
        token = _threaded_decode.set(state)
        try:
            result = fn(*args, **kwargs)
        except Exception:
            if not state.damaged:
                raise
        finally:
            _threaded_decode.reset(token)
        if not state.damaged:
            return result
        result = None
        return fn(*args, **kwargs)

    return run


def default_video_track(container: Any, switch: str) -> int:
    from utils.media_tracks import picture_track

    videos = container.streams.video
    if len(videos) > 1 and os.environ.get(switch, "1") != "0":
        for index, stream in enumerate(videos):
            flags = getattr(stream, "disposition", 0) or 0
            if getattr(flags, "value", flags) & 1:  # AV_DISPOSITION_DEFAULT
                return picture_track(container, index)
    return picture_track(container)


def frame_rotation(frame: Any, stream: Any) -> int:
    """PyAV's counterclockwise degrees. It reads a left-right mirror alone as 180, which would turn the clip upside down."""
    rotation = int(getattr(frame, "rotation", 0) or 0) % 360
    if rotation != 180:
        return rotation
    from core.training.diffusion_h3_clips import display_rotation_degrees

    return display_rotation_degrees(frame, stream)


def pixel_aspect(stream: Any) -> float:
    """Under 1% off counts as square: re-encoded web clips are tagged that way."""
    ratio = float(getattr(stream, "sample_aspect_ratio", None) or 1.0)
    if os.environ.get(PIXEL_ASPECT_ENV, "1") == "0" or not 0.25 <= ratio <= 4.0:
        return 1.0
    return 1.0 if abs(ratio - 1.0) < 0.01 else ratio


def square_pixels(image: Any, stream: Any) -> Any:
    """Call before any display rotation."""
    aspect = pixel_aspect(stream)
    if aspect == 1.0:
        return image
    width, height = image.width * aspect, float(image.height)
    if aspect > 1.0 and width > _WIDEN_MAX:
        width, height = float(image.width), height / aspect
    from PIL import Image

    return image.resize((max(1, round(width)), max(1, round(height))), Image.LANCZOS)


def device_uint8(frames: Any, prepare: Any = None) -> Optional[Any]:
    """(F, C, H, W) floats in [0, 1] to CPU uint8 (F, H, W, C); None if the fast path does not apply."""
    import torch

    device = frames.device
    if device.type not in ("cuda", "cpu") or frames.numel() == 0:
        return None
    count, channels, height, width = frames.shape
    shape = (count, height, width, channels)
    host = None
    from .host_pinning import host_pinning_allowed

    if device.type == "cuda" and host_pinning_allowed(device):
        try:
            host = torch.empty(shape, dtype = torch.uint8, device = "cpu", pin_memory = True)
        except Exception:  # noqa: BLE001 - pinned allocation refused (host limits); a pageable copy is still exact
            host = None
    pinned = host is not None
    if host is None:
        host = torch.empty(shape, dtype = torch.uint8, device = "cpu")
    step = max(1, _SLICE_BYTES // max(1, channels * height * width * 4))
    in_range = None
    try:
        for start in range(0, count, step):
            piece = frames[start : start + step]
            if prepare is not None:
                piece = prepare(piece, start)
            piece = piece.to(torch.float32)
            # Per slice: reducing the whole permuted view copies the clip first.
            lo, hi = torch.aminmax(piece)
            fits = (lo >= 0) & (hi <= 1)
            in_range = fits if in_range is None else in_range & fits
            piece = (piece * 255).round_().to(torch.uint8).permute(0, 2, 3, 1)
            host[start : start + step].copy_(piece, non_blocking = pinned)
        if pinned:
            torch.cuda.current_stream(device).synchronize()
    except torch.cuda.OutOfMemoryError:
        return None
    return host if bool(in_range) else None


class NonFiniteFramesError(RuntimeError):
    """The decoded clip holds NaN / inf: every encoder refuses it (PyAV: "Expected numpy array with dtype uint8")."""


NON_FINITE_FRAMES_MSG = "The decoded video holds NaN or infinite values, so it was not saved. See the server log in Settings > Logs."


def require_finite_frames(frames: Any) -> None:
    import numpy as np

    if isinstance(frames, np.ndarray):
        if np.issubdtype(frames.dtype, np.floating) and not bool(np.isfinite(frames).all()):
            raise NonFiniteFramesError(NON_FINITE_FRAMES_MSG)
        return
    try:
        import torch
    except Exception:  # noqa: BLE001
        return
    tensor = getattr(torch, "Tensor", None)
    if tensor is not None and isinstance(frames, tensor) and frames.is_floating_point():
        if not bool(torch.isfinite(frames).all()):
            raise NonFiniteFramesError(NON_FINITE_FRAMES_MSG)


def nonfinite_check_enabled() -> bool:
    return os.environ.get(NONFINITE_CHECK_ENV, "").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _tensor_all_finite(frames: Any) -> bool:
    import torch

    if frames.numel() == 0:
        return True
    if frames.ndim == 0:
        return bool(torch.isfinite(frames))
    dim = 2 if frames.ndim == 5 else 0
    count = frames.shape[dim]
    step = max(1, _FINITE_SLICE_ELEMS // max(1, frames.numel() // max(1, count)))
    ok = None
    for start in range(0, count, step):
        piece = torch.isfinite(frames.narrow(dim, start, min(step, count - start))).all()
        ok = piece if ok is None else ok & piece
    return bool(ok)


def refuse_non_finite_tensor(frames: Any) -> None:
    import torch
    tensor = getattr(torch, "Tensor", None)
    if (
        tensor is not None
        and isinstance(frames, tensor)
        and frames.is_floating_point()
        and not _tensor_all_finite(frames)
    ):
        raise NonFiniteFramesError(NON_FINITE_FRAMES_MSG)


def _decoded_frames(output: Any) -> Any:
    if isinstance(output, (tuple, list)):
        return output[0] if output else None
    sample = getattr(output, "sample", None)
    return output if sample is None else sample


FINITE_DECODE_LAYER = "video_finite_decode"


@contextlib.contextmanager
def finite_video_decode(pipe: Any, attrs: "tuple[str, ...]" = ("vae",)) -> Iterator[None]:
    """vae.decode raises on NaN / inf before a pipeline clamp or uint8 conversion hides it."""
    if not nonfinite_check_enabled():
        yield
        return
    from . import decode_layers
    from .diffusion_vae_oom import ensure_outermost

    def make(inner: Any, _layer: Any) -> Any:
        def decode(*args: Any, **kwargs: Any) -> Any:
            output = inner(*args, **kwargs)
            refuse_non_finite_tensor(_decoded_frames(output))
            return output

        return decode

    layers: list = []
    for name in attrs:
        owner = getattr(pipe, name, None)
        if owner is None or not callable(getattr(owner, "decode", None)):
            continue
        try:
            layers.append(decode_layers.wrap(owner, "decode", FINITE_DECODE_LAYER, make))
        except Exception:  # noqa: BLE001 - a decoder that refuses the layer keeps the postprocess / encoder checks
            continue
        ensure_outermost(owner)
    try:
        yield
    finally:
        for layer in reversed(layers):
            try:
                decode_layers.unwrap(layer)
                ensure_outermost(layer.owner)
            except Exception:  # noqa: BLE001
                pass


_FRAME_WISE_METHODS = ("postprocess", "_denormalize_conditionally", "denormalize")


def _frame_wise_prepare(proc: Any, postprocess: Any, frames: Any, kwargs: dict) -> Any:
    """None if a VaeImageProcessor method is overridden: it may mix frames."""
    try:
        from diffusers.image_processor import VaeImageProcessor
    except Exception:  # noqa: BLE001
        return None
    own = vars(proc) if hasattr(proc, "__dict__") else {}
    for name in _FRAME_WISE_METHODS:
        if name in own or getattr(type(proc), name, None) is not getattr(
            VaeImageProcessor, name, None
        ):
            return None
    if set(kwargs) - {"do_denormalize"}:
        return None
    flags = kwargs.get("do_denormalize")
    if flags is None:
        return lambda piece, _start: postprocess(piece, "pt")
    if not isinstance(flags, (list, tuple)) or len(flags) < frames.shape[0]:
        return None
    flags = list(flags)
    return lambda piece, start: postprocess(
        piece, "pt", do_denormalize = flags[start : start + piece.shape[0]]
    )


@contextlib.contextmanager
def uint8_video_frames(pipe: Any, *, row_cancelled: Any = None) -> Iterator[None]:
    proc = getattr(pipe, "video_processor", None)
    original = getattr(proc, "postprocess_video", None)
    postprocess = getattr(proc, "postprocess", None)
    if not callable(original) or not callable(postprocess):
        yield
        return
    import torch

    had_own = "postprocess_video" in vars(proc)
    check = nonfinite_check_enabled()

    def postprocess_video(
        video: Any,
        output_type: str = "np",
        **kwargs: Any,
    ) -> Any:
        if check:
            # The denormalize clamp (+inf -> 255) and PIL cast (NaN -> 0) hide a non-finite decode.
            refuse_non_finite_tensor(video)
        if (
            output_type not in ("np", "pil")
            or not isinstance(video, torch.Tensor)
            or video.ndim != 5
        ):
            return original(video, output_type, **kwargs)
        rows = video.shape[0]
        # Rows stopped mid-denoise are undecoded: zero rows the export discards.
        from .video_batch import _cancelled_rows

        cancelled = _cancelled_rows(row_cancelled, rows)
        has_cancelled = any(cancelled)
        joined = None
        for batch in range(rows):
            if cancelled[batch]:
                continue
            frames = video[batch].permute(1, 0, 2, 3)
            prepare = _frame_wise_prepare(proc, postprocess, frames, kwargs)
            if prepare is not None:
                clip = device_uint8(frames, prepare)
            else:
                clip = device_uint8(postprocess(frames, "pt", **kwargs))
            if clip is None:
                del joined
                return original(video, output_type, **kwargs)
            if rows == 1:
                return clip.unsqueeze(0)
            # torch.stack keeps all pinned clips alive at once.
            if joined is None:
                alloc = torch.zeros if has_cancelled else torch.empty
                joined = alloc((rows, *clip.shape), dtype = clip.dtype, device = "cpu")
            if joined.shape[1:] != clip.shape:
                raise RuntimeError("Video clips in one batch must have the same shape")
            joined[batch].copy_(clip)
            del clip
        return joined

    try:
        proc.postprocess_video = postprocess_video
    except Exception:  # noqa: BLE001 - a processor that refuses instance attributes keeps its own path
        yield
        return
    try:
        yield
    finally:
        if had_own:
            proc.postprocess_video = original
        else:
            try:
                del proc.postprocess_video
            except AttributeError:
                pass
