# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Encodes a Wan or MiniMax-H3 clip while its VAE decodes; the streamed mp4 is used only if its
frames equal the final frames bit for bit, else re-encoded; H3 declares audio up front (as
encode_x264) and muxes it last; UNSLOTH_STUDIO_VIDEO_STREAM_ENCODE=0 disables.

Each encoded chunk is spooled to an unlinked temp file and its host (often pinned) copy dropped, so the raw frames
held for the final compare stay bounded by the queue instead of growing to a second full clip;
UNSLOTH_VIDEO_STREAM_SHARED_OUTPUT=0 keeps every chunk in memory as before.

MiniMax-H3 sink mode (UNSLOTH_H3_VAE_U8_SINK=0 disables): the session runs the VAE's chunk loop itself
(video_minimax_h3_vae.h3_sink_decode), turns each finished chunk into uint8 with the export's ops straight into one
host clip and hands the pipeline that clip, so no float clip of the whole video is ever built on the device."""

from __future__ import annotations

import contextlib
import os
import queue
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Iterator, Optional

from .host_pinning import host_pinning_allowed
from .video_encode import bt709_export_enabled

STREAM_ENCODE_ENV = "UNSLOTH_STUDIO_VIDEO_STREAM_ENCODE"
# Kill switch: "0" hides the decode below the session's wrapper from chain walkers again (as before).
STREAM_CHAIN_ENV = "UNSLOTH_STUDIO_VIDEO_STREAM_ENCODE_CHAIN"
QUEUE_DEPTH = 8
_STOP = object()
# "0" = old whole-chunk np.array_equal compare.
STREAM_COMPARE_ENV = "UNSLOTH_STUDIO_VIDEO_STREAM_COMPARE_SLICED"
# 128 KiB bool scratch stays under numpy's 4 MiB hugepage madvise threshold.
_COMPARE_WORDS = 1 << 17
SHARED_OUTPUT_ENV = "UNSLOTH_VIDEO_STREAM_SHARED_OUTPUT"
_SPOOL_READ = _COMPARE_WORDS * 8

STATS = {"streamed": 0, "fallback": 0, "last": ""}


def stream_encode_enabled() -> bool:
    return os.environ.get(STREAM_ENCODE_ENV, "").strip().lower() not in ("0", "false", "no", "off")


def _sliced_compare_enabled() -> bool:
    return os.environ.get(STREAM_COMPARE_ENV, "").strip().lower() not in ("0", "false", "no", "off")


def _spool_enabled() -> bool:
    return os.environ.get(SHARED_OUTPUT_ENV, "").strip().lower() not in ("0", "false", "no", "off")


class _Chunk:
    """One streamed range of frames: ``host`` until the encoder spooled it (then ``offset`` into the spool)."""

    __slots__ = ("host", "done", "frames", "offset", "spool")

    def __init__(
        self,
        host: Any,
        done: Any,
        frames: int,
        spool: bool = True,
    ) -> None:
        self.host = host
        self.done = done
        self.frames = frames
        self.offset = None
        self.spool = spool


def _frames_equal(a: Any, b: Any, scratch: Any) -> bool:
    """Sliced ``np.array_equal`` for uint8 arrays: a chunk-sized hugepage bool temp stalled 115-152 s on fragmented hosts."""
    import numpy as np

    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if not (a.flags.c_contiguous and b.flags.c_contiguous):
        return bool(np.array_equal(a, b))
    a = a.reshape(-1)
    b = b.reshape(-1)
    words = a.size // 8
    if words:
        a64 = a[: words * 8].view(np.uint64)
        b64 = b[: words * 8].view(np.uint64)
        for start in range(0, words, _COMPARE_WORDS):
            stop = min(words, start + _COMPARE_WORDS)
            out = scratch[: stop - start]
            np.equal(a64[start:stop], b64[start:stop], out = out)
            if not out.all():
                return False
    return bool(np.array_equal(a[words * 8 :], b[words * 8 :]))


def _expose_inner(wrapper: Any, original: Any) -> Any:
    """Set ``__wrapped__`` so diffusion_vae_oom's chain walkers see the untiled gate below this wrapper."""
    if os.environ.get(STREAM_CHAIN_ENV, "").strip().lower() not in ("0", "false", "no", "off"):
        wrapper.__wrapped__ = original
    return wrapper


def _note(outcome: str, reason: str, logger: Any) -> None:
    STATS[outcome] += 1
    STATS["last"] = reason
    if logger is not None:
        logger.info("video.stream_encode: %s (%s)", outcome, reason)


class StreamEncode:
    """One render's overlapped encode. Hooks are live only inside ``hooks()``; ``take`` or ``close`` ends it."""

    def __init__(
        self,
        vae: Any,
        processor: Any,
        fps: int,
        logger: Any = None,
        *,
        audio_sample_rate: Optional[int] = None,
    ) -> None:
        import torch

        self._torch = torch
        # the soundtrack's rate, declared before the first frame like encode_x264; None = a video-only file
        self.audio_sample_rate = int(audio_sample_rate) if audio_sample_rate else None
        # encode_x264's reference=True file (MiniMax-H3): CRF 18, BT.709, float AAC
        self.reference = False
        # every family's frames are BT.709 and tagged, as encode_x264 writes them
        self.color = bt709_export_enabled()
        # the last frames may come from the final clip at take() (H3 finishes its tail only when the decode ends)
        self._tail_ok = False
        self._container = None
        self._audio_stream = None
        self.vae = vae
        self.processor = processor
        self.fps = int(fps)
        self.logger = logger
        patch = getattr(getattr(vae, "config", None), "patch_size", None)
        self._unpatchify = (
            getattr(sys.modules.get(type(vae).__module__), "unpatchify", None) if patch else None
        )
        self._patch = patch
        # ROCm's bf16 decode (diffusion_device.install_rocm_vae_bf16_decode) runs the decoder in bf16 and hands the
        # pipeline the fp32 widening of its output, so the pipeline postprocesses fp32: the chunks must be widened the
        # same way or no frame ever matches. Read off the VAE, not ``vae.decode``: the untiled-when-fits decode (and
        # the OOM scope) wrap it from outside. NVIDIA's fp16 decode returns fp16 as is, which the chunks already are.
        self._widen = bool(getattr(vae, "_unsloth_bf16_decode_mode", None)) or bool(
            getattr(getattr(vae, "decode", None), "_unsloth_bf16_decode", False)
        )
        self._side = None
        self.chunks: list = []
        self._spool: Any = None
        self._spool_on = _spool_enabled()
        self._spool_lock = threading.Lock()
        self.reason = ""
        self.valid = True
        self._decoding = False
        self._decoded = False
        self._queue: "queue.Queue[Any]" = queue.Queue(maxsize = QUEUE_DEPTH)
        self._failed = False
        self._thread: Optional[threading.Thread] = None
        handle = tempfile.NamedTemporaryFile(suffix = ".mp4", delete = False)
        handle.close()
        self.path = handle.name

    def invalidate(self, reason: str) -> None:
        if self.valid:
            self.valid = False
            self.reason = reason

    def _on_chunk(self, _module: Any, args: Any, kwargs: Any, output: Any) -> None:
        if not self.valid or not self._decoding:
            return
        torch = self._torch
        try:
            if kwargs.get("first_chunk") and self.chunks:
                # The fp16 decode's fp32 rerun (or any second pass) starts over: the chunks so far are stale.
                self.invalidate("decoder restarted")
                return
            if not torch.is_tensor(output) or output.ndim != 5 or output.shape[0] != 1:
                self.invalidate("unexpected decoder output")
                return
            if self._failed:
                self.invalidate("encoder failed")
                return
            x = output
            if self._patch:
                if self._unpatchify is None:
                    self.invalidate("no unpatchify")
                    return
                x = self._unpatchify(x, patch_size = self._patch)
            if self._widen and x.is_floating_point() and x.dtype != torch.float32:
                x = x.float()
            x = torch.clamp(x, min = -1.0, max = 1.0)
            x = self.processor.postprocess(x[0].permute(1, 0, 2, 3), "pt")
            self._push_uint8(x)
        except Exception as exc:  # noqa: BLE001 - streaming is an optimisation; the normal encode still runs
            self.invalidate(f"chunk failed: {type(exc).__name__}")

    def _push_uint8(self, x: Any) -> None:
        """(F, C, H, W) in [0, 1] -> uint8 (F, H, W, C) with the export's exact ops."""
        torch = self._torch
        x = (x.to(torch.float32) * 255).round_().to(torch.uint8).permute(0, 2, 3, 1).contiguous()
        device = x.device
        done = None
        if device.type == "cuda":
            if self._side is None:
                self._side = torch.cuda.Stream(device = device)
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(device))
            host = torch.empty(x.shape, dtype = torch.uint8, pin_memory = host_pinning_allowed(device))
            with torch.cuda.stream(self._side):
                self._side.wait_event(ready)
                host.copy_(x, non_blocking = True)
                done = torch.cuda.Event()
                done.record(self._side)
            x.record_stream(self._side)
        else:
            host = x.cpu() if device.type != "cpu" else x
        chunk = _Chunk(host, done, int(x.shape[0]))
        self.chunks.append(chunk)
        if not self._start_encoder():
            return
        self._queue.put(chunk)

    @contextlib.contextmanager
    def hooks(self) -> Iterator[None]:
        """Arm the decoder hook for the outermost ``vae.decode``; a tiled decode disarms it for this render."""
        vae = self.vae
        restore: list = []

        def _wrap(name: str, make: Any) -> None:
            original = getattr(vae, name, None)
            if not callable(original):
                return
            had_own = name in getattr(vae, "__dict__", {})
            setattr(vae, name, make(original))
            restore.append((name, original, had_own))

        def _decode_wrapper(original: Any) -> Any:
            def decode(*args: Any, **kwargs: Any) -> Any:
                if self._decoding:
                    return original(*args, **kwargs)
                if self._decoded:
                    self.invalidate("second decode")
                self._decoding = True
                try:
                    return original(*args, **kwargs)
                finally:
                    self._decoding = False
                    self._decoded = True

            return _expose_inner(decode, original)

        def _tiled_wrapper(original: Any) -> Any:
            def tiled_decode(*args: Any, **kwargs: Any) -> Any:
                self.invalidate("tiled decode")
                return original(*args, **kwargs)

            return tiled_decode

        handle = None
        try:
            _wrap("decode", _decode_wrapper)
            _wrap("tiled_decode", _tiled_wrapper)
            # Disabled for Dynamo: under a compiled decode (UNSLOTH_DIFFUSION_COMPILE_VAE=1) the hook's thread, queue and
            # CUDA stream code broke the graph at each of them; as one eager island the chunks still stream.
            handle = vae.decoder.register_forward_hook(
                self._torch.compiler.disable(self._on_chunk), with_kwargs = True
            )
        except Exception:  # noqa: BLE001 - a VAE that refuses the hooks just encodes afterwards
            self.invalidate("hooks refused")
        try:
            yield
        except BaseException:
            self.close()
            raise
        finally:
            if handle is not None:
                handle.remove()
            for name, original, had_own in reversed(restore):
                try:
                    if had_own:
                        setattr(vae, name, original)
                    else:
                        delattr(vae, name)
                except Exception:  # noqa: BLE001 - cleanup is best-effort
                    pass

    def _encode(self) -> None:
        container = None
        stopped = False
        try:
            import av
            while True:
                item = self._queue.get()
                if item is _STOP:
                    stopped = True
                    break
                if self._failed or not self.valid:
                    continue
                host, done = item.host, item.done
                if done is not None:
                    done.synchronize()
                frames = host.numpy()
                if container is None:
                    container = av.open(self.path, mode = "w", format = "mp4")
                    from .video_encode import add_x264_stream, x264_frame, x264_reformatter

                    color = self.reference or self.color
                    reformatter = x264_reformatter(av, reference = color)
                    stream = add_x264_stream(
                        container,
                        self.fps,
                        frames.shape[2],
                        frames.shape[1],
                        reference = self.reference,
                        reference_color = color,
                    )
                    if self.audio_sample_rate is not None:
                        from diffusers.utils.export_utils import _prepare_audio_stream
                        self._audio_stream = _prepare_audio_stream(
                            container, self.audio_sample_rate
                        )
                for frame in frames:
                    for packet in stream.encode(
                        x264_frame(av, frame, reference = color, reformatter = reformatter)
                    ):
                        container.mux(packet)
                # the last ``frame`` is a view that would pin the whole chunk
                frames = host = frame = None
                if item.spool:
                    self._spool_chunk(item)
            if container is not None and self.valid and not self._failed:
                for packet in stream.encode():
                    container.mux(packet)
        except Exception:  # noqa: BLE001 - drain so the render thread never blocks on a full queue
            self._failed = True
            # A failure in the final flush comes after _STOP was taken; waiting for another would hang _join.
            while not stopped and self._queue.get() is not _STOP:
                pass
        finally:
            if container is not None:
                if self._audio_stream is not None and not self._failed and self.valid:
                    self._container = container
                else:
                    try:
                        container.close()
                    except Exception:  # noqa: BLE001
                        self._failed = True

    def _spool_chunk(self, chunk: "_Chunk") -> None:
        """Move an encoded chunk's frames to the spool and drop the host copy; on any failure keep it in memory."""
        if not self._spool_on:
            return
        try:
            frames = chunk.host.numpy()
            with self._spool_lock:
                if self._spool is None:
                    # unlinked at once on POSIX, deleted on close on Windows
                    self._spool = tempfile.TemporaryFile(dir = os.path.dirname(self.path) or None)
                spool = self._spool
                spool.seek(0, os.SEEK_END)
                offset = spool.tell()
                spool.write(memoryview(frames.reshape(-1)))
                # a full disk must fail here, while the chunk is still in memory, not at the compare's seek
                spool.flush()
                chunk.offset = offset
                chunk.host = None
                chunk.done = None
        except Exception:  # noqa: BLE001 - a full disk keeps the chunks in memory, the old way
            self._spool_on = False

    def _spool_equal(self, offset: int, theirs: Any, scratch: Any) -> bool:
        """The spooled bytes at ``offset`` equal ``theirs`` (uint8 frames), read back 1 MiB at a time."""
        import numpy as np

        size = theirs.size
        window = np.empty(min(size, _SPOOL_READ), dtype = np.uint8)
        frame = int(np.prod(theirs.shape[1:])) if theirs.ndim > 1 else 1
        flat = theirs.reshape(-1) if theirs.flags.c_contiguous else None
        pos = 0
        with self._spool_lock:
            spool = self._spool
            spool.seek(offset)
            while pos < size:
                part = window[: min(size - pos, window.size)]
                if spool.readinto(memoryview(part)) != part.size:
                    return False
                if flat is not None:
                    want = flat[pos : pos + part.size]
                else:
                    # strided clip: copy only this window's frames
                    first, last = pos // frame, (pos + part.size - 1) // frame
                    span = np.ascontiguousarray(theirs[first : last + 1]).reshape(-1)
                    want = span[pos - first * frame : pos - first * frame + part.size]
                same = (
                    np.array_equal(part, want)
                    if scratch is None
                    else _frames_equal(part, want, scratch)
                )
                if not same:
                    return False
                pos += part.size
        return True

    def _start_encoder(self) -> bool:
        """Publish the thread only once started: close() must never join a thread that never ran."""
        if self._thread is not None:
            return True
        thread = threading.Thread(target = self._encode, name = "video-stream-encode", daemon = True)
        try:
            thread.start()
        except Exception as exc:  # noqa: BLE001
            self.invalidate(f"encoder start failed: {type(exc).__name__}")
            return False
        self._thread = thread
        return True

    def _join(self) -> None:
        if self._thread is not None:
            self._queue.put(_STOP)
            self._thread.join()
            self._thread = None

    def _close_container(self) -> None:
        container, self._container = self._container, None
        if container is not None:
            try:
                container.close()
            except Exception:  # noqa: BLE001
                self._failed = True

    def _matches(self, video_frames: Any) -> bool:
        torch = self._torch
        if not isinstance(video_frames, torch.Tensor) or video_frames.dtype != torch.uint8:
            self.invalidate("final frames are not uint8")
            return False
        if not self.chunks:
            self.invalidate("no chunks")
            return False
        count = sum(chunk.frames for chunk in self.chunks)
        if count > len(video_frames) or (count != len(video_frames) and not self._tail_ok):
            self.invalidate("frame count differs")
            return False
        if self._is_sunk(video_frames):
            # the encoded chunks are views of these very frames
            if count != len(video_frames):
                self.invalidate("frame count differs")
                return False
            return True
        import numpy as np

        final = video_frames.numpy()
        scratch = np.empty(_COMPARE_WORDS, dtype = np.bool_) if _sliced_compare_enabled() else None
        start = 0
        for chunk in self.chunks:
            with self._spool_lock:
                # local refs: the encoder may spool the chunk meanwhile
                host, done, offset = chunk.host, chunk.done, chunk.offset
            theirs = final[start : start + chunk.frames]
            if host is None:
                try:
                    same = self._spool_equal(offset, theirs, scratch)
                except Exception:  # noqa: BLE001 - an unreadable spool: encode the clip normally
                    self.invalidate("spool unreadable")
                    return False
            else:
                if done is not None:
                    done.synchronize()
                # numpy, not torch.equal: torch's parallel compare costs seconds on a loaded many-core host.
                ours = host.numpy()
                same = (
                    np.array_equal(ours, theirs)
                    if scratch is None
                    else _frames_equal(ours, theirs, scratch)
                )
            del host
            if not same:
                self.invalidate("frames differ")
                return False
            start += chunk.frames
        return True

    def _is_sunk(self, video_frames: Any) -> bool:
        return False

    def take(
        self,
        video_frames: Any,
        fps: int,
        audio: Any = None,
        audio_sample_rate: Optional[int] = None,
    ) -> Optional[bytes]:
        """The streamed mp4 when its frames are exactly ``video_frames`` at ``fps`` and its declared audio stream is
        ``audio`` at ``audio_sample_rate``; None (caller encodes) otherwise."""
        try:
            if self.valid and int(fps) != self.fps:
                self.invalidate("fps differs")
            if self.valid and (audio is None) != (self.audio_sample_rate is None):
                self.invalidate("audio differs")
            if (
                self.valid
                and audio is not None
                and (audio_sample_rate is None or int(audio_sample_rate) != self.audio_sample_rate)
            ):
                self.invalidate("audio rate differs")
            if self.valid and not self._decoded:
                self.invalidate("no decode")
            if self.valid and self._matches(video_frames):
                streamed = sum(chunk.frames for chunk in self.chunks)
                if streamed < len(video_frames):
                    # the caller's frames: never spooled
                    tail = video_frames[streamed:]
                    self._queue.put(_Chunk(tail, None, len(tail), spool = False))
                self._join()
                if audio is not None and not self._failed and self.valid:
                    try:
                        import av

                        from .video_encode import write_audio

                        if self._container is None or self._audio_stream is None:
                            raise RuntimeError("no open container")
                        write_audio(
                            self._container,
                            self._audio_stream,
                            audio,
                            self.audio_sample_rate,
                            av,
                            reference = self.reference,
                        )
                    except Exception as exc:  # noqa: BLE001 - the stock exporter writes the clip instead
                        self.invalidate(f"audio mux failed: {type(exc).__name__}")
                    self._close_container()
                if not self._failed and self.valid:
                    data = Path(self.path).read_bytes()
                    count = _mp4_frame_count(data, video_frames.shape[1:3])
                    if count == len(video_frames):
                        _note("streamed", f"{len(video_frames)} frames", self.logger)
                        return data
                    self.invalidate(f"streamed file holds {count} frames")
                else:
                    self.invalidate(self.reason or "encoder failed")
            _note("fallback", self.reason or "unknown", self.logger)
            return None
        finally:
            self.close()

    def close(self) -> None:
        self.invalidate(self.reason or "closed")
        self._join()
        self._close_container()
        self.chunks = []
        with self._spool_lock:
            spool, self._spool = self._spool, None
        if spool is not None:
            try:
                spool.close()
            except Exception:  # noqa: BLE001
                pass
        try:
            os.unlink(self.path)
        except OSError:
            pass


class H3StreamEncode(StreamEncode):
    """Passive ``_decode_clip`` hook replaying H3's clip split and ``_blend`` on the side; decode output untouched.

    With ``sink`` the session is the decode's uint8 sink instead: ``_decode`` runs ``h3_sink_decode``, which hands every
    finished chunk to ``put``; the frames land in one host uint8 clip that ``postprocess_video`` returns for the
    decode's empty placeholder, so the full-clip float denormalise / uint8 pass never runs."""

    def __init__(
        self,
        vae: Any,
        processor: Any,
        fps: int,
        logger: Any = None,
        **kwargs: Any,
    ) -> None:
        pixel_mean = kwargs.pop("pixel_mean")
        pixel_std = kwargs.pop("pixel_std")
        sink = bool(kwargs.pop("sink", False))
        super().__init__(vae, processor, fps, logger, **kwargs)
        # the same file the reference export writes (encode_x264 reference=True)
        self.reference = True
        self._tail_ok = True
        self._pixel = (tuple(float(v) for v in pixel_mean), tuple(float(v) for v in pixel_std))
        self._overlap = None
        self._clips = 0
        self._sink = sink
        self._sinking = False
        # the clip a sink pass is writing, then (after finish) the clip the pipeline gets
        self._frames: Any = None
        self._sunk: Any = None
        self.sink_passes = 0

    # ── uint8 sink: h3_sink_decode calls begin, put per chunk, finish ──

    def begin(self, frames: int, clip: Any) -> bool:
        """A host uint8 (frames, H, W, C) clip for this pass (pinned when allowed); False declines the sink."""
        torch = self._torch
        if frames <= 0 or clip.ndim != 5 or clip.shape[0] != 1:
            return False
        if self.chunks:
            # a second pass (an OOM retry): its frames replace the first pass's, the streamed file does not
            self.invalidate("decoder restarted")
        shape = (int(frames), int(clip.shape[3]), int(clip.shape[4]), int(clip.shape[1]))
        pinned = clip.device.type == "cuda" and host_pinning_allowed(clip.device)
        try:
            try:
                host = torch.empty(shape, dtype = torch.uint8, pin_memory = pinned)
            except Exception:  # noqa: BLE001 - pinned allocation refused: a pageable clip is still exact
                if not pinned:
                    raise
                pinned = False
                host = torch.empty(shape, dtype = torch.uint8)
        except Exception:  # noqa: BLE001 - no host room: the stock decode runs
            return False
        self._frames, self._frames_pinned, self._sunk = host, pinned, None
        return True

    def put(self, chunk: Any, offset: int) -> None:
        """MiniMaxH3VideoDecodeStep's denormalise, the export's postprocess and uint8 rounding, into the host clip."""
        torch = self._torch
        from .video_frames import refuse_non_finite_tensor

        # the full-clip path refuses a NaN / inf decode before its clamp hides it; the sink does it per chunk
        refuse_non_finite_tensor(chunk)
        mean, std = self._pixel_tensors(chunk.device)
        # in place on a private float32 copy: the same elementwise ops as (x * std + mean).clamp(0, 1)
        x = chunk.to(torch.float32, copy = True).mul_(std).add_(mean).clamp_(0, 1)
        x = self.processor.postprocess(x[0].permute(1, 0, 2, 3), "pt")
        x = x.to(torch.float32).mul_(255).round_().to(torch.uint8).permute(0, 2, 3, 1).contiguous()
        count = int(x.shape[0])
        dst = self._frames[offset : offset + count]
        if dst.shape != x.shape:
            raise RuntimeError("MiniMax-H3 uint8 sink: a chunk does not fit the clip")
        done = None
        if x.device.type == "cuda":
            if self._side is None:
                self._side = torch.cuda.Stream(device = x.device)
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(x.device))
            with torch.cuda.stream(self._side):
                self._side.wait_event(ready)
                dst.copy_(x, non_blocking = self._frames_pinned)
                done = torch.cuda.Event()
                done.record(self._side)
            x.record_stream(self._side)
        else:
            dst.copy_(x)
        if not self.valid or self._failed:
            if self._failed:
                self.invalidate("encoder failed")
            return
        # a view of the final frames: never spooled, never compared
        item = _Chunk(dst, done, count, spool = False)
        self.chunks.append(item)
        if not self._start_encoder():
            return
        self._queue.put(item)

    def finish(self) -> None:
        if self._side is not None:
            # every copy has landed before the pipeline (or the fallback export) reads the clip
            self._side.synchronize()
        self._sunk, self._frames = self._frames, None
        self.sink_passes += 1
        if self.logger is not None:
            self.logger.info(
                "video.h3_u8_sink: %d frames decoded straight into a host uint8 clip",
                len(self._sunk),
            )

    def close(self) -> None:
        super().close()
        # the caller holds the clip it was handed; the session lets go of it
        self._frames = self._sunk = None

    def _is_sunk(self, video_frames: Any) -> bool:
        sunk = self._sunk
        torch = self._torch
        return (
            sunk is not None
            and isinstance(video_frames, torch.Tensor)
            and video_frames.dtype == torch.uint8
            and tuple(video_frames.shape) == tuple(sunk.shape)
            and video_frames.data_ptr() == sunk.data_ptr()
        )

    def _pixel_tensors(self, device: Any) -> tuple:
        """Built once: a pageable ``torch.tensor(..., device=)`` per clip would block the host on the GPU."""
        torch = self._torch
        held = getattr(self, "_pixel_on", None)
        if held is None or held[0] != device:
            pair = []
            for values in self._pixel:
                host = torch.tensor(values, dtype = torch.float32)
                if device.type == "cuda" and host_pinning_allowed(device):
                    try:
                        host = host.pin_memory()
                    except Exception:  # noqa: BLE001 - pin refused: the pageable constants are the same values
                        pass
                pair.append(host.to(device, non_blocking = True).view(1, -1, 1, 1, 1))
            held = (device, tuple(pair))
            self._pixel_on = held
        return held[1]

    def _on_clip(self, clip: Any) -> None:
        if not self.valid or not self._decoding or self._sinking:
            return
        torch = self._torch
        try:
            if self._failed:
                self.invalidate("encoder failed")
                return
            if not torch.is_tensor(clip) or clip.ndim != 5 or clip.shape[0] != 1:
                self.invalidate("unexpected decoder output")
                return
            vae = self.vae
            chunk_frames = int(vae.tokens_chunk_size) * int(vae.temporal_compression_ratio)
            splits = int(int(vae.config.token_drop) > 0) + 1
            pre = int(vae.frame_pre_padding)
            mean, std = self._pixel_tensors(clip.device)
            self._clips += 1
            for j in range(splits):
                chunk = clip[:, :, j * chunk_frames : (j + 1) * chunk_frames][:, :, pre:]
                if j:
                    self._overlap = chunk
                    continue
                if self._overlap is not None:
                    chunk = vae._blend(self._overlap, chunk, vae.frame_overlap, dim = -3)
                    self._overlap = None
                # MiniMaxH3VideoDecodeStep's denormalise, then the uint8 export's postprocess
                x = (chunk.float() * std + mean).clamp(0, 1)
                self._push_uint8(self.processor.postprocess(x[0].permute(1, 0, 2, 3), "pt"))
        except Exception as exc:  # noqa: BLE001 - streaming is an optimisation; the normal encode still runs
            self.invalidate(f"chunk failed: {type(exc).__name__}")

    @contextlib.contextmanager
    def hooks(self) -> Iterator[None]:
        """Arm the clip hook for the outermost ``vae.decode``; a second ``_decode`` in that window disarms it."""
        vae = self.vae
        restore: list = []
        state = {"inner": 0}
        sink = self._sink and _h3_sink_ready(vae, self.processor)

        def _wrap(
            name: str,
            make: Any,
            owner: Any = vae,
        ) -> None:
            original = getattr(owner, name, None)
            if not callable(original):
                raise AttributeError(name)
            had_own = name in getattr(owner, "__dict__", {})
            setattr(owner, name, make(original))
            restore.append((owner, name, original, had_own))

        def _decode_wrapper(original: Any) -> Any:
            def decode(*args: Any, **kwargs: Any) -> Any:
                if self._decoding:
                    return original(*args, **kwargs)
                if self._decoded:
                    self.invalidate("second decode")
                self._decoding = True
                try:
                    return original(*args, **kwargs)
                finally:
                    self._decoding = False
                    self._decoded = True

            return _expose_inner(decode, original)

        def _inner_wrapper(original: Any) -> Any:
            def _decode(*args: Any, **kwargs: Any) -> Any:
                if self._decoding:
                    state["inner"] += 1
                    if state["inner"] > 1:
                        # an OOM retry or a sliced batch: the clips so far belong to another pass
                        self.invalidate("decoder restarted")
                    z = args[0] if len(args) == 1 and not kwargs else None
                    if sink and getattr(z, "ndim", 0) == 5 and z.shape[0] == 1:
                        from .video_minimax_h3_vae import h3_sink_decode
                        self._sinking = True
                        try:
                            return h3_sink_decode(vae, z, self)
                        finally:
                            self._sinking = False
                return original(*args, **kwargs)

            return _decode

        def _postprocess_wrapper(original: Any) -> Any:
            def postprocess_video(
                video: Any,
                output_type: str = "np",
                **kwargs: Any,
            ) -> Any:
                frames = self._sunk
                torch = self._torch
                if (
                    frames is not None
                    and isinstance(video, torch.Tensor)
                    and video.ndim == 5
                    and video.shape[0] == 1
                    and video.shape[-1] == 0
                    and video.shape[2] == frames.shape[0]
                ):
                    # the sink's placeholder: its frames are already the export's uint8 frames
                    if output_type not in ("np", "pil") or kwargs:
                        raise RuntimeError(
                            f"MiniMax-H3 uint8 sink: the clip was asked for as {output_type!r}"
                        )
                    return frames.unsqueeze(0)
                return original(video, output_type, **kwargs)

            return postprocess_video

        # one eager island under a compiled decode, as the Wan hook is
        on_clip = self._torch.compiler.disable(self._on_clip)

        def _clip_wrapper(original: Any) -> Any:
            def _decode_clip(*args: Any, **kwargs: Any) -> Any:
                out = original(*args, **kwargs)
                on_clip(out)
                return out

            return _decode_clip

        try:
            _wrap("decode", _decode_wrapper)
            _wrap("_decode", _inner_wrapper)
            _wrap("_decode_clip", _clip_wrapper)
            if sink:
                # outermost over uint8_video_frames: only the sink's placeholder takes this path
                _wrap("postprocess_video", _postprocess_wrapper, self.processor)
        except Exception:  # noqa: BLE001 - a VAE without the clip loop just encodes afterwards
            sink = False
            self.invalidate("hooks refused")
        try:
            yield
        except BaseException:
            self.close()
            raise
        finally:
            for owner, name, original, had_own in reversed(restore):
                _restore(owner, name, original, had_own)


def _restore(owner: Any, name: str, original: Any, had_own: bool) -> None:
    try:
        if had_own:
            setattr(owner, name, original)
        else:
            delattr(owner, name)
    except Exception:  # noqa: BLE001 - cleanup is best-effort
        pass


def _h3_sink_ready(vae: Any, processor: Any) -> bool:
    """The stock 0.42.1 decode loop, a processor to wrap, and the NaN / inf refusal on (the sink checks per chunk)."""
    try:
        from .video_frames import nonfinite_check_enabled
        from .video_minimax_h3_vae import h3_sink_decode_ok, h3_vae_u8_sink_enabled
        return (
            h3_vae_u8_sink_enabled()
            and nonfinite_check_enabled()
            and callable(getattr(processor, "postprocess_video", None))
            and h3_sink_decode_ok(vae)
        )
    except Exception:  # noqa: BLE001 - the passive hook still streams
        return False


def _mp4_frame_count(data: bytes, size: Any) -> Optional[int]:
    """Video packets in ``data`` when its video stream is ``size`` (H, W); None when it does not demux."""
    if not data:
        return None
    try:
        import io

        import av
        with av.open(io.BytesIO(data), mode = "r", format = "mp4") as container:
            stream = container.streams.video[0]
            if (stream.codec_context.height, stream.codec_context.width) != tuple(
                int(x) for x in size
            ):
                return None
            return sum(1 for packet in container.demux(stream) if packet.size)
    except Exception:  # noqa: BLE001 - an unreadable file is never used
        return None


_offered = threading.local()


@contextlib.contextmanager
def offer_stream(session: Optional[StreamEncode]) -> Iterator[None]:
    """Make ``session`` the mp4 source for ``VideoBackend._encode_mp4`` calls on this thread.

    The export stays the single entry point, so whatever wraps ``_encode_mp4`` still sees every clip."""
    previous = getattr(_offered, "session", None)
    _offered.session = session
    try:
        yield
    finally:
        _offered.session = previous


def claim_stream(
    video_frames: Any,
    fps: int,
    audio: Any = None,
    audio_sample_rate: Optional[int] = None,
) -> Optional[bytes]:
    """The offered session's mp4 for exactly these frames (and soundtrack), once; None (encode normally) otherwise."""
    session = getattr(_offered, "session", None)
    if session is None:
        return None
    _offered.session = None
    if audio is None:
        return session.take(video_frames, fps)
    return session.take(video_frames, fps, audio, audio_sample_rate)


def _decodes_on_cuda(pipe: Any, decoder: Any, torch: Any) -> bool:
    """True if resident on CUDA, or offloaded to host while the pipeline executes on CUDA."""
    if next(decoder.parameters()).device.type == "cuda":
        return True
    try:
        device = torch.device(getattr(pipe, "_execution_device", None) or "cpu")
    except Exception:  # noqa: BLE001 - no execution device: a CPU render
        return False
    return device.type == "cuda"


def open_stream_encode(
    pipe: Any,
    fps: int,
    *,
    engage: bool,
    logger: Any = None,
) -> Optional[StreamEncode]:
    """A session for an ``AutoencoderKLWan`` decoding on CUDA with libx264 frame threads, or None."""
    if not engage or not stream_encode_enabled():
        return None
    from .video_encode import frame_threads_enabled
    from .video_nvenc import nvenc_requested

    if not frame_threads_enabled() or nvenc_requested():
        return None
    vae = getattr(pipe, "vae", None)
    processor = getattr(pipe, "video_processor", None)
    if type(vae).__name__ != "AutoencoderKLWan" or not callable(
        getattr(processor, "postprocess", None)
    ):
        return None
    decoder = getattr(vae, "decoder", None)
    if not callable(getattr(decoder, "register_forward_hook", None)):
        return None
    try:
        import av  # noqa: F401
        import torch

        if not torch.cuda.is_available():
            return None
        if not _decodes_on_cuda(pipe, decoder, torch):
            return None
        return StreamEncode(vae, processor, fps, logger)
    except Exception:  # noqa: BLE001 - no PyAV, no CUDA or no parameters: encode afterwards
        return None


_H3_CLIP_ATTRS = (
    "tokens_chunk_size",
    "temporal_compression_ratio",
    "frame_pre_padding",
    "frame_overlap",
    "_blend",
    "_decode",
    "_decode_clip",
)


def open_h3_stream_encode(
    pipe: Any,
    fps: int,
    *,
    engage: bool,
    logger: Any = None,
    sink: bool = True,
) -> Optional[StreamEncode]:
    """A session for a resident CUDA ``AutoencoderKLMiniMaxH3`` whose soundtrack is muxed at the end, or None; the
    session is the decode's uint8 sink unless UNSLOTH_H3_VAE_U8_SINK=0."""
    if not engage or not stream_encode_enabled():
        return None
    from .video_encode import frame_threads_enabled
    from .video_nvenc import nvenc_requested

    if not frame_threads_enabled() or nvenc_requested():
        return None
    vae = getattr(pipe, "vae", None)
    processor = getattr(pipe, "video_processor", None)
    if type(vae).__name__ != "AutoencoderKLMiniMaxH3" or not callable(
        getattr(processor, "postprocess", None)
    ):
        return None
    if not all(hasattr(vae, name) for name in _H3_CLIP_ATTRS):
        return None
    try:
        import av  # noqa: F401
        import torch
        from diffusers.utils.export_utils import _prepare_audio_stream, _write_audio  # noqa: F401

        if getattr(vae, "use_slicing", False) or not torch.cuda.is_available():
            return None
        # a VAE parked on the host between renders (pinned swap) still decodes on the execution device
        device = next(vae.decoder.parameters()).device
        if device.type != "cuda":
            device = torch.device(getattr(pipe, "_execution_device", None) or "cpu")
        if device.type != "cuda":
            return None
        rate = getattr(pipe, "audio_sampling_rate", None)
        return H3StreamEncode(
            vae,
            processor,
            fps,
            logger,
            audio_sample_rate = int(rate) if rate else None,
            pixel_mean = pipe.pixel_mean,
            pixel_std = pipe.pixel_std,
            sink = sink,
        )
    except Exception:  # noqa: BLE001 - no PyAV, no CUDA or no parameters: encode afterwards
        return None


def h3_stream_switches_on() -> bool:
    """No environment switch keeps the host uint8 decode off. Torch-free: the model list polls it."""
    from .video_encode import frame_threads_enabled
    from .video_frames import nonfinite_check_enabled
    from .video_minimax_h3_vae import h3_vae_u8_sink_enabled
    from .video_nvenc import nvenc_requested

    return (
        stream_encode_enabled()
        and frame_threads_enabled()
        and nonfinite_check_enabled()
        and h3_vae_u8_sink_enabled()
        and not nvenc_requested()
    )


def h3_decode_streams_to_host(pipe: Any, fps: int) -> bool:
    """Whether a render of ``pipe`` decodes into a host uint8 clip, asked of the session the render itself opens."""
    session = open_h3_stream_encode(pipe, fps, engage = True)
    if session is None:
        return False
    try:
        return bool(session._sink) and _h3_sink_ready(session.vae, session.processor)
    finally:
        session.close()
