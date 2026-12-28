# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import functools
import math
import os
import sys
import threading
from typing import Any, Optional

from loggers import get_logger
from utils.audio_resampler import AudioResampler
from utils.code_integrity import smart_app_control_is_on
from utils.media_tracks import UNREADABLE_SOUND, readable, sound_track

logger = get_logger(__name__)

_installed = False
_ORIGINAL_ENCODE = None
_install_lock = threading.Lock()


def _token_for_url(path: str, token_per_repo_id: Optional[dict]) -> Any:
    """Never send one repo's token to another repo."""
    if not token_per_repo_id:
        return None
    from datasets import config
    from datasets.utils.py_utils import string_to_dict

    source_url = path.split("::")[-1]
    pattern = (
        config.HUB_DATASETS_URL
        if source_url.startswith(config.HF_ENDPOINT)
        else config.HUB_DATASETS_HFFS_URL
    )
    try:
        fields = string_to_dict(source_url, pattern)
    except ValueError:
        fields = None
    if fields is None:
        values = list(token_per_repo_id.values())
        return values[0] if len(values) == 1 else None
    return token_per_repo_id.get(fields["repo_id"])


def _av_open(av, source):
    """PyAV 19 removed av.open's metadata_errors."""
    # A concat or HLS playlist opens what it names, so protocols are restricted.
    from utils.media_playlist import refuse_playlist

    # `file` stays allowed for a path, so refuse playlists naming local files.
    refuse_playlist(source)
    local = isinstance(source, (str, os.PathLike))
    options = {"protocol_whitelist": "file" if local else "none"}
    try:
        return av.open(source, mode = "r", metadata_errors = "ignore", container_options = options)
    except TypeError as exc:
        if "metadata_errors" not in str(exc):
            raise
        # format=None is the default; it lets lint tell this from Path.open.
        return av.open(source, mode = "r", format = None, container_options = options)


def _decode_with_av(source: Any, stream_index: Optional[int] = None) -> "tuple[Any, int]":
    import av
    import numpy as np

    chunks = []
    rate = 0
    resampler = None
    with _av_open(av, source) as container:
        if not container.streams.audio:
            raise ValueError("audio container has no audio stream")
        # stream_index is absolute in the container, as in torchcodec.
        try:
            if stream_index is None:
                stream = sound_track(container)
            else:
                stream = container.streams[stream_index]
        except IndexError:
            raise ValueError(
                f"stream {stream_index} is not in the container, which has {len(container.streams)} streams"
            ) from None
        if stream.type != "audio":
            raise ValueError(f"stream {stream_index} is not an audio stream")
        if not readable(stream):
            raise ValueError(UNREADABLE_SOUND)
        for frame in container.decode(stream):
            if resampler is None:
                rate = int(frame.sample_rate or 0)
                if rate <= 0:
                    raise ValueError("decoded audio has an invalid sample rate")
                resampler = AudioResampler(av, format = "flt", layout = "mono", rate = rate)
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        if resampler is not None:
            for out in resampler.resample(None):
                chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        raise ValueError("audio container decoded to no samples")
    return np.concatenate(chunks).astype(np.float32, copy = False), rate


def _read_mono(source: Any, stream_index: Optional[int] = None) -> "tuple[Any, int]":
    import numpy as np
    import soundfile as sf

    if stream_index not in (None, 0):
        return _decode_with_av(source, stream_index)
    try:
        array, rate = sf.read(source, dtype = "float32", always_2d = False)
    except Exception as sf_error:  # noqa: BLE001  libsndfile raises its own hierarchy
        try:
            import av  # noqa: F401
        except ImportError:
            raise sf_error
        if hasattr(source, "seek"):
            source.seek(0)
        try:
            return _decode_with_av(source, stream_index)
        except Exception as av_error:  # noqa: BLE001
            if str(av_error) == UNREADABLE_SOUND:
                name = f"{os.path.basename(source)}: " if isinstance(source, str) else ""
                raise ValueError(name + UNREADABLE_SOUND) from av_error
            raise RuntimeError(
                f"audio could not be decoded by soundfile ({sf_error}) or PyAV ({av_error})"
            ) from av_error
    if array.ndim > 1:
        array = np.mean(array, axis = -1)
    return array, rate


@functools.lru_cache(maxsize = 8)
def _resample_filter(rate, target):
    """torchaudio's sinc_interp_kaiser filter, BSD-2-Clause, https://github.com/pytorch/audio"""
    import torch

    reach, cutoff = 128, min(rate, target) * 0.97
    width = math.ceil(reach * rate / cutoff)
    if target * (2 * width + rate) > 20_000_000:  # 44099 Hz would need gigabytes
        return None, 0
    at = torch.arange(-width, width + rate, dtype = torch.float64)[None] / rate
    at = at - torch.arange(target, dtype = torch.float64)[:, None] / target
    at = (at * cutoff).clamp(-reach, reach)
    beta = torch.tensor(14.769656459379492, dtype = torch.float64)
    window = torch.i0(beta * torch.sqrt(1 - (at / reach) ** 2)) / torch.i0(beta)
    return (torch.sinc(at) * window * (cutoff / rate)).float()[:, None], width


def _resample(array, rate: int, target: int):
    """Keep identical to unsloth/import_fixes.py; a test compares them."""
    import numpy as np

    if not np.isfinite(array).all():
        raise ValueError("the audio has samples that are not finite numbers")
    if not len(array):
        return array
    length = int(np.ceil(len(array) * (float(target) / rate)))
    out = None
    if not smart_app_control_is_on():
        try:
            import soxr
            out = soxr.resample(array, rate, target, quality = "soxr_hq")
        except Exception:  # noqa: BLE001  a soxr built for another NumPy fails at import
            pass
    # Only on Windows: elsewhere torch can hang in a forked `map(num_proc = ...)` worker.
    if out is None and sys.platform == "win32":
        try:
            import torch

            shared = math.gcd(rate, target)
            step = rate // shared
            taps, width = _resample_filter(step, target // shared)
            if taps is not None:
                wave = torch.from_numpy(np.array(array, dtype = np.float32))[None, None]
                wave = torch.nn.functional.pad(wave, (width, width + step))
                out = torch.nn.functional.conv1d(wave, taps, stride = step)[0].T.reshape(-1).numpy()
        except (ImportError, OSError):
            pass
    if out is None:
        import av

        frame = av.AudioFrame.from_ndarray(
            np.ascontiguousarray(array, dtype = np.float32)[np.newaxis, :],
            format = "flt",
            layout = "mono",
        )
        frame.sample_rate = rate
        resampler = AudioResampler(av, format = "flt", layout = "mono", rate = target)
        chunks = [chunk.to_ndarray().reshape(-1) for chunk in resampler.resample(frame)]
        chunks += [chunk.to_ndarray().reshape(-1) for chunk in resampler.resample(None)]
        out = np.concatenate(chunks) if chunks else array[:0]
    out = np.pad(out[:length], (0, max(0, length - len(out))))
    return np.asarray(out, dtype = array.dtype)


def _decode_with_soundfile(
    self,
    value: dict,
    token_per_repo_id: Optional[dict] = None,
) -> dict:
    import io

    from datasets.download.download_config import DownloadConfig
    from datasets.utils.file_utils import is_local_path, xopen

    if not self.decode:
        raise RuntimeError(
            "Decoding is disabled for this feature. Please use Audio(decode=True) instead."
        )
    path, raw = value["path"], value["bytes"]
    if path is None and raw is None:
        raise ValueError(
            f"An audio sample should have one of 'path' or 'bytes' but both are None in {value}."
        )

    if raw is not None:
        source: Any = io.BytesIO(raw)
    elif is_local_path(path):
        source = path
    else:
        source = xopen(
            path,
            "rb",
            download_config = DownloadConfig(token = _token_for_url(path, token_per_repo_id)),
        )

    array, sampling_rate = _read_mono(source, getattr(self, "stream_index", None))
    target = self.sampling_rate
    if target and sampling_rate != target:
        array = _resample(array, sampling_rate, target)
        sampling_rate = target
    return {"path": path, "array": array, "sampling_rate": sampling_rate}


def _encode_with_soundfile(self, value) -> dict:
    import io
    from pathlib import Path

    import soundfile as sf

    if isinstance(value, str):
        return {"bytes": None, "path": value}
    if isinstance(value, Path):
        return {"bytes": None, "path": str(value.absolute())}
    if isinstance(value, (bytes, bytearray)):
        return {"bytes": bytes(value), "path": None}
    if isinstance(value, dict) and value.get("array") is not None:
        import numpy as np

        array = np.asarray(value["array"])
        if array.dtype == object:
            array = np.asarray(array.tolist(), dtype = "float32")
        if array.ndim == 2 and array.shape[0] < array.shape[1]:
            array = (
                array.T
            )  # torchcodec gives (channels, samples); libsndfile writes (frames, channels).
        buf = io.BytesIO()
        sf.write(buf, array, value["sampling_rate"], format = "WAV")
        return {"bytes": buf.getvalue(), "path": value.get("path")}
    if isinstance(value, dict) and ("bytes" in value or "path" in value):
        return {"bytes": value.get("bytes"), "path": value.get("path")}
    return _ORIGINAL_ENCODE(self, value)


def _torchcodec_would_only_be_refused() -> bool:
    """Keep identical to unsloth/import_fixes.py."""
    if sys.platform != "win32" or "torchcodec" in sys.modules:
        return False
    return smart_app_control_is_on() and not _ffmpeg_on_path()


def _ffmpeg_on_path() -> bool:
    import ctypes.util
    import glob

    dirs = [d for d in os.environ.get("PATH", "").split(os.pathsep) if d]
    return all(
        ctypes.util.find_library(name)
        or any(glob.glob(os.path.join(d, name + "-*.dll")) for d in dirs)
        for name in (
            "avutil",
            "avcodec",
            "avformat",
            "avdevice",
            "avfilter",
            "swscale",
            "swresample",
        )
    )


def ensure_audio_decoding() -> bool:
    global _installed
    try:
        from datasets import config
        from datasets.features.audio import Audio
    except ImportError:
        return False
    if not hasattr(config, "TORCHCODEC_AVAILABLE"):
        return True
    if config.TORCHCODEC_AVAILABLE and not _installed:
        try:
            if _torchcodec_would_only_be_refused():
                raise RuntimeError("it needs the FFmpeg libraries")
            # find_spec passes even if native libraries cannot load, so import it.
            from datasets.features._torchcodec import AudioDecoder  # noqa: F401

            # 0.16 and later import without FFmpeg and raise only on the first decode.
            core = sys.modules.get("torchcodec._internally_replaced_utils")
            getattr(core, "load_core_libraries", lambda: None)()
        except Exception as exc:  # noqa: BLE001  a damaged wheel can raise anything at import; every shape means unusable
            logger.info("torchcodec is installed but unusable (%s)", exc)
            config.TORCHCODEC_AVAILABLE = False
    if config.TORCHCODEC_AVAILABLE:
        return True
    if _installed:
        return True
    try:
        import numpy as np
        import soundfile  # noqa: F401
        _resample(np.zeros(16, dtype = np.float32), 8000, 16000)
    except (ImportError, OSError) as exc:
        logger.warning("No usable audio decoder: torchcodec is broken and %s", exc)
        return False
    global _ORIGINAL_ENCODE
    with _install_lock:
        if _installed:
            return True
        _ORIGINAL_ENCODE = Audio.encode_example
        # Behind the same account check as the decoder it replaces.
        from utils.security.dataset_media import guard_decoder

        Audio.decode_example = guard_decoder(_decode_with_soundfile)
        Audio.encode_example = _encode_with_soundfile
        _installed = True
    logger.info("torchcodec is unusable; decoding dataset audio with soundfile and PyAV")
    return True
