# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Decode `datasets` Audio columns with soundfile, then PyAV, when torchcodec cannot load. `datasets` 4.x decodes audio only through torchcodec, which needs an FFmpeg full-shared install to dlopen its native libraries; Windows has none by default, so `disable_torchcodec_if_broken` clears `datasets.config.TORCHCODEC_AVAILABLE` and every audio column raises, blocking the dataset format check and all six audio trainer paths on an otherwise working host. A soundfile decoder restores the pre-4.0 output contract, `{"path", "array", "sampling_rate"}`, which is what those callers already read."""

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

logger = get_logger(__name__)

_installed = False
_ORIGINAL_ENCODE = None
# The read-and-patch below must happen once.
_install_lock = threading.Lock()


def _token_for_url(path: str, token_per_repo_id: Optional[dict]) -> Any:
    """Pick the credential belonging to the repository this URL points at. A mapping holds one entry per source repo, and `concatenate_datasets` or `interleave_datasets` over streaming splits puts several in it at once, so taking an arbitrary value would send one repo's token to another repo's host. Resolved the way `datasets.Audio.decode_example` does it, from the repo id embedded in the URL."""
    if not token_per_repo_id:
        return None
    from datasets import config
    from datasets.utils.py_utils import string_to_dict

    # A chained URL ("zip://inner::https://outer") names its host in the last segment.
    source_url = path.split("::")[-1]
    pattern = (
        config.HUB_DATASETS_URL
        if source_url.startswith(config.HF_ENDPOINT)
        else config.HUB_DATASETS_HFFS_URL
    )
    try:
        fields = string_to_dict(source_url, pattern)
    except ValueError:
        # Older `datasets` raise here instead of returning None.
        fields = None
    if fields is None:
        # Not a Hub URL, so no repo id to key on. One entry is unambiguous and is the shape every caller in this codebase passes; more than one is not guessable.
        values = list(token_per_repo_id.values())
        return values[0] if len(values) == 1 else None
    return token_per_repo_id.get(fields["repo_id"])


def _av_open(av, source):
    """Open ``source`` for reading with undecodable metadata ignored. PyAV 19 removed ``metadata_errors`` from ``av.open``, so passing it there raises TypeError before anything is read; retry without it."""
    # A probed concat or HLS playlist opens what it names: a path may read files only, a buffer nothing.
    from utils.media_playlist import refuse_playlist

    # `file` stays allowed for a path, so a playlist that names local files is refused here.
    refuse_playlist(source)
    local = isinstance(source, (str, os.PathLike))
    options = {"protocol_whitelist": "file" if local else "none"}
    try:
        return av.open(source, mode = "r", metadata_errors = "ignore", container_options = options)
    except TypeError as exc:
        if "metadata_errors" not in str(exc):
            raise
        # format = None is PyAV's default; spelled out so the lint can tell it from Path.open.
        return av.open(source, mode = "r", format = None, container_options = options)


def _decode_with_av(source: Any, stream_index: Optional[int] = None) -> "tuple[Any, int]":
    """Mono float32 at the native rate through PyAV's bundled FFmpeg: every container torchcodec would have read (m4a, aac, webm, wma, amr) without a system FFmpeg. Same shape as routes/inference.py's upload decoder, minus its upload ceilings: a dataset row is not an upload."""
    import av
    import numpy as np

    chunks = []
    rate = 0
    resampler = None
    with _av_open(av, source) as container:
        if not container.streams.audio:
            raise ValueError("audio container has no audio stream")
        # datasets.Audio(stream_index=...) is the container's absolute stream index, as torchcodec reads it; None is the best audio stream.
        try:
            if stream_index is None:
                # av_find_best_stream, which torchcodec uses: the default-disposition track wins over the first. PyAV < 13 has no wrapper, so take the first audio track there.
                best = getattr(container.streams, "best", None)
                stream = best("audio") if best is not None else container.streams.audio[0]
            else:
                stream = container.streams[stream_index]
        except IndexError:
            raise ValueError(
                f"stream {stream_index} is not in the container, which has {len(container.streams)} streams"
            ) from None
        if stream.type != "audio":
            raise ValueError(f"stream {stream_index} is not an audio stream")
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
    """soundfile first (wav, flac, mp3, ogg), PyAV for the rest. `source` is a path, a bytes buffer or an open file."""
    import numpy as np
    import soundfile as sf

    if stream_index not in (None, 0):
        # libsndfile only knows single-stream files, so an explicit other stream is PyAV's alone.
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
            raise RuntimeError(
                f"audio could not be decoded by soundfile ({sf_error}) or PyAV ({av_error})"
            ) from av_error
    if array.ndim > 1:
        # soundfile returns (frames, channels); torchcodec returns (channels, frames).
        array = np.mean(array, axis = -1)
    return array, rate


@functools.lru_cache(maxsize = 8)
def _resample_filter(rate, target):
    """torchaudio's sinc_interp_kaiser filter (BSD-2-Clause, https://github.com/pytorch/audio) with the settings nearest to soxr's of those tried. Windows on ARM has no torchaudio."""
    import torch

    reach, cutoff = 128, min(rate, target) * 0.97
    width = math.ceil(reach * rate / cutoff)
    if target * (2 * width + rate) > 20_000_000:  # rates like 44099 Hz: a filter of gigabytes
        return None, 0
    at = torch.arange(-width, width + rate, dtype = torch.float64)[None] / rate
    at = at - torch.arange(target, dtype = torch.float64)[:, None] / target
    at = (at * cutoff).clamp(-reach, reach)
    beta = torch.tensor(14.769656459379492, dtype = torch.float64)
    window = torch.i0(beta * torch.sqrt(1 - (at / reach) ** 2)) / torch.i0(beta)
    return (torch.sinc(at) * window * (cutoff / rate)).float()[:, None], width


def _resample(array, rate: int, target: int):
    """soxr, called as librosa.resample calls it, so with the same numbers. Without it, or where Smart App Control could refuse its library, a filter in plain torch (Windows), then PyAV. None needs Numba, SciPy or scikit-learn. Kept identical to unsloth/import_fixes.py; a test holds the two together."""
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
        except Exception:  # noqa: BLE001  one built for another NumPy raises ValueError or AttributeError at import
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
        out = np.concatenate(chunks) if chunks else array[:0]  # a few samples only: none comes out
    out = np.pad(out[:length], (0, max(0, length - len(out))))
    return np.asarray(out, dtype = array.dtype)


def _decode_with_soundfile(
    self,
    value: dict,
    token_per_repo_id: Optional[dict] = None,
) -> dict:
    """Stand-in for `datasets.Audio.decode_example` that never needs a system FFmpeg."""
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
    """Stand-in for `datasets.Audio.encode_example` that never needs FFmpeg. The audio VLM path maps without `remove_columns`, so reading `["array"]` writes the decoded value back and `cast_storage` re-encodes it through torchcodec's encoder, failing a run the decoder above had just unblocked. The plain path/bytes forms need no encoder at all, but `datasets` imports `torchcodec.encoders` at the top of `encode_example` before it looks at the value, so casting a column of file paths raises on a broken host too; those are handled here rather than delegated. Only an `AudioDecoder` value falls through, which genuinely needs torchcodec and cannot arrive while this shim is installed."""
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
            array = np.asarray(
                array.tolist(), dtype = "float32"
            )  # a nested list back from Arrow arrives as an object array
        if array.ndim == 2 and array.shape[0] < array.shape[1]:
            array = (
                array.T
            )  # torchcodec hands out (channels, samples); libsndfile writes (frames, channels)
        buf = io.BytesIO()
        sf.write(buf, array, value["sampling_rate"], format = "WAV")
        return {"bytes": buf.getvalue(), "path": value.get("path")}
    if isinstance(value, dict) and ("bytes" in value or "path" in value):
        return {"bytes": value.get("bytes"), "path": value.get("path")}
    return _ORIGINAL_ENCODE(self, value)


def _torchcodec_would_only_be_refused() -> bool:
    """Smart App Control on and no FFmpeg: torchcodec cannot load, and each library it tries can show the user a
    Windows notification. Keep identical to unsloth/import_fixes.py, which this process never imports."""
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
    """Install the soundfile decoder when torchcodec is unusable. Idempotent. False means neither backend is importable, and the caller should report that rather than let a decode raise deep inside `datasets`."""
    global _installed
    try:
        from datasets import config
        from datasets.features.audio import Audio
    except ImportError:
        return False
    # `datasets` < 4 (pyproject still allows >=3.4.1) decodes through soundfile itself and defines no TORCHCODEC_AVAILABLE, so the read below raised AttributeError at the unguarded call site. Nothing to install there, so say so.
    if not hasattr(config, "TORCHCODEC_AVAILABLE"):
        return True
    if config.TORCHCODEC_AVAILABLE and not _installed:
        try:
            if _torchcodec_would_only_be_refused():
                raise RuntimeError("it needs the FFmpeg libraries")
            # config only ran find_spec, and an installed torchcodec whose native libraries cannot dlopen still passes that. The API process never imports unsloth, so disable_torchcodec_if_broken has not corrected the flag here.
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
        # A resampler too: every trainer path casts to a target rate, so a decoder that cannot resample would raise from inside `datasets` exactly where this returns False.
        import numpy as np
        import soundfile  # noqa: F401
        _resample(np.zeros(16, dtype = np.float32), 8000, 16000)
    except (ImportError, OSError) as exc:
        logger.warning("No usable audio decoder: torchcodec is broken and %s", exc)
        return False
    global _ORIGINAL_ENCODE
    with _install_lock:
        # Re-check under the lock: the loser of the race must not re-capture.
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
