# Unsloth - 2x faster, 60% less VRAM LLM training and finetuning
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Lesser General Public License for more details.
"""`datasets` Audio columns keep decoding after a broken torchcodec is disabled (#8642):
soundfile for what libsndfile reads, PyAV's bundled FFmpeg for the rest, no system FFmpeg.
GPU-free; the decoder is installed straight from import_fixes."""

from __future__ import annotations

import ast
import io
import re
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
sf = pytest.importorskip("soundfile")
datasets = pytest.importorskip("datasets")
pytest.importorskip(
    "torch"
)  # importing unsloth needs torch; Studio's no-torch venvs skip this file

from unsloth import import_fixes  # noqa: E402

_REPO = Path(__file__).resolve().parents[1]


def _wav_bytes(samples = 1600, rate = 16000):
    buf = io.BytesIO()
    sf.write(buf, np.linspace(-0.5, 0.5, samples, dtype = "float32"), rate, format = "WAV")
    return buf.getvalue()


def _m4a_bytes(seconds = 1.0, rate = 22050):
    av = pytest.importorskip("av")
    t = np.arange(int(seconds * rate)) / rate
    tone = (0.5 * np.sin(2 * np.pi * 440 * t)).astype("float32")
    buf = io.BytesIO()
    try:
        with av.open(buf, "w", format = "mp4") as container:
            stream = container.add_stream("aac", rate = rate)
            stream.layout = "mono"
            frame = av.AudioFrame.from_ndarray(tone[np.newaxis, :], format = "flt", layout = "mono")
            frame.sample_rate = rate
            for packet in stream.encode(frame):
                container.mux(packet)
            for packet in stream.encode(None):
                container.mux(packet)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"this PyAV cannot encode AAC: {exc}")
    return buf.getvalue()


@pytest.fixture
def broken_torchcodec(monkeypatch):
    """What disable_torchcodec_if_broken leaves behind, with the class restored afterwards."""
    from datasets import config
    from datasets.features.audio import Audio

    if not hasattr(config, "TORCHCODEC_AVAILABLE"):
        pytest.skip("datasets < 4 decodes through soundfile itself")
    monkeypatch.setattr(config, "TORCHCODEC_AVAILABLE", False)
    monkeypatch.setattr(Audio, "decode_example", Audio.decode_example)
    monkeypatch.setattr(Audio, "encode_example", Audio.encode_example)
    monkeypatch.setattr(Audio, "_unsloth_audio_fallback", False, raising = False)


def test_a_wav_row_decodes_and_resamples(broken_torchcodec):
    from datasets import Audio, Dataset

    assert import_fixes.patch_datasets_audio_decoding_without_torchcodec() is True
    ds = Dataset.from_dict({"audio": [{"path": "a.wav", "bytes": _wav_bytes()}]})
    ds = ds.cast_column("audio", Audio(sampling_rate = 24000))
    decoded = ds[0]["audio"]
    assert decoded["sampling_rate"] == 24000
    assert len(decoded["array"]) == pytest.approx(2400, abs = 4)
    assert decoded["path"] == "a.wav"


def test_an_m4a_row_decodes_through_pyav(broken_torchcodec):
    from datasets import Audio, Dataset

    raw = _m4a_bytes()
    with pytest.raises(Exception):
        sf.read(io.BytesIO(raw))  # libsndfile cannot, so this row needs the PyAV leg
    import_fixes.patch_datasets_audio_decoding_without_torchcodec()
    ds = Dataset.from_dict({"audio": [{"path": "tone.m4a", "bytes": raw}]})
    ds = ds.cast_column("audio", Audio(sampling_rate = 16000))
    decoded = ds[0]["audio"]
    array = np.asarray(decoded["array"])
    assert decoded["sampling_rate"] == 16000 and array.ndim == 1
    assert 15000 <= len(array) <= 17500
    assert 0.4 <= float(np.abs(array).max()) <= 0.6


@pytest.mark.parametrize("without", [("soxr",), ("soxr", "torch")])
@pytest.mark.parametrize("rate, target", [(16000, 24000), (22050, 16000), (48000, 16000)])
def test_resampling_works_without_soxr(monkeypatch, without, rate, target):
    import sys

    soxr = pytest.importorskip("soxr")
    pytest.importorskip("av")
    monkeypatch.setattr(sys, "platform", "win32")
    for name in without:
        monkeypatch.setitem(sys.modules, name, None)
    array = (0.5 * np.sin(2 * np.pi * 440 * np.arange(rate) / rate)).astype(np.float32)
    out = import_fixes._audio_resample(array, rate, target)
    real = soxr.resample(array, rate, target, quality = "soxr_hq")
    assert len(out) == target and out.dtype == np.float32
    middle = slice(target // 10, -target // 10)
    assert np.abs(out[middle] - real[middle]).max() < 1e-3


@pytest.mark.parametrize("platform", ["linux", "darwin"])
@pytest.mark.parametrize("soxr", ["absent", "broken"])
def test_without_soxr_other_systems_resample_through_pyav(monkeypatch, tmp_path, platform, soxr):
    import sys

    pytest.importorskip("av")
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(import_fixes, "_audio_resample_filter", lambda *a: pytest.fail("torch"))
    monkeypatch.setitem(sys.modules, "soxr", None)
    if soxr == "broken":
        (tmp_path / "soxr.py").write_text("raise AttributeError('_ARRAY_API')\n", encoding = "utf-8")
        monkeypatch.delitem(sys.modules, "soxr")
        monkeypatch.syspath_prepend(str(tmp_path))
    out = import_fixes._audio_resample(np.zeros(1600, dtype = np.float32), 16000, 24000)
    assert len(out) == 2400


def test_smart_app_control_is_not_asked_about_soxr(monkeypatch):
    import sys

    pytest.importorskip("torch")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(import_fixes, "_smart_app_control_is_on", lambda: True)
    monkeypatch.delitem(sys.modules, "soxr", raising = False)
    import_fixes._audio_resample(np.zeros(1600, dtype = np.float32), 16000, 24000)
    assert "soxr" not in sys.modules


@pytest.mark.parametrize("rate", [8000, 16000, 22050, 44100, 48000])
@pytest.mark.parametrize("seconds", [0.01, 1.3, 30])
def test_resampling_gives_librosas_numbers(monkeypatch, rate, seconds):
    monkeypatch.setattr(import_fixes, "_smart_app_control_is_on", lambda: False)
    librosa = pytest.importorskip("librosa")
    array = np.random.default_rng(0).standard_normal(int(rate * seconds)).astype(np.float32) * 0.1
    for target in (16000, 22050, 24000):
        if target != rate:
            out = import_fixes._audio_resample(array, rate, target)
            real = librosa.resample(array, orig_sr = rate, target_sr = target)
            assert out.dtype == real.dtype
            np.testing.assert_array_equal(out, real)


@pytest.mark.parametrize("rate, target", [(44100, 16000), (17090, 16000), (16000, 24000)])
def test_the_filter_in_plain_torch_gives_torchaudios_numbers(monkeypatch, rate, target):
    import sys

    torch = pytest.importorskip("torch")
    functional = pytest.importorskip("torchaudio.functional")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "soxr", None)
    array = np.random.default_rng(0).standard_normal(rate // 2).astype(np.float32) * 0.1
    real = functional.resample(
        torch.from_numpy(array),
        rate,
        target,
        lowpass_filter_width = 128,
        rolloff = 0.97,
        resampling_method = "sinc_interp_kaiser",
    ).numpy()
    out = import_fixes._audio_resample(array, rate, target)
    assert len(out) == len(real) and np.abs(out - real).max() < 1e-4


@pytest.mark.parametrize("without", [(), ("soxr",), ("soxr", "torch")])
@pytest.mark.parametrize("samples", [0, 1, 16, 40])
def test_a_few_samples_resample_too(monkeypatch, without, samples):
    """Windows on ARM has neither soxr nor torchaudio, and PyAV gives nothing for a few samples."""
    import sys

    pytest.importorskip("av" if without else "soxr")
    monkeypatch.setattr(sys, "platform", "win32")
    for name in without:
        monkeypatch.setitem(sys.modules, name, None)
    out = import_fixes._audio_resample(np.zeros(samples, dtype = np.float32), 8000, 16000)
    assert len(out) == 2 * samples and out.dtype == np.float32


def test_an_odd_rate_builds_no_filter_of_gigabytes(monkeypatch):
    import sys

    pytest.importorskip("av")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "soxr", None)
    assert import_fixes._audio_resample_filter(44099, 16000) == (None, 0)
    out = import_fixes._audio_resample(np.zeros(44099, dtype = np.float32), 44099, 16000)
    assert len(out) == 16000


def test_resampling_refuses_audio_that_is_not_finite():
    with pytest.raises(ValueError, match = "finite"):
        import_fixes._audio_resample(np.array([0.0, np.nan], dtype = np.float32), 16000, 24000)


def test_a_working_torchcodec_is_left_alone(monkeypatch):
    monkeypatch.setattr(import_fixes, "_smart_app_control_is_on", lambda: False)
    from datasets import config
    from datasets.features.audio import Audio

    if not hasattr(config, "TORCHCODEC_AVAILABLE"):
        pytest.skip("datasets < 4")
    monkeypatch.setattr(config, "TORCHCODEC_AVAILABLE", True)
    before = Audio.decode_example
    assert import_fixes.patch_datasets_audio_decoding_without_torchcodec() is False
    assert Audio.decode_example is before


def test_the_disabler_installs_the_decoder():
    # Read the source: importing a real torchcodec would decide this by the host.
    src = ast.parse((_REPO / "unsloth" / "import_fixes.py").read_text(encoding = "utf-8"))
    fn = next(
        n
        for n in ast.walk(src)
        if isinstance(n, ast.FunctionDef) and n.name == "disable_torchcodec_if_broken"
    )
    calls = [
        n.func.id for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    ]
    assert "patch_datasets_audio_decoding_without_torchcodec" in calls


def _two_stream_m4a_bytes(rate = 22050, freqs = (440, 880)):
    """One MP4 holding two AAC tracks, a tone per stream; the second is the one a stream_index must reach."""
    av = pytest.importorskip("av")
    t = np.arange(rate) / rate
    buf = io.BytesIO()
    try:
        with av.open(buf, "w", format = "mp4") as container:
            streams = []
            for hz in freqs:
                stream = container.add_stream("aac", rate = rate)
                stream.layout = "mono"
                streams.append(stream)
            for stream, hz in zip(streams, freqs):
                tone = (0.5 * np.sin(2 * np.pi * hz * t)).astype("float32")
                frame = av.AudioFrame.from_ndarray(tone[np.newaxis, :], format = "flt", layout = "mono")
                frame.sample_rate = rate
                for packet in stream.encode(frame):
                    container.mux(packet)
                for packet in stream.encode(None):
                    container.mux(packet)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"this PyAV cannot encode AAC: {exc}")
    return buf.getvalue()


def _dominant_hz(array, rate):
    spectrum = np.abs(np.fft.rfft(np.asarray(array, dtype = "float64")))
    return float(np.fft.rfftfreq(len(array), 1.0 / rate)[int(np.argmax(spectrum))])


def test_the_stream_index_selects_the_track(broken_torchcodec):
    from datasets import Audio, Dataset

    raw = _two_stream_m4a_bytes()
    assert import_fixes.patch_datasets_audio_decoding_without_torchcodec() is True
    rows = {"audio": [{"path": "two.m4a", "bytes": raw}]}
    first = Dataset.from_dict(rows).cast_column("audio", Audio())[0]["audio"]
    second = Dataset.from_dict(rows).cast_column("audio", Audio(stream_index = 1))[0]["audio"]
    assert abs(_dominant_hz(first["array"], first["sampling_rate"]) - 440) < 20
    assert abs(_dominant_hz(second["array"], second["sampling_rate"]) - 880) < 20
    with pytest.raises(Exception, match = "stream"):
        import_fixes._audio_read_mono(io.BytesIO(raw), stream_index = 5)


def test_a_wheel_that_raises_anything_at_import_is_disabled(
    broken_torchcodec, monkeypatch, tmp_path
):
    # A damaged torchcodec can raise anything, so every failure disables it the same way.
    monkeypatch.setattr(import_fixes, "_smart_app_control_is_on", lambda: False)
    import sys

    pkg = tmp_path / "torchcodec"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding = "utf-8")
    (pkg / "decoders.py").write_text("raise AttributeError('damaged wheel')\n", encoding = "utf-8")
    for name in [n for n in sys.modules if n == "torchcodec" or n.startswith("torchcodec.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(import_fixes, "_torchcodec_version_mismatch_hint", lambda: None)
    monkeypatch.setattr(import_fixes, "_torchcodec_provenance_hint", lambda: None)
    import warnings

    with warnings.catch_warnings(record = True) as caught:
        warnings.simplefilter("always")
        import_fixes.disable_torchcodec_if_broken()
    from datasets.features.audio import Audio

    assert sys.modules["torchcodec"] is None
    assert getattr(Audio, "_unsloth_audio_fallback", False) is True
    said = [str(w.message) for w in caught if "torchcodec is installed but" in str(w.message)]
    assert said and "soundfile and PyAV" in said[0] and "reinstall torchcodec" in said[0]


def test_a_codec_whose_native_library_fails_to_load_does_not_stop_import(
    broken_torchcodec, monkeypatch, tmp_path
):
    # torchcodec 0.17 on torch 2.10 raises OSError from torch.ops.load_library (unslothai/notebooks#304).
    # The AudioDecoder patch runs first at import, so it must let the disabler see the failure.
    import sys

    pkg = tmp_path / "torchcodec"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        "raise OSError('Could not load this library: libtorchcodec_image.so')\n", encoding = "utf-8"
    )
    for name in [
        n
        for n in sys.modules
        if n == "torchcodec" or n.startswith("torchcodec.") or n == "datasets.features._torchcodec"
    ]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(import_fixes, "_torchcodec_version_mismatch_hint", lambda: None)
    monkeypatch.setattr(import_fixes, "_torchcodec_provenance_hint", lambda: None)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import_fixes.patch_torchcodec_audio_decoder()
        import_fixes.disable_torchcodec_if_broken()
    from datasets.features.audio import Audio

    assert sys.modules["torchcodec"] is None
    assert getattr(Audio, "_unsloth_audio_fallback", False) is True


@pytest.mark.parametrize("hint_from", ["version", "provenance"])
def test_a_broken_codec_with_a_remedy_is_reported_once(
    broken_torchcodec, monkeypatch, tmp_path, hint_from
):
    # A torchcodec built for another torch: one warning carrying the remedy, not two.
    import sys
    import warnings

    pkg = tmp_path / "torchcodec"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding = "utf-8")
    (pkg / "decoders.py").write_text("raise RuntimeError('libtorchcodec')\n", encoding = "utf-8")
    for name in [n for n in sys.modules if n == "torchcodec" or n.startswith("torchcodec.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(tmp_path))
    hint = "torchcodec 0.5 is incompatible with torch 2.11.0+cu128; install a matching build."
    monkeypatch.setattr(
        import_fixes,
        "_torchcodec_version_mismatch_hint",
        lambda: hint if hint_from == "version" else None,
    )
    monkeypatch.setattr(import_fixes, "_torchcodec_provenance_hint", lambda: hint)
    with warnings.catch_warnings(record = True) as caught:
        warnings.simplefilter("always")
        import_fixes.disable_torchcodec_if_broken()
    said = [str(w.message) for w in caught if "torchcodec" in str(w.message)]
    assert len(said) == 1, said
    assert "torchcodec is installed but" in said[0] and hint in said[0]


def test_the_audio_extras_carry_the_fallback_decoders():
    # `unsloth[audio-torch2xx]` must install a decoder, or the fallback re-raises libsndfile's error.
    tomllib = pytest.importorskip("tomllib")
    with open(_REPO / "pyproject.toml", "rb") as fh:
        extras = tomllib.load(fh)["project"]["optional-dependencies"]
    audio = {k: v for k, v in extras.items() if k.startswith("audio-torch")}
    assert audio
    for name, specs in audio.items():
        names = {re.split(r"[ ;<>=!~\[]", spec, 1)[0] for spec in specs}
        assert {"torchcodec", "soundfile", "av"} <= names, name


def test_the_load_failure_is_classified_for_the_warning(monkeypatch):
    def raised(msg, cls = RuntimeError):
        try:
            raise cls(msg)
        except cls as exc:
            return exc

    ffmpeg_gone = raised(
        "Could not load libtorchcodec. Likely causes: 1. FFmpeg is not properly installed"
    )
    monkeypatch.setattr(import_fixes, "_ffmpeg_on_loader_path", lambda: False)
    assert import_fixes._torchcodec_load_failure(ffmpeg_gone) == "ffmpeg"
    monkeypatch.setattr(import_fixes, "_ffmpeg_on_loader_path", lambda: True)
    assert import_fixes._torchcodec_load_failure(ffmpeg_gone) == "native"
    refused = raised(
        "Could not load libtorchcodec. FFmpeg version 6: [WinError 4551] Eine Richtlinie hat die Datei blockiert"
    )
    assert import_fixes._torchcodec_load_failure(refused) == "refused"
    assert (
        import_fixes._torchcodec_load_failure(
            raised("DLL load failed while importing _core", ImportError)
        )
        == "broken"
    )
    assert set(import_fixes._TORCHCODEC_FALLBACK_NOTES) == {"ffmpeg", "native", "refused", "broken"}


@pytest.mark.parametrize(
    "policy, ffmpeg, tried",
    [(1, False, False), (1, True, True), (0, False, True), (2, False, True), (None, False, True)],
    ids = ["blocking", "blocking-with-ffmpeg", "off", "evaluation", "no-such-value"],
)
def test_smart_app_control_is_not_asked_about_a_codec_that_cannot_work(
    broken_torchcodec, monkeypatch, tmp_path, policy, ffmpeg, tried
):
    import contextlib
    import sys
    import types
    import warnings

    def query(key, name):
        assert name == "VerifiedAndReputablePolicyState"
        if policy is None:
            raise FileNotFoundError(name)
        return policy, 4

    fake = types.SimpleNamespace(
        HKEY_LOCAL_MACHINE = 0,
        OpenKey = lambda *a: contextlib.nullcontext(),
        QueryValueEx = query,
    )
    mark = tmp_path / "tried"
    pkg = tmp_path / "torchcodec"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        f"open({str(mark)!r}, 'w').close()\nraise RuntimeError('libtorchcodec')\n",
        encoding = "utf-8",
    )
    for name in [n for n in sys.modules if n == "torchcodec" or n.startswith("torchcodec.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setitem(sys.modules, "winreg", fake)
    monkeypatch.setattr(import_fixes.sys, "platform", "win32")
    monkeypatch.setattr(import_fixes, "_ffmpeg_on_loader_path", lambda: ffmpeg)
    monkeypatch.setattr(import_fixes, "_torchcodec_version_mismatch_hint", lambda: None)
    monkeypatch.setattr(import_fixes, "_torchcodec_provenance_hint", lambda: None)
    with warnings.catch_warnings(record = True) as caught:
        warnings.simplefilter("always")
        import_fixes.patch_torchcodec_audio_decoder()
        import_fixes.disable_torchcodec_if_broken()
    assert mark.exists() is tried
    assert sys.modules["torchcodec"] is None
    said = [str(w.message) for w in caught if "torchcodec is installed but" in str(w.message)]
    assert len(said) == 1 and "soundfile and PyAV" in said[0]
    assert ("FFmpeg libraries;" in said[0]) is not ffmpeg


_LAZY_CORE = {
    "raises": "def load_core_libraries():\n    raise RuntimeError('Could not load libtorchcodec.')\n",
    "works": "def load_core_libraries():\n    return (7, 'core')\n",
    "absent": "",
}


@pytest.mark.parametrize("core", list(_LAZY_CORE))
def test_a_torchcodec_that_only_fails_on_the_first_decode_is_replaced(
    broken_torchcodec, monkeypatch, tmp_path, core
):
    """0.16 and later import without FFmpeg."""
    monkeypatch.setattr(import_fixes, "_smart_app_control_is_on", lambda: False)
    import sys
    import warnings

    pkg = tmp_path / "torchcodec"
    pkg.mkdir()
    (pkg / "_internally_replaced_utils.py").write_text(_LAZY_CORE[core], encoding = "utf-8")
    (pkg / "__init__.py").write_text(
        "from . import _internally_replaced_utils, decoders\n", encoding = "utf-8"
    )
    (pkg / "decoders.py").write_text("class AudioDecoder:\n    pass\n", encoding = "utf-8")
    for name in list(sys.modules):
        if name.split(".")[0] == "torchcodec" or name == "datasets.features._torchcodec":
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(import_fixes, "_torchcodec_version_mismatch_hint", lambda: None)
    monkeypatch.setattr(import_fixes, "_torchcodec_provenance_hint", lambda: None)
    installed = []
    monkeypatch.setattr(
        import_fixes,
        "patch_datasets_audio_decoding_without_torchcodec",
        lambda: installed.append(1) or True,
    )
    with warnings.catch_warnings(record = True) as caught:
        warnings.simplefilter("always")
        import_fixes.disable_torchcodec_if_broken()
    broken = core == "raises"
    assert (sys.modules["torchcodec"] is None) is broken
    assert bool(installed) is broken
    assert any("torchcodec is installed but" in str(w.message) for w in caught) is broken


def test_an_audio_column_decodes_when_torchcodec_is_not_installed(broken_torchcodec, monkeypatch):
    """Studio does not install it on Linux and Windows without FFmpeg."""
    import sys

    from datasets import Audio, Dataset

    monkeypatch.setitem(sys.modules, "torchcodec", None)
    monkeypatch.setattr(import_fixes, "_torchcodec_version_mismatch_hint", lambda: None)
    ds = Dataset.from_dict({"audio": [{"path": "a.wav", "bytes": _wav_bytes()}]})
    ds = ds.cast_column("audio", Audio())
    for _ in range(2):
        import_fixes.disable_torchcodec_if_broken()
        assert len(ds[0]["audio"]["array"]) == 1600


def test_a_torchcodec_that_already_loaded_is_kept(monkeypatch):
    """os.add_dll_directory before `import torchcodec` works without FFmpeg on PATH."""
    import contextlib
    import sys
    import types

    monkeypatch.setattr(import_fixes.sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "torchcodec", types.ModuleType("torchcodec"))
    policy = types.SimpleNamespace(
        HKEY_LOCAL_MACHINE = 0,
        OpenKey = lambda *a: contextlib.nullcontext(),
        QueryValueEx = lambda *a: (1, 4),
    )
    monkeypatch.setitem(sys.modules, "winreg", policy)
    monkeypatch.setattr(import_fixes, "_ffmpeg_on_loader_path", lambda: False)
    assert import_fixes._torchcodec_would_only_be_refused() is False
    monkeypatch.delitem(sys.modules, "torchcodec")
    assert import_fixes._torchcodec_would_only_be_refused() is True


def test_a_missing_index_picks_the_default_track_not_the_first(broken_torchcodec, tmp_path):
    # torchcodec resolves stream_index=None via av_find_best_stream, where default disposition wins.
    import shutil
    import subprocess

    av = pytest.importorskip("av")
    if shutil.which("ffmpeg") is None or not hasattr(av.container.streams.StreamContainer, "best"):
        pytest.skip("needs the ffmpeg CLI to set dispositions and PyAV >= 13 for streams.best")
    path = tmp_path / "second_is_default.m4a"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1:sample_rate=22050",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=880:duration=1:sample_rate=22050",
            "-map",
            "0:a",
            "-map",
            "1:a",
            "-c:a",
            "aac",
            "-disposition:a:0",
            "0",
            "-disposition:a:1",
            "default",
            str(path),
        ],
        check = True,
    )
    assert import_fixes.patch_datasets_audio_decoding_without_torchcodec() is True
    array, rate = import_fixes._audio_read_mono(str(path))
    assert abs(_dominant_hz(array, rate) - 880) < 20
    array, rate = import_fixes._audio_read_mono(str(path), stream_index = 0)
    assert abs(_dominant_hz(array, rate) - 440) < 20


def test_a_channel_first_array_round_trips_through_the_encoder(broken_torchcodec):
    # torchcodec yields (channels, samples); libsndfile writes (frames, channels).
    from datasets import Audio, Dataset

    assert import_fixes.patch_datasets_audio_decoding_without_torchcodec() is True
    stereo = np.stack([np.linspace(-0.5, 0.5, 1600, dtype = "float32")] * 2)
    assert stereo.shape == (2, 1600)
    ds = Dataset.from_dict({"audio": [{"array": stereo, "sampling_rate": 16000, "path": "s.wav"}]})
    decoded = ds.cast_column("audio", Audio(sampling_rate = 16000))[0]["audio"]
    assert len(decoded["array"]) == 1600 and decoded["sampling_rate"] == 16000


def test_a_decoded_row_leaves_no_ffmpeg_threads_behind(monkeypatch):
    # PyAV 18.1.1 resampler graphs are reference cycles: with gc off, the wrapper must free them.
    import gc
    import sys

    av = pytest.importorskip("av")
    import av.filter

    row = _m4a_bytes()
    monkeypatch.setitem(sys.modules, "soxr", None)
    monkeypatch.setitem(sys.modules, "torch", None)
    gc.collect()
    gc.disable()
    try:
        for _ in range(3):
            array, rate = import_fixes._audio_decode_with_av(io.BytesIO(row))
            assert len(import_fixes._audio_resample(array, rate, 16000)) > 15000
        # Not isinstance: it follows weakref proxies, and Numba leaves dead ones behind.
        assert not [o for o in gc.get_objects() if issubclass(type(o), av.filter.Graph)]
    finally:
        gc.enable()


def test_a_mac_without_ffmpeg_decodes_audio_and_says_nothing(
    broken_torchcodec, monkeypatch, tmp_path
):
    import sys
    import warnings

    from datasets import Audio, Dataset, config

    pkg = tmp_path / "torchcodec"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding = "utf-8")
    (pkg / "decoders.py").write_text(
        "raise OSError('Could not load this library: libtorchcodec_core4.dylib')\n",
        encoding = "utf-8",
    )
    for name in [n for n in sys.modules if n == "torchcodec" or n.startswith("torchcodec.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(config, "TORCHCODEC_AVAILABLE", True)
    monkeypatch.setattr(import_fixes, "_ffmpeg_on_loader_path", lambda: False)
    # It loads trl and peft, which cost `import unsloth` 0.8 s on a Mac.
    monkeypatch.setattr(import_fixes, "patch_torchcodec_audio_decoder", lambda: pytest.fail("slow"))

    source = (_REPO / "unsloth" / "__init__.py").read_text(encoding = "utf-8")
    [mlx_branch] = [
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.If) and ast.unparse(node.test) == "_IS_MLX"
    ][:1]
    [fix] = [n for n in mlx_branch.body if "disable_torchcodec_if_broken" in ast.unparse(n)]
    with warnings.catch_warnings(record = True) as caught:
        warnings.simplefilter("always")
        exec(ast.unparse(fix), {"__name__": "unsloth", "__package__": "unsloth"})

    row = Dataset.from_dict({"audio": [{"bytes": _wav_bytes(), "path": None}]})
    decoded = row.cast_column("audio", Audio(sampling_rate = 16000))[0]["audio"]
    assert len(decoded["array"]) == 1600 and sys.modules["torchcodec"] is None
    assert not [str(w.message) for w in caught if "torchcodec" in str(w.message)]
