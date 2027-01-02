# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import math
import subprocess
import sys
import textwrap
import threading
import wave
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from core.inference import audio_cpp_backend
from core.inference import audio_cpp_models as acm
from core.inference import audio_cpp_server as srv
from core.inference import stt_audiocpp_sidecar as stt
from core.inference.audio_cpp_models import AUDIO_CPP_REPO
from core.inference.stt_sidecar import SttAudioDecodeError

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_audio_cpp_models import _gguf_bytes, _put, _snapshot, hub  # noqa: E402, F401
from test_audio_inputs import wav_bytes  # noqa: E402

QWEN3 = f"{AUDIO_CPP_REPO}/Qwen3-ASR-0.6B-GGUF"
MOSS = f"{AUDIO_CPP_REPO}/MOSS-Transcribe-Diarize-GGUF"
NIAGARA = f"{AUDIO_CPP_REPO}/Niagara-ASR-GGUF"
NEMOTRON = f"{AUDIO_CPP_REPO}/Nemotron-3.5-ASR-Streaming-0.6B-GGUF"
TRANSCRIBE = f"{AUDIO_CPP_REPO}/Nemotron-3.5-Transcribe-30B-A4B-GGUF"
PARAKEET = f"{AUDIO_CPP_REPO}/Parakeet-TDT-0.6B-v3-GGUF"
ALIGNER_FILE = "Qwen3-ForcedAligner-0.6B-GGUF/qwen3-forced-aligner-0.6b-q8_0.gguf"
ALIGNER_KEY = "qwen3_asr.forced_aligner_model_path"

FAKE_SERVER = textwrap.dedent(
    r"""
    import json, os, socketserver, sys, time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    here = os.path.dirname(os.path.abspath(__file__))
    cfg = json.load(open(sys.argv[sys.argv.index("--config") + 1], encoding="utf-8"))
    entry = cfg["models"][0]
    with open(os.path.join(here, "starts.jsonl"), "a", encoding="utf-8") as log:
        log.write(json.dumps({"backend": cfg["backend"], "entry": entry}) + "\n")
    fits = os.path.join(here, "gpu_fits.txt")
    if cfg["backend"] != "cpu" and os.path.exists(fits):
        offloaded = "nemotron_transcribe.disk_experts" in (entry.get("session_options") or {})
        if open(fits).read() != "offloaded" or not offloaded:
            print("alloc_tensor_range: failed to allocate CUDA0 buffer of size 20798916608", flush=True)
            sys.exit(1)

    SPANS = [(1920, 16000, "Hello there.", "S01"), (17600, 32000, "General Kenobi.", "S02")]
    MOSS = {
        "text": "[0.12][S01] Hello there.[1.00][1.10][S02] General Kenobi.[2.00]",
        "segments": [{"start_sample": a, "end_sample": b, "text": t} for a, b, t, _ in SPANS],
        "speaker_turns": [{"start_sample": a, "end_sample": b, "speaker_id": s} for a, b, _, s in SPANS],
        "sample_rate": 16000,
    }

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def reply(self, code, payload):
            body = json.dumps(payload).encode()
            self.send_response(code); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        def do_GET(self):
            if self.path == "/health":
                return self.reply(200, {"status": "ok"})
            if self.path == "/v1/models":
                return self.reply(200, {"data": [{"id": entry["id"]}]})
            self.reply(404, {})
        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
            audio = req.get("audio")
            record = {"path": self.path, "json": req, "audio_existed": bool(audio) and os.path.isfile(audio)}
            with open(os.path.join(here, "requests.jsonl"), "a", encoding="utf-8") as log:
                log.write(json.dumps(record) + "\n")
            language = req.get("language")
            if language == "xx":
                return self.reply(400, {"error": {"message": "unsupported language"}})
            if language == "boom":
                return self.reply(500, {"error": {"message": "decoder exploded"}})
            if entry["family"] == "moss_transcribe_diarize":
                return self.reply(200, MOSS)
            if entry["family"] == "nemotron_transcribe":
                options = req.get("options") or {}
                known = {"instruct", "language", "return_timestamps", "diarization", "max_tokens"}
                if unknown := sorted(set(options) - known):
                    message = f"unknown Nemotron Transcribe request option: {unknown[0]}"
                    return self.reply(400, {"error": {"message": message}})
                payload = {"text": "<spk:0> Hi there. <spk:1> Hello.", "sample_rate": 16000}
                if options.get("diarization"):
                    spans = [("Hi", 0, 4800), ("there", 4800, 9600), ("Hello", 11200, 16000)]
                    payload["words"] = [
                        {"word": w, "start_sample": a, "end_sample": b} for w, a, b in spans
                    ]
                    payload["speaker_turns"] = [
                        {"start_sample": 0, "end_sample": 10400, "speaker_id": "speaker_0"},
                        {"start_sample": 10400, "end_sample": 16000, "speaker_id": "speaker_1"},
                    ]
                return self.reply(200, payload)
            payload = {"text": "Concord returned.", "language": "English"}
            if entry["family"] == "owsm_ctc":
                payload["language"] = language  # it echoes the language it was sent, "auto" included
            if (req.get("options") or {}).get("return_timestamps") == "true":
                payload["words"] = [
                    {"word": "Concord", "start_sample": 9088, "end_sample": 19328},
                    {"word": "returned.", "start_sample": 19328, "end_sample": 25728},
                ]
            self.reply(200, payload)

    class S(ThreadingHTTPServer):
        allow_reuse_address = os.name != "nt"  # with it, Windows says "forbidden", not "in use"
        # HTTPServer.server_bind reverse-resolves the host via getfqdn, ~35 s per start on macOS runners.
        def server_bind(self):
            socketserver.TCPServer.server_bind(self)
            self.server_name, self.server_port = "127.0.0.1", self.server_address[1]

    S(("127.0.0.1", cfg["port"]), H).serve_forever()
    """
)


def _add(
    hub,
    rel,
    family,
    spec = None,
):
    path = _put(_snapshot(hub), rel, _gguf_bytes(family = family, spec = spec))
    acm.forget()
    with acm._resolve_lock:
        acm._downloaded_cache.clear()
    return path


# From audio.cpp's model_specs/nemotron_transcribe.json, which lists no "prompt".
_TRANSCRIBE_OPTIONS = ("instruct", "language", "return_timestamps", "diarization", "max_tokens")
_TRANSCRIBE_SPEC = {
    "schema_version": 1,
    "tasks": ["asr"],
    "options": {"request": [{"name": n, "type": "string"} for n in _TRANSCRIBE_OPTIONS]},
}


class Fake:
    def __init__(self, root: Path):
        self.root = root

    def log(self, name):
        return [json.loads(line) for line in (self.root / name).read_text("utf-8").splitlines()]

    bodies = property(lambda self: [r["json"] for r in self.log("requests.jsonl")])

    @property
    def starts(self):
        """One entry per load: a start again on a new port, after a lost one, keeps its model id."""
        return list({start["entry"]["id"]: start for start in self.log("starts.jsonl")}.values())


@pytest.fixture
def fake(tmp_path, monkeypatch, hub):
    _add(hub, "Qwen3-ASR-0.6B-GGUF/qwen3-asr-0.6b-q8_0.gguf", "qwen3_asr")
    _add(hub, "MOSS-Transcribe-Diarize-GGUF/moss-q8_0.gguf", "moss_transcribe_diarize")
    _add(hub, "Niagara-ASR-GGUF/niagara-19m-batch.en-f32.gguf", "niagara_asr")
    _add(
        hub,
        "Nemotron-3.5-ASR-Streaming-0.6B-GGUF/nemotron-3.5-asr-streaming-0.6b-q8_0.gguf",
        "nemotron_asr",
    )
    _add(
        hub,
        "Nemotron-3.5-Transcribe-30B-A4B-GGUF/nemotron-transcribe-IQ4_NL.gguf",
        "nemotron_transcribe",
        _TRANSCRIBE_SPEC,
    )
    _add(hub, "Parakeet-TDT-0.6B-v3-GGUF/parakeet-tdt-0.6b-v3-q8_0.gguf", "parakeet_tdt")
    root = tmp_path / "fake"
    root.mkdir()
    for log in ("starts.jsonl", "requests.jsonl"):
        (root / log).touch()
    script = root / "fake_server.py"
    script.write_text(FAKE_SERVER, encoding = "utf-8")
    binary = tmp_path / srv.BINARY_NAME
    binary.write_bytes(b"")
    real_popen = srv.subprocess.Popen

    def launch(command, *args, **kwargs):
        if command and command[0] == str(binary):
            command = [sys.executable, str(script), *command[1:]]
        return real_popen(command, *args, **kwargs)

    monkeypatch.setattr(srv.subprocess, "Popen", launch)
    monkeypatch.setattr(acm, "runtime_knows_family", lambda family: True)
    monkeypatch.setattr(srv, "ensure_binary", lambda: str(binary))
    monkeypatch.setattr(srv, "model_runtime_problem", lambda model, binary = None: None)
    monkeypatch.setattr(
        srv, "select_backend", lambda binary, force_cpu: "cpu" if force_cpu else "cuda"
    )
    monkeypatch.setattr(stt, "_training_active", lambda: False)
    monkeypatch.setenv("UNSLOTH_AUDIO_DEVICE", "auto")
    return Fake(root)


@pytest.fixture
def side():
    sidecar = stt.AudioCppSttSidecar()
    yield sidecar
    sidecar.unload()


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "source.wav"
    path.write_bytes(wav_bytes(2.0))
    return path


def test_bytes_go_as_json_naming_a_temp_file_removed_after_success_or_error(fake, side):
    result = side.transcribe(wav_bytes(2.0), QWEN3, "en")
    assert result["text"] == "Concord returned." and result["language"] == "en"
    assert result["duration"] == pytest.approx(2.0)
    assert not {"segments", "words", "speakers"} & set(result)
    (record,) = fake.log("requests.jsonl")
    body, audio = record["json"], Path(record["json"]["audio"])
    assert record["path"] == "/v1/audio/transcriptions/details"
    assert audio.is_absolute() and audio.parent == stt._stt_tmp_dir() and audio.suffix == ".wav"
    assert record["audio_existed"] and not list(audio.parent.glob("*.wav"))
    # Qwen3-ASR prompts with the language's name; the result keeps the caller's code.
    assert (body["language"], body["model"]) == ("English", fake.starts[0]["entry"]["id"])
    assert "options" not in body
    with pytest.raises(stt.SttEngineUnavailableError):
        side.transcribe(wav_bytes(), NIAGARA, "boom")
    assert not list(audio.parent.glob("*.wav"))
    # A family that rejects the language is asked again without it.
    assert side.transcribe(wav_bytes(), NIAGARA, "xx")["text"] == "Concord returned."
    assert fake.bodies[-2]["language"] == "xx" and "language" not in fake.bodies[-1]


ABSENT = object()


@pytest.mark.parametrize(
    ("language", "sent"),
    [
        ("en", "English"),
        ("en-US", "English"),
        ("EN_us", "English"),
        ("fr-FR", "French"),
        ("yue", "Cantonese"),
        ("fil", "Filipino"),
        ("cmn", "Chinese"),
        # Not in Qwen3-ASR's list, so the model detects the language itself.
        ("sw", ABSENT),
        ("he", ABSENT),
        ("auto", ABSENT),
        (None, ABSENT),
    ],
)
def test_qwen3_gets_the_language_name_it_prompts_with(fake, side, source, language, sent):
    result = side.transcribe_path(source, QWEN3, language)
    (body,) = fake.bodies
    assert body.get("language", ABSENT) == sent
    assert result["language"] == (stt.normalize_whisper_language(language) or "English")


@pytest.mark.parametrize(
    ("language", "sent"),
    [
        # The prompt dictionary has no bare key for these, only the spec locale.
        ("ja", "ja-JP"),
        ("zh", "zh-CN"),
        ("zh-TW", "zh-CN"),
        ("he", "he-IL"),
        ("iw", "he-IL"),
        ("vi", "vi-VN"),
        ("th", "th-TH"),
        ("mt", "mt-MT"),
        ("de", "de-DE"),
        ("en-GB", "en-GB"),
        ("EN_us", "en-US"),
        ("pt-BR", "pt-BR"),
        ("nb", "nb-NO"),
        ("nn-NO", "nn-NO"),
        # Several locales and none chosen: the model keys the bare code itself.
        ("en", "en"),
        ("en-AU", "en"),
        ("es", "es"),
        ("fr", "fr"),
        ("pt", "pt"),
        ("no", "no"),
        ("no-NO", "no"),
        # Outside the model's locales, use its default (auto) prompt, not a refused request.
        ("sw", ABSENT),
        ("id", ABSENT),
        ("auto", ABSENT),
        (None, ABSENT),
    ],
)
def test_nemotron_gets_a_locale_its_prompt_dictionary_keys(fake, side, source, language, sent):
    result = side.transcribe_path(source, NEMOTRON, language)
    (body,) = fake.bodies
    assert body.get("language", ABSENT) == sent
    if language not in (None, "auto"):
        assert result["language"] == stt.normalize_whisper_language(language)


def test_other_families_keep_the_bare_code(fake, side, source):
    side.transcribe_path(source, NIAGARA, "ja-JP")
    side.transcribe_path(source, NIAGARA, "en")
    side.transcribe_path(source, PARAKEET, "en-US")
    assert [body["language"] for body in fake.bodies] == ["ja", "en", "en"]


@pytest.mark.parametrize("duration, timeout", [(2.0, 600.0), (100.0, 600.0), (7200.0, 43200.0)])
def test_the_transcribe_timeout_grows_with_long_audio(
    fake, side, source, monkeypatch, duration, timeout
):
    seen = []
    real = srv.AudioCppServer.post_json

    def post_json(self, path, payload, **kwargs):
        seen.append(kwargs.get("timeout"))
        return real(self, path, payload, **kwargs)

    monkeypatch.setattr(srv.AudioCppServer, "post_json", post_json)
    monkeypatch.setattr(stt, "_wav_rate_and_duration", lambda _path: (16000, duration))
    side.transcribe_path(source, QWEN3, None)
    assert stt._transcribe_timeout(duration) == timeout
    assert seen == [timeout]


def test_parakeet_switches_to_bounded_windows_on_long_audio(fake, side, source):
    side.transcribe_path(source, PARAKEET, None)
    (start,) = fake.starts
    # Full context below the encoder ceiling, because windowing loses words.
    assert start["entry"]["session_options"] == {
        "parakeet_tdt.offline_mode": "auto",
        "parakeet_tdt.audio_chunk_threshold_sec": "390",
    }
    side.unload()
    side.transcribe_path(source, NEMOTRON, None)
    assert "session_options" not in fake.starts[-1]["entry"]


def test_moss_reads_the_source_in_place_with_speakers_and_no_options(fake, side, source):
    result = side.transcribe_path(source, MOSS, None, timestamps = True)
    (body,) = fake.bodies
    assert body["audio"] == str(source) and "options" not in body
    assert source.exists()
    assert result["text"] == "Hello there. General Kenobi." and result["duration"] == 2.0
    assert result["speakers"] == ["S01", "S02"]
    assert [(s["start"], s["end"], s["speaker"]) for s in result["segments"]] == [
        (0.12, 1.0, "S01"),
        (1.1, 2.0, "S02"),
    ]
    assert ALIGNER_KEY not in json.dumps(fake.starts[0]["entry"])
    assert side.transcribe(wav_bytes(), MOSS, None)["text"] == "Hello there. General Kenobi."


@pytest.mark.parametrize(
    ("duration", "expected"),
    [
        (60.0, None),
        (420.0, None),
        (900.0, 10800),
        (960.0, 11520),
        (7200.0, 131_072 - 97_200 - 512),
        (9700.0, None),  # the audio alone fills the context
    ],
)
def test_moss_max_tokens_follow_the_clip_and_stay_inside_the_context(
    fake, side, source, monkeypatch, duration, expected
):
    monkeypatch.setattr(stt, "_wav_rate_and_duration", lambda _path: (16000, duration))
    side.transcribe_path(source, MOSS, None, timestamps = True)
    body = fake.bodies[-1]
    if expected is None:
        assert "options" not in body
    else:
        assert body["options"] == {"max_tokens": expected}
        prompt = math.ceil(duration * 12.5) + duration // 5 * 5
        assert prompt + expected <= 131_072


def test_moss_budget_is_left_out_when_a_strict_spec_has_no_max_tokens(fake):
    entry = stt.resolve_audio_cpp_stt_model(MOSS)
    assert stt._request_options(entry, False, 900.0) == {"max_tokens": 10800}
    strict = replace(entry, request_keys = frozenset({"instruct"}))
    assert stt._request_options(strict, False, 900.0) == {}
    qwen3 = stt.resolve_audio_cpp_stt_model(QWEN3)
    assert stt._request_options(qwen3, False, 900.0) == {}
    assert stt._request_options(qwen3, True, 900.0) == stt._TIMESTAMP_OPTIONS


def test_callers_prompt_and_options_reach_nemotron_transcribe(fake, side, source):
    options = {"diarization": True, "prompt": "Tag speakers"}
    result = side.transcribe_path(source, TRANSCRIBE, "en", prompt = "form", options = options)
    (body,) = fake.bodies
    assert body["text"] == "Tag speakers" and body["options"] == {"diarization": True}
    assert options["prompt"] == "Tag speakers"
    assert result["text"] == "<spk:0> Hi there. <spk:1> Hello."
    assert [(s["text"], s["speaker"]) for s in result["segments"]] == [
        ("Hi there.", "speaker_0"),
        ("Hello.", "speaker_1"),
    ]
    assert [w["speaker"] for w in result["words"]] == ["speaker_0", "speaker_0", "speaker_1"]
    assert result["speaker_turns"] == [
        {"start": 0.0, "end": 0.65, "speaker": "speaker_0"},
        {"start": 0.65, "end": 1.0, "speaker": "speaker_1"},
    ]


def test_a_plain_prompt_is_a_hint_and_never_replaces_an_instruction(fake, side, source):
    side.transcribe(source.read_bytes(), QWEN3, "en", prompt = "Unsloth, GGUF")
    result = side.transcribe(source.read_bytes(), TRANSCRIBE, "en", prompt = "Unsloth, GGUF")
    hinted, body = fake.bodies
    assert hinted["text"] == "Unsloth, GGUF"
    assert "text" not in body and "options" not in body
    assert not {"segments", "words", "speaker_turns"} & set(result)


def test_an_unknown_option_is_the_callers_error(fake, side, source):
    with pytest.raises(SttAudioDecodeError, match = "request option: beams"):
        side.transcribe_path(source, TRANSCRIBE, None, options = {"beams": 4})
    assert stt.runtime_inference_failure() is None


def test_a_prompt_the_model_lists_as_an_option_stays_one(fake, side, source, monkeypatch):
    entry = replace(stt.resolve_audio_cpp_stt_model(MOSS), request_keys = frozenset({"prompt"}))
    monkeypatch.setattr(stt, "resolve_audio_cpp_stt_model", lambda model: entry)
    side.transcribe_path(source, MOSS, None, options = {"prompt": "p", "max_tokens": 9})
    (body,) = fake.bodies
    assert body["options"] == {"prompt": "p", "max_tokens": 9} and "text" not in body


def test_qwen3_aligner_is_downloaded_loaded_once_and_kept(fake, side, source, hub, monkeypatch):
    real_resolve = audio_cpp_backend._resolve_companion
    downloads, phases = [], []

    def resolve(
        model,
        companion,
        hf_token = None,
        *,
        network = True,
    ):
        if network:
            _add(hub, ALIGNER_FILE, "qwen3_forced_aligner")
        return real_resolve(model, companion, hf_token, network = False)

    monkeypatch.setattr(audio_cpp_backend, "_resolve_companion", resolve)
    download = staticmethod(
        lambda model, token, cancel_event = None: downloads.append(model.id) or True
    )
    monkeypatch.setattr(audio_cpp_backend.AudioCppBackend, "_download_missing", download)

    def run(**kwargs):
        phases.clear()
        return side.transcribe_path(source, QWEN3, None, on_phase = phases.append, **kwargs)

    assert run() == {
        "text": "Concord returned.",
        "language": "English",
        "duration": 2.0,
        "model": QWEN3,
    }
    assert "options" not in fake.bodies[-1] and "session_options" not in fake.starts[0]["entry"]
    result = run(timestamps = True)
    assert phases == ["downloading_aligner", "loading", "transcribing"]
    assert downloads == [stt.QWEN3_ALIGNER.id] and len(fake.starts) == 2
    assert Path(fake.starts[1]["entry"]["session_options"][ALIGNER_KEY]).suffix == ".gguf"
    assert fake.bodies[-1]["options"] == {
        "return_timestamps": "true",
        "audio_chunk_mode": "fixed",
        "qwen3_asr.preserve_punctuation": "true",
    }
    assert result["words"] == [
        {"start": 0.568, "end": 1.208, "word": "Concord"},
        {"start": 1.208, "end": 1.608, "word": "returned."},
    ]
    assert result["segments"] == [{"start": 0.568, "end": 1.608, "text": "Concord returned."}]
    run(timestamps = True)
    assert phases == ["transcribing"] and len(downloads) == 1
    run()
    side.transcribe(wav_bytes(), QWEN3, None)
    assert len(fake.starts) == 2 and all("options" not in b for b in fake.bodies[-2:])


def test_stop_during_the_aligner_download_cancels_it(fake, side, source, hub, monkeypatch):
    import threading

    from core.inference.audio_cpp_backend import AudioCppRequestCancelledError
    from core.inference.audio_cpp_backend import AudioCppBackend as backend_cls

    import inspect

    assert "cancel_event.is_set()" in inspect.getsource(backend_cls._download_missing)
    real_resolve = audio_cpp_backend._resolve_companion

    def resolve(
        model,
        companion,
        hf_token = None,
        *,
        network = True,
    ):
        if network:
            _add(hub, ALIGNER_FILE, "qwen3_forced_aligner")
        return real_resolve(model, companion, hf_token, network = False)

    monkeypatch.setattr(audio_cpp_backend, "_resolve_companion", resolve)
    seen = []

    def download(
        model,
        token,
        cancel_event = None,
    ):
        seen.append(cancel_event)
        cancel_event.set()
        raise AudioCppRequestCancelledError("Request cancelled.")

    monkeypatch.setattr(backend_cls, "_download_missing", staticmethod(download))
    cancel = threading.Event()
    with pytest.raises(stt.SttTranscriptionCancelledError):
        side.transcribe_path(source, QWEN3, None, timestamps = True, cancel_event = cancel)
    assert seen == [cancel]


def test_the_aligner_preflight_carries_the_request_cancel(fake, side, source, hub, monkeypatch):
    import threading

    from core.inference.audio_cpp_backend import AudioCppBackend as backend_cls

    real_resolve = audio_cpp_backend._resolve_companion

    def resolve(
        model,
        companion,
        hf_token = None,
        *,
        network = True,
    ):
        if network:
            _add(hub, ALIGNER_FILE, "qwen3_forced_aligner")
        return real_resolve(model, companion, hf_token, network = False)

    monkeypatch.setattr(audio_cpp_backend, "_resolve_companion", resolve)
    seen = []
    monkeypatch.setattr(
        backend_cls,
        "_download_missing",
        staticmethod(lambda model, token, cancel_event = None: seen.append(cancel_event)),
    )
    cancel = threading.Event()
    side.ensure_aligner(QWEN3, None, cancel)
    assert seen == [cancel]


def test_stop_mid_file_returns_before_the_download_finishes(monkeypatch):
    """The aligner is one 1.1 GB file, so a check between files never fires while it streams."""
    import threading
    from types import SimpleNamespace

    from core.inference.audio_cpp_backend import AudioCppRequestCancelledError
    from core.inference.audio_cpp_backend import AudioCppBackend as backend_cls

    entered, release = threading.Event(), threading.Event()

    def streaming(*_args, **_kwargs):
        entered.set()
        release.wait(10)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", streaming)
    monkeypatch.setattr(
        audio_cpp_backend.audio_cpp_files, "missing_files", lambda model: [("aligner.gguf", 1)]
    )
    cancel = threading.Event()
    threading.Timer(0.3, cancel.set).start()
    with pytest.raises(AudioCppRequestCancelledError):
        backend_cls._download_missing(SimpleNamespace(repo_id = "org/aligner"), None, cancel)
    assert entered.is_set() and not release.is_set()
    release.set()


def test_a_retry_joins_the_download_that_stop_left_running(monkeypatch):
    """A retry must share the running download, or it starts a second 1.1 GB transfer."""
    import threading
    from types import SimpleNamespace

    from core.inference.audio_cpp_backend import AudioCppRequestCancelledError
    from core.inference.audio_cpp_backend import AudioCppBackend as backend_cls

    release, calls = threading.Event(), []

    def streaming(*_args, **_kwargs):
        calls.append(1)
        release.wait(10)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", streaming)
    monkeypatch.setattr(
        audio_cpp_backend.audio_cpp_files, "missing_files", lambda model: [("aligner.gguf", 1)]
    )
    model = SimpleNamespace(repo_id = "org/aligner")
    stopped = threading.Event()
    threading.Timer(0.3, stopped.set).start()
    with pytest.raises(AudioCppRequestCancelledError):
        backend_cls._download_missing(model, None, stopped)
    outcome = []
    retry = threading.Thread(
        target = lambda: outcome.append(backend_cls._download_missing(model, None, threading.Event()))
    )
    retry.start()
    threading.Timer(0.3, release.set).start()
    retry.join(10)
    assert outcome == [True]
    assert calls == [1]
    assert audio_cpp_backend._inflight == {}


def test_a_retry_into_a_relocated_cache_starts_its_own_download(monkeypatch):
    """Download joining is keyed by cache root too, since Settings can move the Hub cache."""
    import threading
    from pathlib import Path
    from types import SimpleNamespace

    from core.inference.audio_cpp_backend import AudioCppRequestCancelledError
    from core.inference.audio_cpp_backend import AudioCppBackend as backend_cls
    from utils import hf_cache_settings

    release, cache_dirs = threading.Event(), []

    def streaming(*_args, cache_dir, **_kwargs):
        cache_dirs.append(cache_dir)
        release.wait(10)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", streaming)
    monkeypatch.setattr(
        audio_cpp_backend.audio_cpp_files, "missing_files", lambda model: [("aligner.gguf", 1)]
    )
    monkeypatch.setattr(hf_cache_settings, "active_hf_hub_cache", lambda: Path("/cache/old"))
    model = SimpleNamespace(repo_id = "org/aligner")
    stopped = threading.Event()
    threading.Timer(0.3, stopped.set).start()
    with pytest.raises(AudioCppRequestCancelledError):
        backend_cls._download_missing(model, None, stopped)
    monkeypatch.setattr(hf_cache_settings, "active_hf_hub_cache", lambda: Path("/cache/new"))
    stopped = threading.Event()
    threading.Timer(0.3, stopped.set).start()
    with pytest.raises(AudioCppRequestCancelledError):
        backend_cls._download_missing(model, None, stopped)
    assert [Path(c).name for c in cache_dirs] == ["old", "new"]
    release.set()


def test_a_download_error_still_reaches_the_caller_with_a_cancel_event(monkeypatch):
    import threading
    from types import SimpleNamespace

    from core.inference.audio_cpp_backend import AudioCppBackend as backend_cls

    def failing(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", failing)
    monkeypatch.setattr(
        audio_cpp_backend.audio_cpp_files, "missing_files", lambda model: [("aligner.gguf", 1)]
    )
    with pytest.raises(OSError, match = "disk full"):
        backend_cls._download_missing(
            SimpleNamespace(repo_id = "org/aligner"), None, threading.Event()
        )


def test_an_aligner_download_failure_says_how_to_go_on(fake, side, source, monkeypatch):
    def offline(*_args, **_kwargs):
        raise RuntimeError(
            "Qwen3-ASR needs Qwen3-ForcedAligner-0.6B-GGUF, which Studio could not find."
        )

    monkeypatch.setattr(audio_cpp_backend, "_resolve_companion", offline)
    with pytest.raises(stt.SttModelNotDownloadedError, match = "Turn off Timestamps"):
        side.transcribe_path(source, QWEN3, None, timestamps = True)
    assert fake.starts == []


def test_niagara_runs_on_the_cpu_even_when_the_gpu_is_asked_for(fake, side):
    side.load(NIAGARA, device = "gpu")
    side.load(NIAGARA, device = "gpu")
    side.transcribe(wav_bytes(), NIAGARA, None)
    assert [s["backend"] for s in fake.starts] == ["cpu"]
    assert side.device == "cpu" and side._gpu_disabled is True


def test_an_unreadable_source_is_a_decode_error(fake, side, tmp_path):
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not a wav")
    with pytest.raises(SttAudioDecodeError):
        side.transcribe_path(bad, QWEN3, None)
    assert fake.starts == []


@pytest.mark.parametrize("gpu_visible", [False, True])
def test_training_moves_the_server_only_when_its_placement_changes(
    fake, side, monkeypatch, gpu_visible
):
    monkeypatch.setattr(
        srv,
        "select_backend",
        lambda binary, force_cpu: "cpu" if force_cpu or not gpu_visible else "cuda",
    )
    monkeypatch.setattr(stt, "runtime_runs_on_cpu", lambda: not gpu_visible)
    training = [False]
    monkeypatch.setattr(stt, "_training_active", lambda: training[0])
    for active in (False, True, False):
        training[0] = active
        side.transcribe(wav_bytes(), QWEN3, "en")
    assert len(fake.starts) == (3 if gpu_visible else 1)


def test_dictation_starts_on_the_cpu_when_the_vulkan_build_finds_no_gpu(fake, side, monkeypatch):
    monkeypatch.setattr(
        srv, "select_backend", lambda binary, force_cpu: "cpu" if force_cpu else "vulkan"
    )
    monkeypatch.setattr(stt, "runtime_runs_on_cpu", lambda: True)
    side.transcribe(wav_bytes(), QWEN3, "en")
    side.transcribe(wav_bytes(), QWEN3, "en")
    assert [s["backend"] for s in fake.starts] == ["cpu"] and side.device == "cpu"


@pytest.mark.parametrize("off_torch_gpu", [False, True])
def test_a_chat_model_moves_dictation_to_the_cpu_only_on_the_same_vendors_card(
    fake, side, monkeypatch, off_torch_gpu
):
    monkeypatch.setattr("core.inference.audio_device.stt_auto_yields_gpu", lambda *a, **k: True)
    monkeypatch.setattr(stt, "runs_off_torch_gpu", lambda: off_torch_gpu)
    side.transcribe(wav_bytes(), QWEN3, "en")
    assert [s["backend"] for s in fake.starts] == ["cuda" if off_torch_gpu else "cpu"]


def test_a_device_less_load_follows_the_saved_voice_setting(fake, side, monkeypatch, tmp_path):
    from storage import studio_db

    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    monkeypatch.delenv("UNSLOTH_AUDIO_DEVICE", raising = False)
    studio_db.upsert_app_settings({"stt_device": "cpu"}, read_back = False)
    side.transcribe(wav_bytes(), QWEN3, "en")
    assert side.device == "cpu"
    # None keeps the running server: saving Auto later does not restart it under a caller.
    studio_db.upsert_app_settings({"stt_device": "auto"}, read_back = False)
    side.transcribe(wav_bytes(), QWEN3, "en")
    assert side.device == "cpu" and len(fake.starts) == 1


def test_a_start_again_after_a_lost_port_counts_as_one_load(fake, side, monkeypatch):
    real_reserve, blockers = srv._reserve_free_port, []

    def reserve():
        reservation, port = real_reserve()
        if not blockers:
            reservation.listen()
            blockers.append(reservation.dup())
        return reservation, port

    monkeypatch.setattr(srv, "_reserve_free_port", reserve)
    try:
        side.transcribe(wav_bytes(), QWEN3, "en")
        side.transcribe(wav_bytes(), QWEN3, "en")
    finally:
        for blocker in blockers:
            blocker.close()
    assert len(fake.log("starts.jsonl")) >= 2 and len(fake.starts) == 1


def _placements(fake):
    return [(s["backend"], s["entry"].get("session_options")) for s in fake.starts]


ON_DISK = {"nemotron_transcribe.disk_experts": True}


def _moe(monkeypatch):
    monkeypatch.setattr(stt, "offload_options", lambda model: ["disk_experts", "pin_experts"])


def test_a_moe_model_too_big_for_the_gpu_reads_its_experts_from_disk(
    fake, side, source, monkeypatch
):
    _moe(monkeypatch)
    (fake.root / "gpu_fits.txt").write_text("offloaded")
    for _ in range(2):
        side.transcribe_path(source, TRANSCRIBE, "en")
    assert _placements(fake) == [("cuda", None), ("cuda", ON_DISK)]
    assert side.device == "cuda"


def test_a_model_the_gpu_cannot_hold_falls_back_to_the_cpu_and_stays_loaded(
    fake, side, source, monkeypatch
):
    _moe(monkeypatch)
    (fake.root / "gpu_fits.txt").write_text("nothing")
    for _ in range(2):
        side.transcribe_path(source, TRANSCRIBE, "en")
    assert _placements(fake) == [("cuda", None), ("cuda", ON_DISK), ("cpu", None)]
    assert side.device == "cpu"


def test_a_dense_model_goes_straight_to_the_cpu(fake, side, source):
    (fake.root / "gpu_fits.txt").write_text("nothing")
    side.transcribe_path(source, QWEN3, "en")
    assert _placements(fake) == [("cuda", None), ("cpu", None)]


def test_a_start_that_fails_for_another_reason_is_not_retried(fake, side, source, monkeypatch):
    starts = []

    def start(
        model,
        path,
        *,
        force_cpu = False,
        **_kwargs,
    ):
        starts.append(force_cpu)
        raise srv.AudioCppUnavailableError("The audio runtime did not start in time.")

    monkeypatch.setattr(srv.AudioCppServer, "start", start)
    with pytest.raises(stt.SttEngineUnavailableError, match = "did not start in time"):
        side.transcribe_path(source, QWEN3, "en")
    assert starts == [False]


def test_edit_does_not_reload_over_a_new_selection_during_decode(fake, side, monkeypatch):
    import asyncio
    from fastapi import HTTPException
    from core.inference import stt_registry
    from routes import inference

    monkeypatch.setattr(stt_registry, "STT_ENGINES", ("audiocpp",))
    monkeypatch.setattr(stt_registry, "sidecar_for", lambda _: side)
    decode = stt.plain_wav

    def switch(audio):
        assert side.loaded_model == QWEN3
        stt_registry.load(MOSS, "audiocpp")
        return decode(audio)

    monkeypatch.setattr(stt, "plain_wav", switch)
    with pytest.raises(HTTPException) as error:
        asyncio.run(
            inference._transcribe_audio_result(
                wav_bytes(), QWEN3, "en", False, "audiocpp", temporary = True
            )
        )
    assert error.value.status_code == 409
    assert side.loaded_model == MOSS
    assert len(fake.log("starts.jsonl")) == 2
    assert not fake.bodies


def test_the_server_outlives_the_thread_that_started_it(fake, side):
    """Linux ends a child with the thread that forked it; asyncio.run() above ends its worker threads."""
    starter = threading.Thread(target = side.load, args = (QWEN3,))
    starter.start()
    starter.join()
    with pytest.raises(subprocess.TimeoutExpired):
        side._server.process.wait(1)
    assert side.loaded_model == QWEN3


def test_a_silent_recording_is_not_sent_to_the_model(fake, side, tmp_path):
    path = tmp_path / "silent.wav"
    with wave.open(str(path), "wb") as clip:
        clip.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        clip.writeframes(bytes(5 * 32000))
    result = side.transcribe_path(path, MOSS, "en", timestamps = True)
    assert (result["text"], result["duration"], result["language"]) == ("", 5.0, "en")
    assert not side._server


def test_a_long_silence_is_cut_out_and_the_times_stay_those_of_the_file(fake, side, tmp_path):
    path = tmp_path / "late.wav"
    pcm = np.zeros(60 * 16000, dtype = np.int16)
    pcm[40 * 16000 : 41 * 16000] = pcm[55 * 16000 : 56 * 16000] = 100
    with wave.open(str(path), "wb") as clip:
        clip.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        clip.writeframes(pcm.tobytes())
    sent = []
    post = side._post_details

    def spy(audio, *args, **kwargs):
        with wave.open(str(audio)) as clip:
            sent.append(np.frombuffer(clip.readframes(clip.getnframes()), dtype = np.int16))
        return post(audio, *args, **kwargs)

    side._post_details = spy
    result = side.transcribe_path(path, MOSS, None, timestamps = True)
    assert [(s["start"], s["end"]) for s in result["segments"]] == [(40.12, 41.0), (41.1, 42.0)]
    assert result["text"] == "Hello there. General Kenobi." and result["duration"] == 60.0
    (heard,) = sent
    assert len(heard) == 7 * 16000 and heard[:16000].all() and heard[32000:48000].all()
    assert not heard[16000:32000].any() and not list(stt._stt_tmp_dir().glob("stt-*"))


_CUT = [(40 * 16000, 41 * 16000), (55 * 16000, 56 * 16000)]


@pytest.mark.parametrize(
    "key, heard, meant",
    [
        ("words", (2.0, 2.5), (55.0, 55.5)),
        ("words", (2.0, 2.0), (55.0, 55.0)),
        ("words", (1.92, 2.5), (55.0, 55.5)),
        ("words", (0.5, 1.1), (40.5, 41.0)),
        ("words", (0.5, 2.16), (40.5, 41.0)),
        ("words", (2.5, 3.2), (55.5, 56.0)),
        ("segments", (0.5, 2.16), (40.5, 41.0)),
        ("segments", (0.5, 2.9), (40.5, 55.9)),
        ("speaker_turns", (0.0, 3.0), (40.0, 56.0)),
    ],
)
def test_times_beside_a_cut_go_to_the_part_that_was_heard(key, heard, meant):
    spans = {key: [dict(zip(("start", "end"), heard))]}
    stt._back_on_the_clock(spans, _CUT, 16000)
    assert tuple(spans[key][0].values()) == meant


def test_a_line_across_a_cut_is_split_at_the_silence():
    words = [("ask", 0.2, 0.6), ("not", 0.6, 2.1), ("what", 2.1, 2.5), ("your", 2.5, 2.8)]
    result = {
        "segments": [{"start": 0.2, "end": 2.8, "text": "ask not what your"}],
        "words": [{"word": word, "start": start, "end": end} for word, start, end in words],
    }
    stt._back_on_the_clock(result, _CUT, 16000)
    assert result["segments"] == [
        {"start": 40.2, "end": 41.0, "text": "ask not"},
        {"start": 55.1, "end": 55.8, "text": "what your"},
    ]


def test_the_first_word_of_every_part_keeps_its_time_after_many_cuts():
    parts = [(n * 20 * 16000, n * 20 * 16000 + 160 * (20 + 7 * n)) for n in range(1, 200)]
    begin, words = 0, []
    for start, end in parts:
        words.append({"start": round(begin / 16000, 3), "end": round(begin / 16000 + 0.1, 3)})
        begin += end - start + 16000
    stt._back_on_the_clock({"words": words}, parts, 16000)
    assert [word["start"] for word in words] == [start / 16000 for start, _ in parts]
