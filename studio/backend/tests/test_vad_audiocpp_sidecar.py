# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import threading
from types import SimpleNamespace

import pytest

from core.inference import clip_audiocpp_sidecar as clip
from core.inference import audio_cpp_models as acm
from core.inference import vad_audiocpp_sidecar as vad

PULSEVAD = f"{acm.AUDIO_CPP_REPO}/PulseVAD-GGUF"


def test_segments_are_reported_in_seconds_with_the_voiced_total():
    result = vad.segments_from_result(
        {
            "segments": [
                {"start_sample": 1600, "end_sample": 8000, "confidence": 0.9},
                {"start_sample": 9600, "end_sample": 9600},
                {"start_sample": 16000, "end_sample": 24000},
            ],
            "sample_rate": 16000,
        },
        fallback_rate = 8000,
    )
    assert result["sample_rate"] == 16000
    assert [(s["start_s"], s["end_s"]) for s in result["segments"]] == [(0.1, 0.5), (1.0, 1.5)]
    assert result["speech_ms"] == 900.0


def test_a_clip_with_no_segments_has_no_speech():
    result = vad.segments_from_result({"timing": {"wall_ms": 3.0}}, fallback_rate = 16000)
    assert result == {"segments": [], "speech_ms": 0.0, "sample_rate": 16000}


def test_the_default_detector_is_the_earshot_copy_that_ships_with_studio():
    assert vad.DEFAULT_VAD_MODEL == "builtin/earshot-vad"
    model = vad.resolve_vad_model(None)
    assert (model.family, model.task, model.server_task) == ("earshot_vad", "vad", "vad")
    assert model.is_package and model.repo_id is None
    assert (vad._ASSETS / "earshot_vad" / "earshot_vad.safetensors").stat().st_size > 40_000
    assert model.local_path == str(vad._ASSETS / "earshot_vad")
    assert acm.family_policy("pulsevad").task == "vad"


def test_the_weights_studio_ships_are_not_git_ignored():
    """``*.safetensors`` is git-ignored repo-wide; the detector needs the exception."""
    import subprocess

    weights = vad._ASSETS / "earshot_vad" / "earshot_vad.safetensors"
    try:
        check = subprocess.run(
            ["git", "check-ignore", "-q", weights.name],
            cwd = weights.parent,
            capture_output = True,
            timeout = 30,
        )
    except (OSError, subprocess.TimeoutExpired):
        pytest.skip("git is not available")
    if check.returncode not in (0, 1):
        pytest.skip("not a git checkout")
    assert check.returncode == 1


def test_a_builtin_detector_loads_on_the_cpu_with_nothing_to_download(monkeypatch):
    from core.inference import audio_cpp_backend

    monkeypatch.setattr(
        audio_cpp_backend.AudioCppBackend,
        "_download_missing",
        staticmethod(lambda *a: pytest.fail("downloaded")),
    )
    monkeypatch.setattr(
        clip.audio_cpp_files, "materialize", lambda e: pytest.fail("read the Hub cache")
    )
    launched = []

    def start(
        model,
        path,
        force_cpu = False,
        max_threads = None,
    ):
        launched.append((model.family, path, force_cpu))
        return SimpleNamespace(process = SimpleNamespace(poll = lambda: None), stop = lambda: None)

    monkeypatch.setattr(clip.AudioCppServer, "start", staticmethod(start))
    sidecar = vad.AudioCppVadSidecar()

    assert sidecar.download(None) == "builtin/earshot-vad"
    assert sidecar.load(None) == "builtin/earshot-vad"
    assert launched == [("earshot_vad", str(vad._ASSETS / "earshot_vad"), True)]
    listed = {d["id"]: d for d in sidecar.status()["detectors"]}
    assert listed["builtin/earshot-vad"] == {
        "id": "builtin/earshot-vad",
        "label": "Earshot VAD",
        "available": True,
    }
    monkeypatch.setattr(vad, "resolve_vad_model", lambda *a, **k: pytest.fail("resolved again"))
    assert sidecar.load("Builtin/Earshot-VAD") == "builtin/earshot-vad"
    assert len(launched) == 1


def test_status_answers_while_a_clip_check_holds_the_lock():
    import threading

    sidecar = vad.AudioCppVadSidecar()
    answered = []
    with sidecar._lock:
        reader = threading.Thread(target = lambda: answered.append(sidecar.status()))
        reader.start()
        reader.join(timeout = 10)
    assert answered and answered[0]["default_model"] == "builtin/earshot-vad"
    assert answered[0]["loaded_model"] is None


@pytest.mark.parametrize(
    "model, gated",
    [
        (None, None),
        ("builtin/earshot-vad", None),
        ("Builtin/Silero-VAD", None),
        ("builtin/no-such-detector", None),
        (PULSEVAD, acm.AUDIO_CPP_REPO),
    ],
)
def test_model_access_gates_hub_detectors_only(monkeypatch, model, gated):
    import asyncio

    from routes import inference

    asked = []
    monkeypatch.setattr(inference.account_access, "managed_account", lambda: True)
    monkeypatch.setattr(inference.account_access, "require_model_access", asked.append)
    asyncio.run(inference._require_vad_model_access(model))
    assert asked == ([gated] if gated else [])


def test_only_vad_models_resolve(monkeypatch):
    kokoro = acm.family_policy("kokoro_tts")
    fake = acm.AudioCppModel(
        id = f"{acm.AUDIO_CPP_REPO}/Kokoro-82M-GGUF",
        repo_id = acm.AUDIO_CPP_REPO,
        folder = "Kokoro-82M-GGUF",
        display_name = "Kokoro-82M-GGUF",
        family = kokoro.family,
        task = kokoro.task,
        server_task = kokoro.default_server_task,
        variant = acm.AudioCppVariant("Q8_0", (), "x.gguf"),
        variants = (),
        default_variant = "Q8_0",
    )
    monkeypatch.setattr(clip, "resolve", lambda *a, **k: fake)
    with pytest.raises(vad.ClipError, match = "not a voice activity detection model"):
        vad.resolve_vad_model(fake.id)
    with pytest.raises(vad.ClipError, match = "not an audio GGUF"):
        vad.resolve_vad_model("not a model id at all!!")


def test_a_load_right_after_a_download_finds_the_model_it_fetched(monkeypatch, tmp_path):
    from core.inference import audio_cpp_backend, stt_sidecar
    from utils import hf_cache_settings

    hub = [acm.RepoFile("PulseVAD-GGUF/pulsevad.gguf", 1024)]
    cache = []

    def list_files(
        repo_id,
        folder = "",
        hf_token = None,
        *,
        network = True,
    ):
        return (list(hub), True) if network else (list(cache), False)

    def download_missing(entry, hf_token):
        cache[:] = hub
        return True

    launched = []

    def start(
        model,
        path,
        force_cpu = False,
        max_threads = None,
    ):
        launched.append((model.id, path, force_cpu))
        return SimpleNamespace(process = SimpleNamespace(poll = lambda: None), stop = lambda: None)

    acm.forget()
    monkeypatch.setattr(hf_cache_settings, "active_hf_hub_cache", lambda: str(tmp_path))
    monkeypatch.setattr(acm, "list_files", list_files)
    monkeypatch.setattr(acm, "read_remote_header", lambda *a, **k: None)
    monkeypatch.setattr(
        audio_cpp_backend.AudioCppBackend, "_download_missing", staticmethod(download_missing)
    )
    monkeypatch.setattr(clip.audio_cpp_files, "materialize", lambda e: "pulsevad.gguf")
    monkeypatch.setattr(clip.AudioCppServer, "start", staticmethod(start))
    monkeypatch.setattr(stt_sidecar, "_training_active", lambda: False)
    sidecar = vad.AudioCppVadSidecar()

    with pytest.raises(clip.ClipModelNotDownloadedError):
        sidecar.load(PULSEVAD)
    assert sidecar.download(PULSEVAD) == PULSEVAD
    assert sidecar.load(PULSEVAD) == PULSEVAD
    assert sidecar.loaded_model == PULSEVAD
    assert launched == [(PULSEVAD, "pulsevad.gguf", True)]


def test_a_detect_keeps_the_server_it_loaded_until_the_run_ends(monkeypatch):
    import io
    import threading
    import wave

    from core.inference import stt_sidecar

    monkeypatch.setattr(
        vad,
        "resolve_vad_model",
        lambda *a, **k: SimpleNamespace(id = "pulsevad", display_name = "PulseVAD"),
    )
    monkeypatch.setattr(clip.audio_cpp_files, "materialize", lambda e: "pulsevad.gguf")
    monkeypatch.setattr(stt_sidecar, "_training_active", lambda: False)
    in_run = threading.Event()
    answer = threading.Event()
    stopped = []

    class Server:
        model_id = "pulsevad"
        process = SimpleNamespace(poll = lambda: None)

        def post_json(self, path, body, timeout):
            in_run.set()
            answer.wait(10)
            return 200, b'{"segments": [], "sample_rate": 16000}'

        def stop(self):
            stopped.append(True)

    monkeypatch.setattr(clip.AudioCppServer, "start", staticmethod(lambda *a, **k: Server()))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 1600)
    sidecar = vad.AudioCppVadSidecar()
    detected, unloaded = [], []
    clip_thread = threading.Thread(
        target = lambda: detected.append(sidecar.detect(buf.getvalue(), "pulsevad"))
    )
    unload_thread = None
    clip_thread.start()
    try:
        assert in_run.wait(10)
        unload_thread = threading.Thread(target = lambda: unloaded.append(sidecar.unload()))
        unload_thread.start()
        unload_thread.join(timeout = 0.5)
        assert unload_thread.is_alive()
        assert stopped == []
    finally:
        answer.set()
        clip_thread.join(10)
        if unload_thread is not None:
            unload_thread.join(10)
    assert detected[0]["model"] == "pulsevad"
    assert detected[0]["bars"] == {"utterance_ms": 300.0, "barge_ms": 200.0}
    assert unloaded == [True]
    assert stopped == [True]


def test_a_download_resolves_the_repo_with_the_callers_token(monkeypatch):
    from core.inference import audio_cpp_backend

    seen: list = []
    entry = SimpleNamespace(id = "org/private-vad-GGUF")

    def _resolve(
        model,
        *,
        network = False,
        hf_token = None,
    ):
        seen.append(("resolve", hf_token))
        return entry

    monkeypatch.setattr(vad, "resolve_vad_model", _resolve)
    monkeypatch.setattr(
        audio_cpp_backend.AudioCppBackend,
        "_download_missing",
        staticmethod(lambda e, token: seen.append(("download", token))),
    )
    from core.inference import clip_audiocpp_sidecar

    monkeypatch.setattr(
        clip_audiocpp_sidecar,
        "forget",
        lambda identifier = None: seen.append(("forget", identifier)),
    )
    monkeypatch.setattr(vad.AudioCppVadSidecar, "__init__", lambda self: None)
    sidecar = vad.AudioCppVadSidecar()
    assert sidecar.download("org/private-vad-GGUF", "hf_secret") == "org/private-vad-GGUF"
    assert seen == [
        ("resolve", "hf_secret"),
        ("download", "hf_secret"),
        ("forget", "org/private-vad-GGUF"),
    ]


def test_a_detector_refused_during_an_audio_runtime_update_is_retryable():
    from core.inference import audio_cpp_server
    from core.inference.clip_audiocpp_sidecar import ClipUnavailableError
    from routes import inference

    audio_cpp_server.UPDATE_IN_PROGRESS.set()
    try:
        err = ClipUnavailableError("updating")
        assert inference._clip_http_error(err, "VAD").status_code == 503
    finally:
        audio_cpp_server.UPDATE_IN_PROGRESS.clear()
    assert inference._clip_http_error(ClipUnavailableError("no runtime"), "VAD").status_code == 501


def test_no_detector_starts_while_the_audio_runtime_is_being_replaced(monkeypatch):
    from core.inference import audio_cpp_server

    touched = []
    monkeypatch.setattr(vad, "resolve_vad_model", lambda *a, **k: touched.append("resolve"))
    monkeypatch.setattr(clip.audio_cpp_files, "materialize", lambda e: touched.append("files"))
    audio_cpp_server.UPDATE_IN_PROGRESS.set()
    try:
        with pytest.raises(clip.ClipUnavailableError, match = "being updated"):
            vad.AudioCppVadSidecar().load(PULSEVAD)
    finally:
        audio_cpp_server.UPDATE_IN_PROGRESS.clear()
    assert touched == []


def test_the_detector_starts_on_the_cpu(monkeypatch):
    # GPU memory it held would outlive Voice for training and chat: nothing frees the detector there.
    entry = SimpleNamespace(id = PULSEVAD, display_name = "PulseVAD")
    calls = []
    monkeypatch.setattr(vad, "resolve_vad_model", lambda *a, **k: entry)
    monkeypatch.setattr(clip.audio_cpp_files, "materialize", lambda e: "/models/pulsevad")
    monkeypatch.setattr(
        clip.AudioCppServer, "start", classmethod(lambda cls, *a, **k: calls.append(k) or object())
    )
    assert vad.AudioCppVadSidecar().load(PULSEVAD) == entry.id
    assert [c["force_cpu"] for c in calls] == [True]


def test_status_reports_a_load_in_progress_without_waiting_on_it(monkeypatch):
    entry = SimpleNamespace(id = PULSEVAD, display_name = "PulseVAD")
    sidecar = vad.AudioCppVadSidecar()
    seen = []

    def start(cls, *a, **k):
        # Another thread, so a status() that took the sidecar lock would block here.
        worker = threading.Thread(target = lambda: seen.append(sidecar.status()["loading"]))
        worker.start()
        worker.join(timeout = 5)
        seen.append(sidecar.is_loading())
        return SimpleNamespace(process = SimpleNamespace(poll = lambda: None))

    monkeypatch.setattr(vad, "resolve_vad_model", lambda *a, **k: entry)
    monkeypatch.setattr(clip.audio_cpp_files, "materialize", lambda e: "/models/pulsevad")
    monkeypatch.setattr(clip, "find_audio_cpp_server_binary", lambda: None)
    monkeypatch.setattr(vad, "find_audio_cpp_server_binary", lambda: None)
    monkeypatch.setattr(clip.AudioCppServer, "start", classmethod(start))
    assert sidecar.load(PULSEVAD) == entry.id
    assert seen == [entry.id, True]
    assert not sidecar.is_loading() and sidecar.status()["loaded_model"] == entry.id


def _detector(key):
    return SimpleNamespace(
        id = PULSEVAD,
        display_name = "PulseVAD",
        task = "vad",
        unsupported = None,
        variant = SimpleNamespace(key = key),
    )


def test_another_file_of_the_loaded_detector_replaces_it(monkeypatch):
    started = []

    def start(cls, entry, *a, **k):
        started.append(entry.variant.key)
        return SimpleNamespace(process = SimpleNamespace(poll = lambda: None), stop = lambda: None)

    monkeypatch.setattr(
        vad, "resolve_vad_model", lambda model, **k: _detector(model.partition(":")[2])
    )
    monkeypatch.setattr(clip.audio_cpp_files, "materialize", lambda e: "/models/pulsevad")
    monkeypatch.setattr(clip.AudioCppServer, "start", classmethod(start))
    sidecar = vad.AudioCppVadSidecar()
    for key in ("2.1k/F32", "81k/F32", "81k/F32"):
        sidecar.load(f"{PULSEVAD}:{key}")
    assert started == ["2.1k/F32", "81k/F32"]


def test_a_picked_detector_file_not_downloaded_yet_can_be_fetched(monkeypatch):
    def require(entry, task):
        if entry.variant.key != "2.1k/F32":
            raise acm.AudioCppModelError("no such variant")

    monkeypatch.setattr(
        clip, "resolve", lambda base, variant, *a, **k: _detector(variant or "2.1k/F32")
    )
    monkeypatch.setattr(clip, "require_runnable", require)
    with pytest.raises(clip.ClipModelNotDownloadedError):
        vad.resolve_vad_model(f"{PULSEVAD}:81k/F32")
    with pytest.raises(clip.ClipError) as refused:
        vad.resolve_vad_model(f"{PULSEVAD}:81k/F32", network = True)
    assert not isinstance(refused.value, clip.ClipModelNotDownloadedError)
