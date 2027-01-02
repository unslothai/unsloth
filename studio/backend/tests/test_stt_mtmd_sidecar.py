# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import subprocess
import sys
import threading
import time
from pathlib import Path
import numpy as np
import pytest
from core.inference import stt_mtmd_sidecar as mtmd_mod
from core.inference.stt_mtmd_sidecar import MtmdSttSidecar
from core.inference import stt_ggml_sidecar as ggml_mod


def _shared_setup_1(monkeypatch, spawned):
    made, _, _ = spawned
    sidecar = MtmdSttSidecar(keep_alive_seconds = 0)
    monkeypatch.setattr(MtmdSttSidecar, "_wait_for_server", staticmethod(lambda *a, **k: True))
    sidecar.load("qwen3-asr-0.6b")
    return made, sidecar


def _shared_setup_2(monkeypatch):
    monkeypatch.setattr(
        mtmd_mod, "_decode_audio_bounded", lambda audio, cancel_event = None: b"\x01\x00" * 16000
    )
    monkeypatch.setattr(mtmd_mod, "_pcm_to_wav_bytes", lambda pcm: b"RIFFwav")
    monkeypatch.setattr(MtmdSttSidecar, "_count_prompt_tokens", staticmethod(lambda *a, **k: 20))


class _FakeProcess:
    _next_pid = 9000

    def __init__(self, ignores_sigterm = False):
        _FakeProcess._next_pid += 1
        self.pid = _FakeProcess._next_pid
        self._returncode = None
        self.terminated = False
        self.killed = False
        self.waited = False
        self._ignores_sigterm = ignores_sigterm

    def poll(self):
        return self._returncode

    def terminate(self):
        self.terminated = True
        if not self._ignores_sigterm:
            self._returncode = -15

    def kill(self):
        self.killed = True
        self._returncode = -9

    def wait(self, timeout = None):
        self.waited = True
        if self._returncode is None:
            raise subprocess.TimeoutExpired("llama-server", timeout)
        return self._returncode


@pytest.fixture
def spawned(monkeypatch):
    made = []
    adopted, forgotten = [], []

    def fake_popen(cmd, **kwargs):
        process = _FakeProcess()
        made.append(process)
        return process

    monkeypatch.setattr(mtmd_mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(mtmd_mod, "adopt_pid", adopted.append)
    monkeypatch.setattr(mtmd_mod, "forget_pid", forgotten.append)
    monkeypatch.setattr(mtmd_mod, "ensure_engine_available", lambda: "/bin/llama-server")
    monkeypatch.setattr(mtmd_mod, "_llama_server_child_env", lambda binary: {})
    monkeypatch.setattr(mtmd_mod, "_training_active", lambda: False)
    # Looking for a chat model probes the GPU, and those processes would land in ``made``.
    monkeypatch.setattr("core.inference.audio_device.stt_auto_yields_gpu", lambda *a: False)
    monkeypatch.setattr(
        MtmdSttSidecar, "_ensure_model_downloaded", lambda self, model_id: ("m.gguf", "p.gguf")
    )
    monkeypatch.setattr(MtmdSttSidecar, "_read_server_context", staticmethod(lambda *a, **k: 4096))
    return made, adopted, forgotten


def test_training_preempts_a_startup_before_it_can_publish(spawned, monkeypatch):
    """_process is only set once ready, so training cannot see a startup through it."""
    made, _, forgotten = spawned
    sidecar = MtmdSttSidecar(keep_alive_seconds = 0)
    started = threading.Event()

    def never_ready(
        process,
        port,
        cancel_event = None,
    ):
        started.set()
        while not (cancel_event is not None and cancel_event.is_set()):
            time.sleep(0.01)
        return False

    monkeypatch.setattr(MtmdSttSidecar, "_wait_for_server", staticmethod(never_ready))
    loader = threading.Thread(target = lambda: _swallow(sidecar, "qwen3-asr-0.6b"))
    loader.start()
    try:
        assert started.wait(2), "startup never began"
        assert sidecar.is_loading()
        assert sidecar.cancel_pending_load() is True
        sidecar.wait_for_load_to_settle()
    finally:
        loader.join(timeout = 5)

    assert made[0].terminated, "the starting llama-server was left allocating"
    assert forgotten == [made[0].pid], "a reaped PID must leave the registry"


def test_cancel_pending_load_reports_when_there_is_nothing_to_cancel():
    sidecar = MtmdSttSidecar(keep_alive_seconds = 0)
    assert sidecar.cancel_pending_load() is False


def test_a_child_that_ignores_sigterm_is_killed_not_abandoned(monkeypatch):
    forgotten = []
    monkeypatch.setattr(mtmd_mod, "forget_pid", forgotten.append)
    process = _FakeProcess(ignores_sigterm = True)

    mtmd_mod._reap(process)

    assert process.terminated and process.killed, "SIGTERM alone leaves it holding the GPU"
    assert forgotten == [process.pid]


def test_the_idle_timer_cannot_fire_during_a_long_transcription():
    """Audio can outlast keep-alive; an armed idle timer would kill llama-server mid-request."""
    sidecar = MtmdSttSidecar(keep_alive_seconds = 300)
    with sidecar._lock:
        sidecar._active_requests = 1
        sidecar._schedule_idle_unload_locked()
        assert sidecar._idle_timer is None

        sidecar._active_requests = 0
        sidecar._schedule_idle_unload_locked()
        assert sidecar._idle_timer is not None
        sidecar._cancel_idle_unload_locked()


def test_an_update_blocks_new_dictation_loads(spawned):
    sidecar = MtmdSttSidecar(keep_alive_seconds = 0)
    with sidecar.update_maintenance() as was_active:
        assert was_active is False
        with pytest.raises(mtmd_mod.SttUnavailableError, match = "being updated"):
            sidecar.load("qwen3-asr-0.6b")
    assert sidecar._update_in_progress is False


def test_the_llama_updater_holds_the_dictation_guard(monkeypatch):
    from contextlib import ExitStack, contextmanager

    from utils import llama_cpp_update

    entered, exited = [], []

    class _Sidecar:
        @contextmanager
        def update_maintenance(self):
            entered.append(True)
            try:
                yield True
            finally:
                exited.append(True)

    monkeypatch.setattr("core.inference.stt_mtmd_sidecar.get_mtmd_stt_sidecar", lambda: _Sidecar())
    stack = ExitStack()
    assert llama_cpp_update._block_mtmd_sidecar(stack) is True
    assert entered and not exited, "the guard must be held across the install"
    stack.close()
    assert exited


def test_an_unimportable_sidecar_never_blocks_a_llama_update(monkeypatch):
    from contextlib import ExitStack

    from utils import llama_cpp_update

    def boom():
        raise ImportError("no dictation on this host")

    monkeypatch.setattr("core.inference.stt_mtmd_sidecar.get_mtmd_stt_sidecar", boom)
    assert llama_cpp_update._block_mtmd_sidecar(ExitStack()) is False


def test_a_reaped_download_worker_leaves_the_shutdown_registry(monkeypatch):
    from core.inference import stt_download_worker

    forgotten = []
    monkeypatch.setattr("utils.process_lifetime.forget_pid", forgotten.append)

    class _Worker:
        pid = 4242

        def communicate(self):
            return b"", b"boom"

    assert stt_download_worker.reap_download(_Worker()) == b"boom"
    assert forgotten == [4242], "a PID left adopted can be reused and then signalled"


def _swallow(sidecar, model_id):
    try:
        sidecar.load(model_id)
    except Exception:
        pass


def test_a_switch_to_a_missing_model_keeps_the_working_one(spawned, monkeypatch):
    made, sidecar = _shared_setup_1(monkeypatch, spawned)
    assert sidecar.loaded_model == "qwen3-asr-0.6b"

    def missing(self, model_id):
        raise mtmd_mod.SttModelNotDownloadedError(f"'{model_id}' is not downloaded.")

    monkeypatch.setattr(MtmdSttSidecar, "_ensure_model_downloaded", missing)
    with pytest.raises(mtmd_mod.SttModelNotDownloadedError):
        sidecar.load("qwen3-asr-1.7b")

    assert sidecar.loaded_model == "qwen3-asr-0.6b", "the working server was torn down"
    assert made[0].poll() is None
    sidecar.unload()


def test_path_save_restarts_warm_mtmd_server(spawned, monkeypatch):
    from utils import llama_cpp_path_settings

    made, sidecar = _shared_setup_1(monkeypatch, spawned)
    monkeypatch.setattr(
        llama_cpp_path_settings,
        "_path_revision",
        llama_cpp_path_settings.custom_llama_cpp_path_revision() + 1,
    )

    sidecar.load("qwen3-asr-0.6b")

    assert len(made) == 2
    assert made[0].poll() is not None
    assert sidecar.loaded_model == "qwen3-asr-0.6b"
    sidecar.unload()


def test_a_model_switch_never_kills_a_running_transcription(spawned, monkeypatch):
    made, sidecar = _shared_setup_1(monkeypatch, spawned)
    with sidecar._lock:
        sidecar._active_requests = 1

    with pytest.raises(mtmd_mod.SttModelBusyError):
        sidecar.load("qwen3-asr-1.7b")
    assert made[0].poll() is None, "the in-flight request's server was killed"

    sidecar.load("qwen3-asr-0.6b")
    with sidecar._lock:
        sidecar._active_requests = 0
    sidecar.unload()


def test_a_dead_server_can_still_be_replaced_while_a_request_is_pending(spawned, monkeypatch):
    made, sidecar = _shared_setup_1(monkeypatch, spawned)
    made[0]._returncode = 1
    with sidecar._lock:
        sidecar._active_requests = 1

    sidecar.load("qwen3-asr-1.7b")
    assert sidecar.loaded_model == "qwen3-asr-1.7b"
    with sidecar._lock:
        sidecar._active_requests = 0
    sidecar.unload()


def test_the_output_cap_follows_the_length_of_the_audio():
    budget = mtmd_mod._transcript_token_budget
    # A fixed 2048 truncated anything past roughly ten minutes of speech.
    assert budget(30 * 60) > 2048
    assert budget(1.0) == mtmd_mod._MIN_TRANSCRIPT_TOKENS
    assert budget(None) == mtmd_mod._MIN_TRANSCRIPT_TOKENS
    assert budget(0) == mtmd_mod._MIN_TRANSCRIPT_TOKENS
    assert budget(-5) == mtmd_mod._MIN_TRANSCRIPT_TOKENS
    assert budget(10**6) == mtmd_mod._MAX_TRANSCRIPT_TOKENS
    assert budget(120) > budget(60)


def test_a_prompt_becomes_qwen3_asr_context_in_the_system_turn():
    payload, prefix = mtmd_mod._transcription_payload(
        b"wav", 1.0, "en", " Speaker accent: Chinese-accented English. "
    )
    messages = payload["messages"]
    assert messages[0] == {
        "role": "system",
        "content": "Speaker accent: Chinese-accented English.",
    }
    # The language prefill must still end the turn list.
    assert [m["role"] for m in messages] == ["system", "user", "assistant"]
    assert prefix == messages[-1]["content"] == "language English<asr_text>"
    plain, _ = mtmd_mod._transcription_payload(b"wav", 1.0, None, "  ")
    assert [m["role"] for m in plain["messages"]] == ["user"]


def test_the_engine_is_unavailable_without_pyav(monkeypatch):
    monkeypatch.setattr(mtmd_mod, "find_llama_server_binary", lambda: "/bin/llama-server")
    assert mtmd_mod.is_available() is True

    monkeypatch.setitem(sys.modules, "av", None)
    assert mtmd_mod.is_available() is False


def test_a_training_load_pins_the_projector_off_the_gpu_too(spawned, monkeypatch):
    """-ngl 0 covers the main model only; clip.cpp offloads on its own flag."""
    commands = []

    def capture(cmd, **kwargs):
        commands.append([str(a) for a in cmd])
        return _FakeProcess()

    monkeypatch.setattr(mtmd_mod.subprocess, "Popen", capture)
    monkeypatch.setattr(MtmdSttSidecar, "_wait_for_server", staticmethod(lambda *a, **k: True))
    monkeypatch.setattr(mtmd_mod, "_training_active", lambda: True)

    sidecar = MtmdSttSidecar(keep_alive_seconds = 0)
    sidecar.load("qwen3-asr-0.6b")

    cmd = commands[0]
    assert cmd[cmd.index("-ngl") + 1] == "0"
    assert "--mmproj" in cmd, "the projector is what needs pinning"
    assert cmd[-1] == "--no-mmproj-offload", "last flag wins, so it must be last"
    sidecar.unload()


def test_an_ordinary_load_lets_llama_cpp_fit_the_gpu(spawned, monkeypatch):
    """Pinning every layer on a card that cannot hold them made llama.cpp spill,
    and a fresh dictation took 20-32s. Left to its own fitter it keeps what fits."""
    commands = []

    def capture(cmd, **kwargs):
        commands.append([str(a) for a in cmd])
        return _FakeProcess()

    monkeypatch.setattr(mtmd_mod.subprocess, "Popen", capture)
    monkeypatch.setattr(MtmdSttSidecar, "_wait_for_server", staticmethod(lambda *a, **k: True))
    monkeypatch.setattr(mtmd_mod, "_training_active", lambda: False)

    sidecar = MtmdSttSidecar(keep_alive_seconds = 0)
    sidecar.load("qwen3-asr-0.6b")

    cmd = commands[0]
    assert "-ngl" not in cmd, "a pinned layer count is what spilled on a small card"
    assert "--no-mmproj-offload" not in cmd
    # A dictation never needs the model's 65536-token default, and the bounded
    # context is what leaves room for the weights.
    assert cmd[cmd.index("--ctx-size") + 1] == "4096"
    assert cmd[cmd.index("-fa") + 1] == "on"
    sidecar.unload()


def test_unload_stops_a_startup_instead_of_letting_it_publish(spawned, monkeypatch):
    """_process is unset during startup, so unload must stop the startup or the model returns."""
    made, _, forgotten = spawned
    sidecar = MtmdSttSidecar(keep_alive_seconds = 0)
    started = threading.Event()

    def never_ready(
        process,
        port,
        cancel_event = None,
    ):
        started.set()
        while not (cancel_event is not None and cancel_event.is_set()):
            time.sleep(0.01)
        return False

    monkeypatch.setattr(MtmdSttSidecar, "_wait_for_server", staticmethod(never_ready))
    loader = threading.Thread(target = lambda: _swallow(sidecar, "qwen3-asr-0.6b"))
    loader.start()
    try:
        assert started.wait(2), "startup never began"
        sidecar.unload()
    finally:
        loader.join(timeout = 5)

    assert made[0].terminated, "the starting server survived an explicit unload"
    assert sidecar.loaded_model is None
    assert forgotten == [made[0].pid]


def test_the_cached_lookup_uses_studios_configured_cache(monkeypatch, tmp_path):
    seen = {}

    def fake_download(**kwargs):
        seen.update(kwargs)
        return "/cached/model.gguf"

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    monkeypatch.setattr("core.inference.stt_sidecar._active_hf_hub_cache", lambda: tmp_path)

    assert mtmd_mod._cached_file("qwen3-asr-0.6b", "Qwen3-ASR-0.6B-Q8_0.gguf")
    assert seen["cache_dir"] == str(tmp_path)
    assert seen["local_files_only"] is True


def test_a_server_started_for_training_goes_back_to_the_gpu_after(spawned, monkeypatch):
    """A CPU server started for training must not be reused once training ends."""
    commands = []

    def capture(cmd, **kwargs):
        commands.append([str(a) for a in cmd])
        return _FakeProcess()

    monkeypatch.setattr(mtmd_mod.subprocess, "Popen", capture)
    monkeypatch.setattr(MtmdSttSidecar, "_wait_for_server", staticmethod(lambda *a, **k: True))

    training = {"active": True}
    monkeypatch.setattr(mtmd_mod, "_training_active", lambda: training["active"])
    sidecar = MtmdSttSidecar(keep_alive_seconds = 0)
    sidecar.load("qwen3-asr-0.6b")
    assert commands[0][commands[0].index("-ngl") + 1] == "0"

    sidecar.load("qwen3-asr-0.6b")
    assert len(commands) == 1

    training["active"] = False
    sidecar.load("qwen3-asr-0.6b")
    assert len(commands) == 2, "the CPU-only server was never replaced"
    assert "-ngl" not in commands[1], "the GPU server is fitted, not pinned"
    assert "--no-mmproj-offload" not in commands[1]
    sidecar.unload()


def test_a_running_transcription_outranks_the_offload_upgrade(spawned, monkeypatch):
    commands = []

    def capture(cmd, **kwargs):
        commands.append([str(a) for a in cmd])
        return _FakeProcess()

    monkeypatch.setattr(mtmd_mod.subprocess, "Popen", capture)
    monkeypatch.setattr(MtmdSttSidecar, "_wait_for_server", staticmethod(lambda *a, **k: True))

    training = {"active": True}
    monkeypatch.setattr(mtmd_mod, "_training_active", lambda: training["active"])
    sidecar = MtmdSttSidecar(keep_alive_seconds = 0)
    sidecar.load("qwen3-asr-0.6b")

    training["active"] = False
    with sidecar._lock:
        sidecar._active_requests = 1
    sidecar.load("qwen3-asr-0.6b")
    assert len(commands) == 1, "an in-flight transcription was torn down for an offload change"

    with sidecar._lock:
        sidecar._active_requests = 0
    sidecar.load("qwen3-asr-0.6b")
    assert len(commands) == 2, "the upgrade should happen once the request is done"
    sidecar.unload()


def test_audio_is_never_sent_to_a_server_another_client_swapped_in(spawned, monkeypatch):
    """load() returns before the request slot is taken, so another client can swap the server."""
    sidecar = MtmdSttSidecar(keep_alive_seconds = 0)
    monkeypatch.setattr(MtmdSttSidecar, "_wait_for_server", staticmethod(lambda *a, **k: True))
    _shared_setup_2(monkeypatch)

    posted = []
    monkeypatch.setattr(
        MtmdSttSidecar,
        "_post_transcribe",
        lambda self, port, model_id, wav, seconds = None, **kwargs: posted.append((port, model_id))
        or "hi",
    )

    def swap_after_load(
        self,
        model = None,
        request_cancel_event = None,
    ):
        with self._lock:
            self._process = _FakeProcess()
            self._port = 65000
            self._model_id = "qwen3-asr-1.7b"

    monkeypatch.setattr(MtmdSttSidecar, "load", swap_after_load)
    with pytest.raises(mtmd_mod.SttModelBusyError):
        sidecar.transcribe(b"audio", model = "qwen3-asr-0.6b")
    assert posted == [], "audio went to the model the other client loaded"


def test_a_busy_transcription_is_a_retry_not_a_server_error(monkeypatch):
    import asyncio

    import routes.inference as ri
    from core.inference.stt_sidecar import SttModelBusyError
    from fastapi import HTTPException

    def busy(*args, **kwargs):
        raise SttModelBusyError("The dictation model changed. Try again.")

    monkeypatch.setattr(
        ri, "_stt_sidecar_for", lambda engine: type("S", (), {"transcribe": busy})()
    )
    monkeypatch.setattr(ri, "_resolve_serving_stt_engine", lambda engine: "mtmd")
    # The route loads through the registry first, which would reach the real sidecar.
    monkeypatch.setattr(ri, "_stt_lifecycle", lambda: (lambda *a, **k: None, lambda *a: []))

    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(
            ri._transcribe_audio_bytes(
                b"audio",
                model = "qwen3-asr-0.6b",
                language = None,
                fast = True,
                engine = "mtmd",
            )
        )
    assert excinfo.value.status_code == 409
    assert "Try again" in str(excinfo.value.detail)


def test_dictation_still_works_on_cpu_during_training(spawned, monkeypatch):
    monkeypatch.setattr(MtmdSttSidecar, "_wait_for_server", staticmethod(lambda *a, **k: True))
    monkeypatch.setattr(mtmd_mod, "_training_active", lambda: True)
    _shared_setup_2(monkeypatch)
    monkeypatch.setattr(
        MtmdSttSidecar,
        "_post_transcribe",
        lambda self, port, model_id, wav, seconds = None, **kwargs: "on cpu",
    )

    sidecar = MtmdSttSidecar(keep_alive_seconds = 0)
    result = sidecar.transcribe(b"audio", model = "qwen3-asr-0.6b")
    assert result["text"] == "on cpu"
    sidecar.unload()


def _pcm16_wav(
    seconds: float,
    rate: int = 16000,
    channels: int = 1,
    bits: int = 16,
) -> bytes:
    """A WAV in the exact shape the recorder encodes."""
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(bits // 8)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(rate * seconds))
    return buf.getvalue()


def test_a_recorder_wav_skips_the_decode_round_trip(spawned, monkeypatch):
    """The recorder already sends 16 kHz mono PCM16, so decoding and re-encoding
    it through PyAV was pure overhead on every dictation."""
    sidecar = MtmdSttSidecar(keep_alive_seconds = 0)
    monkeypatch.setattr(MtmdSttSidecar, "_count_prompt_tokens", lambda self, *a, **k: 100)
    monkeypatch.setattr(MtmdSttSidecar, "_wait_for_server", staticmethod(lambda *a, **k: True))

    def should_not_decode(audio, cancel_event = None):
        raise AssertionError("a recorder WAV went through PyAV")

    monkeypatch.setattr(mtmd_mod, "_decode_audio_bounded", should_not_decode)
    monkeypatch.setattr(mtmd_mod, "_pcm_to_wav_bytes", lambda pcm: b"reencoded")
    posted = {}

    def post(
        self,
        port,
        model_id,
        wav,
        seconds = None,
        **kwargs,
    ):
        posted.update(wav = wav, seconds = seconds)
        return "hi"

    monkeypatch.setattr(MtmdSttSidecar, "_post_transcribe", post)

    audio = _pcm16_wav(2.5)
    result = sidecar.transcribe(audio, model = "qwen3-asr-0.6b")

    assert posted["wav"] is audio, "the WAV was re-encoded"
    assert posted["seconds"] == pytest.approx(2.5)
    assert result["duration"] == pytest.approx(2.5)
    sidecar.unload()


def test_long_audio_is_cut_into_windows_that_fit_the_context(spawned, monkeypatch):
    """The server runs a 4096-token context, so a whole long upload cannot be one
    request; each window has to stay well inside it and the text has to join."""
    import numpy as np

    monkeypatch.setattr(MtmdSttSidecar, "_count_prompt_tokens", lambda self, *a, **k: 100)
    monkeypatch.setattr(MtmdSttSidecar, "_wait_for_server", staticmethod(lambda *a, **k: True))
    monkeypatch.setattr(
        mtmd_mod,
        "_decode_audio_bounded",
        lambda audio, cancel_event = None: np.full(150 * 16000, 0.01, dtype = np.float32),
    )
    monkeypatch.setattr(mtmd_mod, "_pcm_to_wav_bytes", lambda pcm: f"wav{len(pcm)}".encode())

    posted = []
    progress = []

    def post(
        self,
        port,
        model_id,
        wav,
        seconds = None,
        **kwargs,
    ):
        posted.append(seconds)
        if kwargs.get("on_progress"):
            kwargs["on_progress"]({"text": f"part{len(posted)}"})
        return f"part{len(posted)}"

    monkeypatch.setattr(MtmdSttSidecar, "_post_transcribe", post)

    sidecar = MtmdSttSidecar(keep_alive_seconds = 0)
    result = sidecar.transcribe(b"audio", model = "qwen3-asr-0.6b", on_progress = progress.append)

    assert len(posted) == 3, posted
    assert all(seconds <= 60 for seconds in posted), posted
    assert sum(posted) == pytest.approx(150.0)
    assert result["text"] == "part1 part2 part3"
    assert result["duration"] == pytest.approx(150.0)
    # A later window's partial carries the windows already finished.
    assert progress[-1]["text"] == "part1 part2 part3"
    sidecar.unload()


def test_keep_alive_rearms_the_timer_only_for_a_live_server(spawned, monkeypatch):
    """Voice typing heartbeats this; it must never spawn a server of its own."""
    commands = []

    def capture(cmd, **kwargs):
        commands.append([str(a) for a in cmd])
        return _FakeProcess()

    monkeypatch.setattr(mtmd_mod.subprocess, "Popen", capture)
    monkeypatch.setattr(MtmdSttSidecar, "_wait_for_server", staticmethod(lambda *a, **k: True))
    monkeypatch.setattr(mtmd_mod, "_training_active", lambda: False)

    sidecar = MtmdSttSidecar(keep_alive_seconds = 300)
    assert sidecar.keep_alive() is False, "nothing was resident to hold"
    assert commands == [], "a heartbeat loaded a model"

    sidecar.load("qwen3-asr-0.6b")
    with sidecar._lock:
        sidecar._cancel_idle_unload_locked()
        assert sidecar._idle_timer is None
    assert sidecar.keep_alive() is True
    assert sidecar._idle_timer is not None, "the idle unload was not pushed back"
    assert len(commands) == 1, "a heartbeat spawned another server"
    sidecar.unload()


# Named cases, not raw bytes: pytest writes the test id into an environment
# variable, and a 96 kB WAV id overflows it. Every case here must miss the fast
# path, so a caller with an unusual WAV still gets the decoder's checks.
@pytest.mark.parametrize(
    "case",
    ["empty", "riff-only", "not-a-wav", "48 kHz", "stereo", "8-bit", "truncated"],
)
def test_anything_else_still_goes_through_the_decoder(case):
    audio = {
        "empty": lambda: b"",
        "riff-only": lambda: b"RIFF",
        "not-a-wav": lambda: b"not a wav at all",
        "48 kHz": lambda: _pcm16_wav(0.25, rate = 48000),
        "stereo": lambda: _pcm16_wav(0.25, channels = 2),
        "8-bit": lambda: _pcm16_wav(0.25, bits = 8),
        "truncated": lambda: _pcm16_wav(0.25)[:-10],
    }[case]()
    assert mtmd_mod._already_pcm16_wav(audio) is None


def test_disconnecting_one_mtmd_request_does_not_kill_its_sibling(monkeypatch):
    monkeypatch.setattr(mtmd_mod, "ensure_engine_available", lambda: None)
    monkeypatch.setattr(MtmdSttSidecar, "_ensure_model_downloaded", lambda *args: None)
    _shared_setup_2(monkeypatch)

    class _AliveProcess:
        terminated = False

        def poll(self):
            return None

        def terminate(self):
            self.terminated = True

    process = _AliveProcess()
    sidecar = MtmdSttSidecar(keep_alive_seconds = 0)
    sidecar._process = process
    sidecar._port = 65000
    sidecar._model_id = "qwen3-asr-0.6b"
    sidecar._context_length = 4096
    monkeypatch.setattr(sidecar, "load", lambda model, **kwargs: None)

    first_cancel = threading.Event()
    second_cancel = threading.Event()
    both_started = threading.Event()
    started_lock = threading.Lock()
    started = 0
    release_second = threading.Event()

    def post(
        _port,
        _model,
        _wav,
        _seconds = None,
        *,
        language = None,
        cancel_event = None,
        payload = None,
    ):
        nonlocal started
        with started_lock:
            started += 1
            if started == 2:
                both_started.set()
        assert both_started.wait(timeout = 5)
        if cancel_event is first_cancel:
            assert first_cancel.wait(timeout = 5)
            raise mtmd_mod.SttTranscriptionCancelledError("Transcription cancelled.")
        assert release_second.wait(timeout = 5)
        return "sibling survived"

    monkeypatch.setattr(sidecar, "_post_transcribe", post)
    results = []
    errors = []

    def run(cancel_event):
        try:
            results.append(
                sidecar.transcribe(b"audio", model = "qwen3-asr-0.6b", cancel_event = cancel_event)[
                    "text"
                ]
            )
        except Exception as exc:
            errors.append(exc)

    first = threading.Thread(target = run, args = (first_cancel,))
    second = threading.Thread(target = run, args = (second_cancel,))
    first.start()
    second.start()
    assert both_started.wait(timeout = 5)
    sidecar.cancel_transcription(first_cancel)
    release_second.set()
    first.join(timeout = 5)
    second.join(timeout = 5)

    assert results == ["sibling survived"]
    assert len(errors) == 1 and isinstance(errors[0], mtmd_mod.SttTranscriptionCancelledError)
    assert process.terminated is False
    assert sidecar._active_requests == 0


def test_mtmd_disconnect_closes_the_request_connection(monkeypatch):
    requested = threading.Event()
    shutdown = threading.Event()

    class _Socket:
        def shutdown(self, _how):
            shutdown.set()

    class _Connection:
        def __init__(self, *args, **kwargs):
            self.sock = _Socket()

        def request(self, *args, **kwargs):
            requested.set()

        def getresponse(self):
            assert shutdown.wait(timeout = 5)
            raise OSError("request connection closed")

        def close(self):
            pass

    monkeypatch.setattr(mtmd_mod.http.client, "HTTPConnection", _Connection)
    sidecar = MtmdSttSidecar()
    cancelled = threading.Event()
    errors = []

    def post():
        try:
            sidecar._post_transcribe(
                65000,
                "qwen3-asr-0.6b",
                b"RIFFwav",
                cancel_event = cancelled,
            )
        except Exception as exc:
            errors.append(exc)

    worker = threading.Thread(target = post)
    worker.start()
    assert requested.wait(timeout = 5)
    cancelled.set()
    worker.join(timeout = 5)

    assert shutdown.is_set()
    assert len(errors) == 1 and isinstance(errors[0], OSError)


def test_mtmd_transcription_rejects_non_success_server_response(monkeypatch):
    class _Response:
        status = 500

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return b'{"error":{"message":"decode failed"}}'

    class _Connection:
        sock = None

        def __init__(self, *args, **kwargs):
            pass

        def request(self, *args, **kwargs):
            pass

        def getresponse(self):
            return _Response()

        def close(self):
            pass

    monkeypatch.setattr(mtmd_mod.http.client, "HTTPConnection", _Connection)

    with pytest.raises(RuntimeError, match = "returned HTTP 500"):
        MtmdSttSidecar()._post_transcribe(
            65000,
            "qwen3-asr-0.6b",
            b"RIFFwav",
        )


def test_mtmd_disconnect_cancels_only_its_owned_startup():
    class _StartingProcess:
        terminated = False

        def poll(self):
            return None

        def terminate(self):
            self.terminated = True

    sidecar = MtmdSttSidecar()
    owner = threading.Event()
    sibling = threading.Event()
    load_cancel = threading.Event()
    process = _StartingProcess()
    sidecar._loading = True
    sidecar._load_cancel_event = load_cancel
    sidecar._load_owner_cancel_event = owner
    sidecar._starting_process = process

    assert sidecar.cancel_transcription(sibling) is True
    assert sibling.is_set()
    assert not load_cancel.is_set()
    assert process.terminated is False

    assert sidecar.cancel_transcription(owner) is True
    assert owner.is_set() and load_cancel.is_set()
    assert process.terminated is True


def test_a_startup_cancelled_for_training_is_retryable_not_unavailable(spawned, monkeypatch):
    """501 reads as a broken runtime; this is ordinary preemption, so 409."""
    sidecar = MtmdSttSidecar(keep_alive_seconds = 0)
    started = threading.Event()
    raised = []

    def never_ready(
        process,
        port,
        cancel_event = None,
    ):
        started.set()
        while not (cancel_event is not None and cancel_event.is_set()):
            time.sleep(0.01)
        return False

    monkeypatch.setattr(MtmdSttSidecar, "_wait_for_server", staticmethod(never_ready))

    def load_and_record():
        try:
            sidecar.load("qwen3-asr-0.6b")
        except Exception as exc:
            raised.append(exc)

    loader = threading.Thread(target = load_and_record)
    loader.start()
    try:
        assert started.wait(2), "startup never began"
        sidecar.cancel_pending_load()
    finally:
        loader.join(timeout = 5)

    assert raised and isinstance(raised[0], mtmd_mod.SttLoadCancelledError)
    assert not isinstance(raised[0], mtmd_mod.SttUnavailableError)


def test_training_that_starts_while_the_old_server_is_reaped_still_pins_the_cpu(
    spawned, monkeypatch
):
    """Reaping can outlast training admission, so offload flags must read training state last."""
    commands = []
    training = {"active": False}
    real_reap = mtmd_mod._reap

    def capture(cmd, **kwargs):
        commands.append([str(a) for a in cmd])
        return _FakeProcess()

    def reap_then_train(process):
        training["active"] = True
        real_reap(process)

    monkeypatch.setattr(mtmd_mod.subprocess, "Popen", capture)
    monkeypatch.setattr(MtmdSttSidecar, "_wait_for_server", staticmethod(lambda *a, **k: True))
    monkeypatch.setattr(mtmd_mod, "_training_active", lambda: training["active"])

    sidecar = MtmdSttSidecar(keep_alive_seconds = 0)
    sidecar.load("qwen3-asr-0.6b")
    assert "-ngl" not in commands[0], "nothing was training yet, so the fitter owns the split"

    monkeypatch.setattr(mtmd_mod, "_reap", reap_then_train)
    sidecar.load("qwen3-asr-1.7b")

    cmd = commands[1]
    assert cmd[cmd.index("-ngl") + 1] == "0", "spawned onto VRAM the training run had claimed"
    assert "--no-mmproj-offload" in cmd, "the projector would still have been offloaded"
    sidecar.unload()


def test_a_load_is_cancellable_before_it_decides_where_to_run(spawned, monkeypatch):
    """Admission after the snapshot must find a load to cancel; _loading is published first."""
    seen = []
    sidecar = MtmdSttSidecar(keep_alive_seconds = 0)

    def training_active():
        seen.append(sidecar.is_loading())
        return False

    monkeypatch.setattr(MtmdSttSidecar, "_wait_for_server", staticmethod(lambda *a, **k: True))
    monkeypatch.setattr(mtmd_mod, "_training_active", training_active)

    sidecar.load("qwen3-asr-0.6b")

    assert seen[-1] is True, "the deciding read happened while nothing could cancel the load"
    sidecar.unload()


class _SlowlyDyingProcess:
    def __init__(self, release: threading.Event):
        self.pid = 4242
        self._release = release
        self._returncode = None

    def poll(self):
        return self._returncode

    def terminate(self):
        pass

    def wait(self, timeout = None):
        if not self._release.wait(timeout = timeout):
            raise subprocess.TimeoutExpired("llama-server", timeout)
        self._returncode = -15
        return self._returncode

    def kill(self):
        self._returncode = -9


def _resident(sidecar: MtmdSttSidecar, process) -> None:
    sidecar._process = process
    sidecar._port = 12345
    sidecar._model_id = "qwen3-asr-0.6b"


def test_status_reads_do_not_block_behind_a_reap(monkeypatch):
    """Status reads must not wait for a reap under _lock; the loop and admission read them."""
    monkeypatch.setattr(mtmd_mod, "forget_pid", lambda pid: None)
    sidecar = MtmdSttSidecar(keep_alive_seconds = 0)
    release = threading.Event()
    _resident(sidecar, _SlowlyDyingProcess(release))

    unloading = threading.Thread(target = sidecar.unload, daemon = True)
    unloading.start()
    try:
        time.sleep(0.2)
        answered = threading.Event()

        def read_status():
            sidecar.loaded_model
            sidecar.device
            sidecar.is_loading()
            answered.set()

        threading.Thread(target = read_status, daemon = True).start()
        assert answered.wait(
            timeout = 5
        ), "a status read blocked behind the reap; the event loop would stall with it"
    finally:
        release.set()
        unloading.join(timeout = 10)


def test_a_reaping_server_stays_visible_to_training_admission(monkeypatch):
    """A reaping server still holds VRAM, so training admission must still see it."""
    monkeypatch.setattr(mtmd_mod, "forget_pid", lambda pid: None)
    sidecar = MtmdSttSidecar(keep_alive_seconds = 0)
    release = threading.Event()
    _resident(sidecar, _SlowlyDyingProcess(release))

    seen = {}

    def unload():
        sidecar.unload()

    unloading = threading.Thread(target = unload, daemon = True)
    unloading.start()
    try:
        time.sleep(0.2)
        seen["model"] = sidecar.loaded_model
        seen["device"] = sidecar.device
    finally:
        release.set()
        unloading.join(timeout = 10)

    assert (
        seen["model"] == "qwen3-asr-0.6b"
    ), "the reaping server read as gone; training admission would miss its VRAM"
    assert seen["device"] == "llama.cpp"
    assert sidecar.loaded_model is None
    assert sidecar._process is None


def test_a_starting_load_is_announced_before_the_probe_and_the_reap():
    """is_loading() must stay True across probe and reap, or training waits instead of cancelling."""
    sidecar = MtmdSttSidecar(keep_alive_seconds = 0)
    probing = threading.Event()
    release = threading.Event()

    def slow_probe(model_id):
        probing.set()
        release.wait(timeout = 10)
        raise RuntimeError("the probe is where the test stops")

    sidecar._ensure_model_downloaded = slow_probe

    def load():
        try:
            sidecar._load_locked("qwen3-asr-0.6b", "llama-server")
        except Exception:
            pass

    loading = threading.Thread(target = load, daemon = True)
    loading.start()
    try:
        assert probing.wait(timeout = 5)
        assert sidecar.is_loading() is True, "the load was not announced before the probe"
        assert sidecar.cancel_pending_load() is True, "training could not cancel this load"
    finally:
        release.set()
        loading.join(timeout = 10)
    assert sidecar.is_loading() is False
    assert sidecar._load_cancel_event is None


def test_device_never_contradicts_the_loaded_model():
    """Mid-publish, _process is set and _model_id is not."""
    sidecar = MtmdSttSidecar(keep_alive_seconds = 0)
    sidecar._process = _SlowlyDyingProcess(threading.Event())
    sidecar._port = 12345
    sidecar._model_id = None
    assert sidecar.loaded_model is None
    assert sidecar.device is None, "the status route would ship a device with no model"


def test_status_reads_do_not_block_during_a_llama_cpp_update():
    """update_maintenance() holds _lock for the whole install; polls continue."""
    sidecar = MtmdSttSidecar(keep_alive_seconds = 0)
    with sidecar.update_maintenance():
        answered = threading.Event()

        def read_status():
            sidecar.loaded_model
            sidecar.is_loading()
            answered.set()

        threading.Thread(target = read_status, daemon = True).start()
        assert answered.wait(
            timeout = 5
        ), "a status read blocked for the length of the llama.cpp install"


def test_ggml_download_drops_its_adopted_pid(monkeypatch, tmp_path):
    """An adopted PID can be reused, and terminate_all would signal whatever inherited it."""
    forgotten = []

    # The session conftest pins HF_HUB_CACHE to the real cache, and _run() writes to it.
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))

    class _Finished:
        pid = 7777
        returncode = 0

        def poll(self):
            return 0

    monkeypatch.setattr(ggml_mod, "_cached_model_path", lambda model_id: None)
    import huggingface_hub

    class _Metadata:
        """_run() refuses revisions that are not 40-char shas."""

        size = 1
        etag = "stub"
        commit_hash = "0" * 40

        def __getattr__(self, _name):
            return None

    monkeypatch.setattr(
        huggingface_hub, "get_hf_file_metadata", lambda *a, **k: _Metadata(), raising = False
    )
    import core.inference.stt_download_worker as worker_mod

    monkeypatch.setattr(worker_mod, "spawn_download", lambda *a, **k: _Finished())
    monkeypatch.setattr(
        worker_mod, "reap_download", lambda process: forgotten.append(process.pid) or b""
    )
    state = ggml_mod._GgmlDownloadState()
    state._run("tiny", None)

    assert forgotten == [7777], "the GGUF download never dropped its adopted PID"


def test_wait_for_server_sleeps_on_a_non_200_success(monkeypatch):
    class _Response:
        status = 204

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    slept = []
    monkeypatch.setattr(mtmd_mod.urllib.request, "urlopen", lambda *a, **k: _Response())
    monkeypatch.setattr(mtmd_mod.time, "sleep", slept.append)
    monkeypatch.setattr(mtmd_mod, "_SERVER_START_TIMEOUT_SECONDS", 0.5)

    class _Alive:
        def poll(self):
            return None

    assert MtmdSttSidecar._wait_for_server(_Alive(), 1234) is False
    assert slept, "the readiness loop spun without sleeping on a non-200 response"


def test_download_probe_is_memoised_then_dropped_when_a_download_ends(monkeypatch):
    mtmd_mod._forget_downloaded_probe()
    calls = []

    def fake_paths(model_id):
        calls.append(model_id)
        return ("m.gguf", "p.gguf")

    monkeypatch.setattr(mtmd_mod, "_cached_model_paths", fake_paths)
    assert mtmd_mod.is_model_downloaded("qwen3-asr-0.6b") is True
    assert mtmd_mod.is_model_downloaded("qwen3-asr-0.6b") is True
    assert len(calls) == 1, "the memo did not spare the second probe"

    mtmd_mod._forget_downloaded_probe("qwen3-asr-0.6b")
    assert mtmd_mod.is_model_downloaded("qwen3-asr-0.6b") is True
    assert len(calls) == 2

    mtmd_mod._forget_downloaded_probe()


def test_download_probe_expires(monkeypatch):
    mtmd_mod._forget_downloaded_probe()
    monkeypatch.setattr(mtmd_mod, "_DOWNLOADED_PROBE_TTL_SECONDS", 0.0)
    calls = []

    def fake_paths(model_id):
        calls.append(model_id)
        return None

    monkeypatch.setattr(mtmd_mod, "_cached_model_paths", fake_paths)
    assert mtmd_mod.is_model_downloaded("qwen3-asr-0.6b") is False
    assert mtmd_mod.is_model_downloaded("qwen3-asr-0.6b") is False
    assert len(calls) == 2, "an expired entry was still served"

    mtmd_mod._forget_downloaded_probe()


def test_an_invalidation_mid_probe_discards_the_stale_answer(monkeypatch):
    """A probe runs outside the lock, so it may finish after a download's invalidation."""
    mtmd_mod._forget_downloaded_probe()

    def probe_then_invalidate(model_id):
        mtmd_mod._forget_downloaded_probe(model_id)
        return None

    monkeypatch.setattr(mtmd_mod, "_cached_model_paths", probe_then_invalidate)
    assert mtmd_mod.is_model_downloaded("qwen3-asr-0.6b") is False
    with mtmd_mod._downloaded_probe_lock:
        assert not any(
            key[0] == "qwen3-asr-0.6b" for key in mtmd_mod._downloaded_probe
        ), "a stale answer was written back over the invalidation"

    monkeypatch.setattr(mtmd_mod, "_cached_model_paths", lambda mid: ("m.gguf", "p.gguf"))
    assert mtmd_mod.is_model_downloaded("qwen3-asr-0.6b") is True
    mtmd_mod._forget_downloaded_probe()


def test_the_entry_is_timestamped_after_the_probe(monkeypatch):
    mtmd_mod._forget_downloaded_probe()
    clock = {"t": 1000.0}
    monkeypatch.setattr(mtmd_mod.time, "monotonic", lambda: clock["t"])

    def slow_probe(model_id):
        clock["t"] += 1.5
        return ("m.gguf", "p.gguf")

    monkeypatch.setattr(mtmd_mod, "_cached_model_paths", slow_probe)
    assert mtmd_mod.is_model_downloaded("qwen3-asr-0.6b") is True

    with mtmd_mod._downloaded_probe_lock:
        (stored_at, _) = next(
            value for key, value in mtmd_mod._downloaded_probe.items() if key[0] == "qwen3-asr-0.6b"
        )
    assert stored_at == 1001.5, "the entry was timestamped before the probe ran"

    clock["t"] += 0.75
    called = []
    monkeypatch.setattr(mtmd_mod, "_cached_model_paths", lambda mid: called.append(mid))
    assert mtmd_mod.is_model_downloaded("qwen3-asr-0.6b") is True
    assert called == [], "the entry expired early and the probe ran again"
    mtmd_mod._forget_downloaded_probe()


def test_unknown_model_is_never_memoised(monkeypatch):
    called = []
    monkeypatch.setattr(mtmd_mod, "_cached_model_paths", lambda model_id: called.append(model_id))
    assert mtmd_mod.is_model_downloaded("not-a-model") is False
    assert called == []


def test_download_status_reports_progress_without_holding_the_lock():
    state = mtmd_mod._MtmdDownloadState()
    observed = []

    def slow_downloaded_bytes(*_args, **_kwargs):
        observed.append(state._lock.acquire(blocking = False))
        if observed[-1]:
            state._lock.release()
        return 1

    state._downloaded_bytes = slow_downloaded_bytes
    state._model_id = "qwen3-asr-0.6b"
    state._thread = threading.Thread(target = lambda: time.sleep(0.5), daemon = True)
    state._thread.start()
    try:
        status = state.status()
    finally:
        state._thread.join(timeout = 5)

    assert status["bytes_done"] == 1
    assert observed == [True], "progress was computed while holding the download lock"


@pytest.mark.parametrize("model_id", sorted(mtmd_mod.MTMD_STT_MODELS))
def test_catalogue_probes_stay_answerable(model_id):
    mtmd_mod._forget_downloaded_probe()
    assert isinstance(mtmd_mod.is_model_downloaded(model_id), bool)
    mtmd_mod._forget_downloaded_probe()


def test_the_dictation_server_gets_a_per_launch_key_that_requests_send(
    spawned, monkeypatch, tmp_path
):
    import utils.paths.storage_roots as roots

    monkeypatch.setattr(roots, "auth_root", lambda: tmp_path)
    monkeypatch.delenv("UNSLOTH_LLAMA_SERVER_API_KEY", raising = False)
    commands, sent = [], []

    def capture(cmd, **kwargs):
        key_file = Path(cmd[cmd.index("--api-key-file") + 1])
        commands.append((list(cmd), key_file.read_text()))
        return _FakeProcess()

    class _Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return b'{"choices":[{"message":{"content":"hi"}}]}'

    class _Connection:
        sock = None

        def __init__(self, *args, **kwargs):
            pass

        def request(
            self,
            method,
            path,
            body = None,
            headers = None,
        ):
            sent.append(headers)

        def getresponse(self):
            return _Response()

        def close(self):
            pass

    monkeypatch.setattr(mtmd_mod.subprocess, "Popen", capture)
    monkeypatch.setattr(MtmdSttSidecar, "_wait_for_server", staticmethod(lambda *a, **k: True))
    monkeypatch.setattr(mtmd_mod.http.client, "HTTPConnection", _Connection)
    sidecar = MtmdSttSidecar(keep_alive_seconds = 0)
    sidecar.load("qwen3-asr-0.6b")
    ((cmd, key),) = commands
    assert cmd[-1] != "--api-key-file" and len(key) > 20
    # llama-server read the key file at startup.
    assert not list(tmp_path.glob("llama_api_key_*"))
    sidecar._post_transcribe(65000, "qwen3-asr-0.6b", b"RIFFwav", api_key = sidecar._api_key)
    assert sent[0]["Authorization"] == f"Bearer {key}"
    sidecar.unload()
    assert sidecar._api_key is None


def test_a_build_without_api_key_file_still_starts_keyless(spawned, monkeypatch):
    from core.inference.llama_cpp import LlamaCppBackend

    commands = []
    monkeypatch.delenv("UNSLOTH_LLAMA_SERVER_API_KEY", raising = False)
    monkeypatch.setattr(
        LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(lambda cls, binary = None: {"supports_api_key_file": False}),
    )
    monkeypatch.setattr(
        mtmd_mod.subprocess, "Popen", lambda cmd, **k: commands.append(list(cmd)) or _FakeProcess()
    )
    monkeypatch.setattr(MtmdSttSidecar, "_wait_for_server", staticmethod(lambda *a, **k: True))
    sidecar = MtmdSttSidecar(keep_alive_seconds = 0)
    sidecar.load("qwen3-asr-0.6b")
    assert "--api-key-file" not in commands[0] and sidecar._api_key is None
    sidecar.unload()


@pytest.mark.parametrize("model_id", ["qwen3-asr-0.6b", "qwen3-asr-1.7b"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "language, expected_language",
    [
        ("en", "English"),
        ("zh", "Chinese"),
        ("en-GB", "English"),
        ("cmn-Hans", "Chinese"),
        (None, None),
        ("auto", None),
        ("", None),
        ("xx", None),
    ],
)
def test_requested_language_reaches_the_decoder(
    spawned, monkeypatch, model_id, stream, language, expected_language
):
    import json

    _shared_setup_2(monkeypatch)
    monkeypatch.setattr(MtmdSttSidecar, "_wait_for_server", staticmethod(lambda *a, **k: True))
    sent, progress = [], []
    # llama-server returns only newly generated text for an assistant prefill.
    chunks = ["Hello ", "world"]
    if expected_language is None:
        chunks.insert(0, "language English<asr_text>")

    class _Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content": "".join(chunks)}}]}).encode()

        def __iter__(self):
            for chunk in chunks:
                event = {"choices": [{"delta": {"content": chunk}, "finish_reason": None}]}
                yield b"data: " + json.dumps(event).encode() + b"\n"
            yield b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n'
            yield b"data: [DONE]\n"

    class _Connection:
        def __init__(self, *args, **kwargs):
            pass

        def request(
            self,
            method,
            path,
            body = None,
            headers = None,
        ):
            assert method == "POST" and path == "/v1/chat/completions"
            sent.append(json.loads(body))

        def getresponse(self):
            return _Response()

        def close(self):
            pass

    monkeypatch.setattr(mtmd_mod.http.client, "HTTPConnection", _Connection)
    sidecar = MtmdSttSidecar(keep_alive_seconds = 0)
    try:
        result = sidecar.transcribe(
            b"audio",
            model = model_id,
            language = language,
            on_progress = progress.append if stream else None,
        )
    finally:
        sidecar.unload()

    assert result["text"] == "Hello world"
    *checks, payload = sent
    assert len(checks) == (1 if expected_language else 0)
    for check in checks:
        assert [m["role"] for m in check["messages"]] == ["user"]
        assert "continue_final_message" not in check and check["max_tokens"] < 10
    assert payload.get("stream", False) is stream
    assert payload["messages"][0]["role"] == "user"
    assistant_messages = [m for m in payload["messages"] if m["role"] == "assistant"]
    if expected_language is None:
        assert assistant_messages == []
        assert "continue_final_message" not in payload and "add_generation_prompt" not in payload
    else:
        assert assistant_messages == [
            {"role": "assistant", "content": f"language {expected_language}<asr_text>"}
        ]
        assert payload["continue_final_message"] is True
        assert payload["add_generation_prompt"] is False
    if stream:
        assert progress, "prefilled responses still need to publish transcription progress"
        assert progress[-1] == {"text": "Hello world"}
        assert all("language " not in event["text"] for event in progress)


def test_a_one_sample_recording_never_reaches_llama_server(monkeypatch):
    """mtmd aborts llama-server on a one-sample clip."""
    import numpy as np
    from core.inference.stt_sidecar import SttAudioDecodeError

    sidecar = MtmdSttSidecar(keep_alive_seconds = 0)
    monkeypatch.setattr(mtmd_mod, "ensure_engine_available", lambda: "/bin/llama-server")
    monkeypatch.setattr(
        MtmdSttSidecar, "_ensure_model_downloaded", lambda self, model_id: ("m.gguf", "p.gguf")
    )
    monkeypatch.setattr(
        mtmd_mod, "_decode_audio_bounded", lambda audio, cancel_event = None: np.zeros(1, np.float32)
    )
    loads = []
    monkeypatch.setattr(MtmdSttSidecar, "load", lambda self, *a, **k: loads.append(a))
    with pytest.raises(SttAudioDecodeError, match = "too short"):
        sidecar.transcribe(b"RIFF", model = "qwen3-asr-0.6b")
    assert loads == []


@pytest.mark.parametrize(
    "answer, expected",
    [
        ((200, "language None<asr_text>"), ""),
        ((200, "language English<asr_text>Yes"), "made up"),
        ((500, None), "made up"),
        (OSError("connection reset"), "made up"),
    ],
)
def test_only_a_no_speech_answer_skips_the_transcription(spawned, monkeypatch, answer, expected):
    _shared_setup_2(monkeypatch)
    monkeypatch.setattr(MtmdSttSidecar, "_wait_for_server", staticmethod(lambda *a, **k: True))
    asked = []

    def server_json(
        port,
        path,
        payload = None,
        **_kwargs,
    ):
        if path != "/v1/chat/completions":
            return 404, {}
        asked.append(payload)
        if isinstance(answer, Exception):
            raise answer
        status, content = answer
        return status, {"choices": [{"message": {"content": content}}]}

    monkeypatch.setattr(MtmdSttSidecar, "_server_json", staticmethod(server_json))
    monkeypatch.setattr(MtmdSttSidecar, "_count_prompt_tokens", lambda *a, **k: 10)
    sidecar = MtmdSttSidecar(keep_alive_seconds = 0)
    monkeypatch.setattr(sidecar, "_post_transcribe", lambda *a, **k: "made up")
    try:
        result = sidecar.transcribe(
            b"audio", model = "qwen3-asr-0.6b", language = "en", prompt = "Vocabulary: Unsloth."
        )
    finally:
        sidecar.unload()
    assert result["text"] == expected
    # Any other turns would miss the prompt cache.
    assert [m["role"] for m in asked[0]["messages"]] == ["system", "user"]


@pytest.mark.parametrize("overlap", ["borrow", "startup", "after-load", "decode"])
def test_edit_during_auto_resize_preserves_ownership(spawned, monkeypatch, overlap):
    from concurrent.futures import ThreadPoolExecutor
    from core.inference import stt_registry

    made, _, _ = spawned
    side = MtmdSttSidecar(keep_alive_seconds = 0)
    model = "qwen3-asr-0.6b"
    monkeypatch.setattr(stt_registry, "STT_ENGINES", ("mtmd",))
    monkeypatch.setattr(stt_registry, "sidecar_for", lambda _: side)
    monkeypatch.setattr(stt_registry, "_model_is_downloaded", lambda *_: True)
    _shared_setup_2(monkeypatch)
    # Without a token counter, Auto restarts with the full context.
    monkeypatch.setattr(side, "_count_prompt_tokens", lambda *a, **k: None)
    monkeypatch.setattr(side, "_post_transcribe", lambda *a, **k: "hello")
    monkeypatch.setattr(side, "_hears_speech", lambda *a, **k: True)
    contexts = iter([4096, 65536])
    monkeypatch.setattr(side, "_read_server_context", lambda *a, **k: next(contexts))
    resizing, joining = threading.Event(), threading.Event()

    def ready(*args):
        if len(made) == 2:
            resizing.set()
            assert joining.wait(5)
        return True

    monkeypatch.setattr(side, "_wait_for_server", ready)
    preloaded = overlap == "borrow"
    first = stt_registry.load(model, "mtmd", temporary = not preloaded)
    load = side.load

    start = threading.Event()

    def transcribe():
        assert start.wait(5)
        return side.transcribe(b"audio", model, preloaded = True)

    def join(*args, **kwargs):
        if overlap in ("after-load", "decode"):
            result = load(*args, **kwargs)
            start.set()
            assert resizing.wait(5)
            return result
        start.set()
        assert resizing.wait(5)
        joining.set()
        return load(*args, **kwargs)

    monkeypatch.setattr(side, "load", join)
    with ThreadPoolExecutor(max_workers = 2) as pool:
        worker = pool.submit(transcribe)
        if preloaded:
            # Start the resize immediately after a lock-free loading check, if made.
            is_loading = side.is_loading

            def check():
                result = is_loading()
                start.set()
                assert resizing.wait(5)
                return result

            monkeypatch.setattr(side, "is_loading", check)
        elif overlap == "startup":
            start.set()
            assert resizing.wait(5)
        second = stt_registry.load(model, "mtmd", temporary = True)
        if overlap == "decode":
            # The worker is intentionally absent until the resize finishes.
            from concurrent.futures import TimeoutError

            edit = pool.submit(side.transcribe, b"audio", model, preloaded = True)
            try:
                with pytest.raises(TimeoutError):
                    edit.result(timeout = 0.2)
            finally:
                joining.set()
            assert edit.result(timeout = 5)["text"] == "hello"
        else:
            joining.set()
        assert worker.result(timeout = 5)["text"] == "hello"
    if first is not None:
        first()
    assert side.loaded_model == model
    assert side.transcribe(b"audio", model, preloaded = True)["text"] == "hello"
    if second is not None:
        second()
    assert side.loaded_model == (model if preloaded else None)


@pytest.mark.parametrize("dtype", [np.int16, np.float32])
def test_long_silence_is_not_sent_to_the_model(spawned, monkeypatch, dtype):
    audio = np.zeros(60 * 16000, dtype)
    decoded = memoryview(audio) if dtype == np.int16 else audio
    monkeypatch.setattr(mtmd_mod, "_decode_audio_bounded", lambda *_a: decoded)
    monkeypatch.setattr(MtmdSttSidecar, "_wait_for_server", staticmethod(lambda *a, **k: True))
    monkeypatch.setattr(MtmdSttSidecar, "_count_prompt_tokens", lambda *a, **k: 10)
    monkeypatch.setattr(MtmdSttSidecar, "_hears_speech", lambda *a, **k: True)
    sidecar, sent = MtmdSttSidecar(keep_alive_seconds = 0), []

    def post(_port, _model, wav, seconds, **_kwargs):
        sent.append((len(wav) - 44, seconds))
        return "Hello."

    monkeypatch.setattr(sidecar, "_post_transcribe", post)
    try:
        result = sidecar.transcribe(b"audio", model = "qwen3-asr-0.6b", language = "en")
        assert (result["text"], result["duration"]) == ("", 60.0) and not sent
        audio[20 * 16000 : 22 * 16000] = audio[45 * 16000 : 46 * 16000] = 1
        result = sidecar.transcribe(b"audio", model = "qwen3-asr-0.6b", language = "en")
        assert (result["text"], result["duration"]) == ("Hello.", 60.0)
        assert sent == [(3 * 32000, 3.0)]
    finally:
        sidecar.unload()
