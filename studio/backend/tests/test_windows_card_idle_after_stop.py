# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import http.server
import json
import os
import subprocess
import sys
import threading
import time
import types
from collections import Counter

import httpx
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import run  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402
from utils import gpu_stop, process_lifetime  # noqa: E402


@pytest.fixture(autouse = True)
def _windows_nvidia(monkeypatch):
    calls = []
    monkeypatch.setattr(gpu_stop, "card_can_stay_busy", lambda: True)
    monkeypatch.setattr(gpu_stop, "wake_card", lambda: calls.append(time.monotonic()) or True)
    monkeypatch.setattr(gpu_stop, "_working", Counter())
    monkeypatch.setattr(gpu_stop, "_closing_until", None)
    monkeypatch.setattr(process_lifetime, "is_process_shutting_down", lambda: False)
    return calls


class _Server:
    def __init__(
        self,
        busy_s = 0.0,
        status = 200,
    ):
        self.idle_at = time.monotonic() + busy_s
        self.asked = 0
        owner = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                owner.asked += 1
                body = json.dumps(
                    [{"id": 0, "is_processing": time.monotonic() < owner.idle_at}]
                ).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.http = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        threading.Thread(target = self.http.serve_forever, daemon = True).start()
        self.child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.ended_at = None
        terminate = self.child.terminate

        def _terminate():
            self.ended_at = self.ended_at or time.monotonic()
            terminate()

        self.child.terminate = _terminate
        self.llama = LlamaCppBackend.__new__(LlamaCppBackend)
        self.llama._process = self.child
        self.llama._port = self.http.server_address[1]
        self.llama._healthy = True
        self.llama._owns_pidfile = False
        self.llama._api_key = None

    def close(self):
        self.http.shutdown()
        self.http.server_close()
        if self.child.poll() is None:
            self.child.kill()
        self.child.wait()


@pytest.fixture
def server():
    made = []

    def _make(**kwargs):
        made.append(_Server(**kwargs))
        return made[-1]

    yield _make
    for one in made:
        one.close()


@pytest.mark.parametrize("teardown", [True, False])
def test_a_writing_server_is_idle_before_it_is_ended(server, _windows_nvidia, teardown):
    s = server(busy_s = 0.5)
    s.llama._kill_process(teardown = teardown)
    assert s.ended_at >= s.idle_at + 0.2, "ended while the keep-alive kernel still ran"
    assert s.child.poll() is not None
    assert not _windows_nvidia


def test_a_server_that_does_not_finish_is_ended_and_the_card_opened(server, monkeypatch):
    s = server(busy_s = 60)
    ended = []
    monkeypatch.setattr(gpu_stop, "wake_card", lambda: ended.append(s.child.poll() is not None))
    start = time.monotonic()
    s.llama._kill_process(teardown = True)
    assert gpu_stop.IDLE_BUDGET_S - 0.5 < s.ended_at - start < 20
    assert ended == [True], "the card is opened once, after the server is gone"


def test_an_idle_server_is_ended_at_once(server, _windows_nvidia):
    s = server()
    s.llama._last_reply_ended = (s.child, time.monotonic() - 5)
    s.llama._kill_process(teardown = True)
    assert s.asked == 1 and s.ended_at
    assert not _windows_nvidia


def test_a_reply_that_just_ended_still_gets_the_keep_alive_time(server):
    s = server()
    ended = time.monotonic()
    s.llama._last_reply_ended = (s.child, ended)
    s.llama._kill_process()
    assert s.ended_at >= ended + 0.2


def test_a_server_without_slots_is_ended_and_the_card_opened(server, _windows_nvidia):
    s = server(status = 501)
    s.llama._kill_process()
    assert s.asked == 1
    assert len(_windows_nvidia) == 1


def test_nothing_changes_elsewhere(server, monkeypatch, _windows_nvidia):
    monkeypatch.setattr(gpu_stop, "card_can_stay_busy", lambda: False)
    s = server(busy_s = 60)
    s.llama._kill_process(teardown = True)
    assert s.asked == 0 and s.ended_at
    assert not _windows_nvidia


def test_a_loading_server_is_not_waited_for(server, _windows_nvidia):
    s = server(busy_s = 60)
    s.llama._healthy = False
    s.llama._kill_process()
    assert s.asked == 0 and not _windows_nvidia


def test_servers_ended_by_one_close_share_the_wait(server, monkeypatch, _windows_nvidia):
    monkeypatch.setattr(process_lifetime, "is_process_shutting_down", lambda: True)
    servers = [server(busy_s = 60) for _ in range(3)]
    start = time.monotonic()
    for i, s in enumerate(servers):
        s.llama._kill_process(teardown = i == 0)  # the extra models are only unloaded
    assert servers[-1].ended_at - start < 2 * gpu_stop.IDLE_BUDGET_S
    assert len(_windows_nvidia) == 3


def test_closing_studio_ends_the_chats_as_interrupted_on_every_system(monkeypatch):
    from core.inference.chat_generation_runs import ChatGenerationSupervisor

    monkeypatch.setattr(gpu_stop, "card_can_stay_busy", lambda: False)
    supervisor = ChatGenerationSupervisor(types.SimpleNamespace(state = types.SimpleNamespace()))
    event = threading.Event()
    supervisor._tasks["r1"], supervisor._cancel_events["r1"] = object(), event
    app = types.SimpleNamespace(state = types.SimpleNamespace(chat_generation_supervisor = supervisor))
    monkeypatch.setitem(sys.modules, "main", types.SimpleNamespace(app = app))
    run._end_running_chats()
    assert event.is_set() and supervisor._shutdown_runs == {"r1"} and supervisor._stopping


def test_a_working_engine_opens_the_card_after_its_end(_windows_nvidia):
    gpu_stop.begin_work(4242)
    assert gpu_stop.any_working()
    gpu_stop.wake_card_if_it_worked(4242)
    gpu_stop.wake_card_if_it_worked(4242)
    assert len(_windows_nvidia) == 1
    gpu_stop.begin_work(4243)
    gpu_stop.end_work(4243)
    gpu_stop.wake_card_if_it_worked(4243)
    assert len(_windows_nvidia) == 1 and not gpu_stop.any_working()


def test_one_finished_request_does_not_hide_another(_windows_nvidia):
    gpu_stop.begin_work("port 1")
    gpu_stop.begin_work("port 1")
    gpu_stop.end_work("port 1")
    gpu_stop.wake_card_if_it_worked("port 1")
    assert len(_windows_nvidia) == 1


def _audio(child, port, tmp_path):
    from core.inference.audio_cpp_server import AudioCppServer

    engine = AudioCppServer.__new__(AudioCppServer)
    engine.process, engine.port, engine._config_dir = child, port, tmp_path / "config"
    return lambda: engine.request("POST", "/x"), engine.stop


def _whisper(child, port, _tmp_path):
    from core.inference.stt_ggml_sidecar import GgmlSttSidecar

    engine = GgmlSttSidecar()
    engine._process, engine._port = child, port
    return lambda: engine._post_inference(b"", None, True), engine._release_locked


def _speech_llama(child, port, _tmp_path):
    from core.inference.stt_mtmd_sidecar import MTMD_STT_MODELS, MtmdSttSidecar

    engine = MtmdSttSidecar()
    engine._process, engine._port = child, port
    payload = {"messages": [{"role": "user", "content": ""}]}
    model = next(iter(MTMD_STT_MODELS))
    return lambda: engine._post_transcribe(
        port, model, b"", payload = payload
    ), engine._release_locked


def _prompt_enhancer(child, port, _tmp_path):
    from core.inference import flux3_prompt_upsampler as upsampler

    engine = upsampler.PromptUpsamplerSidecar()
    engine._process, engine._port = child, port
    return lambda: upsampler._post_chat(port, {}), engine._release_locked


def _decisions(child, port, _tmp_path):
    from core.systemone.native_worker import NativeClefAgent

    engine = NativeClefAgent.__new__(NativeClefAgent)
    engine._process, engine.port, engine.alias, engine._key = child, port, "m", "k"
    engine._client, engine._lock = httpx.Client(trust_env = False), threading.Lock()
    engine._key_file = engine._log_path = None
    return lambda: engine.decide({}, {}), engine.close


def _embedder(child, port, _tmp_path):
    from core.rag.embed_llama_server import LlamaServerBackend

    def _restart(_model):
        raise RuntimeError("no restart here")

    engine = LlamaServerBackend()
    engine._process, engine._port = child, port
    engine._ensure_ready, engine._restart = lambda _model: None, _restart
    return lambda: engine._post_active("/v1/embeddings", {}), engine._kill_process


@pytest.mark.parametrize("answered", [True, False])
@pytest.mark.parametrize(
    "engine", [_audio, _whisper, _speech_llama, _prompt_enhancer, _decisions, _embedder]
)
def test_a_server_ended_during_a_request_opens_the_card(
    engine, answered, tmp_path, _windows_nvidia
):
    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            if answered:
                self.send_response(500)
                self.send_header("Content-Length", "0")
                self.end_headers()
            self.close_connection = True

        def log_message(self, *args):
            pass

    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler) as listener:
        threading.Thread(target = listener.serve_forever, daemon = True).start()
        request, stop = engine(child, listener.server_address[1], tmp_path)
        try:
            request()
        except Exception:
            pass
        assert gpu_stop.any_working() is not answered
        stop()
        listener.shutdown()
    assert child.wait(5) is not None
    assert len(_windows_nvidia) == (0 if answered else 1)


def test_an_image_server_ended_during_a_job_opens_the_card(_windows_nvidia):
    from core.inference.sd_cpp_server import SdCppServer

    engine = SdCppServer.__new__(SdCppServer)
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    engine._process, engine._stdout_thread, engine.port = child, None, 1
    gpu_stop.begin_work(child.pid)
    engine._kill_locked()
    assert child.poll() is not None and len(_windows_nvidia) == 1


@pytest.mark.parametrize(
    "submit, job, computes",
    [
        (httpx.ReadTimeout("slow"), None, True),
        (httpx.Response(202, json = {"id": "j"}), httpx.Response(410), True),
        (httpx.Response(429), None, False),
        (
            httpx.Response(202, json = {"id": "j"}),
            httpx.Response(200, json = {"status": "failed"}),
            False,
        ),
        (
            httpx.Response(202, json = {"id": "j"}),
            httpx.Response(200, json = {"status": "completed"}),
            False,
        ),
    ],
)
def test_an_image_job_counts_until_the_server_says_it_ended(submit, job, computes):
    from core.inference.sd_cpp_server import SdCppServer

    def _post(*_args, **_kwargs):
        if isinstance(submit, Exception):
            raise submit
        return submit

    engine = SdCppServer("sd-server")
    engine._process = types.SimpleNamespace(pid = 4242, poll = lambda: None)
    engine._client = types.SimpleNamespace(post = _post, get = lambda *_a, **_k: job)
    try:
        engine._run_job("img_gen", "/x", {}, lambda _job: b"")
    except RuntimeError:
        pass
    assert gpu_stop.any_working() is computes


def test_system_shutdown_does_not_wait(monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(gpu_stop.Path, "is_file", lambda self: True)
    latch = threading.Event()
    monkeypatch.setattr(gpu_stop, "_system_shutdown", latch)
    assert gpu_stop.card_can_stay_busy()
    gpu_stop.note_system_shutdown()
    assert not gpu_stop.card_can_stay_busy()
