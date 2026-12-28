# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import io
import json
import sys
import textwrap
import types

import pytest

from core.inference import audio_cpp_full_runtime as full_runtime
from core.inference import audio_cpp_server as srv
from core.inference.audio_cpp_models import AudioCppModel, AudioCppVariant, RepoFile

REFUSAL = (
    "This model file has weights in audio.cpp's own format TQ2_1, which Unsloth's shared runtime cannot read. "
    "Please use another version of the model, for example Q8_0"
)

FAKE_SERVER = textwrap.dedent(
    r"""
    import json, os, socketserver, sys
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    kind = sys.argv[1]
    cfg = json.load(open(sys.argv[sys.argv.index("--config") + 1], encoding="utf-8"))
    model_id = cfg["models"][0]["id"]
    do = os.environ.get("FAKE_" + kind.upper(), "")
    refusal = os.environ["FAKE_REFUSAL"]
    with open(os.environ["FAKE_STARTS"], "a", encoding="utf-8") as log:
        log.write(kind + "\n")
    if do == "refuse at start":
        sys.exit("audiocpp_server failed: " + refusal)
    if do == "crash at start":
        os._exit(3)
    if do == "library missing at start":
        print("error while loading shared libraries: libggml.so.1", file=sys.stderr, flush=True)
        os._exit(127)
    if do == "wait at start":
        import time; time.sleep(60)
    if do == "out of memory at start":
        print("CUDA error: out of memory", file=sys.stderr, flush=True)
        os._exit(3)
    if do == "bad file at start":
        sys.exit("error: tensor 'blk.0.attn_q.weight' has the wrong shape")

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def reply(self, code, payload):
            body = json.dumps(payload).encode()
            self.send_response(code); self.send_header("Content-Length", str(len(body)))
            self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body)
        def do_GET(self):
            self.reply(200, {"status": "ok"} if self.path == "/health" else {"data": [{"id": model_id}]})
        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if do == "refuse a request":
                return self.reply(500, {"error": {"message": refusal}})
            if do == "crash at a request":
                os._exit(3)
            if do == "reject a request":
                return self.reply(400, {"error": {"message": "unknown voice"}})
            self.reply(200, {"by": kind, "model": json.loads(body)["model"]})

    class S(ThreadingHTTPServer):
        def server_bind(self):
            socketserver.TCPServer.server_bind(self)
            self.server_name, self.server_port = "127.0.0.1", self.server_address[1]

    S(("127.0.0.1", cfg["port"]), H).serve_forever()
    """
)


def _model(key = "TQ2_1"):
    main = RepoFile(f"KittenTTS2-GGUF/kitten-tts2-{key.lower()}.gguf", 1)
    variant = AudioCppVariant(key, (main,), main.path)
    return AudioCppModel(
        id = "audio-cpp/audio.cpp-gguf/KittenTTS2-GGUF",
        repo_id = "audio-cpp/audio.cpp-gguf",
        folder = "KittenTTS2-GGUF",
        display_name = "KittenTTS2",
        family = "kitten_tts2",
        task = "tts",
        server_task = "tts",
        variant = variant,
        variants = (variant,),
        default_variant = key,
    )


@pytest.fixture
def slim(tmp_path, monkeypatch):
    script = tmp_path / "fake_server.py"
    script.write_text(FAKE_SERVER, encoding = "utf-8")
    root = tmp_path / "audio.cpp"
    binaries = {"slim": root / srv.BINARY_NAME, "full": root / "full" / srv.BINARY_NAME}
    binaries["full"].parent.mkdir(parents = True)
    for path in binaries.values():
        path.write_bytes(b"")
        path.chmod(0o755)
    record = root / "UNSLOTH_AUDIO_CPP_PREBUILT_INFO.json"
    record.write_text(json.dumps({"install_kind": "slim"}), encoding = "utf-8")
    real_popen = srv.subprocess.Popen
    processes, blocked = [], []

    def launch(command, *args, **kwargs):
        for kind, path in binaries.items():
            if command and srv.Path(command[0]) == path:
                if kind in blocked:
                    raise PermissionError("blocked by the system")
                process = real_popen(
                    [sys.executable, str(script), kind, *command[1:]], *args, **kwargs
                )
                processes.append(process)
                return process
        return real_popen(command, *args, **kwargs)

    monkeypatch.setattr(srv.subprocess, "Popen", launch)
    monkeypatch.setattr(srv, "managed_audio_cpp_dir", lambda: root)
    monkeypatch.setattr(srv, "ensure_binary", lambda: str(binaries["slim"]))
    monkeypatch.setattr(srv, "model_runtime_problem", lambda model, binary = None: None)
    monkeypatch.setattr(srv, "select_backend", lambda binary, force_cpu: "cpu")
    starts = tmp_path / "starts.txt"
    monkeypatch.setenv("FAKE_STARTS", str(starts))
    monkeypatch.setenv("FAKE_REFUSAL", REFUSAL)
    monkeypatch.setattr(
        full_runtime, "_download", lambda *a: pytest.fail("the full package is already there")
    )

    def does(what):
        monkeypatch.setenv("FAKE_SLIM", what)

    return types.SimpleNamespace(
        root = root,
        binaries = binaries,
        record = record,
        does = does,
        starts = lambda: starts.read_text("utf-8").split() if starts.exists() else [],
        used = root / "full" / ".used",
        processes = processes,
        blocked = blocked,
        remembered = lambda: full_runtime._models(root),
    )


def _ask(server):
    return json.loads(server.post_json("/v1/audio/speech", {"model": server.model_id})[1])


def test_a_model_the_slim_package_runs_stays_on_it(slim):
    server = srv.AudioCppServer.start(_model(), "/models/fake.gguf")
    try:
        assert _ask(server)["by"] == "slim"
    finally:
        server.stop()
    assert slim.starts() == ["slim"] and not slim.used.exists()


@pytest.mark.parametrize("what", ["refuse at start", "crash at start", "library missing at start"])
def test_a_model_refused_at_start_loads_on_the_full_package(slim, what):
    slim.does(what)
    server = srv.AudioCppServer.start(_model(), "/models/fake.gguf")
    try:
        assert _ask(server)["by"] == "full"
    finally:
        server.stop()
    assert slim.starts() == ["slim", "full"] and slim.used.exists()

    srv.AudioCppServer.start(_model(), "/models/fake.gguf").stop()
    assert slim.starts() == ["slim", "full", "full"]
    slim.does("")
    srv.AudioCppServer.start(_model("Q8_0"), "/models/fake.gguf").stop()
    assert slim.starts()[-1] == "slim"


@pytest.mark.parametrize("what", ["refuse a request", "crash at a request"])
def test_a_model_refused_at_a_request_moves_and_answers(slim, what):
    slim.does(what)
    server = srv.AudioCppServer.start(_model(), "/models/fake.gguf")
    try:
        model_id = server.model_id
        assert _ask(server) == {"by": "full", "model": model_id}
        assert server.model_id == model_id and server.alive()
        assert [p.poll() is None for p in slim.processes] == [False, True]
        assert server.process is slim.processes[-1]
        assert slim.remembered() == [f"{_model().id}:TQ2_1"]
        assert _ask(server)["by"] == "full"
    finally:
        server.stop()
    assert not server.alive() and slim.starts() == ["slim", "full"]


def test_an_operation_the_gpu_backend_of_llama_cpp_refuses_moves_to_the_full_package(
    slim, monkeypatch
):
    monkeypatch.setenv(
        "FAKE_REFUSAL",
        "Piper TTS contains unsupported backend op 'MUL_MAT' at node 4 tensor 'node_4'",
    )
    slim.does("refuse a request")
    server = srv.AudioCppServer.start(_model(), "/models/fake.gguf")
    try:
        assert _ask(server)["by"] == "full"
    finally:
        server.stop()
    assert slim.remembered() == [f"{_model().id}:TQ2_1"]


def test_a_sink_holds_only_the_answer_of_the_full_package(slim):
    slim.does("crash at a request")
    server = srv.AudioCppServer.start(_model(), "/models/fake.gguf")
    sink = io.BytesIO()
    try:
        body = json.dumps({"model": server.model_id}).encode()
        server.request("POST", "/v1/audio/speech", body = body, sink = sink)
        assert json.loads(sink.getvalue())["by"] == "full"
    finally:
        server.stop()


def test_a_slim_server_the_system_does_not_let_start_is_replaced_by_the_full_one(slim):
    slim.blocked.append("slim")
    server = srv.AudioCppServer.start(_model(), "/models/fake.gguf")
    try:
        assert _ask(server)["by"] == "full"
    finally:
        server.stop()


def test_out_of_memory_is_reported_at_once(slim):
    slim.does("out of memory at start")
    with pytest.raises(srv.AudioCppUnavailableError):
        srv.AudioCppServer.start(_model(), "/models/fake.gguf")
    assert slim.starts() == ["slim"] and not slim.used.exists() and slim.remembered() == []


def test_a_model_neither_package_runs_keeps_its_error_and_is_not_remembered(slim, monkeypatch):
    slim.does("bad file at start")
    monkeypatch.setenv("FAKE_FULL", "bad file at start")
    with pytest.raises(srv.AudioCppUnavailableError, match = "wrong shape"):
        srv.AudioCppServer.start(_model(), "/models/fake.gguf")
    assert slim.starts() == ["slim", "full"] and slim.remembered() == []

    (slim.root / "full").rename(slim.root / "away")
    monkeypatch.setattr(full_runtime, "_download", lambda *a: "network is unreachable")
    with pytest.raises(srv.AudioCppUnavailableError, match = "wrong shape"):
        srv.AudioCppServer.start(_model(), "/models/fake.gguf")


@pytest.mark.skipif(sys.platform == "win32", reason = "no signals")
def test_a_start_that_training_ended_does_not_come_back_on_the_full_package(slim):
    slim.does("wait at start")
    with pytest.raises(srv.AudioCppUnavailableError):
        srv.AudioCppServer.start(
            _model(), "/models/fake.gguf", on_process = lambda process: process.terminate()
        )
    assert len(slim.processes) == 1


def test_a_cancelled_start_does_not_come_back_on_the_full_package(slim):
    slim.does("refuse at start")
    cancel = srv.threading.Event()

    def on_process(process):
        process.wait()
        cancel.set()

    with pytest.raises(srv.AudioCppStartCancelledError):
        srv.AudioCppServer.start(
            _model(), "/models/fake.gguf", cancel_event = cancel, on_process = on_process
        )
    assert not any(p.poll() is None for p in slim.processes)


def test_a_rejected_request_does_not_change_the_package(slim):
    slim.does("reject a request")
    server = srv.AudioCppServer.start(_model(), "/models/fake.gguf")
    try:
        with pytest.raises(Exception, match = "unknown voice"):
            _ask(server)
    finally:
        server.stop()
    assert slim.starts() == ["slim"]


@pytest.mark.parametrize("what", ["refuse at start", "crash at start"])
def test_a_full_install_never_looks_for_another_package(slim, what):
    slim.does(what)
    slim.record.write_text("{}", encoding = "utf-8")
    with pytest.raises(srv.AudioCppUnavailableError):
        srv.AudioCppServer.start(_model(), "/models/fake.gguf")
    assert slim.starts() == ["slim"]


def test_the_full_package_is_downloaded_when_it_is_missing(slim, monkeypatch):
    slim.does("refuse at start")
    away = slim.root / "away"
    (slim.root / "full").rename(away)
    asked = []

    def download(folder, cancel_event):
        asked.append(folder)
        away.rename(folder / "full")
        return ""

    monkeypatch.setattr(full_runtime, "_download", download)
    server = srv.AudioCppServer.start(_model(), "/models/fake.gguf")
    try:
        assert _ask(server)["by"] == "full"
    finally:
        server.stop()
    assert asked == [slim.root]


@pytest.mark.parametrize(
    "full_tag, online, asked",
    [
        ("v0.9.9-unsloth.1", True, 0),  # the same audio.cpp, packed again
        ("v0.9.8-unsloth.1", True, 1),
        ("v0.9.8-unsloth.1", False, 1),
    ],
)
def test_a_full_package_of_an_older_audio_cpp_is_updated_first(
    slim, monkeypatch, full_tag, online, asked
):
    slim.does("refuse at start")
    slim.record.write_text(
        json.dumps({"install_kind": "slim", "release_tag": "v0.9.9-unsloth.2"}), encoding = "utf-8"
    )
    (slim.root / "full" / slim.record.name).write_text(
        json.dumps({"release_tag": full_tag}), encoding = "utf-8"
    )
    calls = []

    def download(*a):
        calls.append(a)
        return "" if online else "network is unreachable"

    monkeypatch.setattr(full_runtime, "_download", download)
    server = srv.AudioCppServer.start(_model(), "/models/fake.gguf")
    try:
        assert _ask(server)["by"] == "full"
    finally:
        server.stop()
    assert len(calls) == asked


def test_a_download_that_fails_says_so_and_never_asks_for_another_version(slim, monkeypatch):
    slim.does("refuse at start")
    (slim.root / "full").rename(slim.root / "away")
    monkeypatch.setattr(full_runtime, "_download", lambda *a: "network is unreachable")
    with pytest.raises(srv.AudioCppUnavailableError) as err:
        srv.AudioCppServer.start(_model(), "/models/fake.gguf")
    assert "Check the internet connection" in str(err.value)
    assert "network is unreachable" in str(err.value)
    assert "another version" not in str(err.value)


@pytest.mark.parametrize("when, started", [("download", 1), ("start", 2)])
def test_a_model_unloaded_while_it_moves_leaves_no_server_behind(slim, monkeypatch, when, started):
    slim.does("refuse a request")
    server = srv.AudioCppServer.start(_model(), "/models/fake.gguf")
    owner, name = (
        (full_runtime, "full_binary") if when == "download" else (srv.AudioCppServer, "_start_on")
    )
    real = getattr(owner, name)

    def unload_meanwhile(*args, **kwargs):
        server.stop()
        return real(*args, **kwargs)

    monkeypatch.setattr(owner, name, staticmethod(unload_meanwhile))
    with pytest.raises(srv.AudioCppUnavailableError, match = "stopped"):
        _ask(server)
    assert len(slim.processes) == started
    assert all(p.poll() is not None for p in slim.processes)


def test_a_refused_request_without_internet_leaves_the_slim_server_running(slim, monkeypatch):
    slim.does("refuse a request")
    (slim.root / "full").rename(slim.root / "away")
    monkeypatch.setattr(full_runtime, "_download", lambda *a: "network is unreachable")
    server = srv.AudioCppServer.start(_model(), "/models/fake.gguf")
    try:
        with pytest.raises(srv.AudioCppUnavailableError, match = "Check the internet connection"):
            _ask(server)
        assert server.alive() and slim.remembered() == []
    finally:
        server.stop()
