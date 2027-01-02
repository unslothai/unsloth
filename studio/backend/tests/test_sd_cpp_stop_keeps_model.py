# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import dataclasses
import sys
import threading
import time
from pathlib import Path

import pytest

from core.inference import sd_cpp_backend as bk
from core.inference import sd_cpp_server as srv
from core.inference.diffusion_families import DIFFUSION_CANCELLED_MSG, DIFFUSION_NOT_LOADED_MSG
from core.inference.sd_cpp_args import ENGINE_RESTARTS_HINT

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from test_diffusion_routes import client  # noqa: E402, F401
from test_sd_cpp_backend import _loaded_backend  # noqa: E402

# A prompt "step=N" is one step of N seconds; a cancel counts only when that step is over.
_ENGINE = r"""
import base64, io, json, os, re, sys, threading, time
from http.server import BaseHTTPRequestHandler
from socketserver import ThreadingTCPServer
from PIL import Image

port, pids = int(sys.argv[1]), sys.argv[2]
if os.path.exists(pids + ".broken"):
    sys.exit(1)
if os.path.exists(pids + ".slow"):
    time.sleep(30)
with open(pids, "a") as f:
    f.write("%d\n" % os.getpid())
jobs = {}

def abort():
    if sys.platform == "linux":
        import ctypes
        ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE = 0
    os.abort()

def run(job, seconds, crash):
    time.sleep(seconds)
    if crash:
        # As the real engine ends: the reason on stderr, then an abort.
        print("engine error: too many rows, aborting", file = sys.stderr, flush = True)
        abort()
    job["status"] = "cancelled" if job.pop("stop", False) else "completed"

class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, body, code = 200):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply(jobs.get(self.path.rsplit("/", 1)[-1], {}))

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.path.endswith("/cancel"):
            jobs[self.path.split("/")[-2]]["stop"] = True
            return self.reply({})
        png = io.BytesIO()
        Image.new("RGB", (body["width"], body["height"])).save(png, format = "PNG")
        image = {"index": 0, "b64_json": base64.b64encode(png.getvalue()).decode()}
        key = "job%d" % len(jobs)
        jobs[key] = {"id": key, "status": "generating", "result": {"images": [image]}}
        with open(pids + ".prompts", "a") as f:
            f.write(body["prompt"] + "\n")
        if "at once" in body["prompt"]:
            # A crash writes its report with the connection closed and the process still there.
            self.connection.shutdown(2)
            time.sleep(0.5)
            abort()
        with open(pids + ".loras", "a") as f:
            for lora in body.get("lora") or ():
                with open(os.path.join(sys.argv[3], lora["path"]), "rb") as g:
                    f.write("%s %s\n" % (lora["multiplier"], g.read(8).hex()))
        seconds = float((re.search(r"step=([\d.]+)", body["prompt"]) or [0, 0])[1])
        threading.Thread(target = run, args = (jobs[key], seconds, "crash" in body["prompt"]), daemon = True).start()
        self.reply({"id": key}, 202)

# Not HTTPServer: its bind looks up the host's name, which takes over 30 s on some Macs.
ThreadingTCPServer.allow_reuse_address = os.name == "posix"
ThreadingTCPServer.daemon_threads = True
ThreadingTCPServer(("127.0.0.1", port), H).serve_forever()
"""


_HEADER = b'{"diffusion_model.layers.0.attention.qkv.lora_A.weight":{"dtype":"F32","shape":[1,1],"data_offsets":[0,4]}}'
_LORA = len(_HEADER).to_bytes(8, "little") + _HEADER + bytes(4)


class _Call(threading.Thread):
    def __init__(self, b, prompt):
        super().__init__(daemon = True)
        self.b, self.prompt, self.result, self.error = b, prompt, None, None
        self.start()

    def run(self):
        try:
            self.result = self.b.generate(
                prompt = self.prompt, width = 256, height = 256, steps = 1, seed = 1
            )
        except BaseException as exc:  # noqa: BLE001
            self.error = str(exc)

    def done(self):
        self.join(30)
        assert not self.is_alive()
        return self


def _wait(check, seconds = 20):
    end = time.monotonic() + seconds
    while not check():
        if time.monotonic() > end:
            pytest.fail("timed out")
        time.sleep(0.01)


@pytest.fixture
def rig(monkeypatch, tmp_path):
    script, pids = tmp_path / "engine.py", tmp_path / "pids"
    script.write_text(_ENGINE)
    launches: list = []

    def command(binary, files, *, port, **kwargs):
        launches.append(kwargs)
        return [sys.executable, str(script), str(port), str(pids), str(kwargs.get("scratch_dir"))]

    monkeypatch.setattr(srv, "build_sd_cpp_server_command", command)
    monkeypatch.setattr(srv, "runtime_env", lambda _binary, env: env)
    monkeypatch.setattr(srv, "binary_accelerator", lambda _binary: "cpu")
    monkeypatch.setattr(srv, "_CANCEL_GRACE_S", 0.3)
    b = _loaded_backend()
    server = srv.SdCppServer(str(tmp_path / "sd-server"))
    server.start(b._state.files, startup_timeout = 30.0)
    b._state = dataclasses.replace(b._state, server = server, mode = "server")
    b.launches, b.flag = launches, lambda name: Path(f"{pids}.{name}")
    b.pids = lambda: [int(p) for p in pids.read_text().split()]
    b.prompts = lambda: b.flag("prompts").read_text().splitlines()
    yield b
    b.flag("slow").unlink(missing_ok = True)
    b.unload()


def _rendering(b, prompt):
    call = _Call(b, prompt)
    _wait(lambda: call.error is not None or b._active_generate_cancel is not None)
    assert call.error is None
    time.sleep(0.3)
    return call


def _stop_mid_step(b):
    call = _rendering(b, "step=20")
    seen, over = [], threading.Event()
    poll = threading.Thread(
        target = lambda: [
            seen.append(b.status()["loaded"]) or time.sleep(0.005) for _ in iter(over.is_set, True)
        ]
    )
    poll.start()
    assert b.cancel_generate()
    call.done()
    over.set()
    poll.join()
    assert call.error == DIFFUSION_CANCELLED_MSG
    return seen


def test_stop_in_a_long_step_keeps_the_model_for_the_next_picture(rig):
    old = rig._state.server
    assert set(_stop_mid_step(rig)) == {True}
    assert not old.is_alive()
    assert rig.status()["loaded"] is True and rig.is_loaded
    assert len(_Call(rig, "next").done().result["images"]) == 1
    assert len(rig.pids()) == 2 and rig._state.server.is_alive()
    assert len(_Call(rig, "one more").done().result["images"]) == 1
    assert len(rig.pids()) == 2
    assert rig._pending_server is None and rig._replacing_server is None


def test_a_picture_waiting_in_line_still_renders_after_stop(rig):
    first = _rendering(rig, "step=20")
    waiting = _Call(rig, "next in line")
    time.sleep(0.3)
    assert rig._cancel_own_generate()
    assert first.done().error == DIFFUSION_CANCELLED_MSG
    assert waiting.done().error is None and len(waiting.result["images"]) == 1


def test_stop_that_the_engine_honours_keeps_the_same_process(rig, monkeypatch):
    monkeypatch.setattr(srv, "_CANCEL_GRACE_S", 10.0)
    call = _rendering(rig, "step=0.5")
    assert rig.cancel_generate()
    assert call.done().error == DIFFUSION_CANCELLED_MSG
    assert _Call(rig, "next").done().error is None and len(rig.pids()) == 1


def _shown(error):
    from routes.inference import _generate_failure_detail
    return _generate_failure_detail(RuntimeError(error))


def test_a_crash_keeps_the_model_and_the_next_picture_starts_the_engine_again(rig):
    rig._state = dataclasses.replace(
        rig._state, load_lora_specs = (("style.safetensors", 0.8),), threads = 3, native_speed = "default"
    )
    before = rig._state
    crashed = _Call(rig, "crash step=0.3").done()
    assert "too many rows" in crashed.error
    assert _shown(crashed.error) == f"Image generation failed. {ENGINE_RESTARTS_HINT}"
    assert rig.status()["loaded"] is True and rig.is_loaded and len(rig.pids()) == 1
    assert len(_Call(rig, "next").done().result["images"]) == 1
    assert rig.prompts() == ["crash step=0.3", "next"] and len(rig.pids()) == 2
    assert rig.launches[-1]["threads"] == 3
    assert dataclasses.replace(rig._state, server = before.server, crash_restarted = False) == before
    assert rig._pending_server is None and rig._replacing_server is None


def test_the_page_draws_on_after_a_crash_without_a_load(rig, client, monkeypatch):  # noqa: F811
    import core.inference.diffusion_engine_router as router
    from core.inference import diffusion

    monkeypatch.setattr(diffusion, "get_diffusion_backend", lambda: rig)
    monkeypatch.setattr(router, "_active_engine_name", "sd_cpp")

    def order(prompt):
        body = {"prompt": prompt, "width": 256, "height": 256, "steps": 1}
        answer = client.post("/api/inference/images/generate", json = body)
        return answer.status_code, answer.json().get("detail")

    loaded = lambda: client.get("/api/inference/images/status").json()["loaded"]  # noqa: E731
    assert order("crash") == (500, f"Image generation failed. {ENGINE_RESTARTS_HINT}") and loaded()
    assert order("next") == (200, None) and loaded()
    assert order("crash")[0] == 500 and not loaded()
    assert order("next") == (409, DIFFUSION_NOT_LOADED_MSG)


def test_a_crash_that_closes_the_connection_first_counts_too(rig):
    crashed = _Call(rig, "crash at once").done()
    assert "img_gen submit" in crashed.error and ENGINE_RESTARTS_HINT in crashed.error
    assert _Call(rig, "next").done().error is None and len(rig.pids()) == 2


def test_the_loras_of_a_picture_reach_the_engine_that_started_again(rig, monkeypatch, tmp_path):
    from core.inference import diffusion_lora as dl

    lora = tmp_path / "style.safetensors"
    lora.write_bytes(_LORA)
    monkeypatch.setattr(dl, "supports_lora", lambda **_: True)
    found = [dl.ResolvedLora("o/style", "style", str(lora), "safetensors", 0.7)]
    monkeypatch.setattr(dl, "resolve_specs", lambda *_, **__: found)
    body = dict(width = 256, height = 256, steps = 1, seed = 1, loras = [("o/style", 0.7)])
    rig.generate(prompt = "before", **body)
    with pytest.raises(RuntimeError, match = "too many rows"):
        rig.generate(prompt = "crash", **body)
    rig.generate(prompt = "after", **body)
    drawn = rig.flag("loras").read_text().splitlines()
    assert drawn == [f"0.7 {_LORA[:8].hex()}"] * 3 and len(rig.pids()) == 2


def test_a_second_crash_drops_the_model(rig):
    _Call(rig, "crash").done()
    assert _Call(rig, "good").done().error is None
    again = _Call(rig, "crash").done()
    assert "too many rows" in again.error and ENGINE_RESTARTS_HINT not in _shown(again.error)
    assert rig.status()["loaded"] is False
    assert _Call(rig, "next").done().error == DIFFUSION_NOT_LOADED_MSG and len(rig.pids()) == 2


def test_the_same_crashing_picture_cannot_loop(rig):
    errors = [_Call(rig, "crash").done().error for _ in range(4)]
    assert rig.prompts() == ["crash"] * 2 and len(rig.pids()) == 2
    assert errors[2:] == [DIFFUSION_NOT_LOADED_MSG] * 2


def test_stops_do_not_use_up_the_restart_after_a_crash(rig):
    _stop_mid_step(rig)
    assert _Call(rig, "next").done().error is None
    assert ENGINE_RESTARTS_HINT in _Call(rig, "crash").done().error
    assert _Call(rig, "after").done().error is None
    _stop_mid_step(rig)
    assert _Call(rig, "after a stop").done().error is None and len(rig.pids()) == 4


def test_an_engine_that_died_while_idle_starts_again_once(rig):
    for loaded in (True, False):
        rig._state.server._process.kill()
        rig._state.server._process.wait()
        assert rig.status()["loaded"] is loaded
        error = _Call(rig, "next").done().error
        assert error == (None if loaded else DIFFUSION_NOT_LOADED_MSG)
    assert len(rig.pids()) == 2


def test_a_crash_while_stop_waits_keeps_the_model(rig, monkeypatch):
    monkeypatch.setattr(srv, "_CANCEL_GRACE_S", 0.0)
    server, real = rig._state.server, rig._state.server.cancel

    def cancel_then_crash(job_id):
        real(job_id)
        server._process.kill()
        server._process.wait()

    server.cancel = cancel_then_crash
    call = _rendering(rig, "step=20")
    rig.cancel_generate()
    assert call.done().error == DIFFUSION_CANCELLED_MSG
    assert rig.status()["loaded"] is True and _Call(rig, "next").done().error is None


def test_an_engine_that_cannot_start_after_a_crash_drops_the_model(rig):
    _Call(rig, "crash").done()
    rig.flag("broken").touch()
    assert _Call(rig, "next").done().error == DIFFUSION_NOT_LOADED_MSG
    assert rig.status()["loaded"] is False and rig._pending_server is None


def test_a_crashed_replica_lane_never_starts_itself_again(rig):
    lane = bk._SdCppReplicaLane(rig._state)
    assert ENGINE_RESTARTS_HINT not in _Call(lane, "crash").done().error
    assert _Call(lane, "next").done().error == DIFFUSION_NOT_LOADED_MSG and len(rig.pids()) == 1


def test_the_time_limit_keeps_the_model(rig, monkeypatch):
    monkeypatch.setattr(bk, "NATIVE_GENERATION_TIMEOUT_S", 1.0)
    call = _Call(rig, "step=20").done()
    assert "timed out" in call.error
    monkeypatch.undo()
    assert rig.status()["loaded"] is True


def test_unload_after_stop_starts_nothing(rig):
    _stop_mid_step(rig)
    assert rig.unload()["loaded"] is False
    assert _Call(rig, "next").done().error == DIFFUSION_NOT_LOADED_MSG and len(rig.pids()) == 1


def test_an_engine_that_cannot_start_again_drops_the_model(rig):
    _stop_mid_step(rig)
    rig.flag("broken").touch()
    assert _Call(rig, "next").done().error == DIFFUSION_NOT_LOADED_MSG
    assert rig.status()["loaded"] is False and rig._pending_server is None


def test_stop_while_the_engine_starts_again_keeps_the_model(rig):
    _stop_mid_step(rig)
    rig.flag("slow").touch()
    call = _Call(rig, "next")
    _wait(lambda: rig._pending_server is not None)
    assert rig.status()["loaded"] is True
    assert rig.cancel_generate()
    assert call.done().error == DIFFUSION_CANCELLED_MSG
    rig.flag("slow").unlink()
    assert rig.status()["loaded"] is True and _Call(rig, "after").done().error is None


def test_unload_while_the_engine_starts_again_leaves_no_engine(rig):
    _stop_mid_step(rig)
    rig.flag("slow").touch()
    call = _Call(rig, "next")
    _wait(lambda: rig._pending_server is not None and rig._pending_server.is_alive())
    starting = rig._pending_server
    assert rig.unload()["loaded"] is False
    assert call.done().error == DIFFUSION_CANCELLED_MSG
    assert not starting.is_alive() and rig._pending_server is None and rig._replacing_server is None
    assert rig.status()["loaded"] is False and not bk._tree_in_use(rig)


def test_a_model_moved_to_the_cpu_starts_there_again(rig):
    rig._state = dataclasses.replace(rig._state, device = "mps", offload_flags = ("--mmap",))
    rig._cpu_backend_forced = True
    _stop_mid_step(rig)
    assert _Call(rig, "next").done().error is None
    assert rig.launches[-1]["extra_args"] == list(bk.CPU_BACKEND_FLAGS)
    assert rig.launches[-1]["offload"] == []


def test_a_vram_budget_is_kept(rig):
    rig._state = dataclasses.replace(rig._state, device = "vulkan", vram_budget = "3.5")
    _stop_mid_step(rig)
    assert _Call(rig, "next").done().error is None
    assert rig.launches[-1]["extra_args"] == ["--max-vram", "3.5"]


def test_a_restart_with_too_little_free_ram_reads_the_weights_from_disk(rig, monkeypatch):
    rig._state = dataclasses.replace(rig._state, device = "cuda", offload_flags = ("--offload-to-cpu",))
    monkeypatch.setattr(bk.sd_cpp_args_mod, "gpu_offload_maps_weights", lambda *_: True)
    monkeypatch.setattr(bk, "_settled_host_spare_mib", lambda *_: -100)
    _stop_mid_step(rig)
    assert _Call(rig, "next").done().error is None
    assert list(rig.launches[-1]["offload"]) == ["--offload-to-cpu", "--mmap"]
    assert "--mmap" in rig._state.offload_flags


def test_a_replica_lane_never_starts_itself_again(rig):
    lane = bk._SdCppReplicaLane(rig._state)
    _stop_mid_step(rig)
    assert _Call(lane, "next").done().error == DIFFUSION_NOT_LOADED_MSG and len(rig.pids()) == 1
