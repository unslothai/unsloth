# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A finished clip leaves the engine's RAM after 60 s, and Studio has fetched it long before."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from core.inference import sd_cpp_args
from core.inference.sd_cpp_args import (
    COMPLETED_JOB_TTL_S,
    SdCppModelFiles,
    build_sd_cpp_server_command,
)

FLAG = "--completed-ttl-seconds"


def _command(monkeypatch, supported, **kwargs):
    monkeypatch.setattr(
        sd_cpp_args, "sd_cpp_supports_flag", lambda _binary, flag: supported and flag == FLAG
    )
    files = SdCppModelFiles(diffusion_model = "/m/dit.gguf", vae = "/m/vae.safetensors")
    return build_sd_cpp_server_command("/b/sd-server", files, host = "127.0.0.1", port = 1, **kwargs)


def test_the_server_drops_a_finished_job_after_a_minute(monkeypatch):
    cmd = _command(monkeypatch, True)
    assert cmd.count(FLAG) == 1
    assert cmd[cmd.index(FLAG) + 1] == str(COMPLETED_JOB_TTL_S) == "60"


def test_an_engine_without_the_option_still_starts(monkeypatch):
    assert FLAG not in _command(monkeypatch, False)


class _Engine:
    """sd-server's job routes: every request first drops jobs that ended longer ago than the limit."""

    def __init__(self, clip, polls_before_done):
        self.clip, self.polls_left = clip, polls_before_done
        self.now, self.done_at, self.media_age = 0.0, None, None
        engine = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def _send(
                self,
                status,
                body,
                kind = "application/json",
            ):
                body = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self._send(202, {"id": "j1", "status": "queued"})

            def do_GET(self):
                if engine.expired():
                    self._send(410, {"error": "job expired"})
                elif self.path.endswith("/media"):
                    engine.media_age = engine.now - engine.done_at
                    self._send(200, engine.clip, "video/x-msvideo")
                else:
                    self._send(200, engine.status())

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        threading.Thread(target = self.http.serve_forever, daemon = True).start()

    def expired(self):
        return self.done_at is not None and self.now - self.done_at >= COMPLETED_JOB_TTL_S

    def status(self):
        self.now += 0.4
        self.polls_left -= 1
        if self.polls_left > 0:
            return {"id": "j1", "status": "generating"}
        if self.done_at is None:
            self.done_at = self.now
        media = {"media_url": "/sdcpp/v1/jobs/j1/media", "media_size": len(self.clip)}
        return {"id": "j1", "status": "completed", "result": media}


@pytest.fixture
def engine():
    e = _Engine(b"RIFF" + bytes(range(256)) * 4096, polls_before_done = 3)
    yield e
    e.http.shutdown()
    e.http.server_close()


def test_the_clip_is_fetched_long_before_it_expires(engine, monkeypatch):
    from core.inference.sd_cpp_server import SdCppServer

    server = SdCppServer("/b/sd-server")
    server.port = engine.http.server_port
    monkeypatch.setattr(server, "is_alive", lambda: True)

    assert server.vid_gen({"prompt": "a fox"}, poll_interval = 0.01) == engine.clip
    assert engine.media_age < COMPLETED_JOB_TTL_S / 10

    # The limit is real in this stand-in: a minute later the clip is gone.
    engine.now += COMPLETED_JOB_TTL_S
    late = httpx.get(f"{server.base_url}/sdcpp/v1/jobs/j1/media")
    assert late.status_code == 410
