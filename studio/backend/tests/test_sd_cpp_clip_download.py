# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The engine ends while Studio fetches the finished clip (#29619): the clip is made once more."""

import json
import os
import re
import socket
import struct
import threading
import time

import pytest

from core.inference import sd_cpp_server
from core.inference.sd_cpp_server import SdCppServer
from core.inference.video import VideoBackend

from .test_h3_native_server import _FakeSlot, _params, _Runtime

CLIP = b"RIFF" + bytes(range(252)) * 4_000
ABORTED = 3221226505


class Engine:
    """The engine's routes on a real socket, and the process object that Studio asks about it."""

    pid = None

    def __init__(
        self,
        ends_after = None,
        resets = True,
    ):
        self.ends_after, self.resets, self.ended_at = ends_after, resets, None
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.port = self.listener.getsockname()[1]
        threading.Thread(target = self._accept, daemon = True).start()

    def poll(self):
        gone = self.ended_at is not None and time.monotonic() >= self.ended_at
        return ABORTED if gone else None

    returncode = property(poll)

    def _accept(self):
        while True:
            try:
                conn = self.listener.accept()[0]
            except OSError:
                return
            threading.Thread(target = self._serve, args = (conn,), daemon = True).start()

    def _serve(self, conn):
        with conn:
            while head := self._request(conn):
                if b"/media" not in head:
                    result = {"media_url": "/sdcpp/v1/jobs/j1/media", "media_size": len(CLIP)}
                    job = {"id": "j1", "status": "completed", "result": result}
                    self._answer(conn, json.dumps(job).encode())
                elif not self.resets:
                    self._answer(conn, CLIP)
                else:
                    self._answer(conn, CLIP[:100_000], len(CLIP))
                    if self.ends_after is not None:
                        self.ended_at = time.monotonic() + self.ends_after
                    # A process that ends resets its connections on Windows.
                    linger = struct.pack("hh" if os.name == "nt" else "ii", 1, 0)
                    conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, linger)
                    return

    @staticmethod
    def _request(conn):
        got = b""
        while b"\r\n\r\n" not in got:
            part = conn.recv(65536)
            if not part:
                return b""
            got += part
        head, _, body = got.partition(b"\r\n\r\n")
        length = re.search(rb"(?i)content-length: (\d+)", head)
        while length and len(body) < int(length[1]):
            body += conn.recv(65536)
        return head

    @staticmethod
    def _answer(
        conn,
        body,
        length = None,
    ):
        conn.sendall(
            b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % (length or len(body)) + body
        )


@pytest.fixture
def start():
    made = []

    def run(**how):
        engine = Engine(**how)
        server = SdCppServer("sd-server")
        server.port, server._process = engine.port, engine
        server.vid_gen_output_formats = lambda: ()
        made.append((engine, server))
        return server

    yield run
    for engine, server in made:
        server._process = None
        engine.listener.close()


def render(
    slot,
    tmp_path,
    flags = ("--offload-to-cpu",),
):
    return VideoBackend._h3_native_server_render(
        None,
        _Runtime(slot, offload_flags = flags),
        _params(),
        output_path = tmp_path / "clip.avi",
        on_log = lambda line: None,
        cancel = threading.Event(),
    )


@pytest.mark.parametrize("ends_after", [0.5, 4.0])
def test_an_engine_that_ends_during_the_download_hands_the_clip_to_the_one_shot_engine(
    start, tmp_path, ends_after
):
    slot = _FakeSlot(start(ends_after = ends_after))
    assert render(slot, tmp_path) is None
    assert slot.disabled_reason.startswith("server died")
    assert f"process exited, code {ABORTED}" in slot.disabled_reason
    assert re.search("reset|10054", slot.disabled_reason)


def test_memory_that_ran_out_earlier_in_a_finished_job_does_not_start_the_engine_again(
    start, tmp_path
):
    server = start(ends_after = 0.0)
    server._tail.append("[ERROR] ggml_gallocr_reserve_n_impl: failed to allocate CUDA0 buffer")
    server._tail.append("[WARN ] VAE decode ran out of memory; retrying with 32x32 tiling")
    slot = _FakeSlot(server)
    assert render(slot, tmp_path, ("--max-vram", "12")) is None
    assert slot.disabled_reason.startswith("server died") and len(slot.got) == 1


def test_an_engine_that_goes_on_after_a_lost_download_is_an_error(start, tmp_path, monkeypatch):
    monkeypatch.setattr(sd_cpp_server, "_LOST_CLIP_EXIT_WAIT_S", 0.2, raising = False)
    slot = _FakeSlot(start())
    with pytest.raises(RuntimeError, match = "video download"):
        render(slot, tmp_path)
    assert slot.disabled_reason is None and slot.stopped == 1


def test_a_clip_that_arrives_is_written(start, tmp_path):
    slot = _FakeSlot(start(resets = False))
    assert render(slot, tmp_path).read_bytes() == CLIP
    assert slot.disabled_reason is None
