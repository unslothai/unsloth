# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The connection breaks while Studio fetches the finished clip (#29619).

An engine that goes on is asked again; if it ended, the one-shot engine makes the clip."""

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
        pieces = None,
        lost_pieces = 0,
    ):
        self.ends_after, self.resets, self.ended_at = ends_after, resets, None
        self.pieces, self.lost_pieces, self.asked = pieces, lost_pieces, []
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
                elif self.pieces and (piece := self._piece(head)) is not None:
                    self._answer(conn, *piece)
                else:
                    self._answer(conn, CLIP[:100_000], len(CLIP))
                    if self.ends_after is not None and self.ended_at is None:
                        self.ended_at = time.monotonic() + self.ends_after
                    # A process that ends resets its connections on Windows.
                    linger = struct.pack("hh" if os.name == "nt" else "ii", 1, 0)
                    conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, linger)
                    return

    def _piece(self, head):
        wanted = re.search(rb"(?i)range: bytes=(\d+)-(\d+)", head)
        if wanted is None:
            return None
        self.asked.append((int(wanted[1]), int(wanted[2]) + 1))
        if self.lost_pieces:
            self.lost_pieces -= 1
            return None
        part = CLIP[slice(*self.asked[-1])]
        return {"ignored": (CLIP,), "206": (part,), "sd-server": (part, len(CLIP))}[self.pieces]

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


@pytest.mark.parametrize("pieces", ["sd-server", "206"])
def test_an_engine_that_goes_on_gives_the_finished_clip_in_pieces(
    start, tmp_path, monkeypatch, pieces
):
    monkeypatch.setattr(sd_cpp_server, "_CLIP_PIECE_BYTES", 300_000, raising = False)
    monkeypatch.setattr(sd_cpp_server, "_LOST_CLIP_PAUSE_S", 0.01, raising = False)
    server = start(pieces = pieces, lost_pieces = 3)
    slot = _FakeSlot(server)
    assert render(slot, tmp_path).read_bytes() == CLIP
    assert slot.disabled_reason is None and slot.stopped == 0
    asked = server._process.asked
    assert asked[:4] == [(0, 300_000)] * 4 and asked[-1][1] == len(CLIP) and len(asked) == 3 + 4


@pytest.mark.parametrize("pieces", [None, "ignored"])
def test_an_engine_that_goes_on_but_gives_no_pieces_is_an_error(
    start, tmp_path, monkeypatch, pieces
):
    monkeypatch.setattr(sd_cpp_server, "_CLIP_PIECE_BYTES", 300_000, raising = False)
    monkeypatch.setattr(sd_cpp_server, "_LOST_CLIP_LIMIT_S", 0.3, raising = False)
    monkeypatch.setattr(sd_cpp_server, "_LOST_CLIP_PAUSE_S", 0.01, raising = False)
    slot = _FakeSlot(start(pieces = pieces))
    with pytest.raises(RuntimeError, match = "video download"):
        render(slot, tmp_path)
    assert slot.disabled_reason is None and slot.stopped == 1
    assert not (tmp_path / "clip.avi").exists()


def test_a_clip_that_arrives_is_written(start, tmp_path):
    slot = _FakeSlot(start(resets = False))
    assert render(slot, tmp_path).read_bytes() == CLIP
    assert slot.disabled_reason is None
