# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The LTX-2.5 encoder worker shares its tensors through a socket in the temporary folder. A folder path that leaves
no room for the socket's name lost the reply without an error, and Studio waited for the first prompt for ever."""

from __future__ import annotations

import multiprocessing as mp
import os
import queue as queue_module
import sys
import tempfile
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from core.inference import video_ltx25  # noqa: E402
from core.inference import video_ltx25_te_worker as worker  # noqa: E402

ROWS = [(torch.arange(24.0).reshape(1, 4, 6) + i, torch.tensor([[0, 1, 1, i]])) for i in range(4)]


def _worker(cmd_queue, resp_queue, fail):
    """The real worker loop with four rows instead of Gemma's."""
    worker._activate_sidecar = worker._bind_device = lambda *_a: None
    worker._load = lambda _config: (None, SimpleNamespace(config = SimpleNamespace()))

    def encode(
        _tokenizer,
        _model,
        _config,
        _prompts,
        *_a,
        rows = False,
        **_k,
    ):
        if rows:
            return [e for e, _ in ROWS], [m for _, m in ROWS], "cpu"
        return *ROWS[0], "cpu"

    worker._encode_on = encode
    if fail:
        import torch.multiprocessing.reductions  # noqa: F401
        from multiprocessing.reduction import ForkingPickler

        def no_handle(_tensor):
            raise OSError("cannot share")

        ForkingPickler.register(torch.Tensor, no_handle)
    worker.run_text_encoder_worker(cmd_queue = cmd_queue, resp_queue = resp_queue, config = {})


def _ask(fail = False):
    ctx = mp.get_context("spawn")
    cmd, resp = ctx.Queue(), ctx.Queue()
    proc = ctx.Process(target = _worker, args = (cmd, resp, fail), daemon = True)
    proc.start()
    client = SimpleNamespace(_resp = resp, _proc = proc, alive = proc.is_alive)
    get = lambda what, **k: video_ltx25.Ltx25TextEncoderClient._get(client, None, what, 60, **k)
    try:
        assert get("starting")["type"] == "ready"
        replies = []
        for i, rows in enumerate((False, True, False), start = 1):
            cmd.put({"type": "encode", "id": i, "prompts": ["p"], "rows": rows})
            timeout = 20
            reply = video_ltx25.Ltx25TextEncoderClient._get(
                client, None, "encoding", timeout, request_id = i
            )
            replies.append(reply["rows"] if rows else [(reply["embeds"], reply["mask"])])
        cmd.put({"type": "shutdown"})
        proc.join(20)
        return replies
    finally:
        proc.kill()


def _same(replies):
    for got, want in zip(replies, (ROWS[:1], ROWS, ROWS[:1])):
        assert len(got) == len(want)
        for left, right in zip(got, want):
            assert all(torch.equal(a, b) and a.dtype == b.dtype for a, b in zip(left, right))


def _temp_folder(monkeypatch, length):
    base = tempfile.mkdtemp(dir = "/tmp")
    path = os.path.join(base, "x" * (length - len(base) - 1))
    os.mkdir(path)
    monkeypatch.setenv("TMPDIR", path)
    monkeypatch.setattr(tempfile, "tempdir", None)
    assert len(tempfile.gettempdir()) == length


@pytest.mark.skipif(sys.platform != "linux", reason = "sockets for tensors are Linux only")
@pytest.mark.parametrize("length", [75, 77])
def test_the_prompt_arrives_whatever_the_temporary_folder_is_called(monkeypatch, capfd, length):
    # Socket names take 32 characters more, and 107 are allowed.
    _temp_folder(monkeypatch, length)
    _same(_ask())
    # Once: every failed share leaks a descriptor that keeps its tensor in memory.
    assert capfd.readouterr().err.count("sending them as bytes") == (length == 77)


def test_a_reply_that_cannot_be_shared_is_sent_as_bytes_on_every_system():
    _same(_ask(fail = True))


def test_a_reply_that_cannot_be_sent_at_all_is_an_error_and_the_queue_lives_on(monkeypatch):
    sent = []
    queue = SimpleNamespace(put = sent.append)
    worker._resend_unshared_replies(queue)
    send = worker._send_inline

    def no_memory(*_a):
        raise MemoryError("no room")

    monkeypatch.setattr(worker, "_send_inline", no_memory)
    reply = {"type": "embeds", "id": 7, "embeds": ROWS[0][0], "mask": ROWS[0][1]}
    queue._on_queue_feeder_error(OSError("x"), reply)
    assert [(m["type"], m["id"]) for m in sent] == [("error", 7)]

    monkeypatch.setattr(worker, "_send_inline", send)
    sent.clear()
    worker._send_conditioning(queue, dict(reply, id = 8))
    assert [m["type"] for m in sent] == ["conditioning_bytes"] * 2 + ["embeds"]


def test_a_resent_reply_of_a_stopped_prompt_is_not_taken_for_the_next_one():
    resp = queue_module.Queue()
    abandoned = {"type": "embeds", "id": 1, "embeds": ROWS[3][0], "mask": ROWS[3][1]}
    wanted = {"type": "embeds", "id": 2, "embeds": ROWS[0][0], "mask": ROWS[0][1]}
    late, current = queue_module.Queue(), queue_module.Queue()
    worker._send_inline(late, abandoned, worker._reply_rows(abandoned))
    worker._send_inline(current, wanted, worker._reply_rows(wanted))
    while not current.empty():
        resp.put(late.get())
        resp.put(current.get())
    client = SimpleNamespace(_resp = resp, alive = lambda: True)
    got = video_ltx25.Ltx25TextEncoderClient._get(client, None, "encoding", 5, request_id = 2)
    _same([[(got["embeds"], got["mask"])]])


def test_other_messages_keep_the_queues_own_report():
    seen = []
    queue = SimpleNamespace(_on_queue_feeder_error = lambda exc, item: seen.append(item))
    worker._resend_unshared_replies(queue)
    for item in ({"type": "ready"}, {"type": "embeds", "inline_rows": 1}, None):
        queue._on_queue_feeder_error(OSError("x"), item)
    assert len(seen) == 3
