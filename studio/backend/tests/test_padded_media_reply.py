# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_image_concurrency import (  # noqa: E402,F401  (fixture)
    _until,
    _waiting,
    studio,
)

import routes.inference as route  # noqa: E402

_IMAGE = (
    "/api/inference/images/generate",
    {"prompt": "a fox", "width": 256, "height": 256, "steps": 2},
)
_SPEECH = ("/v1/audio/generate", {"messages": [{"role": "user", "content": "hello"}]})


async def _post(app, target, padded, sent):
    path, body = target
    headers = [(b"content-type", b"application/json"), (b"x-test-account", b"alice")]
    if padded:
        headers.append((b"x-unsloth-padded-reply", b"1"))
    scope = {
        "type": "http", "http_version": "1.1", "method": "POST", "scheme": "http", "path": path, "raw_path": path.encode(),
        "query_string": b"", "headers": headers, "client": ("127.0.0.1", 1), "server": ("studio", 80),
    }  # fmt: skip
    messages = [{"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}]

    async def receive():
        return messages.pop() if messages else await asyncio.Event().wait()

    async def send(message):
        sent.append(message)

    await app(scope, receive, send)


def _reply(sent):
    body = json.loads(b"".join(m.get("body", b"") for m in sent[1:]))
    headers = {k.decode().lower(): v.decode() for k, v in sent[0]["headers"]}
    status = sent[0]["status"]
    if "_deferred_error" in body:
        deferred = body["_deferred_error"]
        status, headers, body = (
            deferred["status_code"],
            deferred.get("headers", {}),
            {"detail": deferred["detail"]},
        )
    return status, body, headers.get("x-unsloth-refusal")


@pytest.fixture
def quick_padding(monkeypatch):
    monkeypatch.setattr(route, "_TUNNEL_KEEPALIVE_AFTER_S", 0.05)
    monkeypatch.setattr(route, "_TUNNEL_KEEPALIVE_EVERY_S", 0.02)


def _render(app, backend, *, padded):
    async def run():
        sent: list[dict] = []
        backend.rendering = True
        post = asyncio.ensure_future(_post(app, _IMAGE, padded, sent))
        await _until(lambda: _waiting() >= 1)
        if padded:
            await _until(lambda: len(sent) >= 2)
        else:
            await asyncio.sleep(0.3)
        early = list(sent)
        backend.rendering = False
        await post
        return early, sent

    return asyncio.run(run())


def test_the_page_gets_a_reply_that_starts_during_the_render(studio, quick_padding):
    app, backend, saved = studio
    early, sent = _render(app, backend, padded = True)
    assert early and early[0]["status"] == 200
    assert {m["body"] for m in early[1:]} == {b" "}
    status, body, _ = _reply(sent)
    assert status == 200
    assert (
        [image["id"] for image in body["images"]] == [record["id"] for record in saved] == ["img0"]
    )


def test_an_api_client_still_gets_one_reply_at_the_end(studio, quick_padding):
    app, backend, saved = studio
    early, sent = _render(app, backend, padded = False)
    assert early == []
    assert sent[0]["status"] == 200 and len(saved) == 1


def _failures():
    from core.inference.diffusion_families import DIFFUSION_CANCELLED_MSG
    from core.inference.gpu_arbiter import CHAT, GpuBusyForAnotherAccountError
    from fastapi import HTTPException

    return {
        "stopped": RuntimeError(DIFFUSION_CANCELLED_MSG),
        "bad input": ValueError("width is required"),
        "memory": HTTPException(
            400, "needs 34 GB", headers = {"X-Unsloth-Refusal": "memory-estimate"}
        ),
        "lora": HTTPException(400, "reload", headers = {"X-Unsloth-Refusal": "lora-reload"}),
        "another account": GpuBusyForAnotherAccountError(CHAT, 1),
    }


@pytest.mark.parametrize("name", list(_failures()))
def test_a_late_failure_reads_as_it_does_without_padding(studio, quick_padding, monkeypatch, name):
    app, backend, _saved = studio
    sent: list[dict] = []
    padded = True

    def fail_in_engine(**_kwargs):
        deadline = time.monotonic() + 10
        while padded and not sent and time.monotonic() < deadline:
            time.sleep(0.01)
        raise _failures()[name]

    async def fail_in_route(*_args, **_kwargs):
        await asyncio.to_thread(fail_in_engine)

    if name in ("stopped", "bad input"):
        monkeypatch.setattr(backend, "generate", fail_in_engine)
    else:
        monkeypatch.setattr(route, "_generate_diffusion_image_core", fail_in_route)
    asyncio.run(_post(app, _IMAGE, True, sent))
    assert sent[0]["status"] == 200
    late = _reply(sent)
    sent, padded = [], False
    asyncio.run(_post(app, _IMAGE, False, sent))
    assert sent[0]["status"] == late[0] >= 400
    if name == "another account":
        # gpu_busy_route sends this detail as the whole body.
        late = (late[0], late[1]["detail"], late[2])
    assert late == _reply(sent)


def test_speech_starts_its_reply_early_too(studio, quick_padding, monkeypatch):
    app, _backend, _saved = studio
    runs = []
    sent: list[dict] = []

    async def speak(*_args, **_kwargs):
        runs.append(1)
        await _until(lambda: len(sent) >= 2)
        return b"RIFF", 24000, "tts", "orpheus"

    monkeypatch.setattr(route, "_generate_tts_wav", speak)
    monkeypatch.setattr(route, "_persist_tts_clip", lambda *_a, **_k: {"id": "clip0"})
    asyncio.run(_post(app, _SPEECH, True, sent))
    assert sent[1]["body"] == b" "
    status, body, _ = _reply(sent)
    assert (status, body["clip_id"], body["audio"]["sample_rate"]) == (200, "clip0", 24000)
    assert runs == [1]


@pytest.mark.parametrize("fails", [False, True])
def test_a_late_speech_failure_does_not_claim_the_model(studio, quick_padding, monkeypatch, fails):
    from core.inference import llama_keepwarm

    app, _backend, _saved = studio
    claims = []
    sent: list[dict] = []
    monkeypatch.setattr(llama_keepwarm, "_claim_non_preview_slot", lambda: claims.append(1))

    async def speak(*_args, **_kwargs):
        await _until(lambda: len(sent) >= 2)
        if fails:
            raise RuntimeError("the speech engine stopped")
        return b"RIFF", 24000, "tts", "orpheus"

    monkeypatch.setattr(route, "_generate_tts_wav", speak)
    monkeypatch.setattr(route, "_persist_tts_clip", lambda *_a, **_k: {"id": "clip0"})
    asyncio.run(_post(llama_keepwarm.LlamaKeepWarmMiddleware(app), _SPEECH, True, sent))
    assert sent[0]["status"] == 200
    assert (_reply(sent)[0] >= 400) is fails
    assert claims == ([] if fails else [1])


def test_the_padding_beats_the_browsers_first_keep_alive_probe():
    # Chromium and Edge: 45 s without traffic.
    assert max(route._TUNNEL_KEEPALIVE_AFTER_S, route._TUNNEL_KEEPALIVE_EVERY_S) < 45
