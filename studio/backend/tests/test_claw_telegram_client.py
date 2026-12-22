# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""TelegramClient against the local fake Bot API (and httpx mock transports for failure paths)."""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from pathlib import Path

import httpx
import pytest
from PIL import Image

from core.claw.channels.telegram import TelegramClient, TelegramError
from core.claw.telegram_format import render_chunks

from ._fake_telegram_api import OWNER_ID
from .test_claw_service import TOKEN, fake  # noqa: F401


def _with_client(
    base: str,
    body,
    transport = None,
):
    async def main():
        client = TelegramClient(TOKEN, base)
        if transport:
            client._http = httpx.AsyncClient(transport = httpx.MockTransport(transport))
        sleeps: list[float] = []

        async def no_sleep(seconds: float) -> None:
            sleeps.append(seconds)

        client._sleep = no_sleep
        try:
            return await body(client), sleeps
        except TelegramError as exc:
            return exc, sleeps
        finally:
            await client.close()

    return asyncio.run(main())


def test_get_updates_offset_semantics(fake):
    first, second = fake.inject_text("one"), fake.inject_text("two")

    async def body(client):
        updates = await client.get_updates(None, timeout = 0)
        assert [u["update_id"] for u in updates] == [first["update_id"], second["update_id"]]
        offset = updates[-1]["update_id"] + 1
        assert await client.get_updates(offset, timeout = 0) == []
        threading.Timer(0.3, fake.inject_text, args = ("three",)).start()
        return await client.get_updates(offset, timeout = 5)

    polled, _ = _with_client(fake.base, body)
    assert [u["message"]["text"] for u in polled] == ["three"]


def test_reply_chunks_go_out_as_html_or_plain_text_when_telegram_cannot_parse_one(fake):
    section = "## Section\n\nSome **bold** text with <tags> & ampersands. " + "filler " * 60
    chunks = render_chunks("\n\n".join([section] * 20))

    async def body(client):
        ids = [await client.send_html_chunk(OWNER_ID, chunk) for chunk in chunks]
        return [*ids, await client.send_html_chunk(OWNER_ID, "<b>broken &amp; <i>unclosed</b>")]

    ids, _ = _with_client(fake.base, body)
    assert len(chunks) >= 3 and ids == [m["message_id"] for m in fake.sent]
    assert [(m["parse_mode"], m["text"]) for m in fake.sent] == [
        *(("HTML", chunk) for chunk in chunks),
        (None, "broken & unclosed"),
    ]


def test_upload_routes_by_type(fake, tmp_path):
    images = {
        "chart.png": (64, 48),
        "photo.jpg": (640, 480),
        "anim.gif": (32, 32),
        "wide.png": (2100, 100),
        "huge.png": (9000, 1500),
    }
    for name, size in images.items():
        Image.new("RGB", size, (200, 30, 30)).save(tmp_path / name)
    routes = {
        "photo": ["chart.png", "photo.jpg"],
        "animation": ["anim.gif"],
        "document": ["wide.png", "huge.png", "report.pdf", "screen.webm", "take.wav"],
        "video": ["clip.mp4"],
        "audio": ["song.mp3", "memo.m4a"],
        "voice": ["note.opus", "note.ogg"],
    }
    expected = [(name, field) for field, names in routes.items() for name in names]
    for name, _ in expected:
        if not (tmp_path / name).exists():
            (tmp_path / name).write_bytes(b"fake " + name.encode())

    async def body(client):
        ids = [await client.upload_file(OWNER_ID, tmp_path / name) for name, _ in expected]
        fake.refuse["sendVoice"] = "Bad Request: VOICE_MESSAGES_FORBIDDEN"
        return [*ids, await client.upload_file(OWNER_ID, tmp_path / "note.ogg", "<b>memo</b>")]

    ids, _ = _with_client(fake.base, body)
    assert ids == [m["message_id"] for m in fake.sent]
    expected.append(("note.ogg", "document"))
    for message, (name, field) in zip(fake.sent, expected, strict = True):
        assert message["method"] == f"send{field.capitalize()}", name
        upload = message["files"][field]
        assert upload["filename"] == name
        assert Path(upload["path"]).read_bytes() == (tmp_path / name).read_bytes()
    assert (message["caption"], message["parse_mode"]) == ("<b>memo</b>", "HTML")


def test_files_over_the_size_limits_are_refused(fake, tmp_path):
    big = tmp_path / "big.zip"
    big.touch()
    os.truncate(big, 50 * 1024 * 1024 + 1)
    error, _ = _with_client(fake.base, lambda client: client.upload_file(OWNER_ID, big))
    assert error.code == 413 and "50 MB" in error.description
    assert fake.sent == []

    os.truncate(big, 20 * 1024 * 1024 + 1)
    update = fake.inject_document(str(big))
    file_id = update["message"]["document"]["file_id"]
    error, _ = _with_client(fake.base, lambda client: client.download_bytes(file_id))
    assert error.code == 413 and "20 MB" in error.description


def test_server_errors_back_off_then_succeed_and_an_api_error_is_raised_at_once():
    answers = [
        httpx.Response(502, text = "bad gateway"),
        httpx.Response(503, json = {"ok": False}),
        httpx.Response(429, json = {"ok": False, "parameters": {"retry_after": 9}}),
        httpx.Response(200, json = {"ok": True, "result": {"id": 1}}),
        httpx.Response(400, json = {"ok": False, "error_code": 400, "description": "no chat"}),
    ]

    def call(body):
        return _with_client("https://api.telegram.org", body, lambda request: answers.pop(0))

    assert call(lambda client: client.get_me()) == ({"id": 1}, [1.0, 2.0, 9.0])
    error, sleeps = call(lambda client: client.call("sendMessage", {"chat_id": 1, "text": "x"}))
    assert (error.method, error.code, error.description) == ("sendMessage", 400, "no chat")
    assert sleeps == []


def test_network_errors_raise_without_the_token():
    seen: list[str] = []

    def handler(request):
        seen.append(str(request.url))
        raise httpx.ConnectError(f"cannot reach {request.url}", request = request)

    error, sleeps = _with_client(
        "https://api.telegram.org", lambda client: client.get_me(), handler
    )
    assert len(seen) == 4 and TOKEN in seen[0]
    assert sleeps == [1.0, 2.0, 4.0]
    assert error.code == 0
    for rendered in (str(error), repr(error), error.description):
        assert TOKEN.split(":")[1] not in rendered
    assert "bot<token>" in str(error)
    assert error.__cause__ is None and error.__suppress_context__


def test_httpx_request_log_is_redacted(caplog):
    caplog.set_level(logging.INFO, logger = "httpx")
    url = f"https://api.telegram.org/bot{TOKEN}/getUpdates"
    logging.getLogger("httpx").info('HTTP Request: %s %s "%s"', "POST", url, "HTTP/1.1 200 OK")
    assert "bot<token>/getUpdates" in caplog.text
    assert TOKEN not in caplog.text


def test_download_gives_the_bytes_and_a_sanitized_name(fake, tmp_path):
    source = tmp_path / "report.pdf"
    source.write_bytes(b"%PDF-1.4 content")
    file_id = fake.inject_document(str(source))["message"]["document"]["file_id"]
    names = {
        "../../etc/evil\x07name\u202e.pdf": "evilname.pdf",
        None: "report.pdf",
        "...": "report.pdf",
        "y" * 300 + ".pdf": "y" * 116 + ".pdf",
    }

    async def body(client):
        return [await client.download_bytes(file_id, name) for name in names]

    downloads, _ = _with_client(fake.base, body)
    assert downloads == [(b"%PDF-1.4 content", name) for name in names.values()]
