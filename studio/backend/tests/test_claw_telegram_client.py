# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path

import httpx
from PIL import Image

from core.claw.channels import telegram_pairing
from core.claw.channels.telegram import TelegramClient, TelegramError

from ._fake_telegram_api import OWNER_ID, STRANGER_ID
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


def test_reply_chunks_go_out_as_html_or_plain_text_when_telegram_cannot_parse_one(fake):
    chunks = ["<b>bold</b> &amp; more", "<b>broken &amp; <i>unclosed</b>"]

    async def body(client):
        return [await client.send_html_chunk(OWNER_ID, chunk) for chunk in chunks]

    ids, _ = _with_client(fake.base, body)
    assert ids == [m["message_id"] for m in fake.sent]
    sent = [(m["parse_mode"], m["text"]) for m in fake.sent]
    assert sent == [("HTML", chunks[0]), (None, "broken & unclosed")]


def test_upload_routes_by_type(fake, tmp_path):
    images = {"photo.jpg": (640, 480), "anim.gif": (32, 32), "wide.png": (2100, 100)}
    images["huge.png"] = (9000, 1500)
    expected = [
        ("photo.jpg", "photo"),
        ("anim.gif", "animation"),
        ("wide.png", "document"),
        ("huge.png", "document"),
        ("report.pdf", "document"),
        ("clip.mp4", "video"),
        ("song.mp3", "audio"),
        ("note.ogg", "voice"),
    ]
    for name, _ in expected:
        if name in images:
            Image.new("RGB", images[name], (200, 30, 30)).save(tmp_path / name)
        else:
            (tmp_path / name).write_bytes(b"fake " + name.encode())

    async def body(client):
        ids = [await client.upload_file(OWNER_ID, tmp_path / name) for name, _ in expected]
        fake.refuse["sendVoice"] = "Bad Request: VOICE_MESSAGES_FORBIDDEN"
        return [*ids, await client.upload_file(OWNER_ID, tmp_path / "note.ogg", "<b>memo</b>")]

    ids, _ = _with_client(fake.base, body)
    assert ids == [m["message_id"] for m in fake.sent]
    for message, (name, field) in zip(
        fake.sent, [*expected, ("note.ogg", "document")], strict = True
    ):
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
    assert error.code == 413 and fake.sent == []

    os.truncate(big, 20 * 1024 * 1024 + 1)
    file_id = fake.inject_document(str(big))["message"]["document"]["file_id"]
    error, _ = _with_client(fake.base, lambda client: client.download_bytes(file_id))
    assert error.code == 413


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
    def handler(request):
        assert TOKEN in str(request.url)
        raise httpx.ConnectError(f"cannot reach {request.url}", request = request)

    error, sleeps = _with_client(
        "https://api.telegram.org", lambda client: client.get_me(), handler
    )
    assert error.code == 0 and sleeps == [1.0, 2.0, 4.0]
    for rendered in (str(error), repr(error), error.description):
        assert TOKEN.split(":")[1] not in rendered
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


def _pair(fake, *tries):
    session = telegram_pairing.PairingSession(TOKEN, fake.base, "fake_claw_bot")
    session.code = "424242"
    for sender, code in tries:
        fake.inject_text(f"/pair {code}", from_id = sender)

    async def done(_):
        pass

    asyncio.run(asyncio.wait_for(session.run(done), 20))
    return session


def test_a_strangers_wrong_codes_lock_out_only_the_stranger(fake):
    guesses = [(STRANGER_ID, f"{n:06d}") for n in range(telegram_pairing.PAIR_MAX_WRONG)]
    session = _pair(fake, *guesses, (STRANGER_ID, "424242"), (OWNER_ID, "424242"))
    assert (session.state, session.owner_user_id) == ("saving", OWNER_ID)
    assert [(m["chat_id"], m["text"]) for m in fake.sent] == [
        (STRANGER_ID, telegram_pairing.PAIR_LOCKED),
        (OWNER_ID, telegram_pairing.PAIRED_GREETING),
    ]
