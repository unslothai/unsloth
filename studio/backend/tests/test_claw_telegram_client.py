# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""TelegramClient against the local fake Bot API (and httpx mock transports for failure paths)."""

from __future__ import annotations

import asyncio
import logging
import threading
from pathlib import Path

import httpx
import pytest
from PIL import Image

from core.claw.channels.telegram import TelegramClient, TelegramError, safe_filename
from core.claw.telegram_format import render_chunks, utf16_len

from ._fake_telegram_api import OWNER_ID, FakeTelegram, _html_error

TOKEN = "123456789:AAH-test-token-that-must-never-leak-0123"


@pytest.fixture
def fake(tmp_path):
    server = FakeTelegram(token = TOKEN, upload_dir = tmp_path / "uploads")
    server.base_url = server.start()
    yield server
    server.stop()


def run(coro):
    return asyncio.run(coro)


async def _with_client(fake: FakeTelegram, body, **kwargs):
    client = TelegramClient(TOKEN, fake.base_url, **kwargs)
    sleeps: list[float] = []

    async def no_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    client._sleep = no_sleep
    client.sleeps = sleeps
    try:
        return await body(client)
    finally:
        await client.close()


def _mock_client(handler) -> TelegramClient:
    client = TelegramClient(TOKEN, "https://api.telegram.org")
    client._http = httpx.AsyncClient(transport = httpx.MockTransport(handler))
    client.sleeps = []

    async def no_sleep(seconds: float) -> None:
        client.sleeps.append(seconds)

    client._sleep = no_sleep
    return client


def _image(
    path: Path,
    size: tuple[int, int],
    fmt: str = "PNG",
) -> Path:
    Image.new("RGB", size, (200, 30, 30)).save(path, fmt)
    return path


def test_get_me_and_delete_webhook(fake):
    async def body(client):
        me = await client.get_me()
        await client.delete_webhook()
        return me

    me = run(_with_client(fake, body))
    assert me["username"] == "fake_claw_bot"
    assert fake.calls["deleteWebhook"] == 1


def test_get_updates_offset_semantics(fake):
    first = fake.inject_text("one")
    second = fake.inject_text("two")

    async def body(client):
        updates = await client.get_updates(None, timeout = 0)
        assert [u["update_id"] for u in updates] == [first["update_id"], second["update_id"]]
        offset = updates[-1]["update_id"] + 1
        assert await client.get_updates(offset, timeout = 0) == []
        third = fake.inject_text("three")
        assert [u["message"]["text"] for u in await client.get_updates(offset, timeout = 0)] == [
            "three"
        ]
        # Long polling returns as soon as an update arrives.
        offset = third["update_id"] + 1
        threading.Timer(0.3, fake.inject_text, args = ("four",)).start()
        polled = await client.get_updates(offset, timeout = 5)
        return [u["message"]["text"] for u in polled]

    assert run(_with_client(fake, body)) == ["four"]


def _long_reply() -> str:
    parts = []
    for n in range(14):
        parts.append(
            f"## Section {n}\n\nSome **bold** text with <tags> & ampersands. " + "filler " * 60
        )
        parts.append("- item one\n- item `two`\n- [link](https://example.com/page?a=1&b=2)")
    parts.insert(
        6, "```python\n" + "\n".join(f"x_{i} = {i} < {i + 1}" for i in range(150)) + "\n```"
    )
    return "\n\n".join(parts)


def test_each_chunk_of_a_long_reply_is_accepted(fake):
    reply = _long_reply()
    assert len(reply) > 10000

    async def body(client):
        return [await client.send_html_chunk(OWNER_ID, chunk) for chunk in render_chunks(reply)]

    ids = run(_with_client(fake, body))
    messages = [m for m in fake.sent if m["method"] == "sendMessage"]
    assert len(ids) == len(messages) >= 3
    assert ids == [m["message_id"] for m in messages]
    for message in messages:
        assert message["parse_mode"] == "HTML"
        assert utf16_len(message["text"]) <= 4096
        assert _html_error(message["text"]) is None
    text = "".join(m["text"] for m in messages)
    assert text.count("Section") == 14
    assert text.count("x_") == 150


def test_a_chunk_telegram_cannot_parse_goes_out_as_plain_text(fake):
    async def body(client):
        return [
            await client.send_html_chunk(OWNER_ID, "<b>fine</b> first"),
            await client.send_html_chunk(OWNER_ID, "<b>broken &amp; <i>unclosed</b>"),
        ]

    ids = run(_with_client(fake, body))
    assert len(ids) == 2
    first, second = fake.sent
    assert first["parse_mode"] == "HTML" and first["text"] == "<b>fine</b> first"
    assert second["parse_mode"] is None and second["text"] == "broken & unclosed"


def test_plain_text_is_split_without_parse_mode(fake):
    async def body(client):
        return await client.send_plain(OWNER_ID, "plain <b>not html</b> & " + "x" * 5000)

    ids = run(_with_client(fake, body))
    # The cut prefers the last space, then hard-cuts the unbroken run.
    assert [len(m["text"]) for m in fake.sent] == [23, 4096, 904]
    assert len(ids) == 3
    assert all(m["parse_mode"] is None for m in fake.sent)
    assert fake.sent[0]["text"] == "plain <b>not html</b> &"


def test_upload_routes_by_type(fake, tmp_path):
    png = _image(tmp_path / "chart.png", (64, 48))
    jpg = _image(tmp_path / "photo.jpg", (640, 480), "JPEG")
    gif = _image(tmp_path / "anim.gif", (32, 32), "GIF")
    wide = _image(tmp_path / "wide.png", (2100, 100))  # ratio 21 > 20
    huge = _image(tmp_path / "huge.png", (9000, 1500))  # width + height > 10000
    pdf = tmp_path / "report.pdf"
    pdf.write_bytes(b"%PDF-1.4\n%fake\n")
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"\x00\x00\x00\x18ftypmp42fake")
    webm = tmp_path / "screen.webm"
    webm.write_bytes(b"\x1a\x45\xdf\xa3fake")
    notes = tmp_path / "notes.txt"
    notes.write_text("hello")
    order = [png, jpg, gif, wide, huge, pdf, video, webm, notes]

    async def body(client):
        return [await client.upload_file(OWNER_ID, path) for path in order]

    ids = run(_with_client(fake, body))
    methods = [m["method"] for m in fake.sent]
    assert methods == [
        "sendPhoto",
        "sendPhoto",
        "sendAnimation",
        "sendDocument",
        "sendDocument",
        "sendDocument",
        "sendVideo",
        "sendDocument",
        "sendDocument",
    ]
    assert ids == [m["message_id"] for m in fake.sent]
    fields = [next(iter(m["files"])) for m in fake.sent]
    assert fields == [
        "photo",
        "photo",
        "animation",
        "document",
        "document",
        "document",
        "video",
        "document",
        "document",
    ]
    for message, field, path in zip(fake.sent, fields, order, strict = True):
        upload = message["files"][field]
        assert upload["filename"] == path.name
        assert Path(upload["path"]).read_bytes() == path.read_bytes()


def test_rejected_video_is_resent_as_document(fake, tmp_path):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\x00\x00\x00\x18ftypmp42fake")
    original = fake.handle

    def handle(method, params, files):
        if method == "sendVideo":
            return 400, {"ok": False, "error_code": 400, "description": "Bad Request: wrong file"}
        return original(method, params, files)

    fake.handle = handle

    async def body(client):
        return await client.upload_file(OWNER_ID, clip)

    message_id = run(_with_client(fake, body))
    assert [m["method"] for m in fake.sent] == ["sendDocument"]
    assert fake.sent[0]["message_id"] == message_id


def test_rejected_photo_is_resent_as_document(fake, tmp_path):
    png = _image(tmp_path / "chart.png", (64, 48))
    original = fake.handle

    def handle(method, params, files):
        if method == "sendPhoto":
            return 400, {
                "ok": False,
                "error_code": 400,
                "description": "Bad Request: PHOTO_INVALID_DIMENSIONS",
            }
        return original(method, params, files)

    fake.handle = handle

    async def body(client):
        return await client.upload_file(OWNER_ID, png, caption = "a chart")

    message_id = run(_with_client(fake, body))
    assert [m["method"] for m in fake.sent] == ["sendDocument"]
    assert fake.sent[0]["message_id"] == message_id
    assert fake.sent[0]["caption"] == "a chart"


def test_file_over_50_mb_is_refused_before_upload(fake, tmp_path):
    big = tmp_path / "big.bin"
    with open(big, "wb") as handle:
        handle.truncate(50 * 1024 * 1024 + 1)

    async def body(client):
        with pytest.raises(TelegramError) as caught:
            await client.upload_file(OWNER_ID, big)
        return caught.value

    error = run(_with_client(fake, body))
    assert error.code == 413 and "50 MB" in error.description
    assert fake.sent == []


def test_429_is_retried_after_retry_after(fake):
    fake.fail_next["sendMessage"] = 2

    async def body(client):
        ids = await client.send_plain(OWNER_ID, "hello")
        return ids, list(client.sleeps)

    ids, sleeps = run(_with_client(fake, body))
    assert len(ids) == 1
    assert sleeps == [1.0, 1.0]
    assert fake.calls["sendMessage"] == 3


def test_429_gives_up_after_three_retries(fake):
    fake.fail_next["sendMessage"] = 10

    async def body(client):
        with pytest.raises(TelegramError) as caught:
            await client.send_plain(OWNER_ID, "hello")
        return caught.value, list(client.sleeps)

    error, sleeps = run(_with_client(fake, body))
    assert error.code == 429 and error.retry_after == 1
    assert sleeps == [1.0, 1.0, 1.0]
    assert fake.calls["sendMessage"] == 4


def test_retry_after_is_capped():
    def handler(request):
        return httpx.Response(
            429,
            json = {
                "ok": False,
                "error_code": 429,
                "description": "Too Many Requests",
                "parameters": {"retry_after": 600},
            },
        )

    client = _mock_client(handler)

    async def body():
        try:
            with pytest.raises(TelegramError):
                await client.call("getMe")
        finally:
            await client.close()

    run(body())
    assert client.sleeps == [60.0, 60.0, 60.0]


def test_server_errors_back_off_then_succeed():
    answers = [
        httpx.Response(502, text = "bad gateway"),
        httpx.Response(503, json = {"ok": False}),
        httpx.Response(200, json = {"ok": True, "result": {"id": 1}}),
    ]

    client = _mock_client(lambda request: answers.pop(0))

    async def body():
        try:
            return await client.get_me()
        finally:
            await client.close()

    assert run(body()) == {"id": 1}
    assert client.sleeps == [1.0, 2.0]


def test_network_errors_raise_without_the_token():
    seen: list[str] = []

    def handler(request):
        seen.append(str(request.url))
        raise httpx.ConnectError(f"cannot reach {request.url}", request = request)

    client = _mock_client(handler)

    async def body():
        try:
            with pytest.raises(TelegramError) as caught:
                await client.get_me()
            return caught.value
        finally:
            await client.close()

    error = run(body())
    assert len(seen) == 4 and TOKEN in seen[0]
    assert client.sleeps == [1.0, 2.0, 4.0]
    assert error.code == 0
    for rendered in (str(error), repr(error), error.description):
        assert TOKEN not in rendered
        assert "AAH-test-token" not in rendered
    assert "bot<token>" in str(error)
    assert error.__cause__ is None and error.__suppress_context__


def test_api_error_is_raised_with_description():
    client = _mock_client(
        lambda request: httpx.Response(
            400, json = {"ok": False, "error_code": 400, "description": "Bad Request: chat not found"}
        )
    )

    async def body():
        try:
            with pytest.raises(TelegramError) as caught:
                await client.call("sendMessage", {"chat_id": 1, "text": "x"})
            return caught.value
        finally:
            await client.close()

    error = run(body())
    assert (error.method, error.code, error.description) == (
        "sendMessage",
        400,
        "Bad Request: chat not found",
    )
    assert client.sleeps == []


def test_send_chat_action_is_best_effort(fake):
    failing = _mock_client(
        lambda request: httpx.Response(
            400, json = {"ok": False, "error_code": 400, "description": "Bad Request"}
        )
    )

    async def body():
        try:
            await failing.send_chat_action(OWNER_ID)
        finally:
            await failing.close()

    run(body())

    async def ok(client):
        await client.send_chat_action(OWNER_ID, "upload_document")

    run(_with_client(fake, ok))
    assert fake.calls["sendChatAction"] == 1


def test_httpx_request_log_is_redacted(caplog):
    caplog.set_level(logging.INFO, logger = "httpx")
    logging.getLogger("httpx").info(
        'HTTP Request: %s %s "%s"',
        "POST",
        f"https://api.telegram.org/bot{TOKEN}/getUpdates",
        "HTTP/1.1 200 OK",
    )
    assert "bot<token>/getUpdates" in caplog.text
    assert TOKEN not in caplog.text


def _document_file_id(update: dict) -> str:
    return update["message"]["document"]["file_id"]


def test_download_gives_the_bytes_and_a_sanitized_name(fake, tmp_path):
    source = tmp_path / "report.pdf"
    source.write_bytes(b"%PDF-1.4 content")
    update = fake.inject_document(str(source), file_name = "../../etc/evil\x07name\u202e.pdf")
    file_id = _document_file_id(update)

    async def body(client):
        given = update["message"]["document"]["file_name"]
        return [
            await client.download_bytes(file_id, given),
            await client.download_bytes(file_id),
            await client.download_bytes(file_id, "y" * 300 + ".pdf"),
            await client.download_bytes(file_id, "..."),
        ]

    (data, first), (_, fallback), (_, long_name), (_, dots) = run(_with_client(fake, body))
    assert data == b"%PDF-1.4 content"
    assert first == "evilname.pdf"
    assert fallback == dots == "report.pdf"
    assert len(long_name) == 120 and long_name.endswith(".pdf")


def test_download_refuses_files_over_20_mb(fake, tmp_path):
    big = tmp_path / "big.zip"
    with open(big, "wb") as handle:
        handle.truncate(20 * 1024 * 1024 + 1)
    file_id = _document_file_id(fake.inject_document(str(big)))

    async def body(client):
        with pytest.raises(TelegramError) as caught:
            await client.download_bytes(file_id)
        return caught.value

    error = run(_with_client(fake, body))
    assert error.code == 413 and "20 MB" in error.description


@pytest.mark.parametrize(
    "name,fallback,expected",
    [
        ("report.pdf", None, "report.pdf"),
        ("C:\\Users\\me\\Desktop\\notes.txt", None, "notes.txt"),
        ("a/b/../c.txt", None, "c.txt"),
        ("we<i>rd|na:me?.md", None, "we_i_rd_na_me_.md"),
        ("\x00\x1f", "docs/file_12.jpg", "file_12.jpg"),
        (".hidden", None, "hidden"),
        ("", "", "file"),
        ("ü" * 200 + ".txt", None, "ü" * 98 + ".txt"),
    ],
)
def test_safe_filename(name, fallback, expected):
    assert safe_filename(name, fallback) == expected


def test_buttons_go_out_and_a_press_comes_back_as_a_callback_query(fake):
    async def body(client):
        sent = await client.send_with_buttons(
            OWNER_ID,
            "Approve <code>rm -rf out</code>?",
            [[("Allow", "ap:k1:a"), ("Deny", "ap:k1:d")]],
        )
        fake.press(sent, "ap:k1:a")
        fake.inject_text("plain message")
        only_messages = await client.get_updates(None, timeout = 1)
        both = await client.get_updates(
            None, timeout = 1, allowed_updates = ("message", "callback_query")
        )
        return sent, only_messages, both

    sent, only_messages, both = run(_with_client(fake, body))
    message = fake.sent[-1]
    assert message["message_id"] == sent and message["parse_mode"] == "HTML"
    assert message["reply_markup"] == {
        "inline_keyboard": [
            [
                {"text": "Allow", "callback_data": "ap:k1:a"},
                {"text": "Deny", "callback_data": "ap:k1:d"},
            ]
        ]
    }
    assert [list(u)[0:1] for u in only_messages] == [["message"]]
    query = next(u["callback_query"] for u in both if "callback_query" in u)
    assert query["data"] == "ap:k1:a" and query["from"]["id"] == OWNER_ID
    assert query["message"]["message_id"] == sent


def test_buttons_with_unparsable_html_go_out_plain(fake):
    async def body(client):
        return await client.send_with_buttons(OWNER_ID, "a <b>b", [[("Deny", "ap:k1:d")]])

    run(_with_client(fake, body))
    message = fake.sent[-1]
    assert message["parse_mode"] is None and message["text"] == "a b"
    assert message["reply_markup"]["inline_keyboard"][0][0]["text"] == "Deny"


def test_edit_removes_the_keyboard_and_answers_are_best_effort(fake):
    async def body(client):
        sent = await client.send_with_buttons(OWNER_ID, "Approve?", [[("Allow", "ap:k:a")]])
        await client.edit_message_text(OWNER_ID, sent, "Allowed in Studio")
        await client.edit_message_text(OWNER_ID, sent, "")  # refused by Telegram, not raised
        await client.answer_callback_query("cb1", "x" * 300)
        return sent

    sent = run(_with_client(fake, body))
    edit = next(m for m in fake.sent if m["method"] == "editMessageText")
    assert edit["edited_message_id"] == sent and edit["text"] == "Allowed in Studio"
    assert edit["reply_markup"] == {"inline_keyboard": []}
    answer = next(m for m in fake.sent if m["method"] == "answerCallbackQuery")
    assert answer["callback_query_id"] == "cb1" and len(answer["text"]) == 200


def test_a_polling_conflict_is_a_409(fake):
    fake.conflict = True

    async def body(client):
        with pytest.raises(TelegramError) as raised:
            await client.get_updates(None, timeout = 1)
        return raised.value

    error = run(_with_client(fake, body))
    assert error.code == 409 and "Conflict" in error.description
