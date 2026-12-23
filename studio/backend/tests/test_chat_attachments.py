# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import base64
import copy
import json
import os
import sqlite3
import sys
from pathlib import Path

import pytest
from fastapi import HTTPException

_backend = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, _backend)

from routes import chat_history
from storage import studio_db
from utils.paths import studio_db_path

PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
PNG_DATA_URL = "data:image/png;base64," + base64.b64encode(PNG_BYTES).decode("ascii")


def _reset_studio_db(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "Projects"))
    monkeypatch.setattr(studio_db, "_schema_ready", set())


def _thread(
    thread_id: str = "thread-1",
    title: str = "Test Chat",
    pair_id: str | None = None,
) -> dict:
    return {
        "id": thread_id,
        "title": title,
        "modelType": "base",
        "modelId": "test-model",
        "pairId": pair_id,
        "archived": False,
        "createdAt": 1_700_000_000_000,
    }


def _message(
    message_id: str,
    created_at: int = 1_700_000_000_000,
    attachments = None,
    thread_id: str = "thread-1",
) -> dict:
    message = {
        "id": message_id,
        "threadId": thread_id,
        "parentId": None,
        "role": "user",
        "content": [{"type": "text", "text": "hello"}],
        "createdAt": created_at,
    }
    if attachments is not None:
        message["attachments"] = attachments
    return message


def _image_attachment(attachment_id: str = "att-1", name: str = "photo.png") -> dict:
    return {
        "id": attachment_id,
        "type": "image",
        "name": name,
        "contentType": "image/png",
        "content": [{"type": "image", "image": PNG_DATA_URL}],
        "status": {"type": "complete"},
    }


def _seed(
    tmp_path,
    monkeypatch,
    attachments,
    message_id: str = "msg-1",
):
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread())
    studio_db.upsert_chat_message(_message(message_id, attachments = attachments))


def _set_raw_attachments_json(message_id: str, raw: str) -> None:
    conn = sqlite3.connect(studio_db_path())
    try:
        conn.execute(
            "UPDATE chat_messages SET attachments_json = ? WHERE id = ?",
            (raw, message_id),
        )
        conn.commit()
    finally:
        conn.close()


def _raw_attachments_json(message_id: str):
    conn = sqlite3.connect(studio_db_path())
    try:
        row = conn.execute(
            "SELECT attachments_json FROM chat_messages WHERE id = ?",
            (message_id,),
        ).fetchone()
        return row[0] if row is not None else None
    finally:
        conn.close()


def test_list_chat_attachments_empty_db(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    assert studio_db.list_chat_attachments() == []


def test_list_chat_attachments_round_trip(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, [_image_attachment()])
    records = studio_db.list_chat_attachments()
    assert len(records) == 1
    record = records[0]
    assert record["id"] == "att-1"
    assert record["messageId"] == "msg-1"
    assert record["threadId"] == "thread-1"
    assert record["threadTitle"] == "Test Chat"
    assert record["name"] == "photo.png"
    assert record["type"] == "image"
    assert record["contentType"] == "image/png"
    assert record["createdAt"] == 1_700_000_000_000
    # Base64 length estimate is within padding error.
    assert abs(record["sizeBytes"] - len(PNG_BYTES)) <= 2


def test_list_chat_attachments_counts_text_utf8(tmp_path, monkeypatch):
    text = "héllo wörld é世界"
    attachment = {
        "id": "att-txt",
        "type": "document",
        "name": "notes.txt",
        "content": [{"type": "text", "text": text}],
    }
    _seed(tmp_path, monkeypatch, [attachment])
    records = studio_db.list_chat_attachments()
    assert records[0]["sizeBytes"] == len(text.encode("utf-8"))


def test_list_chat_attachments_no_content_size_is_none(tmp_path, monkeypatch):
    attachment = {"id": "att-empty", "name": "ghost.bin", "content": []}
    _seed(tmp_path, monkeypatch, [attachment])
    records = studio_db.list_chat_attachments()
    assert records[0]["sizeBytes"] is None
    assert records[0]["name"] == "ghost.bin"


def test_list_chat_attachments_defaults_missing_name(tmp_path, monkeypatch):
    attachment = {"id": "att-noname", "content": []}
    _seed(tmp_path, monkeypatch, [attachment])
    assert studio_db.list_chat_attachments()[0]["name"] == "attachment"


def test_list_chat_attachments_sanitizes_structured_metadata(tmp_path, monkeypatch):
    attachment = {
        "id": "att-weird",
        "name": {"nested": "name"},
        "type": ["image"],
        "contentType": {"mime": "image/png"},
        "content": [],
    }
    _seed(tmp_path, monkeypatch, [attachment])
    record = studio_db.list_chat_attachments()[0]
    assert record["name"] == "attachment"
    assert record["type"] is None
    assert record["contentType"] is None


def test_list_chat_attachments_skips_malformed_rows(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread())
    for i, raw in enumerate(
        [
            "not json at all",
            '{"id": "att-obj"}',
            "null",
            "[]",
            '[{"noid": true}, "just a string", 42]',
            '[{"id": ""}]',
        ]
    ):
        message_id = f"msg-bad-{i}"
        studio_db.upsert_chat_message(_message(message_id))
        _set_raw_attachments_json(message_id, raw)
    studio_db.upsert_chat_message(_message("msg-good", attachments = [_image_attachment("att-ok")]))
    records = studio_db.list_chat_attachments()
    assert [r["id"] for r in records] == ["att-ok"]


def test_list_chat_attachments_orders_newest_first(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread())
    studio_db.upsert_chat_message(
        _message("msg-old", 1_700_000_000_000, [_image_attachment("att-old")])
    )
    studio_db.upsert_chat_message(
        _message("msg-new", 1_700_000_100_000, [_image_attachment("att-new")])
    )
    assert [r["id"] for r in studio_db.list_chat_attachments()] == ["att-new", "att-old"]


def test_list_chat_attachments_survives_missing_thread_row(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread())
    studio_db.upsert_chat_message(_message("msg-1", attachments = [_image_attachment()]))
    conn = sqlite3.connect(studio_db_path())
    try:
        conn.execute("DELETE FROM chat_threads WHERE id = 'thread-1'")
        conn.commit()
    finally:
        conn.close()
    records = studio_db.list_chat_attachments()
    assert len(records) == 1
    assert records[0]["threadTitle"] is None


def test_list_chat_attachments_includes_compare_pair_id(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread(pair_id = "pair-1"))
    studio_db.upsert_chat_message(_message("msg-compare", attachments = [_image_attachment()]))
    record = studio_db.list_chat_attachments()[0]
    assert record["threadId"] == "thread-1"
    assert record["pairId"] == "pair-1"


def test_list_chat_attachments_gone_after_thread_delete(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, [_image_attachment()])
    studio_db.delete_chat_threads(["thread-1"])
    assert studio_db.list_chat_attachments() == []


def test_get_chat_attachment_found_and_missing(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, [_image_attachment()])
    attachment = studio_db.get_chat_attachment("msg-1", "att-1")
    assert attachment is not None
    assert attachment["content"][0]["image"] == PNG_DATA_URL
    assert studio_db.get_chat_attachment("msg-1", "att-missing") is None
    assert studio_db.get_chat_attachment("msg-missing", "att-1") is None


def test_delete_chat_attachment_keeps_others(tmp_path, monkeypatch):
    _seed(
        tmp_path,
        monkeypatch,
        [_image_attachment("att-1"), _image_attachment("att-2", "other.png")],
    )
    assert studio_db.delete_chat_attachment("msg-1", "att-1") is True
    assert studio_db.get_chat_attachment("msg-1", "att-1") is None
    assert studio_db.get_chat_attachment("msg-1", "att-2") is not None
    assert [r["id"] for r in studio_db.list_chat_attachments()] == ["att-2"]


@pytest.mark.parametrize("content_part", [False, True])
@pytest.mark.parametrize("revision", [None, 4])
def test_attachment_deletion_invalidates_saved_usage_inputs(
    tmp_path, monkeypatch, content_part, revision
):
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread())
    message = _message("msg-1", attachments = [] if content_part else [_image_attachment()])
    message["metadata"] = {"customField": "preserved"}
    if revision is not None:
        message["metadata"]["revision"] = revision
    if content_part:
        message["content"].append({"type": "image", "image": PNG_DATA_URL})
    studio_db.upsert_chat_message(message)
    attachment_id = studio_db.list_chat_attachments()[0]["id"]

    assert studio_db.delete_chat_attachment("msg-1", attachment_id) is True
    saved = studio_db.get_chat_message("thread-1", "msg-1")
    assert saved["metadata"] == {"customField": "preserved", "revision": (revision or 0) + 1}
    assert studio_db.delete_chat_attachment("msg-1", attachment_id) is False
    assert studio_db.get_chat_message("thread-1", "msg-1")["metadata"] == saved["metadata"]


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("content_parts", [False, True])
@pytest.mark.parametrize("pruned", [False, True])
def test_stale_attachment_writes_cannot_restore_a_saved_usage_revision(
    tmp_path, monkeypatch, batch, content_parts, pruned
):
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread())
    original = _message("msg-1", attachments = [])
    original["metadata"] = {"revision": 4, "customField": "preserved"}
    if content_parts:
        original["content"].extend(
            [
                {"type": "image", "image": PNG_DATA_URL},
                {"type": "audio", "audio": "data:audio/wav;base64,AAAA"},
            ]
        )
    else:
        original["attachments"] = [_image_attachment("att-1"), _image_attachment("att-2")]
    studio_db.upsert_chat_message(original)
    attachment_ids = [item["id"] for item in studio_db.list_chat_attachments()]

    def write(message):
        if batch:
            studio_db.sync_chat_messages("thread-1", [message])
        else:
            studio_db.upsert_chat_message(message)
        return studio_db.get_chat_message("thread-1", "msg-1")

    assert studio_db.delete_chat_attachment("msg-1", attachment_ids[0]) is True
    intermediate = studio_db.get_chat_message("thread-1", "msg-1")
    assert intermediate["metadata"]["revision"] == 5
    assert write(original)["metadata"]["revision"] == 5
    assert studio_db.delete_chat_attachment("msg-1", attachment_ids[1]) is True
    if pruned:
        studio_db.sync_chat_messages("thread-1", [], prune_missing = True)
        assert studio_db.get_chat_message("thread-1", "msg-1") is None

    for stale in [original, intermediate, original]:
        saved = write(stale)
        assert saved["metadata"] == {"revision": 6, "customField": "preserved"}
        assert saved["content"] == [{"type": "text", "text": "hello"}]
        assert saved["attachments"] == []
    assert original["metadata"]["revision"] == 4
    assert intermediate["metadata"]["revision"] == 5

    clean = copy.deepcopy(saved)
    clean["metadata"]["revision"] = 4
    assert write(clean)["metadata"]["revision"] == 6
    clean["metadata"]["revision"] = 7
    assert write(clean)["metadata"]["revision"] == 7
    revised_stale = copy.deepcopy(original)
    revised_stale["metadata"]["revision"] = 7
    assert write(revised_stale)["metadata"]["revision"] == 9
    assert write(revised_stale)["metadata"]["revision"] == 9


def test_attachment_and_content_sharing_a_deleted_id_advance_revision_once(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread())
    part = {"type": "image", "image": PNG_DATA_URL}
    attachment_id = studio_db._content_part_id(part)
    message = _message("msg-1", attachments = [_image_attachment(attachment_id)])
    message["content"].append(part)
    message["metadata"] = {"revision": 4}
    studio_db.upsert_chat_message(message)

    assert studio_db.delete_chat_attachment("msg-1", attachment_id) is True
    studio_db.sync_chat_messages("thread-1", [], prune_missing = True)
    saved = studio_db.upsert_chat_message(message)

    assert saved["metadata"]["revision"] == 5
    assert saved["attachments"] == []
    assert saved["content"] == [{"type": "text", "text": "hello"}]


def test_delete_last_chat_attachment_stores_empty_list(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, [_image_attachment()])
    assert studio_db.delete_chat_attachment("msg-1", "att-1") is True
    # '[]' not NULL: NULL triggers the legacy IndexedDB backfill and resurrects the attachment.
    assert _raw_attachments_json("msg-1") == "[]"
    assert studio_db.list_chat_attachments() == []
    message = studio_db.get_chat_message("thread-1", "msg-1")
    assert message is not None
    assert message["content"] == [{"type": "text", "text": "hello"}]
    assert message["attachments"] == []


def test_delete_chat_attachment_missing_targets(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, [_image_attachment()])
    assert studio_db.delete_chat_attachment("msg-missing", "att-1") is False
    assert studio_db.delete_chat_attachment("msg-1", "att-missing") is False
    _set_raw_attachments_json("msg-1", "not json")
    assert studio_db.delete_chat_attachment("msg-1", "att-1") is False


def test_list_attachments_route(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, [_image_attachment()])
    result = chat_history.list_attachments(current_subject = "unsloth")
    assert [a["id"] for a in result["attachments"]] == ["att-1"]


def test_attachment_file_serves_image_bytes(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, [_image_attachment()])
    response = chat_history.get_attachment_file("msg-1", "att-1", current_subject = "unsloth")
    assert response.body == PNG_BYTES
    assert response.media_type == "image/png"


def test_attachment_file_tolerates_whitespace_in_base64(tmp_path, monkeypatch):
    encoded = base64.b64encode(PNG_BYTES).decode("ascii")
    wrapped = "\n".join(encoded[i : i + 8] for i in range(0, len(encoded), 8))
    attachment = _image_attachment()
    attachment["content"] = [{"type": "image", "image": "data:image/png;base64," + wrapped}]
    _seed(tmp_path, monkeypatch, [attachment])
    response = chat_history.get_attachment_file("msg-1", "att-1", current_subject = "unsloth")
    assert response.body == PNG_BYTES


def test_attachment_file_corrupt_base64_is_422(tmp_path, monkeypatch):
    attachment = _image_attachment()
    attachment["content"] = [{"type": "image", "image": "data:image/png;base64,%%%"}]
    _seed(tmp_path, monkeypatch, [attachment])
    with pytest.raises(HTTPException) as excinfo:
        chat_history.get_attachment_file("msg-1", "att-1", current_subject = "unsloth")
    assert excinfo.value.status_code == 422


def test_attachment_file_accepts_urlsafe_base64(tmp_path, monkeypatch):
    data = bytes(range(251, 256)) * 3
    payload = base64.urlsafe_b64encode(data).decode("ascii")
    assert "-" in payload or "_" in payload
    attachment = _image_attachment()
    attachment["content"] = [{"type": "image", "image": "data:image/png;base64," + payload}]
    _seed(tmp_path, monkeypatch, [attachment])
    response = chat_history.get_attachment_file("msg-1", "att-1", current_subject = "unsloth")
    assert response.body == data


def test_attachment_file_accepts_missing_padding(tmp_path, monkeypatch):
    payload = base64.b64encode(PNG_BYTES).decode("ascii").rstrip("=")
    attachment = _image_attachment()
    attachment["content"] = [{"type": "image", "image": "data:image/png;base64," + payload}]
    _seed(tmp_path, monkeypatch, [attachment])
    response = chat_history.get_attachment_file("msg-1", "att-1", current_subject = "unsloth")
    assert response.body == PNG_BYTES


def test_attachment_file_serves_percent_encoded_data_url(tmp_path, monkeypatch):
    attachment = _image_attachment()
    attachment["content"] = [{"type": "image", "image": "data:text/plain,hello%20world"}]
    _seed(tmp_path, monkeypatch, [attachment])
    response = chat_history.get_attachment_file("msg-1", "att-1", current_subject = "unsloth")
    assert response.body == b"hello world"
    # Non-image data URL types are clamped so markup never renders same-origin.
    assert response.media_type == "application/octet-stream"


def test_attachment_file_serves_text_parts(tmp_path, monkeypatch):
    attachment = {
        "id": "att-txt",
        "type": "document",
        "name": "notes.txt",
        "content": [
            {"type": "text", "text": "<attachment name=notes.txt>\nfirst\n</attachment>"},
            {"type": "text", "text": "[PDF: notes.pdf]\nsecond"},
            {"type": "text", "text": "third"},
        ],
    }
    _seed(tmp_path, monkeypatch, [attachment])
    response = chat_history.get_attachment_file("msg-1", "att-txt", current_subject = "unsloth")
    assert response.body.decode("utf-8") == "first\nsecond\nthird"
    assert response.media_type.startswith("text/plain")


def test_attachment_file_unwraps_a_pasted_text_attachment(tmp_path, monkeypatch):
    attachment = {
        "id": "att-paste",
        "type": "document",
        "name": "Pasted text",
        "content": [
            {
                "type": "text",
                "text": "<pasted_text name=Pasted text bytes=11>\nhello\nworld\n</pasted_text>",
            }
        ],
    }
    _seed(tmp_path, monkeypatch, [attachment])
    response = chat_history.get_attachment_file("msg-1", "att-paste", current_subject = "unsloth")
    assert response.body.decode("utf-8") == "hello\nworld"


def test_attachment_file_no_content_is_404(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, [{"id": "att-empty", "name": "ghost", "content": []}])
    with pytest.raises(HTTPException) as excinfo:
        chat_history.get_attachment_file("msg-1", "att-empty", current_subject = "unsloth")
    assert excinfo.value.status_code == 404


def test_attachment_file_missing_message_is_404(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    with pytest.raises(HTTPException) as excinfo:
        chat_history.get_attachment_file("nope", "att-1", current_subject = "unsloth")
    assert excinfo.value.status_code == 404


def test_attachment_file_non_data_url_image_is_404(tmp_path, monkeypatch):
    attachment = _image_attachment()
    attachment["content"] = [{"type": "image", "image": "https://example.com/a.png"}]
    _seed(tmp_path, monkeypatch, [attachment])
    with pytest.raises(HTTPException) as excinfo:
        chat_history.get_attachment_file("msg-1", "att-1", current_subject = "unsloth")
    assert excinfo.value.status_code == 404


def test_attachment_file_defaults_media_type(tmp_path, monkeypatch):
    payload = base64.b64encode(b"raw-bytes").decode("ascii")
    attachment = _image_attachment()
    attachment["content"] = [{"type": "image", "image": "data:;base64," + payload}]
    _seed(tmp_path, monkeypatch, [attachment])
    response = chat_history.get_attachment_file("msg-1", "att-1", current_subject = "unsloth")
    assert response.body == b"raw-bytes"
    assert response.media_type == "application/octet-stream"


def test_attachment_file_svg_media_type(tmp_path, monkeypatch):
    svg = b"<svg xmlns='http://www.w3.org/2000/svg'/>"
    payload = base64.b64encode(svg).decode("ascii")
    attachment = _image_attachment()
    attachment["content"] = [{"type": "image", "image": "data:image/svg+xml;base64," + payload}]
    _seed(tmp_path, monkeypatch, [attachment])
    response = chat_history.get_attachment_file("msg-1", "att-1", current_subject = "unsloth")
    assert response.body == svg
    # SVG can carry scripts, so it downloads as bytes instead of rendering.
    assert response.media_type == "application/octet-stream"


def test_delete_attachment_route_then_404(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, [_image_attachment()])
    result = chat_history.delete_attachment("msg-1", "att-1", current_subject = "unsloth")
    assert result == {"ok": True}
    with pytest.raises(HTTPException) as excinfo:
        chat_history.delete_attachment("msg-1", "att-1", current_subject = "unsloth")
    assert excinfo.value.status_code == 404


WAV_BYTES = b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00"
WAV_B64 = base64.b64encode(WAV_BYTES).decode("ascii")


def _audio_attachment(attachment_id: str = "att-audio") -> dict:
    return {
        "id": attachment_id,
        "type": "file",
        "name": "clip.wav",
        "contentType": "audio/wav",
        "content": [{"type": "audio", "audio": {"data": WAV_B64, "format": "wav"}}],
        "status": {"type": "complete"},
    }


def test_audio_attachment_lists_with_size(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, [_audio_attachment()])
    records = studio_db.list_chat_attachments()
    assert len(records) == 1
    assert records[0]["id"] == "att-audio"
    assert abs(records[0]["sizeBytes"] - len(WAV_BYTES)) <= 2


def test_audio_attachment_file_serves_bytes(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, [_audio_attachment()])
    response = chat_history.get_attachment_file("msg-1", "att-audio", current_subject = "unsloth")
    assert response.body == WAV_BYTES
    assert response.media_type == "audio/wav"


@pytest.mark.parametrize(
    "mime_type, served", [("video/mp4", "video/mp4"), ("video/webm;codecs=vp9", "video/webm")]
)
def test_video_attachment_file_serves_bytes_and_lists_with_size(
    tmp_path, monkeypatch, mime_type, served
):
    clip = b"\0\0\0\x18ftypmp42" * 100
    attachment = {
        "id": "att-video",
        "type": "file",
        "name": "clip",
        "contentType": mime_type,
        "content": [
            {
                "type": "file",
                "filename": "clip",
                "data": base64.b64encode(clip).decode("ascii"),
                "mimeType": mime_type,
            }
        ],
        "status": {"type": "complete"},
    }
    _seed(tmp_path, monkeypatch, [attachment])
    response = chat_history.get_attachment_file("msg-1", "att-video", current_subject = "unsloth")
    assert response.body == clip
    assert response.media_type == served
    assert abs(studio_db.list_chat_attachments()[0]["sizeBytes"] - len(clip)) <= 2


def test_audio_attachment_media_type_from_format(tmp_path, monkeypatch):
    attachment = _audio_attachment()
    attachment["contentType"] = None
    attachment["content"] = [{"type": "audio", "audio": {"data": WAV_B64, "format": "mp3"}}]
    _seed(tmp_path, monkeypatch, [attachment])
    response = chat_history.get_attachment_file("msg-1", "att-audio", current_subject = "unsloth")
    assert response.media_type == "audio/mpeg"


def test_audio_attachment_corrupt_payload_is_422(tmp_path, monkeypatch):
    attachment = _audio_attachment()
    attachment["content"] = [{"type": "audio", "audio": {"data": "%%%", "format": "wav"}}]
    _seed(tmp_path, monkeypatch, [attachment])
    with pytest.raises(HTTPException) as excinfo:
        chat_history.get_attachment_file("msg-1", "att-audio", current_subject = "unsloth")
    assert excinfo.value.status_code == 422


def _compare_message(message_id: str = "msg-cmp") -> dict:
    return {
        "id": message_id,
        "threadId": "thread-1",
        "parentId": None,
        "role": "user",
        "content": [
            {"type": "image", "image": PNG_DATA_URL},
            {"type": "audio", "audio": WAV_B64},
            {"type": "text", "text": "compare these"},
        ],
        "createdAt": 1_700_000_000_000,
    }


def _seed_compare(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread())
    studio_db.upsert_chat_message(_compare_message())


_CONTENT_PART_PREFIX = "content-part-sha256-"


def _content_part_id_for(message_id: str, kind: str) -> str:
    """Content-part ids are SHA-256 hashes, not indices, so look them up from the listing."""
    for record in studio_db.list_chat_attachments():
        if record["messageId"] == message_id and record["type"] == kind:
            return record["id"]
    raise AssertionError(f"no {kind} content-part upload for {message_id}")


def test_content_part_uploads_are_listed(tmp_path, monkeypatch):
    _seed_compare(tmp_path, monkeypatch)
    records = studio_db.list_chat_attachments()
    assert all(r["id"].startswith(_CONTENT_PART_PREFIX) for r in records)
    assert {r["type"] for r in records} == {"image", "audio"}
    image = next(r for r in records if r["type"] == "image")
    assert image["contentType"] == "image/png"
    assert abs(image["sizeBytes"] - len(PNG_BYTES)) <= 2
    audio = next(r for r in records if r["type"] == "audio")
    assert audio["type"] == "audio"


def test_content_part_file_serves_image_bytes(tmp_path, monkeypatch):
    _seed_compare(tmp_path, monkeypatch)
    image_id = _content_part_id_for("msg-cmp", "image")
    response = chat_history.get_attachment_file("msg-cmp", image_id, current_subject = "unsloth")
    assert response.body == PNG_BYTES
    assert response.media_type == "image/png"


def test_content_part_delete_keeps_text(tmp_path, monkeypatch):
    _seed_compare(tmp_path, monkeypatch)
    image_id = _content_part_id_for("msg-cmp", "image")
    assert studio_db.delete_chat_attachment("msg-cmp", image_id) is True
    message = studio_db.get_chat_message("thread-1", "msg-cmp")
    types = [p["type"] for p in message["content"]]
    assert types == ["audio", "text"]
    remaining = studio_db.list_chat_attachments()
    assert [r["type"] for r in remaining] == ["audio"]
    assert remaining[0]["id"].startswith(_CONTENT_PART_PREFIX)
    assert remaining[0]["id"] != image_id


def test_content_part_delete_rejects_non_blob(tmp_path, monkeypatch):
    _seed_compare(tmp_path, monkeypatch)
    assert len(studio_db.list_chat_attachments()) == 2
    assert studio_db.delete_chat_attachment("msg-cmp", _CONTENT_PART_PREFIX + "0" * 64) is False
    assert studio_db.delete_chat_attachment("msg-cmp", "content-part-99") is False
    assert studio_db.delete_chat_attachment("msg-cmp", "content-part-x") is False


def test_text_only_messages_not_listed_as_uploads(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread())
    message = _message("msg-txt")
    message["content"] = [{"type": "text", "text": 'discussing an "image" and "audio" here'}]
    studio_db.upsert_chat_message(message)
    assert studio_db.list_chat_attachments() == []


def test_remote_image_urls_are_not_listed_as_uploads(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread())
    message = _message("msg-remote")
    message["content"] = [
        {"type": "image", "image": "https://example.com/cat.png"},
        {"type": "text", "text": "look at this"},
    ]
    studio_db.upsert_chat_message(message)
    assert studio_db.list_chat_attachments() == []
    assert studio_db.get_chat_attachment("msg-remote", "content-part-0") is None
    assert studio_db.delete_chat_attachment("msg-remote", "content-part-0") is False
    stored = studio_db.get_chat_message("thread-1", "msg-remote")
    assert [p["type"] for p in stored["content"]] == ["image", "text"]


def test_html_data_url_serves_as_octet_stream(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread())
    html_b64 = base64.b64encode(b"<script>alert(1)</script>").decode()
    message = _message("msg-html")
    message["content"] = [
        {"type": "image", "image": f"data:text/html;base64,{html_b64}"},
    ]
    studio_db.upsert_chat_message(message)
    attachment_id = _content_part_id_for("msg-html", "image")
    response = chat_history.get_attachment_file(
        "msg-html", attachment_id, current_subject = "unsloth"
    )
    # Never echo a script-capable media type back under the app origin.
    assert response.media_type == "application/octet-stream"
    assert response.body == b"<script>alert(1)</script>"


def test_svg_data_url_serves_as_octet_stream(tmp_path, monkeypatch):
    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread())
    svg_b64 = base64.b64encode(b"<svg onload='x'/>").decode()
    message = _message("msg-svg")
    message["content"] = [
        {"type": "image", "image": f"data:image/svg+xml;base64,{svg_b64}"},
    ]
    studio_db.upsert_chat_message(message)
    attachment_id = _content_part_id_for("msg-svg", "image")
    response = chat_history.get_attachment_file("msg-svg", attachment_id, current_subject = "unsloth")
    assert response.media_type == "application/octet-stream"


def test_png_data_url_keeps_its_media_type(tmp_path, monkeypatch):
    _seed_compare(tmp_path, monkeypatch)
    image_id = _content_part_id_for("msg-cmp", "image")
    response = chat_history.get_attachment_file("msg-cmp", image_id, current_subject = "unsloth")
    assert response.media_type == "image/png"


def test_a_sweep_never_creates_the_originals_folder(tmp_path, monkeypatch):
    from core import chat_originals

    _reset_studio_db(tmp_path, monkeypatch)
    assert chat_originals.sweep(force = True) == 0
    assert not chat_originals.originals_dir().exists()


def test_a_sweep_rechecks_a_stale_snapshot_before_removing(tmp_path, monkeypatch):
    from core import chat_originals

    _reset_studio_db(tmp_path, monkeypatch)
    sha256, size = chat_originals.save([b"%PDF-1.4 kept"])
    path = chat_originals.originals_dir() / sha256
    os.utime(path, (0, 0))
    studio_db.upsert_chat_thread(_thread())
    attachment = {
        "id": "att-1",
        "type": "document",
        "name": "a.pdf",
        "contentType": "application/pdf",
        "content": [{"type": "text", "text": "x"}],
        "original": {"sha256": sha256, "sizeBytes": size},
    }
    studio_db.upsert_chat_message(_message("msg-1", attachments = [attachment]))
    monkeypatch.setattr(studio_db, "referenced_chat_original_hashes", lambda: set())
    assert chat_originals.sweep(force = True) == 0
    assert path.is_file()
    studio_db.delete_chat_threads(["thread-1"])
    assert chat_originals.sweep(force = True) == 1
    assert not path.exists()


def _docx_with_original(tmp_path, monkeypatch) -> tuple[dict, dict]:
    from core import chat_originals

    _reset_studio_db(tmp_path, monkeypatch)
    sha256, size = chat_originals.save([b"PK\x03\x04 docx bytes"])
    studio_db.upsert_chat_thread(_thread())
    without = {
        "id": "att-1",
        "type": "document",
        "name": "report.docx",
        "contentType": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "content": [{"type": "text", "text": "extracted"}],
        "status": {"type": "complete"},
    }
    return without, {**without, "original": {"sha256": sha256, "sizeBytes": size}}


@pytest.mark.parametrize("write", ["sync", "upsert"])
def test_a_write_without_the_original_keeps_the_stored_one(tmp_path, monkeypatch, write):
    without, saved = _docx_with_original(tmp_path, monkeypatch)
    studio_db.sync_chat_messages("thread-1", [_message("msg-1", attachments = [saved])])
    resend = _message("msg-1", attachments = [without, _image_attachment("att-2")])
    if write == "sync":
        studio_db.sync_chat_messages("thread-1", [resend])
    else:
        studio_db.upsert_chat_message(resend)

    stored = json.loads(_raw_attachments_json("msg-1"))
    assert [a["id"] for a in stored] == ["att-1", "att-2"]
    assert stored[0]["original"] == saved["original"]
    assert "original" not in stored[1]
    assert studio_db.referenced_chat_original_hashes() == {saved["original"]["sha256"]}
    response = chat_history.get_attachment_file("msg-1", "att-1", current_subject = "unsloth")
    assert response.media_type == "application/octet-stream"
    assert Path(response.path).name == saved["original"]["sha256"]


@pytest.mark.parametrize("seeded", [True, False])
def test_a_later_duplicate_in_one_sync_keeps_the_original_an_earlier_one_sent(
    tmp_path, monkeypatch, seeded
):
    without, saved = _docx_with_original(tmp_path, monkeypatch)
    if seeded:
        studio_db.sync_chat_messages("thread-1", [_message("msg-1", attachments = [saved])])
    replaced = {**saved, "original": {"sha256": "b" * 64, "sizeBytes": 3}}
    studio_db.sync_chat_messages(
        "thread-1",
        [_message("msg-1", attachments = [replaced]), _message("msg-1", attachments = [without])],
    )
    assert json.loads(_raw_attachments_json("msg-1"))[0]["original"] == replaced["original"]


def test_a_resent_original_or_removed_attachment_is_not_restored(tmp_path, monkeypatch):
    without, saved = _docx_with_original(tmp_path, monkeypatch)
    studio_db.sync_chat_messages("thread-1", [_message("msg-1", attachments = [saved])])
    studio_db.sync_chat_messages("thread-1", [_message("msg-2", attachments = [without])])
    assert "original" not in json.loads(_raw_attachments_json("msg-2"))[0]
    replaced = {**saved, "original": {"sha256": "b" * 64, "sizeBytes": 3}}
    studio_db.sync_chat_messages("thread-1", [_message("msg-1", attachments = [replaced])])
    assert json.loads(_raw_attachments_json("msg-1"))[0]["original"]["sha256"] == "b" * 64
    studio_db.sync_chat_messages("thread-1", [_message("msg-1", attachments = [])])
    assert json.loads(_raw_attachments_json("msg-1")) == []


def test_originals_upload_takes_any_name_and_caps_tool_only_files_higher(tmp_path, monkeypatch):
    import io

    from fastapi import UploadFile

    from core import chat_originals

    _reset_studio_db(tmp_path, monkeypatch)
    monkeypatch.setattr(chat_originals, "MAX_BYTES", 4)
    monkeypatch.setattr(chat_originals, "TOOL_ONLY_MAX_BYTES", 8)

    def upload(name: str, data: bytes) -> dict:
        file = UploadFile(io.BytesIO(data), filename = name)
        return chat_history.upload_attachment_original(file, current_subject = "unsloth")

    assert upload("data.csv", b"a,b")["sizeBytes"] == 3
    assert upload("t.PARQUET", b"12345678")["sizeBytes"] == 8
    for name, data in (("a.pdf", b"12345"), ("notes.rtf", b"12345"), ("t.parquet", b"123456789")):
        with pytest.raises(HTTPException) as refused:
            upload(name, data)
        assert refused.value.status_code == 413, name


def test_rtf_label_is_stripped_from_the_stored_text():
    assert chat_history._attachment_body_text("[RTF: notes.rtf]\nhello") == "hello"


def test_image_original_keeps_safe_raster_media_type(tmp_path, monkeypatch):
    from core import chat_originals

    _reset_studio_db(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(_thread())
    png_sha, png_size = chat_originals.save([b"\x89PNG\r\n\x1a\n"])
    svg_sha, svg_size = chat_originals.save([b"<svg/>"])
    studio_db.upsert_chat_message(
        _message(
            "msg-img",
            attachments = [
                {
                    **_image_attachment("att-png"),
                    "original": {"sha256": png_sha, "sizeBytes": png_size},
                },
                {
                    **_image_attachment("att-png-param"),
                    "contentType": "image/png; charset=binary",
                    "original": {"sha256": png_sha, "sizeBytes": png_size},
                },
                {
                    **_image_attachment("att-untyped"),
                    "contentType": "",
                    "original": {"sha256": png_sha, "sizeBytes": png_size},
                },
                {
                    "id": "att-svg",
                    "type": "image",
                    "name": "bad.svg",
                    "contentType": "image/svg+xml",
                    "content": [{"type": "image", "image": "data:image/svg+xml;base64,PHN2Zy8+"}],
                    "original": {"sha256": svg_sha, "sizeBytes": svg_size},
                },
                {
                    "id": "att-svg-param",
                    "type": "image",
                    "name": "bad-param.svg",
                    "contentType": "image/svg+xml; charset=utf-8",
                    "content": [{"type": "image", "image": "data:image/png;base64,iVBORw0KGgo="}],
                    "original": {"sha256": svg_sha, "sizeBytes": svg_size},
                },
                {
                    "id": "att-x-svg-xml",
                    "type": "image",
                    "name": "bad-xml.svg",
                    "contentType": "image/x-svg+xml",
                    "content": [{"type": "image", "image": "data:image/x-svg+xml;base64,PHN2Zy8+"}],
                    "original": {"sha256": svg_sha, "sizeBytes": svg_size},
                },
                {
                    "id": "att-custom-xml",
                    "type": "image",
                    "name": "bad-custom.xml",
                    "contentType": "image/vnd.custom+xml",
                    "content": [{"type": "image", "image": "data:image/png;base64,iVBORw0KGgo="}],
                    "original": {"sha256": svg_sha, "sizeBytes": svg_size},
                },
            ],
        )
    )
    png_resp = chat_history.get_attachment_file("msg-img", "att-png", current_subject = "unsloth")
    png_param_resp = chat_history.get_attachment_file(
        "msg-img", "att-png-param", current_subject = "unsloth"
    )
    untyped_resp = chat_history.get_attachment_file(
        "msg-img", "att-untyped", current_subject = "unsloth"
    )
    svg_resp = chat_history.get_attachment_file("msg-img", "att-svg", current_subject = "unsloth")
    svg_param_resp = chat_history.get_attachment_file(
        "msg-img", "att-svg-param", current_subject = "unsloth"
    )
    x_svg_resp = chat_history.get_attachment_file(
        "msg-img", "att-x-svg-xml", current_subject = "unsloth"
    )
    custom_xml_resp = chat_history.get_attachment_file(
        "msg-img", "att-custom-xml", current_subject = "unsloth"
    )
    assert png_resp.media_type == "image/png"
    assert png_resp.headers.get("x-content-type-options") == "nosniff"
    assert png_param_resp.media_type == "image/png"
    assert untyped_resp.media_type == "image/png"
    assert svg_resp.media_type == "application/octet-stream"
    assert svg_param_resp.media_type == "application/octet-stream"
    assert x_svg_resp.media_type == "application/octet-stream"
    assert custom_xml_resp.media_type == "application/octet-stream"
