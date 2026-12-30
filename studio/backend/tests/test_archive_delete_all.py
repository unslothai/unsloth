# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Delete all in an archive window that is out of date keeps what another window restored."""

import contextlib

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from auth.authentication import authenticated_via_api_key, get_current_subject
from core.inference import audio_gallery, gallery_flags, image_gallery, transcript_gallery
from routes import chat_history, inference
from storage import studio_db


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    app = FastAPI()
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    app.include_router(inference.router, prefix = "/api/inference")
    app.include_router(inference.studio_router, prefix = "/api/inference")
    app.include_router(chat_history.router, prefix = "/api/chat")
    return TestClient(app)


def _picture():
    meta = {"prompt": "p", "model": "m", "created_at": 1.0, "width": 8, "height": 8}
    meta.update(steps = 1, guidance = 1.0, seed = 1)
    return image_gallery.save(Image.new("RGB", (8, 8)), meta)


def _clip():
    meta = {"prompt": "p", "model": "m", "audio_type": "snac", "sample_rate": 24000}
    meta.update(created_at = "2026-08-06T00:00:00Z", duration_s = 1.0)
    return audio_gallery.save(b"RIFF\x24\x00\x00\x00WAVEfmt ", meta)


def _transcript():
    return transcript_gallery.save({"text": "t", "model": "m", "duration": 1.0}, "t")


@pytest.mark.parametrize("file_locks", [True, False])
@pytest.mark.parametrize(
    "root,save,gallery",
    [
        ("images/gallery", _picture, image_gallery),
        ("audio/gallery", _clip, audio_gallery),
        ("audio/transcripts", _transcript, transcript_gallery),
    ],
)
def test_a_restored_file_is_kept(client, monkeypatch, root, save, gallery, file_locks):
    if not file_locks:
        monkeypatch.setattr(gallery_flags, "_file_lock", lambda _: contextlib.nullcontext(False))
    url = f"/api/inference/{root}/{save()['id']}"

    def files():
        return [p.name for p in gallery.gallery_dir().iterdir() if p.stem in url]

    assert client.delete(url + "?archived_only=true").json() == {"deleted": False}
    assert files()

    assert client.patch(url, json = {"archived": True}).status_code == 200
    assert client.delete(url + "?archived_only=true").json() == {"deleted": True}
    assert not files()
    assert client.delete(url).status_code == 404


def test_a_file_is_kept_when_the_archive_cannot_be_read(client):
    url = f"/api/inference/images/gallery/{_picture()['id']}"
    assert client.patch(url, json = {"archived": True}).status_code == 200
    (image_gallery.gallery_dir() / ".flags.json").write_text("{broken")
    assert client.delete(url + "?archived_only=true").status_code == 503
    assert client.get(url + "/file").status_code == 200


def test_a_picture_archived_after_the_archive_was_damaged_can_be_deleted(client):
    before, after = (f"/api/inference/images/gallery/{_picture()['id']}" for _ in range(2))
    assert client.patch(before, json = {"archived": True}).status_code == 200
    (image_gallery.gallery_dir() / ".flags.json").write_text("{broken")
    assert client.patch(after, json = {"archived": True}).status_code == 200
    assert client.delete(before + "?archived_only=true").json() == {"deleted": False}
    assert client.delete(after + "?archived_only=true").json() == {"deleted": True}


def test_a_restored_chat_is_kept_with_every_chat_of_its_request(client):
    for id, archived in (("a", True), ("b", False), ("c", True)):
        thread = {"id": id, "title": id, "modelType": "base", "archived": archived, "createdAt": 1}
        assert client.post("/api/chat/threads", json = thread).status_code == 200

    def delete(*ids, **extra):
        return client.request("DELETE", "/api/chat/threads", json = {"ids": ids, **extra})

    kept = delete("a", "b", archived_only = True)
    assert (kept.status_code, kept.json()["detail"]["code"]) == (409, "chat_not_archived")
    assert all(studio_db.get_chat_thread(id) for id in "abc")
    assert delete("a", "gone", archived_only = True).status_code == 200
    assert studio_db.get_chat_thread("a") is None
    assert delete("b").status_code == 200
    assert studio_db.get_chat_thread("b") is None and studio_db.get_chat_thread("c")
