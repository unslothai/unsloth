# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os

import pytest

import core.inference.audio_gallery as gallery


@pytest.fixture(autouse = True)
def _tmp_gallery(monkeypatch, tmp_path):
    monkeypatch.setattr(gallery, "studio_root", lambda: tmp_path)


def _wav():
    return b"RIFF\x24\x00\x00\x00WAVEfmt "


def _meta(**over):
    base = {
        "prompt": "hello from a sloth",
        "model": "unsloth/orpheus-3b-0.1-ft",
        "audio_type": "snac",
        "sample_rate": 24000,
        "duration_s": 1.5,
        "created_at": "2026-08-06T00:00:00Z",
    }
    base.update(over)
    return base


def _save_with_mtime(prompt: str, t: float) -> dict:
    record = gallery.save(_wav(), _meta(prompt = prompt))
    os.utime(gallery.gallery_dir() / f"{record['id']}.wav", (t, t))
    return record


def test_prune_under_both_caps_reads_no_sidecar(monkeypatch):
    for i in range(5):
        gallery.save(_wav(), _meta(prompt = f"clip {i}"))
    monkeypatch.setenv("UNSLOTH_AUDIO_GALLERY_MAX_CLIPS", "5")
    reads = []
    monkeypatch.setattr(gallery, "_read_meta", lambda path: reads.append(path))
    assert gallery._prune_to_cap() == 0
    assert reads == []


@pytest.mark.parametrize("over", ["count", "bytes", "source_bytes"])
def test_prune_just_over_a_cap_still_prunes_the_oldest(monkeypatch, over):
    first = _save_with_mtime("first", 100.0)
    if over == "source_bytes":
        (gallery.gallery_dir() / f"{first['id']}.source.wav").write_bytes(b"s" * 64)
    second = _save_with_mtime("second", 200.0)
    size = (gallery.gallery_dir() / f"{second['id']}.wav").stat().st_size
    if over == "count":
        monkeypatch.setenv("UNSLOTH_AUDIO_GALLERY_MAX_CLIPS", "1")
    else:
        monkeypatch.setenv("UNSLOTH_AUDIO_GALLERY_MAX_CLIPS", "0")
        slack = 63 if over == "source_bytes" else -1
        monkeypatch.setenv("UNSLOTH_AUDIO_GALLERY_MAX_BYTES", str(2 * size + slack))
    assert gallery._prune_to_cap() == 1
    assert gallery.audio_path(first["id"]) is None
    assert gallery.audio_path(second["id"]) is not None


@pytest.mark.parametrize("grouped", [False, True])
def test_a_clip_starred_while_the_prune_reads_is_kept(monkeypatch, grouped):
    from storage import library_db

    if grouped:
        old = gallery.save(_wav(), _meta(workflow = "separate", group_id = "g", role = "vocals"))
        sibling = gallery.save(_wav(), _meta(workflow = "separate", group_id = "g", role = "backing"))
        for record in (old, sibling):
            os.utime(gallery.audio_path(record["id"]), (100, 100))
    else:
        old = _save_with_mtime("old", 100.0)
    _save_with_mtime("new", 200.0)
    monkeypatch.setenv("UNSLOTH_AUDIO_GALLERY_MAX_CLIPS", "1")
    read_sources = gallery._sources_in_use

    def _star_meanwhile(directory, leaving):
        library_db.add_favorites([f"audio:{old['id']}"])
        return read_sources(directory, leaving)

    monkeypatch.setattr(gallery, "_sources_in_use", _star_meanwhile)
    assert gallery._prune_to_cap() == 0
    assert gallery.audio_path(old["id"]) is not None
    if grouped:
        assert gallery.audio_path(sibling["id"]) is not None


def test_a_clip_starred_while_the_cleanup_deletes_is_kept_or_reported_gone(monkeypatch):
    import threading
    import traceback

    from fastapi import HTTPException

    from core import library

    kept = _save_with_mtime("newest", 300.0)
    clips = [_save_with_mtime(f"old {n}", 100.0 + n) for n in range(2)]
    monkeypatch.setenv("UNSLOTH_AUDIO_GALLERY_MAX_CLIPS", "1")
    from routes.library import ItemPatch, patch_item

    answers = {}

    def _star(clip_id):
        try:
            answers[clip_id] = patch_item(
                ItemPatch(id = f"audio:{clip_id}", favorite = True), "unsloth"
            )
        except HTTPException as exc:
            answers[clip_id] = exc.status_code

    stars = []
    read_meta = gallery._read_meta

    def _star_meanwhile(path):
        # The first deletion has begun: every check of the favorites is over.
        if not stars and threading.current_thread() is threading.main_thread():
            if traceback.extract_stack()[-2].name == "_prune_to_cap":
                stars.extend(threading.Thread(target = _star, args = (c["id"],)) for c in clips)
                for star in stars:
                    star.start()
                    star.join(0.5)
        return read_meta(path)

    monkeypatch.setattr(gallery, "_read_meta", _star_meanwhile)
    gallery._prune_to_cap()
    for star in stars:
        star.join(20)
    assert len(answers) == 2
    for clip_id, answer in answers.items():
        assert (answer == {"ok": True}) is (gallery.audio_path(clip_id) is not None)
    assert library.item_exists(f"audio:{kept['id']}")


@pytest.mark.parametrize("kind", ["image", "video", "audio", "upload"])
def test_no_gallery_is_locked_after_the_favorites(monkeypatch, tmp_path, kind):
    """starring() takes the gallery first: the other order anywhere would be a deadlock."""
    from core import library
    from core.inference import gallery_flags, image_gallery, video_gallery
    from routes.library import ItemPatch, patch_item

    for module in (image_gallery, video_gallery):
        monkeypatch.setattr(module, "studio_root", lambda: tmp_path)
    ref = _save_with_mtime("clip", 100.0)["id"] if kind == "audio" else "0" * 32
    if kind in ("image", "video"):
        module = image_gallery if kind == "image" else video_gallery
        (module.gallery_dir() / f"{ref}.{'png' if kind == 'image' else 'mp4'}").write_bytes(b"x")
    real, late = gallery_flags._lock, []

    class _Lock:
        def __enter__(self):
            if library._replace_lock.locked() and not real._is_owned():
                late.append(kind)
            return real.__enter__()

        def __exit__(self, *exc):
            return real.__exit__(*exc)

    monkeypatch.setattr(gallery_flags, "_lock", _Lock())
    item = f"{kind}:{ref}"
    for change in ({"favorite": True}, {"name": "New name"}, {"favorite": False}):
        assert patch_item(ItemPatch(id = item, **change), "unsloth") == {"ok": True}
    library.mark_opened(item)
    library.list_items()
    assert not late
