# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
from datetime import datetime
from itertools import count
from types import SimpleNamespace

import pytest

from core.inference import gallery_flags, transcript_gallery as gallery


@pytest.fixture(autouse = True)
def isolated_gallery(monkeypatch, tmp_path):
    monkeypatch.setattr(gallery, "studio_root", lambda: tmp_path)


def save(title = "speech.wav"):
    return gallery.save({"text": "Hello 世界", "model": "tiny", "duration": 3.5}, title)


def test_round_trip_preserves_text_and_origin():
    record = save("some/folder/speech.wav")
    assert record["title"] == "speech.wav"
    assert gallery.get(record["id"]) == record
    assert gallery.list_transcripts()["transcripts"] == [gallery.summary(record)]


def test_a_clip_keeps_the_slashes_of_its_text_in_its_title():
    def titled(kind, title):
        source = {"kind": kind, "id": "a" * 32, "name": title}
        return gallery.save({"text": "x", "model": "tiny", "source": source}, title)["title"]

    assert titled("clip", "Call me at 5/6 or any time") == "Call me at 5/6 or any time"
    assert titled("voice", "24/7 support/") == "24/7 support/"
    assert titled("input", "C:\\recordings\\speech.wav") == "speech.wav"


def test_cursor_survives_new_records_and_deletion():
    first, second = save(), save()
    page = gallery.list_transcripts(limit = 1)
    assert page["transcripts"] == [gallery.summary(second)]
    gallery.delete(second["id"])
    save()
    assert gallery.list_transcripts(before = page["next_cursor"])["transcripts"] == [
        gallery.summary(first)
    ]


def test_search_looks_through_titles_and_words_and_pages_like_the_rest():
    bees = gallery.save({"text": "The hive hums in winter", "model": "tiny"}, "Priya and Tom.mp3")
    save("staff meeting.m4a")
    later = gallery.save({"text": "A quiet winter", "model": "tiny"}, "memo.wav")

    def found(**kwargs):
        return [row["id"] for row in gallery.list_transcripts(**kwargs)["transcripts"]]

    assert found(search = "HIVE priya") == [bees["id"]]
    assert found(search = "winter") == [later["id"], bees["id"]]
    page = gallery.list_transcripts(limit = 1, search = "winter")
    assert found(before = page["next_cursor"], search = "winter") == [bees["id"]]
    assert found(search = "nobody said this") == []
    assert len(found(search = "  ")) == 3


def test_clear_keeps_archived_transcripts():
    keep, remove = save(), save()
    gallery.set_archived(keep["id"], True)
    assert gallery.clear() == 1
    assert gallery.get(remove["id"]) is None
    assert gallery.list_transcripts(archived = True)["transcripts"][0]["id"] == keep["id"]
    gallery.set_archived(keep["id"], False)
    assert gallery.list_transcripts()["transcripts"][0]["id"] == keep["id"]


def test_clear_does_not_guess_when_archive_flags_are_corrupt():
    record = save()
    gallery.set_archived(record["id"], True)
    flags_path = gallery_flags._store_path(gallery.gallery_dir())
    flags_path.write_text("broken")
    with pytest.raises(gallery_flags.FlagsUnavailable):
        gallery.clear()
    assert (gallery.gallery_dir() / f"{record['id']}.json").exists()


@pytest.mark.parametrize(
    "contents",
    ["broken", json.dumps({"version": 1, "items": {}, "unreadable": True})],
)
def test_listing_recovers_when_archive_flags_are_unavailable(contents):
    record = save()
    gallery_flags._store_path(gallery.gallery_dir()).write_text(contents)
    assert gallery.list_transcripts()["transcripts"] == [gallery.summary(record)]
    with pytest.raises(gallery_flags.FlagsUnavailable):
        gallery.clear()
    assert gallery.get(record["id"])["text"] == record["text"]


def test_foreign_files_and_unsafe_ids_are_untouched(tmp_path):
    directory = gallery.gallery_dir()
    foreign = directory / ("a" * 32 + ".json")
    foreign.write_text(json.dumps({"text": "foreign"}))
    outside = tmp_path / "private.json"
    outside.write_text("secret")
    assert gallery.get("../private") is None
    assert not gallery.delete("../private")
    assert gallery.clear() == 0
    assert foreign.exists() and outside.exists()


def test_atomic_save_failure_does_not_leave_history_entry(monkeypatch):
    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(gallery.os, "replace", fail)
    with pytest.raises(OSError):
        save()
    assert gallery.list_transcripts()["transcripts"] == []
    assert not list(gallery.gallery_dir().glob("*.tmp"))


def test_account_roots_are_separate(monkeypatch, tmp_path):
    owner = save()
    monkeypatch.setattr(gallery, "is_owner_context", lambda: False)
    monkeypatch.setattr(gallery, "account_path", lambda name: tmp_path / "account" / name)
    monkeypatch.setattr(gallery, "ensure_account_dir", gallery.ensure_dir)
    assert gallery.get(owner["id"]) is None
    account = save()
    monkeypatch.setattr(gallery, "is_owner_context", lambda: True)
    assert gallery.get(account["id"]) is None


def test_archive_and_delete_survive_a_filesystem_without_flock(monkeypatch):
    """Archive and delete use the plain lock; require_file_lock would 500 on a mount without flock."""
    import contextlib

    @contextlib.contextmanager
    def unlockable(directory):
        yield False

    record = save()
    monkeypatch.setattr(gallery_flags, "_file_lock", unlockable)

    assert gallery.set_archived(record["id"], True)["archived"] is True
    assert gallery.delete(record["id"]) is True
    with pytest.raises(gallery_flags.FlagsUnavailable):
        gallery.clear()


DETAILS = {
    "segments": [
        {"start": 0.12, "end": 3.14, "text": "Welcome back.", "speaker": "S01"},
        {"start": 3.21, "end": 7.82, "text": "Check the forecast.", "speaker": "S02"},
    ],
    "words": [{"start": 0.12, "end": 0.5, "word": "Welcome"}],
    "speakers": [{"id": "S01", "label": "Speaker 1"}, {"id": "S02", "label": "Speaker 2"}],
    "source": {"kind": "input", "id": "c" * 32, "name": "meeting.webm"},
    "timestamps": True,
}


def save_details(**overrides):
    result = {"text": "Welcome back. Check the forecast.", "model": "moss", "duration": 7.9}
    return gallery.save({**result, **DETAILS, **overrides}, "meeting.webm")


def test_an_old_record_reads_exactly_as_before():
    record = {
        "id": "d" * 32,
        "title": "old.wav",
        "text": "old words",
        "model": "tiny",
        "duration": 1.0,
        "language": None,
        "created_at": "2026-01-01T00:00:00+00:00",
        "archived": False,
    }
    (gallery.gallery_dir() / f"{record['id']}.json").write_text(json.dumps(record))
    assert gallery.get(record["id"]) == record
    assert gallery.list_transcripts()["transcripts"] == [
        {**record, "segment_count": 0, "has_words": False}
    ]


def test_details_round_trip_and_the_list_carries_counts_only():
    record = save_details()
    assert {key: record[key] for key in DETAILS} == DETAILS
    assert gallery.get(record["id"]) == record
    (row,) = gallery.list_transcripts()["transcripts"]
    assert "segments" not in row and "words" not in row
    assert (row["segment_count"], row["has_words"]) == (2, True)
    assert (row["speakers"], row["source"]) == (DETAILS["speakers"], DETAILS["source"])


def test_malformed_details_are_dropped_and_the_record_survives():
    record = save_details(
        segments = [
            {"start": "soon", "end": 1, "text": "bad time"},
            {"start": 5, "end": 1, "text": "backwards"},
            {"start": 0, "end": 1, "text": "kept"},
            "not a segment",
        ],
        words = [{"start": 0, "end": 1, "word": "ok"}] * 100_001,
        speakers = [{"id": "S01", "label": "Speaker 1"}, {"id": 3}],
        speaker_names = {"S01": "x" * 41, "S99": "ghost"},
        source = {"kind": "path", "id": "/etc/passwd", "name": "x"},
    )
    assert record["segments"] == [{"start": 0.0, "end": 1.0, "text": "kept"}]
    assert record["speakers"] == [{"id": "S01", "label": "Speaker 1"}]
    assert not {"words", "speaker_names", "source"} & set(record)
    path = gallery.gallery_dir() / f"{record['id']}.json"
    data = json.loads(path.read_text(encoding = "utf-8"))
    data.update(segments = {"not": "a list"}, speaker_names = {"S01": 7})
    path.write_text(json.dumps(data))
    read = gallery.get(record["id"])
    assert read["text"] == record["text"]
    assert not {"segments", "speaker_names", "timestamps"} & set(read)


def test_speaker_names_are_validated_cleared_and_written_atomically(monkeypatch):
    record_id = save_details()["id"]
    named = gallery.set_speaker_names(record_id, {"S01": "  Alice ", "S02": "Bob"})
    assert named["speaker_names"] == {"S01": "Alice", "S02": "Bob"}
    assert gallery.set_speaker_names(record_id, {"S02": None})["speaker_names"] == {"S01": "Alice"}
    for names, error in (({"S09": "Ghost"}, "no speaker"), ({"S01": "x" * 41}, "40")):
        with pytest.raises(gallery.TranscriptPatchError, match = error):
            gallery.set_speaker_names(record_id, names)
    assert gallery.get(record_id)["speaker_names"] == {"S01": "Alice"}
    assert "speaker_names" not in gallery.set_speaker_names(record_id, {"S01": ""})
    gallery.set_archived(record_id, True)
    assert gallery.set_speaker_names(record_id, {"S01": "Al"})["archived"] is True
    monkeypatch.setattr(gallery.os, "replace", lambda *a: (_ for _ in ()).throw(OSError("full")))
    with pytest.raises(OSError):
        gallery.set_speaker_names(record_id, {"S01": "Never"})
    assert gallery.get(record_id)["speaker_names"] == {"S01": "Al"}
    assert not list(gallery.gallery_dir().glob(".*.tmp"))


def test_set_content_replaces_only_what_it_is_given():
    record = save_details()
    gallery.set_archived(record["id"], True)
    word = {**DETAILS["words"][0], "word": "Fixed", "confidence": 0.4}
    fixed = gallery.set_content(record["id"], "Fixed text", None, [word])
    assert fixed["archived"] is True and fixed["text"] == "Fixed text"
    assert fixed["words"] == [word] and fixed["segments"] == record["segments"]
    assert "words" not in gallery.set_content(record["id"], None, None, [])
    with pytest.raises(gallery.TranscriptPatchError):
        gallery.set_content(record["id"], "Half", None, None, {"S09": "Ghost"})
    assert gallery.get(record["id"])["text"] == "Fixed text"
    both = gallery.set_content(record["id"], "Both", None, None, {"S01": "Al"})
    assert both["text"] == "Both" and both["speaker_names"] == {"S01": "Al"}
    assert gallery.set_content("e" * 32, "x", None, None) is None


def test_unknown_and_unsafe_ids_have_no_speakers_to_name():
    (gallery.gallery_dir() / ("f" * 32 + ".json")).write_text(json.dumps({"text": "foreign"}))
    for transcript_id in ("../private", "e" * 32, "f" * 32):
        assert gallery.set_speaker_names(transcript_id, {"S01": "x"}) is None


def test_other_orders_page_through_the_whole_list(monkeypatch):
    # Windows' clock gives quick saves the same time.
    ticks = count(1)
    clock = SimpleNamespace(now = lambda tz: datetime.fromtimestamp(next(ticks), tz))
    monkeypatch.setattr(gallery, "datetime", clock)

    def add(title, seconds):
        return gallery.save({"text": "x", "model": "tiny", "duration": seconds}, title)["id"]

    ten, nine, apple = add("Part 10.wav", 5.0), add("part 9.wav", 20.0), add("Apple.wav", None)

    def order(**kwargs):
        ids, before = [], None
        while True:
            page = gallery.list_transcripts(limit = 2, before = before, **kwargs)
            ids += [row["id"] for row in page["transcripts"]]
            before = page["next_cursor"]
            if before is None:
                return ids

    assert order() == [apple, nine, ten]
    assert order(ascending = True) == [ten, nine, apple]
    assert order(sort = "name", ascending = True) == [apple, nine, ten]
    assert order(sort = "name") == [ten, nine, apple]
    assert order(sort = "size") == [nine, ten, apple]
