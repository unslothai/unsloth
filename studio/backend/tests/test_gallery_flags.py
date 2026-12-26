# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Unit tests for the gallery archive/order flag store: patch semantics, the fail-safe read,
atomic writes and orphan pruning."""

from __future__ import annotations

import json
import os

import pytest

import core.inference.gallery_flags as flags
from storage import library_db


@pytest.fixture
def gdir(tmp_path):
    d = tmp_path / "images"
    d.mkdir()
    return d


def _store(directory):
    return directory / ".flags.json"


def test_unknown_id_reads_as_no_flags(gdir):
    items = flags.read(gdir)
    assert items == {}
    assert flags.flags_for(items, "nope") == {"archived": False}
    assert flags.is_archived(items, "nope") is False


def test_missing_store_is_not_created_by_reading(gdir):
    flags.read(gdir)
    assert not _store(gdir).exists()


def test_set_and_read_back_each_flag(gdir):
    assert flags.set_flags(gdir, "a", archived = False) == {"archived": False}
    assert flags.set_flags(gdir, "b", archived = True) == {"archived": True}
    items = flags.read(gdir)
    assert flags.flags_for(items, "a") == {"archived": False}
    assert flags.is_archived(items, "b") is True


def test_toggling_everything_off_removes_the_entry(gdir):
    flags.set_flags(gdir, "a", archived = True)
    flags.set_flags(gdir, "a", archived = False)
    # Ids back at their defaults must not leave a row.
    assert flags.read(gdir) == {}


@pytest.mark.parametrize(
    "raw",
    [
        "not json at all",
        "[]",
        '{"version": 1, "items": []}',
        '{"version": 99, "items": {"a": {}}}',
    ],
)
def test_a_corrupt_store_degrades_to_no_flags(gdir, raw):
    _store(gdir).write_text(raw, encoding = "utf-8")
    assert flags.read(gdir) == {}


def test_a_corrupt_store_is_overwritten_by_the_next_write(gdir):
    _store(gdir).write_text("garbage", encoding = "utf-8")
    flags.set_flags(gdir, "a", archived = True)
    items = flags.read(gdir)
    assert set(items) == {"a"}
    assert flags.flags_for(items, "a") == {"archived": True}


def test_a_non_dict_entry_reads_as_no_flags(gdir):
    _store(gdir).write_text(
        json.dumps({"version": 1, "items": {"a": "hand edited"}}), encoding = "utf-8"
    )
    items = flags.read(gdir)
    assert flags.flags_for(items, "a") == {"archived": False}


def test_forget_prunes_only_the_named_ids(gdir):
    flags.set_flags(gdir, "keep", archived = True)
    flags.set_flags(gdir, "drop", archived = True)
    flags.forget(gdir, ["drop", "never-existed"])
    items = flags.read(gdir)
    assert set(items) == {"keep"}


def test_forget_on_an_empty_store_writes_nothing(gdir):
    flags.forget(gdir, ["a"])
    assert not _store(gdir).exists()


def test_writes_leave_no_temp_files_behind(gdir):
    flags.set_flags(gdir, "a", archived = True)
    flags.forget(gdir, ["a"])
    leftovers = {p.name for p in gdir.iterdir()} - {".flags.json", ".flags.json.lock"}
    assert leftovers == set()


def test_read_trusted_raises_on_a_corrupt_store(gdir):
    _store(gdir).write_text("garbage", encoding = "utf-8")
    with pytest.raises(flags.FlagsUnavailable):
        flags.read_trusted(gdir)


def test_read_trusted_accepts_a_missing_store(gdir):
    assert flags.read_trusted(gdir) == {}


def test_set_flags_raises_when_the_store_cannot_be_written(gdir, monkeypatch):
    def _boom(*a, **k):
        raise OSError("read-only filesystem")

    monkeypatch.setattr(flags.os, "replace", _boom)
    with pytest.raises(OSError):
        flags.set_flags(gdir, "a", archived = True)
    assert [p.name for p in gdir.iterdir() if p.name.startswith(".flags.json.tmp")] == []


def test_forget_stays_best_effort_when_the_store_cannot_be_written(gdir, monkeypatch):
    flags.set_flags(gdir, "a", archived = True)
    real = flags.os.replace
    monkeypatch.setattr(flags.os, "replace", lambda *a, **k: (_ for _ in ()).throw(OSError("nope")))
    # Media is already deleted by now, so a stale row must not raise.
    flags.forget(gdir, ["a"])
    monkeypatch.setattr(flags.os, "replace", real)


def test_a_corrupt_store_is_replaced_rather_than_blocking_new_flags(gdir):
    _store(gdir).write_text("[]", encoding = "utf-8")
    flags.set_flags(gdir, "a", archived = True)
    assert flags.is_archived(flags.read(gdir), "a") is True


def test_a_store_rebuilt_from_illegible_contents_stays_untrusted(gdir):
    # Writing over an unread store must not mark it trusted, or clear() could delete archived items.
    _store(gdir).write_text("[]", encoding = "utf-8")
    flags.set_flags(gdir, "a", archived = True)
    with pytest.raises(flags.FlagsUnavailable):
        flags.read_trusted(gdir)
    flags.set_flags(gdir, "b", archived = True)
    with pytest.raises(flags.FlagsUnavailable):
        flags.read_trusted(gdir)


def test_a_malformed_entry_taints_the_whole_store_for_trusted_reads(gdir):
    # A silently dropped bad value reads as not archived, letting clear() delete the file.
    _store(gdir).write_text(
        json.dumps({"version": 1, "items": {"ok": {"archived": True}, "bad": "corrupt"}}),
        encoding = "utf-8",
    )
    with pytest.raises(flags.FlagsUnavailable):
        flags.read_trusted(gdir)
    assert flags.read(gdir) == {"ok": {"archived": True}}


def test_exclusive_serializes_against_set_flags(gdir):
    # clear() snapshots then unlinks; a concurrent archive must wait, not slip in between.
    import threading

    started = threading.Event()
    landed = threading.Event()

    def _archive():
        started.set()
        flags.set_flags(gdir, "a", archived = True)
        landed.set()

    with flags.exclusive(gdir):
        worker = threading.Thread(target = _archive)
        worker.start()
        started.wait(timeout = 5)
        assert not landed.wait(timeout = 0.5)
    worker.join(timeout = 5)
    assert landed.is_set()
    assert flags.is_archived(flags.read(gdir), "a") is True


def test_forget_locked_does_not_deadlock_inside_exclusive(gdir):
    # The cross-process lock is per descriptor, so nested forget() would self-deadlock; use forget_locked.
    flags.set_flags(gdir, "a", archived = True)
    with flags.exclusive(gdir):
        flags.forget_locked(gdir, ["a"])
    assert flags.read(gdir) == {}


def test_a_write_repairs_a_store_with_a_malformed_entry(gdir):
    # A write must repair the bad entry, not merge it back and block every later clear().
    _store(gdir).write_text(
        json.dumps({"version": 1, "items": {"good": {"archived": True}, "bad": "corrupt"}}),
        encoding = "utf-8",
    )
    flags.set_flags(gdir, "new", archived = True)
    items = flags.read_trusted(gdir)
    assert set(items) == {"good", "bad", "new"}
    assert flags.is_archived(items, "good") is True
    assert flags.is_archived(items, "new") is True
    # Unreadable entries stay archived so clear() never deletes them.
    assert flags.is_archived(items, "bad") is True


@pytest.mark.parametrize("archived", [None, 1, "yes", []])
def test_a_non_bool_archived_is_refused_rather_than_read_as_active(gdir, archived):
    # Readers treat non-bool as not archived (what clear() deletes on), so the store must refuse.
    _store(gdir).write_text(
        json.dumps({"version": 1, "items": {"a": {"archived": archived}}}), encoding = "utf-8"
    )
    with pytest.raises(flags.FlagsUnavailable):
        flags.read_trusted(gdir)


def test_a_write_repairs_a_bad_field_without_dropping_the_archive(gdir):
    _store(gdir).write_text(
        json.dumps({"version": 1, "items": {"a": {"order_at": 10**400, "archived": True}}}),
        encoding = "utf-8",
    )
    flags.set_flags(gdir, "b", archived = True)
    items = flags.read_trusted(gdir)
    assert flags.is_archived(items, "a") is True
    assert flags.order_at(items, "a") is None


def test_a_write_never_repairs_an_archive_into_an_active_item(gdir):
    _store(gdir).write_text(
        json.dumps({"version": 1, "items": {"a": {"archived": None}}}), encoding = "utf-8"
    )
    flags.set_flags(gdir, "b", archived = True)
    items = flags.read_trusted(gdir)
    assert flags.is_archived(items, "a") is True
    assert flags.is_archived(items, "b") is True


def test_an_absent_archived_key_is_not_treated_as_damage(gdir):
    # Unarchiving removes the key, so absent means active.
    _store(gdir).write_text(
        json.dumps({"version": 1, "items": {"a": {"order_at": 10**400}}}), encoding = "utf-8"
    )
    flags.set_flags(gdir, "b", archived = True)
    assert flags.is_archived(flags.read_trusted(gdir), "a") is False


def test_archived_false_is_a_shape_we_write_and_stays_trusted(gdir):
    _store(gdir).write_text(
        json.dumps({"version": 1, "items": {"a": {"archived": False, "order_at": 1.0}}}),
        encoding = "utf-8",
    )
    items = flags.read_trusted(gdir)
    assert flags.flags_for(items, "a") == {"archived": False}


def test_a_filesystem_that_cannot_lock_still_completes_the_write(gdir, monkeypatch):
    # Some filesystems refuse to lock, so unlock must tolerate it; fcntl is absent on Windows.
    if os.name == "nt":
        import msvcrt as locking
        primitive = "locking"
    else:
        import fcntl as locking
        primitive = "flock"

    def _unsupported(*_args):
        raise OSError(45, "Operation not supported")

    monkeypatch.setattr(locking, primitive, _unsupported)
    assert flags.set_flags(gdir, "a", archived = True) == {"archived": True}
    flags.forget(gdir, ["a"])
    with flags.exclusive(gdir):
        pass
    assert flags.read(gdir) == {}


def _shelf(gdir, mtimes):
    """The shelf in listing order, as the galleries sort it."""
    items = flags.read(gdir)
    pairs = list(mtimes.items())
    pairs.sort(
        key = lambda p: flags.order_rank(items, *p),
        reverse = True,
    )
    return [i for i, _ in pairs]


def _move(gdir, mtimes, item_id, after_id):
    with flags.exclusive(gdir):
        items = flags.read(gdir)
        ordered = sorted(
            mtimes.items(),
            key = lambda p: flags.order_rank(items, *p),
            reverse = True,
        )
        return flags.place_locked(gdir, item_id, ordered, after_id = after_id)


MTIMES = {"a": 400.0, "b": 300.0, "c": 200.0, "d": 100.0}


def test_an_undragged_shelf_sorts_newest_first(gdir):
    assert _shelf(gdir, MTIMES) == ["a", "b", "c", "d"]


@pytest.mark.parametrize(
    "item, after, expected",
    [
        ("d", None, ["d", "a", "b", "c"]),
        ("a", "d", ["b", "c", "d", "a"]),
        ("a", "b", ["b", "a", "c", "d"]),
        ("d", "a", ["a", "d", "b", "c"]),
        ("b", "c", ["a", "c", "b", "d"]),
    ],
)
def test_a_drag_lands_after_its_neighbour(gdir, item, after, expected):
    assert _move(gdir, MTIMES, item, after) == {"archived": False}
    assert _shelf(gdir, MTIMES) == expected


def test_only_the_moved_item_is_rewritten(gdir):
    _move(gdir, MTIMES, "d", "a")
    items = flags.read(gdir)
    assert set(items) == {"d"}
    assert 300.0 < flags.order_at(items, "d") < 400.0


def test_new_media_still_lands_first_after_a_drag_to_the_front(gdir):
    _move(gdir, MTIMES, "d", None)
    later = {**MTIMES, "new": flags.order_at(flags.read(gdir), "d") + 1}
    assert _shelf(gdir, later)[:2] == ["new", "d"]


def test_repeated_drops_in_one_gap_keep_their_order(gdir):
    mtimes = dict(MTIMES)
    for _ in range(5):
        _move(gdir, mtimes, "d", "a")
        _move(gdir, mtimes, "c", "a")
    assert _shelf(gdir, mtimes) == ["a", "c", "d", "b"]


def test_an_unknown_neighbour_is_refused(gdir):
    with pytest.raises(KeyError):
        _move(gdir, MTIMES, "a", "gone")
    assert not _store(gdir).exists()


@pytest.mark.parametrize("order_at", ["x", True, None, 10**400])
def test_an_unusable_order_key_reads_as_undragged_and_costs_trust(gdir, order_at):
    _store(gdir).write_text(json.dumps({"version": 1, "items": {"d": {"order_at": order_at}}}))
    items = flags.read(gdir)
    assert flags.order_at(items, "d") is None
    assert _shelf(gdir, MTIMES) == ["a", "b", "c", "d"]
    assert flags.is_trusted(gdir) is False


def _pinned_store(gdir, **entries):
    _store(gdir).write_text(json.dumps({"version": 1, "items": entries}), encoding = "utf-8")


def _favorites():
    return {i for i, entry in library_db.list_entries().items() if entry["favorite"]}


def test_old_pins_become_favorites_and_nothing_else_moves(gdir):
    _pinned_store(
        gdir,
        a = {"pinned_at": 5.0},
        b = {"pinned_at": 6.0, "archived": True, "order_at": 9.0},
        c = {"order_at": 7.0},
    )
    library_db.update_entry("image:b", name = "Kept name")
    flags.pins_to_favorites(gdir, "image")
    assert _favorites() == {"image:a", "image:b"}
    assert library_db.list_entries()["image:b"]["name"] == "Kept name"
    assert flags.read_trusted(gdir) == {
        "b": {"archived": True, "order_at": 9.0},
        "c": {"order_at": 7.0},
    }


def test_a_pin_is_turned_into_a_favorite_once(gdir):
    _pinned_store(gdir, a = {"pinned_at": 5.0})
    flags.pins_to_favorites(gdir, "video")
    library_db.update_entry("video:a", favorite = False)
    flags.pins_to_favorites(gdir, "video")
    assert _favorites() == set()


def test_a_pin_stays_until_its_favorite_is_stored(gdir, monkeypatch):
    _pinned_store(gdir, a = {"pinned_at": 5.0})

    def _boom(_ids):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(library_db, "add_favorites", _boom)
        with pytest.raises(OSError):
            flags.pins_to_favorites(gdir, "audio")
    assert flags.read(gdir) == {"a": {"pinned_at": 5.0}}
    flags.pins_to_favorites(gdir, "audio")
    assert _favorites() == {"audio:a"}


def test_a_folder_that_cannot_be_written_gives_no_star_that_would_come_back(gdir, monkeypatch):
    _pinned_store(gdir, a = {"pinned_at": 5.0})

    def _read_only(_directory, _data):
        raise PermissionError("read only")

    with monkeypatch.context() as patch:
        patch.setattr(flags, "_save", _read_only)
        with pytest.raises(PermissionError):
            flags.pins_to_favorites(gdir, "image")
    assert _favorites() == set()
    flags.pins_to_favorites(gdir, "image")
    assert _favorites() == {"image:a"}


def test_an_unreadable_store_is_left_as_it_is(gdir):
    _store(gdir).write_text("garbage", encoding = "utf-8")
    flags.pins_to_favorites(gdir, "image")
    assert _store(gdir).read_text(encoding = "utf-8") == "garbage"
