# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import errno
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "unsloth" / "_fp8_copies.py"
_spec = importlib.util.spec_from_file_location("_fp8_copies_under_test", SOURCE)
copies = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(copies)

DAY = 24 * 60 * 60


@pytest.fixture(autouse = True)
def own_state(monkeypatch):
    monkeypatch.setattr(copies, "_HELD", {})
    for name in ("UNSLOTH_FP8_KEEP_OLD_COPIES", "UNSLOTH_FP8_CACHE_DIR"):
        monkeypatch.delenv(name, raising = False)


def _copy(
    root,
    name,
    model = "org/m",
    revision = None,
    days = 0,
    marked = True,
):
    folder = root / name
    folder.mkdir(parents = True)
    (folder / "pytorch_model.bin").write_bytes(b"x" * 100)
    (folder / copies.SOURCE_FILE).write_text(
        json.dumps({"model_name": model, "revision": revision})
    )
    if marked:
        (folder / copies.IN_USE_FILE).touch()
    then = time.time() - days * DAY
    for path in (*folder.iterdir(), folder):
        os.utime(path, (then, then))
    return folder


def test_only_older_weights_of_the_same_request_go(tmp_path):
    new = _copy(tmp_path, "m-fp8-row-222222222222")
    old = _copy(tmp_path, "m-fp8-row-111111111111")
    stay = [
        _copy(tmp_path, "m-fp8-block-111111111111"),
        _copy(tmp_path, "m-fp8-row-333333333333", model = "other/m"),
        _copy(tmp_path, "m-fp8-row-444444444444-rev-v1-0", revision = "v1"),
        _copy(tmp_path / "text", "m-fp8-row-111111111111-text-only"),
    ]
    assert copies.remove_replaced(str(new), "m-fp8-row-") == [str(old)]
    assert not old.exists() and new.is_dir() and all(folder.is_dir() for folder in stay)
    assert [p for p in os.listdir(tmp_path) if copies.PARTIAL in p] == []


def test_copies_with_and_without_the_trained_head_both_stay(tmp_path):
    new, plain = ("m-fp8-row-222222222222" + mark for mark in ("-classifier", ""))
    new, plain = _copy(tmp_path, new), _copy(tmp_path, plain)
    old = _copy(tmp_path, "m-fp8-row-111111111111-classifier")
    assert copies.remove_replaced(str(new), "m-fp8-row-") == [str(old)]
    assert copies.remove_replaced(str(plain), "m-fp8-row-") == []
    assert new.is_dir() and plain.is_dir()


def test_model_names_that_look_like_a_mode_or_a_partial(tmp_path):
    new = _copy(tmp_path, "m-fp8-row-v2-fp8-row-222222222222")
    old = _copy(tmp_path, "m-fp8-row-v2-fp8-row-111111111111")
    block = _copy(tmp_path, "m-fp8-row-v2-fp8-block-111111111111")
    finished = _copy(tmp_path, "m.partial-x-fp8-row-111111111111", model = "org/p", days = 9)
    assert copies.remove_replaced(str(new), "m-fp8-row-v2-fp8-row-") == [str(old)]
    assert block.is_dir() and finished.is_dir()
    assert copies.clear(str(tmp_path)) == [] and not finished.exists()


def test_the_switch_keeps_every_copy(tmp_path, monkeypatch):
    new, old = _copy(tmp_path, "m-fp8-row-2"), _copy(tmp_path, "m-fp8-row-1")
    monkeypatch.setenv("UNSLOTH_FP8_KEEP_OLD_COPIES", "1")
    assert copies.remove_replaced(str(new), "m-fp8-row-") == [] and old.is_dir()


def test_a_copy_another_process_uses_stays_until_it_ends(tmp_path):
    new, old = _copy(tmp_path, "m-fp8-row-2"), _copy(tmp_path, "m-fp8-row-1")
    code = (
        "import importlib.util as u, sys\n"
        f"s = u.spec_from_file_location('c', {str(SOURCE)!r}); c = u.module_from_spec(s); s.loader.exec_module(c)\n"
        f"print(c.hold({str(old)!r}), flush = True); sys.stdin.read()\n"
    )
    user = subprocess.Popen(
        [sys.executable, "-c", code], stdin = subprocess.PIPE, stdout = subprocess.PIPE, text = True
    )
    try:
        assert user.stdout.readline().strip() == "True"
        assert copies.remove_replaced(str(new), "m-fp8-row-") == [] and old.is_dir()
        assert copies.clear(str(tmp_path)) == [old.name] and not new.exists()
    finally:
        user.stdin.close()
        user.wait()
    assert copies.clear(str(tmp_path)) == [] and not old.exists()


def test_a_copy_built_again_at_the_same_name_is_held_again(tmp_path):
    folder = _copy(tmp_path, "m-fp8-row-1")
    assert copies.hold(str(folder))
    if os.name == "nt":
        copies._HELD[str(folder)].close()
        copies._HELD.clear()
    shutil.rmtree(folder)
    _copy(tmp_path, "m-fp8-row-1", marked = False)
    assert copies.hold(str(folder))
    assert not copies.remove(str(folder), even_unmarked = True) and folder.is_dir()


@pytest.mark.skipif(os.name == "nt", reason = "Windows keeps a folder with an open file")
def test_a_copy_built_again_while_the_old_one_is_removed_stays(tmp_path, monkeypatch):
    folder, lock = _copy(tmp_path, "m-fp8-row-1"), copies._lock

    def another_process_was_faster(handle, exclusive):
        monkeypatch.setattr(copies, "_lock", lock)
        shutil.rmtree(folder)
        _copy(tmp_path, "m-fp8-row-1", marked = False)
        assert copies.hold(str(folder))
        return lock(handle, exclusive)

    monkeypatch.setattr(copies, "_lock", another_process_was_faster)
    assert not copies.remove(str(folder)) and folder.is_dir()


@pytest.mark.skipif(os.name == "nt", reason = "Windows takes the mark after the rename")
def test_a_new_copy_is_in_use_from_the_moment_it_has_its_name(tmp_path, monkeypatch):
    partial = _copy(tmp_path, "m-fp8-row-1.partial-aa", marked = False)
    folder, rename, left = tmp_path / "m-fp8-row-1", os.rename, []

    def cleared_right_after(source, target):
        rename(source, target)
        left.extend(copies.clear(str(tmp_path)))

    monkeypatch.setattr(os, "rename", cleared_right_after)
    copies.publish(str(partial), str(folder))
    assert left == [folder.name] and folder.is_dir() and list(copies._HELD) == [str(folder)]


def test_publishing_beside_a_finished_copy_keeps_that_one(tmp_path):
    folder, partial = (_copy(tmp_path, n) for n in ("m-fp8-row-1", "m-fp8-row-1.partial-aa"))
    copies.publish(str(partial), str(folder))
    assert folder.is_dir() and copies._HELD == {}
    with pytest.raises(OSError):
        copies.publish(str(tmp_path / "gone"), str(tmp_path / "m-fp8-row-2"))


def test_a_copy_this_process_uses_stays(tmp_path):
    new, old = _copy(tmp_path, "m-fp8-row-2"), _copy(tmp_path, "m-fp8-row-1")
    assert copies.hold(str(old)) and copies.hold(str(old))
    assert copies.remove_replaced(str(new), "m-fp8-row-") == [] and old.is_dir()
    copies._HELD.pop(str(old)).close()
    assert copies.remove_replaced(str(new), "m-fp8-row-") == [str(old)]
    assert not copies.hold(str(old))


@pytest.mark.parametrize("code", ["ENOLCK", "EOPNOTSUPP", "EBADF"])
def test_without_file_locks_a_copy_loads_and_is_never_removed(tmp_path, monkeypatch, code):
    fcntl = pytest.importorskip("fcntl")

    def flock(handle, operation):
        assert handle.readable() or not operation & fcntl.LOCK_SH
        raise OSError(getattr(errno, code), code)

    monkeypatch.setattr(fcntl, "flock", flock)
    new, old = _copy(tmp_path, "m-fp8-row-2"), _copy(tmp_path, "m-fp8-row-1")
    assert copies.hold(str(new))
    assert copies.remove_replaced(str(new), "m-fp8-row-") == [] and old.is_dir()
    copies._HELD.pop(str(new)).close()


@pytest.mark.parametrize("days, gone", [(1, False), (3, True)])
def test_a_copy_of_an_older_version_waits_two_days(tmp_path, days, gone):
    new = _copy(tmp_path, "m-fp8-row-2")
    old = _copy(tmp_path, "m-fp8-row-1", days = days, marked = False)
    copies.remove_replaced(str(new), "m-fp8-row-")
    assert old.exists() is not gone


def test_stopped_conversions_go_after_a_day(tmp_path):
    new = _copy(tmp_path, "m-fp8-row-2")
    stopped = _copy(tmp_path, "m-fp8-row-1.partial-aa", days = 2)
    in_text = _copy(tmp_path / "text", "n-fp8-row-1-text-only.partial-bb", days = 2)
    running = _copy(tmp_path, "m-fp8-row-1.partial-cc", days = 2)
    (running / "pytorch_model.bin").write_bytes(b"still writing")
    copies.remove_replaced(str(new), "m-fp8-row-")
    assert not stopped.exists() and not in_text.exists() and running.is_dir()


def test_the_place_can_be_chosen_and_gets_its_own_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_FP8_CACHE_DIR", str(tmp_path / "big disk"))
    path = Path(copies.cache_path())
    assert path.parent == tmp_path / "big disk" and path.name.startswith("unsloth-fp8")
    loader_utils = pytest.importorskip("unsloth.models.loader_utils", exc_type = ImportError)
    assert Path(loader_utils._private_fp8_cache_dir()) == path and path.is_dir()
