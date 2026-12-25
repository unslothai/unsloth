# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""refs/<branch> of a Hub cache can be updated while something on Windows reads it."""

import importlib.util
import os
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
OLD, NEW = "a" * 40, "b" * 40
windows_only = pytest.mark.skipif(sys.platform != "win32", reason = "only Windows refuses the move")


@pytest.fixture
def refs_module():
    spec = importlib.util.spec_from_file_location(
        "_windows_hub_refs_under_test", ROOT / "unsloth" / "_windows_hub_refs.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def ref(tmp_path):
    path = tmp_path / "models--org--model" / "refs" / "main"
    path.parent.mkdir(parents = True)
    path.write_text(OLD)
    return path


@pytest.fixture
def temp(ref):
    path = ref.with_name("main.0123abcd.tmp")
    path.write_text(NEW)
    return path


def _refusing(*args, **kwargs):
    raise PermissionError(13, "Access is denied")


def test_a_ref_is_written_in_place(refs_module, ref, temp):
    refs_module._wrap(_refusing)(temp, ref)
    assert ref.read_text() == NEW and os.listdir(ref.parent) == ["main"]


def test_a_new_ref_is_created(refs_module, ref, temp):
    ref.unlink()
    refs_module._wrap(_refusing)(temp, ref)
    assert ref.read_text() == NEW and os.listdir(ref.parent) == ["main"]


def test_a_ref_nobody_may_open_yet_is_tried_again(refs_module, ref, temp, monkeypatch):
    calls = []

    def write(
        src,
        dst,
        real = refs_module._write_in_place,
    ):
        calls.append(dst)
        if len(calls) < 4:
            raise PermissionError(13, "Permission denied")
        return real(src, dst)

    monkeypatch.setattr(refs_module, "_write_in_place", write)
    refs_module._wrap(_refusing)(temp, ref)
    assert len(calls) == 4
    assert ref.read_text() == NEW and os.listdir(ref.parent) == ["main"]


def test_a_ref_that_cannot_be_written_raises_and_leaves_no_temp_file(refs_module, ref, temp):
    ref.unlink()
    ref.mkdir()  # cannot be opened for writing, also not by root
    with pytest.raises(OSError):
        refs_module._wrap(_refusing)(temp, ref)
    assert os.listdir(ref.parent) == ["main"]


def test_other_files_keep_the_plain_replace(refs_module, tmp_path):
    for folder in ("models--org--model/blobs", "project/refs/heads"):
        target = tmp_path / folder / "x"
        target.parent.mkdir(parents = True)
        source = target.with_name("x.tmp")
        source.write_text("new")
        with pytest.raises(PermissionError):
            refs_module._wrap(_refusing)(source, target)
        assert source.exists() and not target.exists()


def test_only_windows_is_patched_and_once(refs_module, monkeypatch):
    plain = _refusing
    monkeypatch.setattr(os, "replace", plain)
    monkeypatch.setattr(sys, "platform", "linux")
    refs_module.install()
    assert os.replace is plain
    monkeypatch.setattr(sys, "platform", "win32")
    refs_module.install()
    patched = os.replace
    assert patched is not plain
    refs_module.install()
    assert os.replace is patched


@windows_only
def test_huggingface_hub_updates_a_ref_that_is_open(refs_module, ref, monkeypatch):
    file_download = pytest.importorskip("huggingface_hub.file_download")
    monkeypatch.setattr(os, "replace", os.replace)  # undone after the test
    refs_module.install()
    with open(ref):
        file_download._cache_commit_hash_for_specific_revision(str(ref.parent.parent), "main", NEW)
    assert ref.read_text() == NEW and os.listdir(ref.parent) == ["main"]


@windows_only
def test_reading_a_ref_that_is_being_updated_never_fails(refs_module, ref, monkeypatch):
    """The other half of the race: a move over the ref also locks readers out for a moment."""
    file_download = pytest.importorskip("huggingface_hub.file_download")
    monkeypatch.setattr(os, "replace", os.replace)
    refs_module.install()
    seen, failed, stop = set(), [], threading.Event()

    def read():
        while not stop.is_set():
            try:
                seen.add(ref.read_text())
            except OSError as error:
                failed.append(error)

    readers = [threading.Thread(target = read) for _ in range(3)]
    for reader in readers:
        reader.start()
    try:
        for step in range(2000):
            file_download._cache_commit_hash_for_specific_revision(
                str(ref.parent.parent), "main", (OLD, NEW)[step % 2]
            )
    finally:
        stop.set()
        for reader in readers:
            reader.join()
    assert not failed, (len(failed), failed[0])
    assert seen <= {OLD, NEW}
