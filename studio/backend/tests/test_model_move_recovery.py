# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Crash a mover without running Python cleanup, then recover from disk in a fresh process."""

from __future__ import annotations

import errno
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from hub.services.models import move_journal, move_storage
from hub.services.models.move_plan import MovePlan
from hub.services.models.move_transaction import MoveTransaction

_SHARDS = {"model-00001-of-00002.gguf": b"first", "model-00002-of-00002.gguf": b"second"}
_CRASH = 86


def _transaction(root: Path, point: str) -> MoveTransaction:
    pairs = tuple((root / "src" / name, root / "dst" / name) for name in _SHARDS)
    plan = MovePlan("files", pairs[0][0], pairs, same_device = point in ("rename", "link"))
    return MoveTransaction(plan, set(), leave_symlink = point in ("alias", "missing_link"))


def _crash(root: Path, point: str) -> None:
    move_journal.journal_root = lambda: root / ".model-moves"
    if point in ("tree", "cache"):
        kind = "dir" if point == "tree" else "hf_cache"
        src, dst = root / "src" / "demo", root / "dst" / "demo"
        txn = MoveTransaction(
            MovePlan(kind, src, ((src, dst),), same_device = kind == "dir"),
            set(),
            leave_symlink = False,
        )
        txn.stage()
        txn.journal.commit = lambda: os._exit(_CRASH)
        txn.commit()
        raise AssertionError("Missed commit")
    txn = _transaction(root, point)
    if point == "copy":

        def interrupt_copy(src, dst):
            Path(dst).write_bytes(b"f")
            os._exit(_CRASH)

        move_storage.copy_checked = interrupt_copy
    txn.stage()
    if point == "rename":

        def unsupported(*args):
            raise OSError(errno.EOPNOTSUPP, "No hard links")

        os.link = unsupported
    if point in ("rename", "link", "staged"):
        publish = move_storage._publish_file_no_replace

        def interrupt_publish(src, dst):
            publish(src, dst)
            os._exit(_CRASH)

        move_storage._publish_file_no_replace = interrupt_publish
    if point == "alias":
        symlink = os.symlink

        def interrupt_alias(*args, **kwargs):
            symlink(*args, **kwargs)
            os._exit(_CRASH)

        os.symlink = interrupt_alias
    txn.commit()
    if point in ("committed", "changed", "missing_link"):
        os._exit(_CRASH)
    raise AssertionError(f"Missed crash point {point}")


@pytest.fixture
def move_root(tmp_path, monkeypatch):
    monkeypatch.setattr(move_journal, "journal_root", lambda: tmp_path / ".model-moves")
    (tmp_path / "src").mkdir()
    (tmp_path / "dst").mkdir()
    for name, payload in _SHARDS.items():
        (tmp_path / "src" / name).write_bytes(payload)
    return tmp_path


def _kill_mover(move_root, point):
    backend = Path(__file__).resolve().parents[1]
    env = {**os.environ, "UNSLOTH_STUDIO_HOME": str(move_root), "PYTHONPATH": str(backend)}
    child = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), str(move_root), point],
        cwd = backend,
        env = env,
        timeout = 60,
    )
    assert child.returncode == _CRASH


@pytest.mark.parametrize(
    "point", ["copy", "rename", "link", "staged", "alias", "committed", "changed"]
)
def test_restart_after_interrupted_move(move_root, point):
    if point == "alias" and os.name == "nt":
        pytest.skip("Creating symlinks requires special privileges on Windows")
    _kill_mover(move_root, point)
    journals = move_root / ".model-moves"
    assert list(journals.glob("*.json"))
    src, dst = move_root / "src", move_root / "dst"
    first = next(iter(_SHARDS))
    if point == "rename":
        assert not (src / first).exists()
    if point == "link":
        assert (src / first).samefile(dst / first)
    if point == "changed":
        (dst / first).write_bytes(b"newer destination data")

    # A second startup must be harmless even when manual intervention is needed.
    move_journal.recover_pending_moves()
    move_journal.recover_pending_moves()
    if point == "changed":
        assert (dst / first).read_bytes() == b"newer destination data"
        assert _SHARDS[first] in [p.read_bytes() for p in src.rglob("*") if p.is_file()]
        assert list(journals.glob("*.json"))
        return
    kept, empty = (dst, src) if point == "committed" else (src, dst)
    assert not list(empty.iterdir())
    assert all(not p.is_symlink() for p in kept.iterdir())
    assert {p.name: p.read_bytes() for p in kept.iterdir()} == _SHARDS
    assert not list(journals.glob("*.json"))


def test_recovery_leaves_live_move_alone(move_root):
    txn = _transaction(move_root, "staged")
    try:
        txn.stage()
        move_journal.recover_pending_moves()
        assert list((move_root / ".model-moves").glob("*.json"))
        txn.commit()
    finally:
        txn.cleanup()
    assert {p.name: p.read_bytes() for p in (move_root / "dst").iterdir()} == _SHARDS


@pytest.mark.parametrize("point", ["tree", "cache"])
@pytest.mark.skipif(os.name == "nt", reason = "Requires creating symlinks")
def test_interrupted_tree_restores_original_links(move_root, point):
    src = move_root / "src" / "demo"
    data = src / "blobs" / "weights"
    data.parent.mkdir(parents = True)
    data.write_bytes(b"weights")
    link = src / "snapshots" / "rev" / "model.bin"
    link.parent.mkdir(parents = True)
    link.symlink_to(data)
    _kill_mover(move_root, point)
    assert not src.exists()
    assert (move_root / "dst" / "demo").exists()
    move_journal.recover_pending_moves()
    assert link.is_symlink() and os.readlink(link) == str(data)
    assert link.read_bytes() == b"weights"
    assert not list((move_root / "dst").iterdir())
    assert not list((move_root / ".model-moves").glob("*.json"))


@pytest.mark.parametrize("phase", ["copying", "publishing", "committed"])
def test_failed_journal_write_preserves_source(move_root, monkeypatch, phase):
    write = move_journal._write

    def fail_write(path, record):
        if record.phase == phase:
            raise OSError(errno.ENOSPC, "No space for recovery record")
        write(path, record)

    monkeypatch.setattr(move_journal, "_write", fail_write)
    txn = _transaction(move_root, "staged")
    with pytest.raises(OSError, match = "No space"):
        try:
            txn.stage()
            txn.commit()
        finally:
            txn.cleanup()
    assert not list((move_root / "dst").iterdir())
    assert {p.name: p.read_bytes() for p in (move_root / "src").iterdir()} == _SHARDS
    assert not list((move_root / ".model-moves").glob("*.json"))


def test_recovery_skips_broken_records_and_replaced_folders(move_root):
    _kill_mover(move_root, "committed")
    journals = move_root / ".model-moves"
    broken = journals / "broken.json"
    broken.write_bytes(b"{")
    dst = move_root / "dst"
    dst.rename(move_root / "original")
    dst.mkdir()
    move_journal.recover_pending_moves()
    assert sorted(p.read_bytes() for p in (move_root / "src").iterdir()) == sorted(_SHARDS.values())
    assert len(list(journals.glob("*.json"))) == 2
    dst.rmdir()
    (move_root / "original").rename(dst)
    move_journal.recover_pending_moves()
    assert not list((move_root / "src").iterdir())
    assert list(journals.glob("*.json")) == [broken]


@pytest.mark.skipif(os.name == "nt", reason = "Requires creating symlinks")
def test_missing_requested_link_keeps_committed_backups(move_root):
    _kill_mover(move_root, "missing_link")
    src = move_root / "src"
    (src / next(iter(_SHARDS))).unlink()
    move_journal.recover_pending_moves()
    assert sorted(p.read_bytes() for p in src.iterdir() if not p.is_symlink()) == sorted(
        _SHARDS.values()
    )
    assert list((move_root / ".model-moves").glob("*.json"))


def test_destination_edited_before_commit_cannot_retire_original(move_root, monkeypatch):
    txn = _transaction(move_root, "staged")
    txn.stage()
    commit = txn.journal.commit
    changed = move_root / "dst" / next(iter(_SHARDS))

    def edit_after_publication():
        changed.write_bytes(b"replaced")
        commit()

    monkeypatch.setattr(txn.journal, "commit", edit_after_publication)
    try:
        with pytest.raises(OSError):
            txn.commit()
    finally:
        txn.cleanup()
    assert {p.name: p.read_bytes() for p in (move_root / "src").iterdir()} == _SHARDS
    assert list((move_root / "dst").iterdir()) == [changed]
    assert changed.read_bytes() == b"replaced"


@pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason = "Requires non-root POSIX directory permissions",
)
def test_recovery_cleans_committed_readonly_backup_dir(move_root):
    external_dir = move_root / "external_ro"
    external_dir.mkdir()
    (external_dir / "keep.bin").write_bytes(b"keep")
    external_dir.chmod(0o555)

    src = move_root / "src" / "readonly-tree"
    ro_sub = src / "ro_sub"
    ro_sub.mkdir(parents = True)
    (ro_sub / "weights.bin").write_bytes(b"weights")
    (ro_sub / "escape").symlink_to(external_dir)
    ro_sub.chmod(0o555)

    dst = move_root / "dst" / "readonly-tree"
    txn = MoveTransaction(
        MovePlan("dir", src, ((src, dst),), same_device = False),
        set(),
        leave_symlink = False,
    )
    try:
        txn.stage()
        txn.commit()
        # Simulate crash after commit before cleanup runs: release only the journal lock.
        txn.journal.lock.release()

        assert list((move_root / "src").glob(".unsloth-move-backup-*"))
        assert list((move_root / ".model-moves").glob("*.json"))

        move_journal.recover_pending_moves()

        assert not list((move_root / "src").glob(".unsloth-move-*"))
        assert not list((move_root / ".model-moves").glob("*.json"))
        assert (dst / "ro_sub" / "weights.bin").read_bytes() == b"weights"
        assert stat.S_IMODE(external_dir.lstat().st_mode) == 0o555
        assert (external_dir / "keep.bin").read_bytes() == b"keep"
    finally:
        for d in (external_dir, dst / "ro_sub", ro_sub):
            if d.exists() and not d.is_symlink():
                d.chmod(0o755)


if __name__ == "__main__":
    _crash(Path(sys.argv[1]), sys.argv[2])
