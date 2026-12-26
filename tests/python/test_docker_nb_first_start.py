# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-Present the Unsloth team. See /studio/LICENSE.AGPL-3.0

"""The first container start writes the notebooks in one pass; later starts do not read them again."""

from __future__ import annotations

import errno
import hashlib
import importlib.util
import io
import json
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

DOCKER = Path(__file__).resolve().parents[2] / "docker"
SYNC = DOCKER / "unsloth_sync_notebooks.sh"

pytestmark = pytest.mark.skipif(
    os.name != "posix" or any(shutil.which(t) is None for t in ("bash", "sha256sum")),
    reason = "needs bash and sha256sum",
)

MARK = "Tesla T4 Google Colab instance"
INTRO = f'To run this, press "*Runtime*" and press "*Run all*" on a **free** {MARK}!\n'


@pytest.fixture
def strip():
    spec = importlib.util.spec_from_file_location(
        "unsloth_nb_strip_first_start", DOCKER / "unsloth_nb_strip_colab.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _nb(tag, intro = True):
    cell = {
        "cell_type": "markdown",
        "metadata": {},
        "source": [INTRO] * intro + [f"# {tag}\n"],
    }
    return json.dumps({"cells": [cell], "metadata": {}, "nbformat": 4, "nbformat_minor": 5})


@pytest.fixture
def tree(tmp_path):
    template = tmp_path / "template"
    (template / "nb" / "deep").mkdir(parents = True)
    for i in range(20):
        (template / "nb" / f"n{i}.ipynb").write_text(_nb(i))
    (template / "nb" / "deep" / "plain.ipynb").write_text(_nb("plain", intro = False))
    (template / "run.sh").write_text("#!/bin/sh\n")
    os.chmod(template / "run.sh", 0o755)
    os.utime(template / "run.sh", (1_500_000_000, 1_500_000_000))
    (template / ".unsloth_template_commit").write_text("a" * 40 + "\n")
    dest = tmp_path / "dest"
    dest.mkdir()
    return template, dest


def _start(
    tree,
    path_prefix = None,
    **env,
):
    template, dest = tree
    env = dict(
        os.environ,
        UNSLOTH_NOTEBOOKS_TEMPLATE = str(template),
        UNSLOTH_NOTEBOOKS_DIR = str(dest),
        UNSLOTH_SKIP_NOTEBOOK_REFRESH = "1",
        UNSLOTH_SKIP_NOTEBOOK_VIEW = "1",
        **env,
    )
    if path_prefix:
        env["PATH"] = f"{path_prefix}{os.pathsep}{env['PATH']}"
    proc = subprocess.run(["bash", str(SYNC)], capture_output = True, text = True, env = env, timeout = 120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc.stdout


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _state(dest):
    lines = (dest / ".unsloth_sync_state").read_text().splitlines()
    return {rel: digest for digest, rel in (line.split("  ", 1) for line in lines)}


def _count_programs(tmp_path):
    bin_dir, log = tmp_path / "bin", tmp_path / "calls"
    bin_dir.mkdir()
    log.touch()
    for tool in ("sha256sum", "cp", "chmod", "chown", "dirname", "cut"):
        real = shutil.which(tool)
        (bin_dir / tool).write_text(f'#!/bin/sh\necho {tool} >> "{log}"\nexec {real} "$@"\n')
        os.chmod(bin_dir / tool, 0o755)
    return bin_dir, log


def test_the_first_start_does_not_run_programs_per_file(tree, tmp_path):
    bin_dir, log = _count_programs(tmp_path)
    _start(tree, bin_dir)
    calls = log.read_text().split()
    assert len(calls) < 10, f"{len(calls)} programs for 22 files: {calls[:20]}"


def test_the_first_start_publishes_cleaned_and_recorded_files(tree):
    template, dest = tree
    out = _start(tree)
    assert "notebooks ready at" in out and "cleaned 20 notebook(s)" in out, out
    state = _state(dest)
    assert len(state) == 22 and all(_sha(dest / rel) == h for rel, h in state.items())
    assert not any(MARK in p.read_text() for p in dest.rglob("*.ipynb"))
    assert (dest / ".unsloth_sync_commit").read_text() == "a" * 40 + "\n"

    # A plain file keeps the image's bytes and time, and gets the mode a normal write gives.
    run = dest / "run.sh"
    assert run.read_bytes() == (template / "run.sh").read_bytes()
    assert run.stat().st_mtime == 1_500_000_000
    umask = os.umask(0)
    os.umask(umask)
    assert stat.S_IMODE(run.stat().st_mode) == 0o666 & ~umask


def test_new_files_and_folders_take_the_owner_of_their_folder(strip, tree, monkeypatch):
    template, dest = tree
    calls = {}
    monkeypatch.setattr(
        strip.os,
        "chown",
        lambda p, *owner: calls.setdefault(str(p).replace(".unsloth_nb_new.", ""), owner),
    )
    assert strip.populate(str(template), str(dest / ".unsloth_sync_state"), str(dest)) == 0
    owner = (dest.stat().st_uid, dest.stat().st_gid)
    for rel in ("nb", "nb/deep", "nb/deep/plain.ipynb", "nb/n0.ipynb", "run.sh"):
        assert calls.get(str(dest / rel)) == owner, rel


def test_keep_intro_copies_the_notebooks_as_they_are(tree):
    template, dest = tree
    out = _start(tree, UNSLOTH_KEEP_COLAB_INTRO = "1")
    assert "cleaned" not in out
    for rel in _state(dest):
        assert (dest / rel).read_bytes() == (template / rel).read_bytes(), rel
    assert "cleaned 20 notebook(s)" in _start(tree), "without the switch the next start cleans"
    assert all(_sha(dest / rel) == h for rel, h in _state(dest).items())


@pytest.mark.parametrize("stop_at", ["_create", "_write_state"])
def test_a_first_start_cut_off_midway_is_finished_by_the_next(strip, tree, monkeypatch, stop_at):
    """Files written without a state are recognised by their bytes, so none is left to the user."""
    template, dest = tree
    real, calls = getattr(strip, stop_at), []

    def stop(*args, **kwargs):
        calls.append(1)
        if stop_at == "_write_state" or len(calls) > 7:
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    monkeypatch.setattr(strip, stop_at, stop)
    with pytest.raises(KeyboardInterrupt):
        strip.populate(str(template), str(dest / ".unsloth_sync_state"), str(dest))
    assert not (dest / ".unsloth_sync_state").exists() and list(dest.rglob("*.*"))

    out = _start(tree)
    assert "kept existing user file" not in out, out
    state = _state(dest)
    assert len(state) == 22 and all(_sha(dest / rel) == h for rel, h in state.items())
    assert (dest / ".unsloth_sync_commit").is_file()


def test_a_stop_or_full_disk_in_the_middle_of_a_file_leaves_no_half_notebook(
    strip, tree, monkeypatch
):
    """Half a file matches nothing the image wrote, so it would count as the user's own for good."""
    template, dest = tree
    args = (str(template), str(dest / ".unsloth_sync_state"), str(dest))

    class Cut(io.FileIO):
        stop = KeyboardInterrupt

        def write(self, data):
            super().write(bytes(data)[: len(data) // 2])
            if self.stop is KeyboardInterrupt:
                raise KeyboardInterrupt
            return len(data)

        def close(self):  # a network volume reports a full disk only here
            if not self.closed:
                super().close()
                raise self.stop(errno.EDQUOT, "Disk quota exceeded")

    def cut_open(
        path,
        mode = "r",
        *rest,
        **kwargs,
    ):
        if mode == "xb" and "plain.ipynb" in str(path):
            return Cut(path, "x")
        return open(path, mode, *rest, **kwargs)

    monkeypatch.setattr(strip, "open", cut_open, raising = False)
    with pytest.raises(KeyboardInterrupt):
        strip.populate(*args)
    monkeypatch.setattr(Cut, "stop", OSError)
    assert strip.populate(*args) == 1
    assert not (dest / "nb" / "deep" / "plain.ipynb").exists()
    monkeypatch.delattr(strip, "open")
    (dest / ".unsloth_sync_partial").touch()

    assert "kept existing user file" not in _start(tree)
    state = _state(dest)
    assert len(state) == 22 and all(_sha(dest / rel) == h for rel, h in state.items())
    assert not list(dest.rglob(".unsloth_nb_new*"))


def test_a_file_that_appears_during_the_first_start_is_never_replaced(strip, tree, monkeypatch):
    template, dest = tree
    path = dest / "nb" / "n3.ipynb"
    real = strip._own_like

    def appear(tmp, ref):
        real(tmp, ref)
        if tmp.endswith("n3.ipynb"):
            path.write_text(_nb("my own"))

    monkeypatch.setattr(strip, "_own_like", appear)
    assert strip.populate(str(template), str(dest / ".unsloth_sync_state"), str(dest)) == 1
    assert path.read_text() == _nb("my own") and "nb/n3.ipynb" not in _state(dest)
    assert not list(dest.rglob(".unsloth_nb_new*"))


def test_a_notebook_saved_during_the_cleanup_stays_a_user_edit(strip, tree, monkeypatch):
    """Recorded as the image's own, the next refresh would replace the user's work."""
    dest = tree[1]
    _start(tree, UNSLOTH_KEEP_COLAB_INTRO = "1")
    path, real = dest / "nb" / "n3.ipynb", strip._stage_clean

    def save_first(target):
        if target == str(path):
            path.write_text(_nb("my own"))
        return real(target)

    monkeypatch.setattr(strip, "_stage_clean", save_first)
    strip.migrate(str(dest / ".unsloth_sync_state"), str(dest))
    assert path.read_text() == _nb("my own")
    assert _state(dest)["nb/n3.ipynb"] != _sha(path)


def test_a_restore_cut_off_by_a_full_disk_leaves_no_half_notebook(tree, tmp_path):
    template, dest = tree
    _start(tree)
    path = dest / "nb" / "n3.ipynb"
    path.unlink()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "cp").write_text('#!/bin/sh\nfor last; do :; done\nprintf half > "$last"\nexit 1\n')
    os.chmod(bin_dir / "cp", 0o755)
    _start(tree, bin_dir)
    assert not path.exists() and not list(dest.rglob(".unsloth_nb_new*"))
    assert "restored 1 deleted notebook(s)" in _start(tree)
    assert _state(dest)["nb/n3.ipynb"] == _sha(path)


def test_a_stop_right_after_the_state_keeps_the_commit_stamp(strip, tree, monkeypatch):
    """The state ends the first start, so a stamp still missing then costs a full clone."""
    template, dest = tree

    def stop(state_path):
        raise KeyboardInterrupt

    monkeypatch.setattr(strip, "_mark_clean", stop)
    with pytest.raises(KeyboardInterrupt):
        strip.populate(str(template), str(dest / ".unsloth_sync_state"), str(dest))
    assert (dest / ".unsloth_sync_state").exists()
    assert (dest / ".unsloth_sync_commit").read_text() == "a" * 40 + "\n"


def test_files_already_there_are_not_rewritten(tree):
    template, dest = tree
    (dest / "nb").mkdir()
    mine, same = dest / "nb" / "n0.ipynb", dest / "run.sh"
    mine.write_text(_nb("my own"))
    same.write_bytes((template / "run.sh").read_bytes())
    os.chmod(same, 0o600)
    before = same.stat()

    out = _start(tree)

    assert f"kept existing user file: {mine}" in out
    assert mine.read_text() == _nb("my own") and "nb/n0.ipynb" not in _state(dest)
    after = same.stat()
    assert (after.st_ino, after.st_mode, after.st_mtime_ns) == (
        before.st_ino,
        before.st_mode,
        before.st_mtime_ns,
    )
    assert _state(dest)["run.sh"] == _sha(same)


def _migrate(strip, dest, monkeypatch):
    """Runs the per-start cleanup and returns how many notebooks it parsed."""
    seen = []
    real = strip.json.loads
    with monkeypatch.context() as m:
        m.setattr(strip.json, "loads", lambda raw: seen.append(1) or real(raw))
        assert strip.migrate(str(dest / ".unsloth_sync_state"), str(dest)) == 0
    return len(seen)


def test_later_starts_read_no_notebook_until_a_record_changes(strip, tree, monkeypatch):
    dest = tree[1]
    _start(tree)
    assert _migrate(strip, dest, monkeypatch) == 0

    # A refresh publishes a new upstream notebook and its record.
    path, state = dest / "nb" / "n3.ipynb", dest / ".unsloth_sync_state"
    old = _sha(path)
    path.write_text(_nb("upstream v2"))
    state.write_text(state.read_text().replace(old, _sha(path)))
    assert _migrate(strip, dest, monkeypatch) == 21
    assert MARK not in path.read_text() and _state(dest)["nb/n3.ipynb"] == _sha(path)
    assert _migrate(strip, dest, monkeypatch) == 0


def test_a_restored_notebook_is_cleaned_again(tree):
    dest = tree[1]
    _start(tree)
    (dest / "nb" / "n3.ipynb").unlink()
    out = _start(tree)
    assert "restored 1 deleted notebook(s)" in out and "cleaned 1 notebook(s)" in out, out
    assert MARK not in (dest / "nb" / "n3.ipynb").read_text()


@pytest.mark.parametrize("edited", [False, True])
def test_a_restored_notebook_with_an_unchanged_record_is_cleaned(tree, edited):
    """Its record is the raw copy's, so the restore leaves the state as the cleanup last saw it."""
    dest = tree[1]
    path = dest / "nb" / "n3.ipynb"
    _start(tree, UNSLOTH_KEEP_COLAB_INTRO = "1")
    if edited:
        path.write_text(_nb("my own"))
    else:
        path.unlink()
    _start(tree, UNSLOTH_KEEP_DELETED_NOTEBOOKS = "1")
    path.unlink(missing_ok = True)
    out = _start(tree)
    assert "restored 1 deleted notebook(s)" in out and "cleaned 1 notebook(s)" in out, out
    assert MARK not in path.read_text() and _state(dest)["nb/n3.ipynb"] == _sha(path)


def test_a_failed_cleanup_is_tried_again_on_the_next_start(strip, tree, monkeypatch):
    dest = tree[1]
    _start(tree, UNSLOTH_KEEP_COLAB_INTRO = "1")
    with monkeypatch.context() as m:
        m.setattr(strip, "_publish", lambda tmp, path, before: strip._unlink(tmp) or False)
        _migrate(strip, dest, monkeypatch)
    assert _migrate(strip, dest, monkeypatch) >= 20
    assert not any(MARK in p.read_text() for p in dest.rglob("*.ipynb"))


def test_a_notebook_that_is_not_an_object_does_not_stop_the_cleanup(strip, tree):
    dest = tree[1]
    _start(tree, UNSLOTH_KEEP_COLAB_INTRO = "1")
    odd, state = dest / "nb" / "odd.ipynb", dest / ".unsloth_sync_state"
    odd.write_text("null")
    state.write_text(f"{_sha(odd)}  nb/odd.ipynb\n" + state.read_text())
    assert strip.migrate(str(state), str(dest)) == 0
    assert not any(MARK in p.read_text() for p in dest.rglob("*.ipynb"))
    assert odd.read_text() == "null"
