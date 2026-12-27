# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""The temporary 16-bit copy of a killed GGUF LoRA export goes with the next export, one in use stays."""

import multiprocessing
import os
import sys
import time
from pathlib import Path

import pytest

# The spawned exports import this file too, without conftest.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _zoo_aggressive_cuda_spoof  # noqa: E402

_zoo_aggressive_cuda_spoof.apply()
pytest.importorskip("unsloth_zoo")
pytest.importorskip("trl.trainer")

import unsloth.models.gguf_packed as gp  # noqa: E402

_PREFIX = ".unsloth_gguf_dense_base_"


def _write(
    model,
    directory,
    dtype = None,
):
    with open(os.path.join(directory, "model.safetensors"), "wb") as file:
        file.write(b"16-bit base")


def _patch(monkeypatch):
    monkeypatch.setattr(gp, "is_gguf_packed_model", lambda model: True)
    monkeypatch.setattr(gp, "write_gguf_dense_base", _write)


def _export(save_directory, ready):
    with pytest.MonkeyPatch.context() as patch:
        _patch(patch)
        with gp.gguf_dense_base_for_merge(object(), save_directory):
            ready.set()
            time.sleep(600)


def _bases(folder):
    return {path.name for path in folder.glob(_PREFIX + "*")}


@pytest.fixture
def start(tmp_path):
    context, running = multiprocessing.get_context("spawn"), []

    def run():
        before, ready = _bases(tmp_path), context.Event()
        process = context.Process(target = _export, args = (str(tmp_path / "out"), ready), daemon = True)
        process.start()
        running.append(process)
        for _ in range(1500):
            if ready.wait(0.2):
                break
            assert process.is_alive()
        assert ready.is_set()
        (made,) = _bases(tmp_path) - before
        return process, made

    yield run
    for process in running:
        process.kill()
        process.join()


def test_the_next_export_removes_a_killed_ones_copy_and_no_other(tmp_path, start, monkeypatch):
    killed, left = start()
    _, live = start()
    assert _bases(tmp_path) == {left, live}
    killed.kill()
    killed.join()
    unmarked, foreign, starting = (
        tmp_path / (_PREFIX + name) for name in ("old", "foreign", "new")
    )
    for folder, text in ((unmarked, None), (foreign, b"another-machine\n"), (starting, b"")):
        folder.mkdir()
        if text is not None:
            (folder / gp._IN_USE).write_bytes(text)
    kept = {live, unmarked.name, foreign.name, starting.name}
    assert _bases(tmp_path) == kept | {left}
    _patch(monkeypatch)
    with gp.gguf_dense_base_for_merge(object(), str(tmp_path / "out")) as base:
        assert os.listdir(base()) == ["model.safetensors"]
        (mine,) = _bases(tmp_path) - kept
        assert mine != left
    assert _bases(tmp_path) == kept


def test_without_file_locks_no_copy_is_removed(tmp_path, monkeypatch):
    _patch(monkeypatch)
    monkeypatch.setattr(gp, "_lock_merge_base", lambda handle: False)
    old = tmp_path / (_PREFIX + "old")
    old.mkdir()
    (old / gp._IN_USE).write_bytes(gp._this_machine())
    with gp.gguf_dense_base_for_merge(object(), str(tmp_path / "out")) as base:
        assert not os.path.exists(os.path.join(os.path.dirname(base()), gp._IN_USE))
    assert _bases(tmp_path) == {old.name}
