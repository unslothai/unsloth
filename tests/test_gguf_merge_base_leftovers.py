# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""The temporary 16-bit copy of a killed GGUF LoRA export goes with the next export, one in use stays."""

import multiprocessing
import os
import platform
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

if multiprocessing.current_process().name != "MainProcess":
    # The spawned exports import this file without conftest.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import _zoo_aggressive_cuda_spoof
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
    same_name = f"{platform.node()} another-boot\n".encode()
    for folder, text in ((unmarked, None), (foreign, same_name), (starting, b"")):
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


@pytest.mark.parametrize("granted", [False, True])
def test_a_running_export_in_this_process_keeps_its_copy(tmp_path, monkeypatch, granted):
    _patch(monkeypatch)
    if granted:
        monkeypatch.setattr(gp, "_lock_merge_base", lambda handle: True)
    with gp.gguf_dense_base_for_merge(object(), str(tmp_path / "a")) as first:
        marked = os.path.exists(os.path.join(os.path.dirname(first()), gp._IN_USE))
        assert marked is not granted
        if hasattr(os, "fork"):
            child = os.fork()
            if child == 0:
                os.closerange(3, 1024)
                os._exit(0)
            os.waitpid(child, 0)
        with gp.gguf_dense_base_for_merge(object(), str(tmp_path / "b")):
            assert os.listdir(first()) == ["model.safetensors"]
            assert len(_bases(tmp_path)) == 2
    assert not _bases(tmp_path)


def test_a_linked_folder_is_never_emptied(tmp_path, monkeypatch):
    _patch(monkeypatch)
    mine, link = tmp_path / "mine", tmp_path / (_PREFIX + "link")
    (mine / "model").mkdir(parents = True)
    (mine / "model" / "weights").write_bytes(b"keep")
    (mine / gp._IN_USE).write_bytes(gp._this_machine())
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(mine), str(link))
    else:
        link.symlink_to(mine, target_is_directory = True)
    with gp.gguf_dense_base_for_merge(object(), str(tmp_path / "out")):
        pass
    assert (mine / "model" / "weights").read_bytes() == b"keep"
    assert (mine / gp._IN_USE).exists() and link.name in _bases(tmp_path)


def test_a_partial_removal_is_finished_later(tmp_path, monkeypatch):
    import shutil

    _patch(monkeypatch)
    root = tmp_path / (_PREFIX + "old")
    (root / "model").mkdir(parents = True)
    (root / gp._IN_USE).write_bytes(gp._this_machine())
    with monkeypatch.context() as held:
        # Windows deletes what it can, but not a weight file that another program has open.
        held.setattr(
            shutil,
            "rmtree",
            lambda path, ignore_errors = False: Path(path, gp._IN_USE).unlink(missing_ok = True),
        )
        gp._remove_killed_merge_bases(str(tmp_path))
    assert (root / gp._IN_USE).exists()
    gp._remove_killed_merge_bases(str(tmp_path))
    assert not root.exists()


def test_a_push_to_an_existing_revision_uploads_the_model_without_studios_mark(monkeypatch):
    import huggingface_hub
    from huggingface_hub.errors import EntryNotFoundError
    from unsloth import save

    make, made, calls = tempfile.mkdtemp, [], []

    def mkdtemp(*args, **kwargs):
        made.append(make(*args, **kwargs))
        (Path(made[-1]) / ".unsloth_reap_owner").write_text("1")
        return made[-1]

    class Api:
        def __init__(self, **kwargs):
            pass

        def create_repo(self, **kwargs):
            pass

        def create_branch(self, **kwargs):
            calls.append(kwargs)

        def create_commit(self, **kwargs):
            calls.append({**kwargs, "names": sorted(o.path_in_repo for o in kwargs["operations"])})

    def staged(save_directory, **kwargs):
        (Path(save_directory) / "config.json").write_text("{}")
        (Path(save_directory) / "sub").mkdir()
        (Path(save_directory) / "sub" / "model.safetensors").write_bytes(b"weights")

    def no_card(**kwargs):
        raise EntryNotFoundError.__new__(EntryNotFoundError)

    monkeypatch.setattr(tempfile, "mkdtemp", mkdtemp)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", no_card)
    monkeypatch.setattr(save, "HfApi", Api)
    monkeypatch.setattr(save, "_determine_username", lambda *args: ("me/model", "me"))
    monkeypatch.setattr(save, "_refuse_private_push_to_public_repo", lambda *args, **kwargs: None)
    monkeypatch.setattr(save, "unsloth_generic_save", staged)
    save._push_merged_to_hub_revision(
        dict(
            model = SimpleNamespace(
                config = SimpleNamespace(_name_or_path = "me/base", model_type = "llama")
            ),
            is_main_process = True,
            token = "x",
            save_directory = "me/model",
            save_method = "lora",
            private = None,
            revision = "v2",
            create_pr = False,
            datasets = None,
            tags = None,
            commit_message = None,
            commit_description = "",
        )
    )
    branch, commit = calls
    assert branch["branch"] == commit["revision"] == "v2" and branch["exist_ok"]
    assert commit["names"] == ["README.md", "config.json", "sub/model.safetensors"]
    assert not any(os.path.exists(folder) for folder in made)
