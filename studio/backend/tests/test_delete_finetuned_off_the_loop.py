# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Deleting a trained or exported model must not stop the chats, and nothing may start to use it meanwhile."""

from __future__ import annotations

import asyncio
import os
import shutil
import threading
from pathlib import Path

import pytest
from fastapi import HTTPException

import routes.models as models_module
from storage import library_db
from utils.models import model_config
from utils.paths import storage_roots


@pytest.fixture()
def roots(monkeypatch):
    outputs, exports = (
        root().resolve() for root in (storage_roots.outputs_root, storage_roots.exports_root)
    )
    outputs.mkdir(parents = True, exist_ok = True)
    exports.mkdir(parents = True, exist_ok = True)
    monkeypatch.setattr(models_module, "_active_diffusion_backend", lambda: None)
    monkeypatch.setattr(models_module, "_active_video_backend", lambda: None)
    monkeypatch.setattr(library_db, "list_entries", lambda: {})
    return outputs, exports


def _run_folder(outputs: Path, name = "my-run") -> Path:
    run = outputs / name
    for folder in (run, run / "checkpoint-10"):
        folder.mkdir()
        (folder / "adapter_config.json").write_text("{}", encoding = "utf-8")
        (folder / "adapter_model.safetensors").write_bytes(b"x")
    return run


def _delete(
    path,
    source = "training",
    export_type = None,
    gguf_variant = None,
):
    return models_module.delete_finetuned_model(
        model_path = str(path),
        source = source,
        export_type = export_type,
        gguf_variant = gguf_variant,
        current_subject = "t",
    )


def _spy(monkeypatch, owner, name, calls):
    real = getattr(owner, name)

    def spy(*args, **kwargs):
        calls.append((name, str(args[0]), threading.get_ident()))
        return real(*args, **kwargs)

    monkeypatch.setattr(owner, name, spy)


def test_a_folder_is_removed_in_a_thread(roots, monkeypatch):
    outputs, _ = roots
    run = _run_folder(outputs)
    calls = []
    _spy(monkeypatch, shutil, "rmtree", calls)

    assert asyncio.run(_delete(run)) == {"status": "deleted", "path": str(run)}
    assert calls and threading.get_ident() not in {thread for _, _, thread in calls}
    assert list(outputs.iterdir()) == []


def test_the_folder_is_gone_for_everyone_while_its_files_are_still_being_removed(
    roots, monkeypatch
):
    """A load or a training that starts in between must miss the folder, not open half of it."""
    outputs, _ = roots
    run = _run_folder(outputs)
    entered, go_on = threading.Event(), threading.Event()
    real = shutil.rmtree

    def slow(path, *args, **kwargs):
        entered.set()
        assert go_on.wait(20)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", slow)

    async def during():
        task = asyncio.create_task(_delete(run))
        while not entered.is_set():
            await asyncio.sleep(0.01)
        seen = run.exists(), model_config.scan_trained_models(str(outputs))
        go_on.set()
        return seen, await task

    timer = threading.Timer(10, go_on.set)  # On the loop the delete would wait for itself.
    timer.start()
    try:
        (exists, listed), answer = asyncio.run(during())
    finally:
        timer.cancel()
    assert answer["status"] == "deleted"
    assert not exists and listed == []


def test_no_await_between_the_checks_and_the_rename(roots, monkeypatch):
    """The last check and the rename happen in one turn of the loop."""
    outputs, _ = roots
    run = _run_folder(outputs)
    turns = 0
    seen = {}

    def last_check():
        seen["check"] = turns
        return None

    real = Path.rename

    def rename(self, target):
        seen.setdefault("rename", turns)
        return real(self, target)

    monkeypatch.setattr(models_module, "_active_video_backend", last_check)
    monkeypatch.setattr(Path, "rename", rename)

    async def main():
        async def count():
            nonlocal turns
            while True:
                turns += 1
                await asyncio.sleep(0)

        counter = asyncio.create_task(count())
        await _delete(run)
        counter.cancel()

    asyncio.run(main())
    assert seen["check"] == seen["rename"] and not run.exists()


def test_files_that_cannot_be_removed_come_back_and_the_error_stays(roots, monkeypatch):
    outputs, _ = roots
    run = _run_folder(outputs)

    def locked(path, *args, **kwargs):
        if kwargs.get("ignore_errors"):
            return None
        raise PermissionError(13, "in use", str(path))

    monkeypatch.setattr(shutil, "rmtree", locked)
    with pytest.raises(HTTPException) as failed:
        asyncio.run(_delete(run))
    assert failed.value.status_code == 500
    assert failed.value.detail == "Failed to delete fine-tuned model"
    assert (run / "checkpoint-10" / "adapter_model.safetensors").exists()


def test_a_folder_that_cannot_be_renamed_is_deleted_in_place(roots, monkeypatch):
    """Windows refuses the rename while a file inside is open; another drive refuses it too."""
    outputs, _ = roots
    run = _run_folder(outputs)

    def refuse(self, target):
        raise PermissionError(13, "in use", str(self))

    monkeypatch.setattr(Path, "rename", refuse)
    assert asyncio.run(_delete(run))["status"] == "deleted"
    assert list(outputs.iterdir()) == []


def test_the_next_delete_frees_what_a_killed_studio_left(roots):
    outputs, _ = roots
    left = outputs / ".deleting" / ("0" * 16) / "0"
    left.mkdir(parents = True)
    (left / "model.safetensors").write_bytes(b"x")
    (outputs / ".deleting" / "notes.txt").write_text("mine", encoding = "utf-8")
    assert model_config.scan_trained_models(str(outputs)) == []

    asyncio.run(_delete(_run_folder(outputs)))
    assert not left.exists()
    assert (outputs / ".deleting" / "notes.txt").exists()


@pytest.mark.skipif(os.name == "nt", reason = "symlinks need a privilege on Windows")
def test_a_linked_holding_folder_is_not_used(roots):
    outputs, exports = roots
    elsewhere = exports / ("0" * 16)
    elsewhere.mkdir()
    (outputs / ".deleting").symlink_to(exports, target_is_directory = True)

    run = _run_folder(outputs)
    assert asyncio.run(_delete(run))["status"] == "deleted"
    assert not run.exists() and elsewhere.exists()


@pytest.mark.skipif(os.name == "nt", reason = "symlinks need a privilege on Windows")
def test_a_linked_model_loses_only_its_link(roots, tmp_path):
    outputs, _ = roots
    real = tmp_path / "elsewhere"
    real.mkdir()
    (real / "config.json").write_text("{}", encoding = "utf-8")
    link = outputs / "linked"
    link.symlink_to(real, target_is_directory = True)
    asyncio.run(_delete(link))
    assert not link.is_symlink() and (real / "config.json").exists()


def test_one_quant_is_listed_and_removed_in_a_thread(roots, monkeypatch):
    _, exports = roots
    export = exports / "my-export"
    export.mkdir()
    q4, q8 = export / "model-Q4_K_M.gguf", export / "model-Q8_0.gguf"
    q4.write_bytes(b"x")
    q8.write_bytes(b"x")
    calls = []
    _spy(monkeypatch, Path, "rglob", calls)
    _spy(monkeypatch, Path, "unlink", calls)

    asyncio.run(_delete(q4, "exported", "gguf", "Q4_K_M"))
    assert {name for name, _, _ in calls} == {"rglob", "unlink"}
    assert threading.get_ident() not in {thread for _, _, thread in calls}
    assert list(export.iterdir()) == [q8]

    asyncio.run(_delete(q8, "exported", "gguf", "Q8_0"))
    assert list(exports.iterdir()) == []


def test_two_deletes_of_one_folder_answer_like_one_after_the_other(roots):
    outputs, _ = roots
    run = _run_folder(outputs)

    async def both():
        return await asyncio.gather(_delete(run), _delete(run), return_exceptions = True)

    answers = asyncio.run(both())
    assert [a for a in answers if isinstance(a, dict)] == [{"status": "deleted", "path": str(run)}]
    assert [a.status_code for a in answers if isinstance(a, HTTPException)] == [404]
