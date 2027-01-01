# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import inspect
import os
import shutil
import threading
from pathlib import Path

import pytest
from fastapi import HTTPException

import routes.models as models_module
from core.inference import local_model_resolver, model_slots
from core.inference.npu_local_models import find_local_models
from storage import library_db
from utils import deferred_delete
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

    timer = threading.Timer(10, go_on.set)
    timer.start()
    try:
        (exists, listed), answer = asyncio.run(during())
    finally:
        timer.cancel()
    assert answer["status"] == "deleted"
    assert not exists and listed == []


def test_no_await_between_the_checks_and_the_rename(roots, monkeypatch):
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
    outputs, _ = roots
    run = _run_folder(outputs)

    def refuse(self, target):
        raise PermissionError(13, "in use", str(self))

    monkeypatch.setattr(Path, "rename", refuse)
    assert asyncio.run(_delete(run))["status"] == "deleted"
    assert list(outputs.iterdir()) == []


def test_a_file_that_is_really_open(roots):
    outputs, _ = roots
    run = _run_folder(outputs)
    with open(run / "adapter_model.safetensors", "rb"):
        if os.name == "nt":
            with pytest.raises(HTTPException) as failed:
                asyncio.run(_delete(run))
            assert failed.value.status_code == 500
            assert (run / "adapter_model.safetensors").exists()
        else:
            asyncio.run(_delete(run))
    assert not (outputs / ".deleting").exists()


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
    assert not run.exists() and list(exports.iterdir()) == [elsewhere]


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


def test_a_load_that_starts_while_the_folder_is_read_keeps_it(roots, monkeypatch):
    outputs, _ = roots
    run = _run_folder(outputs)
    real = models_module._read_before_delete

    def read(*args):
        monkeypatch.setattr(model_slots, "filling_model", lambda: str(run))
        return real(*args)

    monkeypatch.setattr(models_module, "_read_before_delete", read)
    with pytest.raises(HTTPException) as refused:
        asyncio.run(_delete(run))
    assert refused.value.status_code == 409
    assert [p.name for p in outputs.iterdir()] == ["my-run"]


def _crash_during(monkeypatch, *deletes):
    with monkeypatch.context() as killed:
        killed.setattr(deferred_delete.DeferredDelete, "purge", lambda self: None)
        for delete in deletes:
            asyncio.run(delete)
    deferred_delete._active.clear()


def test_what_a_crash_left_is_no_model_and_the_next_start_frees_it(roots, monkeypatch):
    outputs, exports = roots
    nested = exports / "run" / "checkpoint-5"
    nested.mkdir(parents = True)
    merged = exports / "merged"
    merged.mkdir()
    for folder in (nested, merged):
        (folder / "config.json").write_text("{}", encoding = "utf-8")
        (folder / "model.safetensors").write_bytes(b"x")
    gguf = exports / "quants" / "model-Q4_K_M.gguf"
    gguf.parent.mkdir()
    gguf.write_bytes(b"x")
    assert len(model_config.scan_exported_models(str(exports))) == 3

    _crash_during(
        monkeypatch,
        _delete(_run_folder(outputs)),
        _delete(nested, "exported"),
        _delete(merged, "exported"),
        _delete(gguf, "exported", "gguf", "Q4_K_M"),
    )
    assert any((outputs / ".deleting").rglob("*.safetensors"))
    assert len([p for p in (exports / ".deleting").rglob("*") if p.is_file()]) == 5
    assert model_config.scan_trained_models(str(outputs)) == []
    assert model_config.scan_exported_models(str(exports)) == []
    assert find_local_models(exports) == []

    deferred_delete.sweep_leftovers()
    assert list(outputs.iterdir()) == list(exports.iterdir()) == []


def test_the_start_of_studio_frees_every_account(monkeypatch):
    import main

    source = inspect.getsource(main.lifespan)
    body = source.split("def _free_deleted_models", 1)[1].split("threading.Thread(", 1)[0]
    assert "for account in _reconcile_accounts" in body
    assert "_run_as(account, sweep_leftovers)" in body


def test_two_quants_deleted_at_once_leave_nothing_behind(roots):
    _, exports = roots
    export = exports / "my-export"
    export.mkdir()
    quants = {name: export / f"model.{name}.gguf" for name in ("Q4_K_M", "Q8_0")}
    for path in (*quants.values(), export / "mmproj-model.F16.gguf", export / "Modelfile"):
        path.write_bytes(b"x")

    async def both():
        return await asyncio.gather(
            *(_delete(path, "exported", "gguf", name) for name, path in quants.items())
        )

    assert [a["status"] for a in asyncio.run(both())] == ["deleted"] * 2
    assert list(exports.iterdir()) == []


@pytest.mark.parametrize("fails", [False, True])
def test_the_model_index_is_dropped_before_and_after_the_files_go(roots, monkeypatch, fails):
    outputs, _ = roots
    run = _run_folder(outputs)
    seen = []

    def purge(self):
        seen.append("purge")
        if fails:
            self._restore()
            raise PermissionError(13, "in use")

    monkeypatch.setattr(deferred_delete.DeferredDelete, "purge", purge)
    monkeypatch.setattr(
        local_model_resolver, "invalidate_index", lambda: seen.append(("index", run.exists()))
    )
    if fails:
        with pytest.raises(HTTPException):
            asyncio.run(_delete(run))
    else:
        asyncio.run(_delete(run))
    assert seen[:3] == [("index", False), "purge", ("index", fails)]


def test_a_new_file_at_the_old_place_is_not_overwritten(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    first, second = root / "a.gguf", root / "b.gguf"
    first.write_text("old", encoding = "utf-8")
    second.write_text("old", encoding = "utf-8")
    doomed = deferred_delete.DeferredDelete(root)
    doomed.take(first)
    doomed.take(second)
    first.write_text("new", encoding = "utf-8")

    def locked(path):
        raise PermissionError(13, "in use", str(path))

    monkeypatch.setattr(deferred_delete, "_remove", locked)
    with pytest.raises(PermissionError):
        doomed.purge()
    assert first.read_text(encoding = "utf-8") == "new"
    assert second.read_text(encoding = "utf-8") == "old"


@pytest.mark.parametrize("step", ["mkdir", "rename"])
def test_a_sweep_beside_a_delete_leaves_its_batch_alone(roots, monkeypatch, step):
    outputs, _ = roots
    run = _run_folder(outputs)
    real = getattr(Path, step)
    removed = []

    def beside(self, *args, **kwargs):
        if step == "rename":
            deferred_delete.DeferredDelete(outputs).purge()
        result = real(self, *args, **kwargs)
        if step == "mkdir" and self.parent.name == ".deleting":
            deferred_delete.DeferredDelete(outputs)._sweep()
        return result

    monkeypatch.setattr(Path, step, beside)
    monkeypatch.setattr(deferred_delete, "_remove", removed.append)
    doomed = deferred_delete.DeferredDelete(outputs)
    doomed.take(run)
    assert removed == [] and not run.exists()
    monkeypatch.undo()
    doomed.purge()
    assert not (outputs / ".deleting").exists()
