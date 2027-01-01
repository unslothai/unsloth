# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import multiprocessing
import os
import sys
import tempfile
import time
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
for _path in (str(_TESTS_DIR), str(_TESTS_DIR.parent)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

_CORE_FOLDERS = {
    "torchao": "unsloth-torchao-",
    "gguf_lora": ".unsloth_gguf_dense_base_",
    "hub_merged": ".unsloth-merged-",
    "hub_compressed": ".unsloth-compressed-",
}
_KINDS = ("gguf", "hub_gguf", "hub_resave", "q4nx", *_CORE_FOLDERS)


def _hang(folder, ready):
    Path(folder).mkdir(parents = True, exist_ok = True)
    # Left open: Windows refuses to delete a file its (killed) owner still holds.
    with open(Path(folder) / "model.safetensors", "wb") as weights:
        weights.write(b"16-bit merge")
        weights.flush()
        ready.set()
        time.sleep(300)


def _worker(kind, root, ready):
    report = Path(root) / "worker_ended.txt"
    try:
        outcome = _export(kind, root, ready)
    except ImportError as exc:
        report.write_text(
            f"{exc!r}. A new import in core/export needs a stand-in in "
            "test_export_absolute_paths._install_lightweight_backend_stubs",
            encoding = "utf-8",
        )
        raise
    except BaseException as exc:
        report.write_text(repr(exc), encoding = "utf-8")
        raise
    report.write_text(f"it returned {outcome}", encoding = "utf-8")


def _why_it_ended(root):
    report = root / "worker_ended.txt"
    why = report.read_text(encoding = "utf-8") if report.exists() else "no report"
    return f"the export ended before it was cancelled: {why}"


def _export(kind, root, ready):
    """The export worker: real ExportBackend code around a model whose save never ends."""
    import utils.paths  # noqa: F401 - whole, before the harness loads its parts by path
    import test_export_quantized_reused_sibling as harness

    root = Path(root)
    tempfile.tempdir = str(root / "tmp")
    patch = pytest.MonkeyPatch()
    if kind in ("gguf", "hub_gguf"):
        from test_export_gguf_discovery import _backend

        class Model:
            def save_pretrained_gguf(self, folder, tokenizer, quantization_method):
                _hang(folder, ready)

            def push_to_hub_gguf(self, *args, **kwargs):
                _hang(Path(tempfile.mkdtemp(prefix = "unsloth_gguf_")) / "model", ready)

        _, backend, save_dir, _ = _backend(patch, root, Model())
        harness._real_reap(patch, root)
        if kind == "hub_gguf":
            return backend.export_gguf(
                None, "q4_k_m", push_to_hub = True, repo_id = "me/model", hf_token = "x"
            )
        return backend.export_gguf(str(save_dir), "q4_k_m")
    backend = harness._CASES._non_mlx_backend(patch, "test_export_cancel_backend", [], {})
    harness._real_reap(patch, root)
    if kind == "q4nx":
        from core.export import q4nx
        with q4nx.staged_output(root / "export" / "npu-q4nx") as staging:
            _hang(staging, ready)
    saves = []

    def save_merged(folder, tokenizer, save_method, **kwargs):
        saves.append(folder)
        if kind in _CORE_FOLDERS:
            parent = Path(folder).parent if kind == "gguf_lora" else None
            _hang(Path(tempfile.mkdtemp(prefix = _CORE_FOLDERS[kind], dir = parent)) / "model", ready)
        if len(saves) == 2:
            _hang(folder, ready)
        (Path(folder) / "saved.safetensors").write_bytes(b"finished")

    patch.setattr(backend.current_model, "save_pretrained_merged", save_merged)
    return backend.export_merged_model(
        str(root / "export"),
        push_to_hub = kind == "hub_resave",
        repo_id = "model",
        hf_token = "hf_fake",
        compressed_method = "torchao_fp8" if kind == "torchao" else None,
    )


@pytest.fixture
def running_export(tmp_path, monkeypatch):
    from core.export import orchestrator as orchestrator_module
    from core.export import reap

    monkeypatch.setattr(reap, "_registry", lambda: tmp_path / "reap_staging.json")
    (tmp_path / "tmp").mkdir()
    (tmp_path / "export").mkdir()
    (tmp_path / "export" / "Model.Q8_0.gguf").write_bytes(b"finished")
    # An earlier version's leftover has no owner marker: it may be anything, so it stays.
    (tmp_path / "export" / "_tmp_model_old").mkdir()
    (tmp_path / "export" / "_tmp_model_old" / "old.gguf").write_bytes(b"old")
    context = multiprocessing.get_context("spawn")
    started = []

    def start(kind):
        ready = context.Event()
        proc = context.Process(target = _worker, args = (kind, str(tmp_path), ready), daemon = True)
        proc.start()
        started.append(proc)
        for _ in range(1200):
            if ready.wait(0.2):
                break
            assert proc.is_alive(), _why_it_ended(tmp_path)
        assert ready.is_set(), "the export never started"
        assert list(tmp_path.rglob("model.safetensors"))
        orch = orchestrator_module.ExportOrchestrator()
        orch._proc = proc
        return orch, proc

    yield start
    for proc in started:
        if proc.is_alive():
            proc.kill()
        proc.join()


def _left(root):
    return sorted(
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and p.suffix != ".json" and p.name != "saved.safetensors"
    )


_KEPT = ["export/Model.Q8_0.gguf", "export/_tmp_model_old/old.gguf"]


@pytest.mark.parametrize("kind", _KINDS)
def test_cancel_removes_the_temporary_model(running_export, tmp_path, kind):
    orch, proc = running_export(kind)
    assert orch.cancel_export() is True
    assert not proc.is_alive()
    assert _left(tmp_path) == _KEPT
    orch._proc = None


def test_a_crashed_worker_leaves_no_temporary_model(running_export, tmp_path, monkeypatch):
    orch, proc = running_export("gguf")
    proc.kill()
    proc.join()
    monkeypatch.setattr(orch, "_read_resp", lambda timeout = None: None)
    with pytest.raises(RuntimeError, match = "crashed"):
        orch._wait_response("export_gguf_done")
    assert _left(tmp_path) == _KEPT
    orch._proc = None


def test_a_gguf_kept_on_purpose_survives_the_workers_exit(tmp_path, monkeypatch):
    import test_export_quantized_reused_sibling as harness
    from test_export_gguf_discovery import _backend, _gguf

    class Model:
        def save_pretrained_gguf(self, folder, tokenizer, quantization_method):
            _gguf(Path(folder) / "Model.Q4_K_M.gguf")

    export_mod, backend, save_dir, _ = _backend(monkeypatch, tmp_path, Model())
    reap = harness._real_reap(monkeypatch, tmp_path)

    def refuse(*args, **kwargs):
        raise OSError("move failed")

    monkeypatch.setattr(export_mod.shutil, "move", refuse)
    success, message, _ = backend.export_gguf(str(save_dir), "q4_k_m")
    assert not success and "move failed" in message
    reap.sweep_reap_staging(dead_pid = os.getpid())
    kept = list(save_dir.glob("_tmp_model_*/*/*"))
    assert [p.name for p in kept] == ["Model.Q4_K_M.gguf"]


@pytest.mark.parametrize("held_for", [2, 1000])
def test_a_partial_delete_is_finished_later(tmp_path, monkeypatch, held_for):
    # Windows deletes what it can, the marker included, while a killed worker's file is still open.
    from core.export import reap

    monkeypatch.setattr(reap, "_registry", lambda: tmp_path / "reap_staging.json")
    monkeypatch.setattr(reap.time, "sleep", lambda seconds: None)
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "model.safetensors").write_bytes(b"weights")
    reap._register_staging(str(staging))
    import shutil

    real, calls = shutil.rmtree, []

    def rmtree(path, ignore_errors = False):
        calls.append(path)
        if len(calls) <= held_for:
            (Path(path) / reap._OWNER_FILE).unlink()
        else:
            real(path, ignore_errors = ignore_errors)

    monkeypatch.setattr(shutil, "rmtree", rmtree)
    reap.sweep_reap_staging(dead_pid = os.getpid())
    assert staging.exists() is (held_for == 1000)
    monkeypatch.setattr(shutil, "rmtree", real)
    reap.sweep_reap_staging(dead_pid = os.getpid())
    assert not staging.exists()


@pytest.fixture
def registry(tmp_path, monkeypatch):
    from core.export import reap
    monkeypatch.setattr(reap, "_registry", lambda: tmp_path / "reap_staging.json")
    return reap


def _owned(reap, folder):
    folder.mkdir()
    (folder / "model.safetensors").write_bytes(b"weights")
    reap._register_staging(str(folder))
    return folder


def test_another_machines_worker_is_never_called_dead(tmp_path, monkeypatch, registry):
    monkeypatch.setattr(registry.platform, "node", lambda: "container-a")
    live = _owned(registry, tmp_path / "live")
    monkeypatch.setattr(registry.platform, "node", lambda: "container-b")
    monkeypatch.setattr("psutil.pid_exists", lambda pid: False)
    registry.sweep_reap_staging(dead_pid = os.getpid())
    registry.sweep_reap_staging()
    assert live.is_dir()
    monkeypatch.setattr(registry.platform, "node", lambda: "container-a")
    registry.sweep_reap_staging()
    assert not live.exists()


@pytest.mark.skipif(os.name == "nt", reason = "Windows keeps the pid while its handle is open")
def test_a_reused_pid_is_not_the_stopped_worker(tmp_path, registry):
    from core.export import orchestrator

    live = _owned(registry, tmp_path / "live")
    # This process stands for another Studio's worker that got the stopped worker's old pid.
    orchestrator._sweep_reap_staging_of(os.getpid())
    assert live.is_dir()


def test_a_folder_registered_during_a_delete_stays_registered(tmp_path, monkeypatch, registry):
    import shutil

    dead = _owned(registry, tmp_path / "dead")
    other, real = tmp_path / "other", shutil.rmtree

    def rmtree(path, ignore_errors = False):
        real(path)
        other.mkdir()
        registry._write_registry(registry._read_registry() + [{"path": str(other), "pid": 1}])

    monkeypatch.setattr(shutil, "rmtree", rmtree)
    registry.sweep_reap_staging(dead_pid = os.getpid())
    assert not dead.exists()
    assert [e["path"] for e in registry._read_registry()] == [str(other)]


def test_an_unreachable_drive_neither_fails_an_export_nor_is_forgotten(
    tmp_path, monkeypatch, registry
):
    (tmp_path / "gone").mkdir()
    left = _owned(registry, tmp_path / "gone" / "left")
    real = os.stat

    def stat(path, *args, **kwargs):
        if str(path).startswith(str(tmp_path / "gone")):
            raise PermissionError(13, "network drive", str(path))
        return real(path, *args, **kwargs)

    with monkeypatch.context() as unreachable:
        unreachable.setattr(os, "stat", stat)
        assert _owned(registry, tmp_path / "new").is_dir()
    registry.sweep_reap_staging(dead_pid = os.getpid())
    assert not left.exists()


@pytest.mark.skipif(not hasattr(os, "symlink") or os.name == "nt", reason = "needs symlinks")
def test_a_linked_folder_is_never_emptied(tmp_path, registry, monkeypatch):
    monkeypatch.setattr(registry.time, "sleep", lambda seconds: None)
    mine = tmp_path / "mine"
    mine.mkdir()
    (mine / "notes.txt").write_text("keep")
    inside = _owned(registry, tmp_path / "staging")
    (inside / "link").symlink_to(mine, target_is_directory = True)
    replaced = tmp_path / "replaced"
    replaced.symlink_to(mine, target_is_directory = True)
    registry._register_staging(str(replaced))
    registry.sweep_reap_staging(dead_pid = os.getpid())
    assert not inside.exists() and (mine / "notes.txt").read_text() == "keep"


def test_the_status_lock_is_free_while_a_cancel_deletes(monkeypatch):
    from core.export import orchestrator

    class Proc:
        pid, alive = 4242, True

        def is_alive(self):
            return self.alive

        def terminate(self):
            self.alive = False

        def join(self, timeout = None):
            pass

    orch = orchestrator.ExportOrchestrator()
    orch._proc, orch._active_op_id = Proc(), "op"
    free = []
    monkeypatch.setattr(
        orchestrator, "_sweep_reap_staging_of", lambda pid: free.append(not orch._op_lock.locked())
    )
    assert orch.cancel_export(expected_op_id = "op") is True
    assert free == [True]
    orch._proc = None


def test_only_cores_merge_folder_is_owned_and_other_threads_keep_working(
    tmp_path, monkeypatch, registry
):
    import threading

    import test_export_quantized_reused_sibling as harness

    harness._CASES._non_mlx_backend(monkeypatch, "test_export_mkdtemp_backend", [], {})
    module = sys.modules["test_export_mkdtemp_backend"]
    reap = harness._real_reap(monkeypatch, tmp_path)
    make, made = tempfile.mkdtemp, []

    def other():
        made.append(tempfile.mkdtemp(prefix = "other-", dir = tmp_path))
        with tempfile.TemporaryDirectory(dir = tmp_path) as folder:
            made.append(os.listdir(folder))

    with module._own_core_staging():
        thread = threading.Thread(target = other)
        thread.start()
        thread.join()
        merge = tempfile.mkdtemp(prefix = "unsloth-torchao-", dir = tmp_path)
    assert tempfile.mkdtemp is make
    assert os.listdir(made[0]) == [] == made[1]
    assert os.listdir(merge) == [reap._OWNER_FILE]
