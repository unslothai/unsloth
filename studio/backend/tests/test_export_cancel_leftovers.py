# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A cancelled or crashed export leaves none of its temporary model copies on disk (a real killed child process)."""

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

_KINDS = ("gguf", "torchao", "hub_resave", "q4nx")


def _hang(folder, ready):
    Path(folder).mkdir(parents = True, exist_ok = True)
    # Left open: Windows refuses to delete a file its (killed) owner still holds.
    with open(Path(folder) / "model.safetensors", "wb") as weights:
        weights.write(b"16-bit merge")
        weights.flush()
        ready.set()
        time.sleep(300)


def _worker(kind, root, ready):
    """The export worker: real ExportBackend code around a model whose save never ends."""
    import utils.paths  # noqa: F401 - whole, before the harness loads its parts by path
    import test_export_quantized_reused_sibling as harness

    root = Path(root)
    tempfile.tempdir = str(root / "tmp")
    patch = pytest.MonkeyPatch()
    if kind == "gguf":
        from test_export_gguf_discovery import _backend

        class Model:
            def save_pretrained_gguf(self, folder, tokenizer, quantization_method):
                _hang(folder, ready)

        _, backend, save_dir, _ = _backend(patch, root, Model())
        harness._real_reap(patch, root)
        backend.export_gguf(str(save_dir), "q4_k_m")
        return
    backend = harness._CASES._non_mlx_backend(patch, "test_export_cancel_backend", [], {})
    harness._real_reap(patch, root)
    if kind == "q4nx":
        from core.export import q4nx
        with q4nx.staged_output(root / "export" / "npu-q4nx") as staging:
            _hang(staging, ready)
    saves = []

    def save_merged(folder, tokenizer, save_method, **kwargs):
        saves.append(folder)
        if kind == "torchao":
            # As unsloth.save does: a 16-bit merge in a temporary folder of its own.
            _hang(Path(tempfile.mkdtemp(prefix = "unsloth-torchao-")) / "model", ready)
        if len(saves) == 2:
            _hang(folder, ready)
        (Path(folder) / "saved.safetensors").write_bytes(b"finished")

    patch.setattr(backend.current_model, "save_pretrained_merged", save_merged)
    backend.export_merged_model(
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
        deadline = time.monotonic() + 240
        while not ready.wait(0.2):
            assert proc.is_alive() and time.monotonic() < deadline, "the export never started"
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
    assert orch._terminate_worker() is True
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
    kept = list(save_dir.glob("_tmp_model_*/model/*"))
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
