# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""A quantized (torchao / compressed-tensors) export writes the "<dir>-<suffix>" sibling and pushes it; when that
sibling already holds an earlier export, only the files this save wrote may go to the Hub."""

from __future__ import annotations

import errno
import importlib.util
import os
import sys
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "export_hub_push_cases", Path(__file__).with_name("test_export_hub_push.py")
)
_CASES = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_CASES)


def _real_reap(monkeypatch, tmp_path):
    # The stub core.export package of this harness gets the real reap module the export imports.
    spec = importlib.util.spec_from_file_location(
        "core.export.reap", Path(__file__).resolve().parents[1] / "core/export/reap.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, "core.export.reap", module)
    monkeypatch.setattr(module, "_registry", lambda: tmp_path / "reap_staging.json")
    return module


def _push(
    tmp_path,
    monkeypatch,
    before = None,
):
    calls: list[str] = []
    seen: dict = {}
    backend = _CASES._non_mlx_backend(
        monkeypatch, "test_export_quantized_reused_backend", calls, seen
    )
    if before is not None:
        before(backend)
    success, message, output_path = backend.export_merged_model(
        str(tmp_path / "export"),
        push_to_hub = True,
        repo_id = "model",
        hf_token = "hf_fake",
        compressed_method = "torchao_fp8",
    )
    assert success is True, message
    return backend, calls, seen, output_path


def test_reused_quantized_sibling_uploads_only_this_saves_files(tmp_path, monkeypatch):
    sibling = tmp_path / "export-torchao-fp8"
    sibling.mkdir()
    (sibling / "model-00002-of-00002.safetensors").write_bytes(b"an earlier private export")
    (sibling / "notes.txt").write_text("private")
    _CASES._age(sibling)

    backend, calls, seen, output_path = _push(tmp_path, monkeypatch)

    assert seen["folder"] == output_path
    assert seen["uploaded"] == ["model.safetensors"]
    assert (sibling / "notes.txt").read_text() == "private"


def test_untracked_reused_quantized_sibling_is_rebuilt_in_a_fresh_folder(tmp_path, monkeypatch):
    sibling = tmp_path / "export-torchao-fp8"
    sibling.mkdir()
    (sibling / "notes.txt").write_text("private")
    # Written moments ago: a rewrite cannot be told apart from it, so the sibling is not uploaded.

    sidecars: list[tuple] = []

    def spy(backend):
        backend._package_drafter_merged = lambda folder, repo_id, **kw: sidecars.append(
            ("drafter", folder)
        )
        backend._sync_reap_report = lambda folder: sidecars.append(("reap", folder))

    backend, calls, seen, output_path = _push(tmp_path, monkeypatch, spy)

    # Rebuilt in a fresh folder so Studio sidecars go up; a reused sibling's files never do.
    assert backend.current_model.merges == ["torchao_fp8", "torchao_fp8"]
    assert "upload_folder" in calls
    assert seen["folder"] != output_path
    assert seen["uploaded"] == ["model.safetensors"]
    assert (sibling / "notes.txt").read_text() == "private"
    assert ("drafter", seen["folder"]) in sidecars and ("reap", seen["folder"]) in sidecars


def test_fresh_quantized_sibling_is_uploaded_as_before(tmp_path, monkeypatch):
    backend, calls, seen, output_path = _push(tmp_path, monkeypatch)

    assert backend.current_model.merges == ["torchao_fp8"]
    assert "model.safetensors" in seen["uploaded"]
    assert not os.path.exists(tmp_path / "export-torchao-fp8" / "notes.txt")


@pytest.mark.parametrize("conversion_fails", [False, True])
def test_compressed_export_preserves_existing_16bit_weights(
    tmp_path, monkeypatch, conversion_fails
):
    backend = _CASES._non_mlx_backend(monkeypatch, "test_export_compressed_staging_backend", [], {})
    _real_reap(monkeypatch, tmp_path)
    export_module = sys.modules[type(backend).__module__]
    save = sys.modules["unsloth.save"]
    monkeypatch.setattr(export_module, "_has_nvidia_gpu", lambda: True)
    monkeypatch.setattr(export_module, "_compressed_export_supported", lambda: True)
    monkeypatch.setattr(
        save, "_COMPRESSED_QUANTIZE_PYTHONPATH_ENV", "TEST_COMPRESSOR_PATH", raising = False
    )
    monkeypatch.setattr(
        save, "_transformers_exceeds_llm_compressor_ceiling", lambda: (False, "5.0"), raising = False
    )
    monkeypatch.setattr(
        save, "_normalize_compressed_method", lambda _: (None, None, "fp8"), raising = False
    )
    staging = []

    def save_merged(directory, tokenizer, save_method):
        directory = Path(directory)
        directory.mkdir(exist_ok = True)
        (directory / "model.safetensors").write_bytes(b"16-bit intermediate")
        staging.append(directory)
        if conversion_fails:
            raise RuntimeError("conversion failed")
        compressed = directory.with_name(directory.name + "-fp8")
        compressed.mkdir()
        (compressed / "model.safetensors").write_bytes(b"FP8")
        (compressed / "tokenizer.json").write_text("{}")

    monkeypatch.setattr(backend.current_model, "save_pretrained_merged", save_merged)
    destination = tmp_path / "saved"
    destination.mkdir()
    (destination / "model.safetensors").write_bytes(b"existing 16-bit weights")

    ok, message, output = backend.export_merged_model(str(destination), compressed_method = "fp8")

    assert (destination / "model.safetensors").read_bytes() == b"existing 16-bit weights"
    assert staging and not staging[0].exists()
    if conversion_fails:
        assert not ok and "conversion failed" in message
        assert output is None and not (tmp_path / "saved-fp8").exists()
    else:
        assert ok, message
        assert output == str(tmp_path / "saved-fp8")
        assert (Path(output) / "model.safetensors").read_bytes() == b"FP8"
        assert (Path(output) / "tokenizer.json").is_file()


@pytest.mark.parametrize("sibling_on_other_device", [False, True])
def test_compressed_export_drops_stale_shards_from_reused_sibling(
    tmp_path, monkeypatch, sibling_on_other_device
):
    backend = _CASES._non_mlx_backend(monkeypatch, "test_export_compressed_reshard_backend", [], {})
    _real_reap(monkeypatch, tmp_path)
    export_module = sys.modules[type(backend).__module__]
    save = sys.modules["unsloth.save"]
    monkeypatch.setattr(export_module, "_has_nvidia_gpu", lambda: True)
    monkeypatch.setattr(export_module, "_compressed_export_supported", lambda: True)
    monkeypatch.setattr(
        save, "_COMPRESSED_QUANTIZE_PYTHONPATH_ENV", "TEST_COMPRESSOR_PATH", raising = False
    )
    monkeypatch.setattr(
        save, "_transformers_exceeds_llm_compressor_ceiling", lambda: (False, "5.0"), raising = False
    )
    monkeypatch.setattr(
        save, "_normalize_compressed_method", lambda _: (None, None, "fp8"), raising = False
    )

    def save_merged(directory, tokenizer, save_method):
        compressed = Path(directory).with_name(Path(directory).name + "-fp8")
        compressed.mkdir(parents = True, exist_ok = True)
        # Like save_pretrained: shards a previous save left in this folder are removed.
        for old in compressed.glob("model-*-of-*.safetensors"):
            old.unlink()
        (compressed / "model.safetensors").write_bytes(b"FP8")

    monkeypatch.setattr(backend.current_model, "save_pretrained_merged", save_merged)
    sibling = tmp_path / "saved-fp8"
    sibling.mkdir()
    for shard in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"):
        (sibling / shard).write_bytes(b"old FP8 shard")
    (sibling / "pytorch_model-00001-of-00002.bin").write_bytes(b"not this export's format")
    (sibling / "notes.txt").write_text("keep")
    if sibling_on_other_device:
        for name in ("rename", "replace"):
            original = getattr(os, name)

            def cross_device(
                src,
                dst,
                *args,
                _original = original,
                **kwargs,
            ):
                if Path(dst).parent == sibling:
                    raise OSError(errno.EXDEV, "Invalid cross-device link")
                return _original(src, dst, *args, **kwargs)

            monkeypatch.setattr(os, name, cross_device)

    ok, message, output = backend.export_merged_model(
        str(tmp_path / "saved"), compressed_method = "fp8"
    )

    assert ok, message
    assert not list(sibling.glob("model-*-of-*.safetensors"))
    assert (sibling / "notes.txt").read_text() == "keep"
    assert (sibling / "pytorch_model-00001-of-00002.bin").is_file()
    assert (sibling / "model.safetensors").read_bytes() == b"FP8"


def test_compressed_export_stages_elsewhere_when_the_parent_is_read_only(tmp_path, monkeypatch):
    backend = _CASES._non_mlx_backend(
        monkeypatch, "test_export_compressed_ro_parent_backend", [], {}
    )
    _real_reap(monkeypatch, tmp_path)
    export_module = sys.modules[type(backend).__module__]
    save = sys.modules["unsloth.save"]
    monkeypatch.setattr(export_module, "_has_nvidia_gpu", lambda: True)
    monkeypatch.setattr(export_module, "_compressed_export_supported", lambda: True)
    monkeypatch.setattr(
        save, "_COMPRESSED_QUANTIZE_PYTHONPATH_ENV", "TEST_COMPRESSOR_PATH", raising = False
    )
    monkeypatch.setattr(
        save, "_transformers_exceeds_llm_compressor_ceiling", lambda: (False, "5.0"), raising = False
    )
    monkeypatch.setattr(
        save, "_normalize_compressed_method", lambda _: (None, None, "fp8"), raising = False
    )

    def save_merged(directory, tokenizer, save_method):
        compressed = Path(directory).with_name(Path(directory).name + "-fp8")
        compressed.mkdir(parents = True)
        (compressed / "model.safetensors").write_bytes(b"FP8")

    monkeypatch.setattr(backend.current_model, "save_pretrained_merged", save_merged)
    mount = tmp_path / "mnt"
    (mount / "saved").mkdir(parents = True)
    (mount / "saved-fp8").mkdir()
    (mount / "saved" / "model.safetensors").write_bytes(b"existing 16-bit weights")
    real_temporary_directory = export_module.tempfile.TemporaryDirectory

    def read_only_mount(
        *args,
        dir = None,
        **kwargs,
    ):
        if dir is not None and Path(dir) == mount:
            raise PermissionError(13, "Permission denied", str(dir))
        return real_temporary_directory(*args, dir = dir, **kwargs)

    monkeypatch.setattr(export_module.tempfile, "TemporaryDirectory", read_only_mount)

    ok, message, output = backend.export_merged_model(str(mount / "saved"), compressed_method = "fp8")

    assert ok, message
    assert (mount / "saved-fp8" / "model.safetensors").read_bytes() == b"FP8"
    assert (mount / "saved" / "model.safetensors").read_bytes() == b"existing 16-bit weights"
    assert sorted(p.name for p in mount.iterdir()) == ["saved", "saved-fp8"]


def test_compressed_staging_is_swept_when_the_worker_is_killed(tmp_path, monkeypatch):
    backend = _CASES._non_mlx_backend(monkeypatch, "test_export_compressed_killed_backend", [], {})
    export_module = sys.modules[type(backend).__module__]
    save = sys.modules["unsloth.save"]
    reap = _real_reap(monkeypatch, tmp_path)
    monkeypatch.setattr(export_module, "_has_nvidia_gpu", lambda: True)
    monkeypatch.setattr(export_module, "_compressed_export_supported", lambda: True)
    monkeypatch.setattr(
        save, "_COMPRESSED_QUANTIZE_PYTHONPATH_ENV", "TEST_COMPRESSOR_PATH", raising = False
    )
    monkeypatch.setattr(
        save, "_transformers_exceeds_llm_compressor_ceiling", lambda: (False, "5.0"), raising = False
    )
    monkeypatch.setattr(
        save, "_normalize_compressed_method", lambda _: (None, None, "fp8"), raising = False
    )
    swept = []

    def save_merged(directory, tokenizer, save_method):
        Path(directory).mkdir()
        (Path(directory) / "model.safetensors").write_bytes(b"16-bit merge")
        # What the orchestrator runs once Cancel has killed this worker.
        reap.sweep_reap_staging(dead_pid = os.getpid())
        swept.append(not Path(directory).parent.exists())
        raise RuntimeError("worker killed")

    monkeypatch.setattr(backend.current_model, "save_pretrained_merged", save_merged)
    exports = tmp_path / "exports"
    exports.mkdir()

    ok, message, output = backend.export_merged_model(
        str(exports / "saved"), compressed_method = "fp8"
    )

    assert not ok and "worker killed" in message
    assert swept == [True]
    assert list(exports.iterdir()) == []


def _worker_with_a_converter(pid_file):
    import subprocess
    import time

    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    Path(pid_file).write_text(str(child.pid))
    time.sleep(120)


@pytest.mark.skipif(sys.platform == "win32", reason = "fork start method")
@pytest.mark.parametrize("stop", ["cancel", "shutdown"])
def test_stopping_the_export_worker_also_stops_its_converter(tmp_path, monkeypatch, stop):
    import multiprocessing
    import time

    psutil = pytest.importorskip("psutil")
    reap = _real_reap(monkeypatch, tmp_path)
    orchestrator_module = pytest.importorskip("core.export.orchestrator")

    monkeypatch.setattr(reap, "sweep_reap_staging", lambda dead_pid = None: None)
    pid_file = tmp_path / "converter.pid"
    worker = multiprocessing.get_context("fork").Process(
        target = _worker_with_a_converter, args = (str(pid_file),), daemon = True
    )
    worker.start()
    deadline = time.monotonic() + 30
    while not (pid_file.exists() and pid_file.read_text()) and time.monotonic() < deadline:
        time.sleep(0.05)
    converter = psutil.Process(int(pid_file.read_text()))
    orch = orchestrator_module.ExportOrchestrator()
    orch._proc = worker
    try:
        if stop == "cancel":
            assert orch._terminate_worker() is True
        else:
            monkeypatch.setattr(orch, "_drain_queue", lambda: None)
            orch._cmd_queue = type("Q", (), {"put": lambda self, item: None})()
            assert orch._shutdown_subprocess(timeout = 0) is True
        try:
            converter.wait(timeout = 10)
        except psutil.TimeoutExpired:
            pass
        assert not converter.is_running() or converter.status() == psutil.STATUS_ZOMBIE
    finally:
        orch._proc = None
        if converter.is_running():
            converter.kill()
        if worker.is_alive():
            worker.kill()
