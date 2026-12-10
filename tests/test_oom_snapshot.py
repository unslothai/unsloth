# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""UNSLOTH_OOM_SNAPSHOT: off by default (nothing recorded or attached), on it records the CUDA allocator
history and the first out of memory error writes a snapshot the memory visualiser opens."""

import importlib.util
import os
import pickle
import subprocess
import sys
from pathlib import Path

import pytest
from real_accelerator import has_real_cuda

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location(
        "_unsloth_oom_snapshot", ROOT / "unsloth" / "oom_snapshot.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_env_parsing():
    m = _load()
    assert m.oom_snapshot_dir({}) is None
    for off in ("", "0", "false", "off", "no"):
        assert m.oom_snapshot_dir({"UNSLOTH_OOM_SNAPSHOT": off}) is None
    for on in ("1", "true", "ON"):
        assert m.oom_snapshot_dir({"UNSLOTH_OOM_SNAPSHOT": on}) == "unsloth_oom_snapshots"
    assert m.oom_snapshot_dir({"UNSLOTH_OOM_SNAPSHOT": "/tmp/x"}) == "/tmp/x"


def test_enable_records_and_observer_dumps_once(monkeypatch, tmp_path):
    m = _load()
    calls = {"record": [], "attach": [], "dump": []}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda.memory, "_record_memory_history", lambda **kw: calls["record"].append(kw)
    )
    monkeypatch.setattr(
        torch._C, "_cuda_attach_out_of_memory_observer", calls["attach"].append, raising = False
    )

    def dump(path):
        calls["dump"].append(path)
        Path(path).write_bytes(b"x")

    monkeypatch.setattr(torch.cuda.memory, "_dump_snapshot", dump)
    monkeypatch.delenv("UNSLOTH_OOM_SNAPSHOT_MAX_DUMPS", raising = False)
    assert m.enable_oom_snapshot(str(tmp_path / "snaps"), max_entries = 123)
    assert calls["record"] == [{"enabled": "all", "max_entries": 123}]
    assert calls["attach"] == [m._on_oom]
    assert m.enable_oom_snapshot(str(tmp_path / "snaps"))  # idempotent
    assert len(calls["record"]) == 1 and len(calls["attach"]) == 1
    m._on_oom(0, 1 << 40, 0, 0)
    m._on_oom(0, 1 << 40, 0, 0)  # a retried OOM does not write a second file
    assert len(calls["dump"]) == 1 and m.OOM_SNAPSHOT_STATE["dumps"] == calls["dump"]
    assert os.path.basename(calls["dump"][0]).startswith(f"oom_rank0_pid{os.getpid()}_dev0_")
    m.OOM_SNAPSHOT_STATE["max_dumps"] = 3
    m._on_oom(0, 1 << 40, 0, 0)
    m._on_oom(0, 1 << 40, 0, 0)
    assert len(set(calls["dump"])) == 3  # same-second retries do not overwrite each other


def test_import_hook_is_env_gated():
    src = (ROOT / "unsloth" / "__init__.py").read_text(encoding = "utf-8")
    hook = src[src.index("UNSLOTH_OOM_SNAPSHOT=1 / <dir>") :]
    hook = hook[: hook.index("\n\n")]
    assert 'environ.get("UNSLOTH_OOM_SNAPSHOT")' in hook and "from .oom_snapshot import" in hook


_GPU_CHILD = r"""
import os, sys, torch
sys.path.insert(0, sys.argv[1])
import importlib.util
spec = importlib.util.spec_from_file_location("oom", os.path.join(sys.argv[1], "unsloth", "oom_snapshot.py"))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
if sys.argv[3] == "1":
    assert m.enable_oom_snapshot(sys.argv[2])
keep = torch.empty(64 << 20, dtype = torch.uint8, device = "cuda")
try:
    torch.empty(1 << 50, dtype = torch.uint8, device = "cuda")
except torch.OutOfMemoryError:
    print("OOM_CAUGHT")
print("DUMPS", len(m.OOM_SNAPSHOT_STATE["dumps"]))
"""


@pytest.mark.gpu
@pytest.mark.skipif(
    not has_real_cuda(), reason = "needs a CUDA GPU to raise a real out of memory error"
)
@pytest.mark.parametrize("on", ["1", "0"])
def test_forced_oom_writes_a_loadable_snapshot(tmp_path, on):
    out = tmp_path / "snaps"
    proc = subprocess.run(
        [sys.executable, "-c", _GPU_CHILD, str(ROOT), str(out), on],
        capture_output = True,
        text = True,
        timeout = 300,
    )
    assert proc.returncode == 0 and "OOM_CAUGHT" in proc.stdout, proc.stderr[-3000:]
    files = sorted(out.glob("oom_rank*_pid*_dev*.pickle")) if out.exists() else []
    if on == "0":
        assert files == [] and "DUMPS 0" in proc.stdout
        return
    assert len(files) == 1 and "DUMPS 1" in proc.stdout, (files, proc.stdout, proc.stderr[-2000:])
    with open(files[0], "rb") as f:
        snapshot = pickle.load(f)
    assert snapshot["segments"] and any(trace for trace in snapshot["device_traces"])
    sizes = [
        block["size"]
        for seg in snapshot["segments"]
        for block in seg["blocks"]
        if block["state"] == "active_allocated"
    ]
    assert max(sizes) >= 64 << 20  # the live 64 MB tensor is in the snapshot
    assert any(e["action"] == "oom" for trace in snapshot["device_traces"] for e in trace)
