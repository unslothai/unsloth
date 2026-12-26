# SPDX-License-Identifier: AGPL-3.0-only

import os
from types import SimpleNamespace

import pytest

from core.inference import resident_usage as usage


def test_nvidia_reports_only_the_models_processes():
    output = """# gpu pid type sm mem enc dec jpg ofa fb command
# Idx # C/G % % % % % % MB name
0 42 C 64 21 - - - - 6000 llama-server
1 42 C 0 0 - - - - 3000 llama-server
0 54 C 12 19 - - - - 2000 other
0 43 C - - - - - - 128 helper
"""
    vram, compute = usage._sum_by_gpu(usage._pmon_rows(output), {42, 43})
    assert dict(vram) == {0: 6128 * usage._MIB, 1: 3000 * usage._MIB}
    assert compute == {0: 64, 1: 0}


def test_cpu_percent_uses_logical_capacity_and_process_identity(monkeypatch):
    monkeypatch.setattr(usage, "_cpu_samples", {})
    assert usage._cpu_percent("load", {(7, 1.0): (10, 1)}, 100, 8) is None
    assert usage._cpu_percent("load", {(7, 1.0): (20, 1)}, 105, 8) == 25
    assert usage._cpu_percent("load", {(7, 3.0): (200, 1)}, 110, 8) is None
    assert usage._cpu_percent("new-load", {(7, 3.0): (300, 1)}, 115, 8) is None


def test_disk_counts_selected_shards_and_deduplicates_links(tmp_path, monkeypatch):
    first = tmp_path / "model-00001-of-00002.gguf"
    first.write_bytes(b"x" * 100)
    (tmp_path / "model-00002-of-00002.gguf").write_bytes(b"x" * 50)
    (tmp_path / "model-other.gguf").write_bytes(b"x" * 900)
    alias = tmp_path / "alias.gguf"
    os.link(first, alias)
    monkeypatch.setattr(usage.shutil, "disk_usage", lambda path: SimpleNamespace(total = 1000))
    assert usage._disk_footprint((str(first), str(alias)), 1) == {"bytes": 150, "percent": 15}
    assert usage._disk_footprint((str(tmp_path / "missing.gguf"),), 1) == {
        "bytes": None,
        "percent": None,
    }


@pytest.mark.parametrize("unified", [False, True])
def test_resident_usage_reports_separate_denominators(monkeypatch, unified):
    mib = usage._MIB
    sampler = usage.ResidentUsage.__new__(usage.ResidentUsage)
    sampler.ram = 64 * 1024 * mib
    sampler.cores = 16
    sampler.unified = unified
    sampler.gpu = {
        "index_kind": "physical",
        "devices": [
            {"index": 4, "vram_total_gb": 16},
            {"index": 5, "vram_total_gb": 24},
        ],
    }
    sampler.pmon = [] if unified else [(4, 10, 48, 8192), (5, 12, 15, 4096)]
    monkeypatch.setattr(usage, "_process_samples", lambda pid: {(pid, 1.0): (1, 4096 * mib)})
    monkeypatch.setattr(usage, "_cpu_samples", {})
    llama = SimpleNamespace(_process = SimpleNamespace(pid = 10))
    result = sampler.read("id", "repo/model", llama = llama)
    assert result["dram"] == {"bytes": 4096 * mib, "percent": 6.25}
    assert result["unified_memory"] == unified
    assert result["cpu_percent"] is None
    assert result["disk"]["percent"] is None
    if unified:
        assert result["vram"]["percent"] is None
        assert result["gpu_compute"] == []
    else:
        assert result["vram"] == {"bytes": 8192 * mib, "percent": 50}
        assert result["gpu_compute"] == [{"gpu": 4, "percent": 48}]
