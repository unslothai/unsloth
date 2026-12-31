# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""#28094: expert lookups on the GPU lock every mapped expert, and Windows lends a GPU only half the RAM."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _TESTS_DIR.parent
for _p in (str(_BACKEND_DIR), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402
import core.inference.llama_cpp as lc  # noqa: E402
import test_llama_cpp_placement as placement  # noqa: E402
from test_llama_cpp_placement import (  # noqa: F401, E402 -- fixtures by name
    _discrete_linux_host,
    _moe_cache_host,
)

DEVICE = "LLAMA_MOE_CACHE_DEVICE"
GIB = 1024**3
_TYPED = ["--load-mode", "mmap", "--moe-cache-mib", "auto"]
_4090 = {
    "cuda_card": ("NVIDIA GeForce RTX 4090", "8.9"),
    "total_mib": 24564,
    "free_mib": 23000,
    "ram_mib": 65400,
    "avail_mib": 60000,
    "commit_mib": (118500, 125400),
}
_4060 = {
    "cuda_card": ("NVIDIA GeForce RTX 4060", "8.9"),
    "total_mib": 8188,
    "free_mib": 7700,
    "ram_mib": 32500,
    "commit_mib": (62500, 72500),
}
PROFILES = {
    "nemo": _4090,
    "nemo_typed": {**_4090, "extra_args": _TYPED},
    "nemo_fixed": {**_4090, "extra_args": [*_TYPED[:-1], "8000"]},
    "nemo_ram128": {
        **_4090,
        "ram_mib": 130000,
        "avail_mib": 118000,
        "commit_mib": (150000, 170000),
        "extra_args": _TYPED,
    },
    "nemo_kept": {**_4090, "keep_resident": True},
    "qwen_fits": {**_4060, "avail_mib": 24000},
    "qwen_over": {**_4060, "avail_mib": 28000},
}
CELLS = {
    "nemo": "nemochonk_95b_a7b_q4kxl|v24|g4|r64",
    "nemo_typed": "nemochonk_95b_a7b_q4kxl|v24|g4|r64",
    "nemo_fixed": "nemochonk_95b_a7b_q4kxl|v24|g4|r64",
    "nemo_ram128": "nemochonk_95b_a7b_q4kxl|v24|g4|r128",
    "nemo_kept": "nemochonk_95b_a7b_q4kxl|v24|g4|r64",
    "qwen_fits": "qwen4_35b_a3b_iq3xxs|v8|g4|r32",
    "qwen_over": "qwen4_35b_a3b_q4kxl|v8|g4|r32",
}


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
@pytest.mark.parametrize("group", ["cuda-win", "cuda-linux"])
def test_lookups_leave_the_gpu_only_past_what_windows_lends_it(tmp_path, group):
    cells = {name: f"{group}|{cell}|{name}" for name, cell in CELLS.items()}
    own, user = H.plan_variants(
        tmp_path,
        [(list(cells.values()), {}), (list(cells.values()), {DEVICE: "1"})],
        profiles = PROFILES,
    )
    for name, cell in cells.items():
        row, summ, argv = own[cell]
        if group == "cuda-win":
            assert H.flag(argv, "--moe-cache-mib"), (name, summ)
            assert H.flag(argv, "--load-mode") != "none", (name, summ)
            over = name in ("nemo", "nemo_typed", "nemo_kept")
            assert row["env_added"].get(DEVICE) == ("0" if over else None), (name, summ)
        elif name in ("nemo_typed", "nemo_fixed", "nemo_ram128"):
            assert DEVICE not in row["env_added"], (name, summ)
        assert user[cell][0]["env_added"].get(DEVICE) != "0", name
    if group == "cuda-win":
        # Typed, the experts stay locked for the GPU, so the prompt cache must stay small. --mlock locks them as well.
        cram = {
            (who, name): int(H.flag(plans[cells[name]][2], "--cache-ram"))
            for who, plans in (("own", own), ("user", user))
            for name in ("nemo", "nemo_kept")
        }
        small = cram["user", "nemo"]
        assert cram["own", "nemo"] > small + 4096, cram
        assert cram["own", "nemo_kept"] == cram["user", "nemo_kept"] <= small, cram
        assert H.flag(own[cells["nemo_kept"]][2], "--load-mode") == "mmap+mlock"


@pytest.mark.parametrize(
    ("platform", "experts", "ram", "over"),
    [
        ("win32", 44.62, 63.9, True),
        ("win32", 33.38, 63.9, True),
        ("win32", 33.38, 47.8, True),
        ("win32", 71.73, 95.6, True),
        # No crash is known for these 32 GB PCs: they get the second start.
        ("win32", 20.44, 31.8, False),
        ("win32", 13.8, 31.8, False),
        ("win32", 44.62, 95.6, False),
        ("win32", 44.62, None, False),
        ("linux", 44.62, 63.9, False),
    ],
)
def test_the_limit_is_half_the_ram_and_a_third_more_below_64_gb(
    monkeypatch, platform, experts, ram, over
):
    monkeypatch.setattr(lc.sys, "platform", platform)
    ram_mib = None if ram is None else int(ram * 1024)
    assert lc._cuda_lookups_overfill_windows(int(experts * GIB), ram_mib) is over


_ON = (
    "init_device_lookup: CUDA0: MoE cache lookups of small batches run on the device for 28 layers "
    "(LLAMA_MOE_CACHE_DEVICE=0 to disable)"
)
_OOM = ["E CUDA error: out of memory", "E   cudaFreeHost(buffer->context)"]
_IMAGE = [
    "E CUDA error: shared object initialization failed",
    "E   cudaFuncGetAttributes(&attr, kernel)",
]


@pytest.mark.parametrize(
    ("lines", "crashed"),
    [
        ([_ON, *_OOM], True),
        ([_ON, *_IMAGE], True),
        ([_ON, "error: unknown model architecture: 'foo'"], False),
        (_OOM, False),
        ([*_OOM, _ON], False),
        ([], False),
    ],
)
def test_only_a_cuda_error_after_the_lookups_started_counts(lines, crashed):
    assert lc._cuda_lookups_crashed(lines) is crashed


@pytest.fixture
def _loads(tmp_path, _moe_cache_host, monkeypatch):
    """load(lines) -> the launches of one load; a launch with the lookups on the GPU ends with these lines."""
    from utils.hardware import nvidia

    monkeypatch.delenv(DEVICE, raising = False)
    monkeypatch.setattr(lc, "_cuda_pins_mapped_experts", lambda: True)
    monkeypatch.setattr(lc, "studio_root", lambda: tmp_path / "home")
    monkeypatch.setattr(
        lc.LlamaCppBackend, "_total_system_memory_mib", staticmethod(lambda: 256 * 1024)
    )
    monkeypatch.setattr(lc.LlamaCppBackend, "_cgroup_memory_limit_mib", staticmethod(lambda: None))
    monkeypatch.setattr(nvidia, "driver_versions", lambda: ("610.74", "13.3"))
    monkeypatch.setattr(lc.LlamaCppBackend, "_binary_revision", staticmethod(lambda _b: ("b1",)))
    monkeypatch.setattr(
        lc.LlamaCppBackend, "_installed_ggml_backends", staticmethod(lambda *a: frozenset({"cuda"}))
    )

    def load(
        lines,
        cured = True,
        then = None,
    ):
        spawned = []

        def fake_popen(cmd, **kwargs):
            if not cmd or str(cmd[0]) != "/fake/llama-server":
                return placement._REAL_POPEN(cmd, **kwargs)
            env = dict(kwargs.get("env") or {})
            crashed = env.get(DEVICE) != "0" or not cured
            crashed = crashed and placement._has_moe_cache(cmd)
            if then is not None:
                crashed = len(spawned) < 2
            spawned.append((list(cmd), env.get(DEVICE), crashed))
            return type(
                "Process",
                (),
                {
                    "pid": 100 + len(spawned),
                    "stdout": iter(()),
                    "returncode": 3221226505 if crashed else None,
                    "poll": lambda self: self.returncode,
                    "terminate": lambda self: None,
                    "wait": lambda self, timeout = None: self.returncode or 0,
                    "kill": lambda self: None,
                },
            )()

        folder = tmp_path / "model"
        folder.mkdir(exist_ok = True)
        backend, gguf = placement._moe_backend(folder, size_gib = 20, memory = placement._IN_BAND_CARD)
        os.utime(gguf, (1_700_000_000, 1_700_000_000))  # written anew above, but the same file
        backend._can_estimate_kv = lambda: True
        backend._estimate_kv_cache_bytes = lambda *a, **k: GIB // 4
        backend._available_system_memory_mib = lambda: 256 * 1024
        backend._gguf_tensor_scan = lambda _path: ("qwen3moe", {}, 15 * GIB)
        caps = dict(lc.LlamaCppBackend.probe_server_capabilities.__func__(lc.LlamaCppBackend, None))
        caps.update(placement._CACHE_CAPS_ON)
        backend.probe_server_capabilities = lambda _binary = None: caps

        def health(timeout, **_kw):
            printed = lines if then is None or len(spawned) == 1 else then
            backend._stdout_lines = list(printed) if spawned[-1][2] else []
            return not spawned[-1][2]

        backend._wait_for_health = health
        with patch.object(subprocess, "Popen", side_effect = fake_popen):
            try:
                backend.load_model(lc.GgufLoadIntent(gguf_path = str(gguf), model_identifier = "test"))
            except Exception:  # the stand-in server answers nothing after its health check
                pass
        return spawned

    return load


@pytest.mark.parametrize("lines", [_OOM, _IMAGE], ids = ["out_of_memory", "kernel_image"])
def test_a_crash_first_moves_the_lookups_and_is_remembered(tmp_path, _loads, monkeypatch, lines):
    lines = [_ON, *lines]
    (first, device, _), (second, moved, _) = _loads(lines)[:2]
    assert (device, moved) == (None, "0")
    assert first == second and placement._has_moe_cache(first)

    # This load was pinned: a memory-mapped one of the same model still tries the GPU lookups.
    kept = json.loads((tmp_path / "home" / lc._WINDOWS_AMD_LIMITS_FILE).read_text())
    assert [key.rsplit("|", 1)[1] for key in kept] == ["pinned"]

    [again] = _loads(lines)
    assert again[1:] == ("0", False) and placement._has_moe_cache(again[0])

    # A new llama.cpp gets the GPU lookups again.
    monkeypatch.setattr(lc.LlamaCppBackend, "_binary_revision", staticmethod(lambda _b: ("b2",)))
    assert [device for _cmd, device, _ in _loads(lines)[:2]] == [None, "0"]


def test_only_a_cured_crash_is_remembered(_loads):
    lines = [_ON, *_OOM]
    launches = _loads(lines, cured = False)
    assert [device for _cmd, device, _ in launches[:3]] == [None, "0", "0"]
    assert [placement._has_moe_cache(cmd) for cmd, *_ in launches[:3]] == [True, True, False]
    assert _loads(lines)[0][1] is None


def test_a_start_that_needed_another_retry_is_not_remembered(tmp_path, _loads):
    launches = _loads([_ON, *_OOM], then = ["E graph_reserve: failed to allocate compute buffers"])
    assert [launch[1:] for launch in launches] == [(None, True), ("0", True), ("0", False)]
    assert placement._has_moe_cache(launches[2][0])
    assert not (tmp_path / "home" / lc._WINDOWS_AMD_LIMITS_FILE).exists()


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"\xff\xfe\x00broken",
        b'{"expert lookups|',
        b"[]",
        b"null",
        b"[" * 200_000,
        "old values",
        "a folder",
    ],
    ids = ["empty", "binary", "cut", "list", "null", "nested", "old_values", "folder"],
)
def test_a_broken_or_old_file_never_stops_a_load(tmp_path, _loads, content):
    lines = [_ON, *_OOM]
    path = tmp_path / "home" / lc._WINDOWS_AMD_LIMITS_FILE
    if content == "old values":
        _loads(lines)
        kept = json.loads(path.read_text())
        for value in (None, 7, "x", [], [None], {"a": 1}):
            path.write_text(json.dumps(dict.fromkeys(kept, value) | {"another model": [1]}))
            assert [device for _cmd, device, _ in _loads(lines)] == [None, "0"]
            assert json.loads(path.read_text()) == kept | {"another model": [1]}
        return
    path.parent.mkdir()
    if content == "a folder":
        path.mkdir()
    else:
        path.write_bytes(content)
    launches = _loads(lines)
    assert [(device, crashed) for _cmd, device, crashed in launches] == [(None, True), ("0", False)]
    if content != "a folder":
        assert [launch[1] for launch in _loads(lines)] == ["0"]


def test_elsewhere_a_crash_drops_the_cache_as_before(_loads, monkeypatch):
    monkeypatch.setattr(lc, "_cuda_pins_mapped_experts", lambda: False)
    first, second = _loads([_ON, *_OOM])[:2]
    assert (first[1], second[1]) == (None, None)
    assert placement._has_moe_cache(first[0]) and not placement._has_moe_cache(second[0])
