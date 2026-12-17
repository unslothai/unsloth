# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Restyle reports a Cosmos3 sd-server that cannot run it here (CPU-only, or does not start) as missing."""

import threading

import pytest

from core.inference import sd_cpp_backend
from core.inference import video_restyle as vr
from core.inference import video_restyle_setup as rs

_CUDA_LISTING = "CUDA0\tNVIDIA L4\nCPU\tAMD EPYC\n"
_CPU_LISTING = "CPU\tAMD EPYC\n"


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setenv(rs.DIR_ENV, str(tmp_path / "restyle"))
    monkeypatch.setattr(vr, "_ENGINE_PROBE_CACHE", {}, raising = False)
    binary = tmp_path / "bin" / "sd-server"
    binary.parent.mkdir()
    binary.write_bytes(b"\x7fELF" + vr._COSMOS3_MARKER)
    monkeypatch.setattr("core.inference.sd_cpp_engine.find_sd_server_binary", lambda: str(binary))
    monkeypatch.setattr(
        rs, "hardware_plan", lambda: {"weights": "bf16", "vram_gib": 80.0, "refusal": None}
    )
    return binary


def _probe(monkeypatch, *, runs: bool, listing: str, calls: list):
    def identifies(binary):
        calls.append(("--help",))
        return runs

    def probe(binary, *args):
        calls.append(args)
        return listing if runs else None

    def runnable(binary):
        calls.append(("runnable",))
        return runs

    monkeypatch.setattr("core.inference.sd_cpp_engine.sd_cpp_binary_identifies", identifies)
    monkeypatch.setattr(sd_cpp_backend, "_server_binary_runnable", runnable)
    monkeypatch.setattr(sd_cpp_backend, "_sd_cpp_probe_output", probe)


@pytest.mark.parametrize(
    "runs, listing, expect",
    [
        (True, _CUDA_LISTING, None),
        (True, _CPU_LISTING, "CPU-only build"),
        (False, "", "does not start"),
        (True, "no tabs here", None),
    ],
)
def test_engine_problem(server, monkeypatch, runs, listing, expect):
    _probe(monkeypatch, runs = runs, listing = listing, calls = [])
    problem = vr.engine_problem(str(server))
    if expect is None:
        assert problem is None
    else:
        assert expect in problem and str(server) in problem


def test_cpu_only_server_is_not_available_and_setup_is_offered(server, monkeypatch):
    _probe(monkeypatch, runs = True, listing = _CPU_LISTING, calls = [])
    monkeypatch.setattr(vr, "model_files", lambda env = None: None)
    out = vr.availability()
    assert out["available"] is False and out["missing"] == ["engine"]
    assert "CPU-only build" in out["reason"] and out["can_setup"] is True


def test_probe_is_cached_until_the_binary_changes(server, monkeypatch):
    calls: list = []
    _probe(monkeypatch, runs = True, listing = _CUDA_LISTING, calls = calls)
    vr.engine_problem(str(server))
    vr.engine_problem(str(server))
    assert len(calls) == 3
    server.write_bytes(server.read_bytes() + b"rebuilt")
    vr.engine_problem(str(server))
    assert len(calls) == 6


def test_setup_refuses_an_engine_that_cannot_run_restyle(server, monkeypatch):
    _probe(monkeypatch, runs = True, listing = _CPU_LISTING, calls = [])
    monkeypatch.setattr(
        "core.inference.sd_cpp_backend.ensure_sd_server_binary", lambda **k: str(server)
    )
    monkeypatch.setattr(rs, "install_accelerator", lambda: "cuda")
    with pytest.raises(rs.SetupError, match = "CPU-only build"):
        rs._ensure_engine(threading.Event())


def test_old_build_that_exits_1_on_help_still_counts_as_starting(server, monkeypatch):
    import subprocess

    from core.inference import sd_cpp_engine

    monkeypatch.setattr(sd_cpp_engine, "_IDENTITY_MEMO", {})
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(
            a[0], 1, "usage: sd-server [options]\nstable-diffusion.cpp", ""
        ),
    )
    monkeypatch.setattr(sd_cpp_backend, "_sd_cpp_probe_output", lambda binary, *args: _CUDA_LISTING)
    assert vr.engine_problem(str(server)) is None


def test_loader_failure_under_studios_install_dir_does_not_start(server, monkeypatch, tmp_path):
    import subprocess

    from core.inference import sd_cpp_engine

    binary = tmp_path / "stable-diffusion.cpp" / "sd-master-bin-cuda13" / "sd-server"
    binary.parent.mkdir(parents = True)
    binary.write_bytes(server.read_bytes())
    loader_error = (
        f"{binary}: error while loading shared libraries: libcudart.so.13: "
        "cannot open shared object file: No such file or directory\n"
    )
    monkeypatch.setattr(sd_cpp_engine, "_IDENTITY_MEMO", {})
    monkeypatch.setattr(sd_cpp_backend, "_native_start_failure", None)
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a[0], 127, "", loader_error)
    )
    assert "does not start" in vr.engine_problem(str(binary))


@pytest.mark.parametrize("runs, listing", [(False, ""), (True, "no tabs here")])
def test_indeterminate_probe_is_asked_again(server, monkeypatch, runs, listing):
    calls: list = []
    _probe(monkeypatch, runs = runs, listing = listing, calls = calls)
    vr.engine_problem(str(server))
    first = len(calls)
    vr.engine_problem(str(server))
    assert len(calls) == 2 * first


def test_changing_gpu_visibility_asks_again(server, monkeypatch):
    calls: list = []
    _probe(monkeypatch, runs = True, listing = _CPU_LISTING, calls = calls)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert "CPU-only build" in vr.engine_problem(str(server))
    _probe(monkeypatch, runs = True, listing = _CUDA_LISTING, calls = calls)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert vr.engine_problem(str(server)) is None
