# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A Studio on torch 2.14.1 shares vLLM 0.35.0 and SGLang 1.0.0; every other Studio keeps the
torch 2.13 / 2.11 releases it had, and a torch no lock matches keeps the torch 2.13 fallback."""

import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from core.inference import engine_install as install
from core.inference import wsl_host

_LINUX = pytest.mark.skipif(sys.platform != "linux", reason = "local engine host is Linux only")


@pytest.fixture(autouse = True)
def nvidia_host(monkeypatch):
    monkeypatch.setattr(install, "gpu_platform", lambda: "cuda")
    monkeypatch.setattr(wsl_host, "active", lambda: False)
    # This host's GPUs and driver must not decide the vLLM 0.35 driver gate.
    monkeypatch.setattr(install, "_driver_rows", lambda gpu_id, wait = True: None)


def _studio_torch(monkeypatch, torch):
    monkeypatch.setattr(install, "_studio_packages", lambda: {"torch": torch} if torch else {})


@pytest.mark.parametrize(
    ("studio_torch", "vllm", "sglang"),
    [
        # torch 2.14: both engines on one torch.
        ("2.14.1+cu130", "0.35.0", "1.0.0"),
        ("2.14.1", "0.35.0", "1.0.0"),
        # Unchanged: torch 2.13 and 2.11 homes keep their releases.
        ("2.13.0+cu130", "0.30.0", "0.5.20"),
        ("2.11.0+cu130", "0.26.0", "0.5.17"),
        # No lock is built on these: the 2.13 fallback, as before torch 2.14 locks existed.
        ("2.14.0+cu130", "0.30.0", "0.5.20"),
        ("2.12.1+cu130", "0.30.0", "0.5.20"),
        ("2.15.0+cu130", "0.30.0", "0.5.20"),
        (None, "0.30.0", "0.5.20"),
    ],
)
@_LINUX
def test_release_per_studio_torch(monkeypatch, studio_torch, vllm, sglang):
    _studio_torch(monkeypatch, studio_torch)
    for engine, version in (("vllm", vllm), ("sglang", sglang)):
        chosen = install.profile(engine)
        assert chosen["version"] == version, engine
        assert install._pins(engine)[engine][0] == version
        assert install._pins(engine)["torch"][0] == chosen["torch"]


@pytest.mark.parametrize("studio_torch", ["2.14.1+cu130", "2.13.0+cu130", None])
def test_wsl_guest_keeps_the_fallback_release(monkeypatch, studio_torch):
    # The Windows Studio's torch never reaches the WSL guest, so it never picks the lock.
    _studio_torch(monkeypatch, studio_torch)
    monkeypatch.setattr(wsl_host, "active", lambda: True)
    assert install.profile("vllm")["lock"] == "vllm-linux-cu130-torch213"
    assert install.profile("sglang")["lock"] == "sglang-linux-cu130-torch213"


def test_both_torch214_locks_share_one_torch_build():
    releases = {
        engine: next(
            r for r in install.PROFILES[engine]["releases"] if r["torch"].startswith("2.14")
        )
        for engine in ("vllm", "sglang")
    }
    assert releases["vllm"]["torch"] == releases["sglang"]["torch"] == "2.14.1"
    for engine, release in releases.items():
        assert not release.get("fallback"), engine
    for engine in ("vllm", "sglang"):
        assert sum(bool(r.get("fallback")) for r in install.PROFILES[engine]["releases"]) == 1


@_LINUX
def test_torch214_vllm_lock_overrides_only_torch(monkeypatch):
    _studio_torch(monkeypatch, "2.14.1+cu130")
    assert install.profile("vllm")["overrides"] == ("torch",)
    assert "overrides" not in install.profile("sglang")
    lock = install.requirements("vllm")
    overrides = lock.with_suffix(".overrides").read_text(encoding = "utf-8")
    assert [line for line in overrides.splitlines() if line and not line.startswith("#")] == [
        "torch==2.14.1"
    ]
    # The lock's own header records the override, so a regeneration keeps it.
    assert f"--overrides {lock.stem}.overrides" in lock.read_text(encoding = "utf-8")[:600]


@_LINUX
@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_studio_on_torch_2141_shares_the_torch214_lock(monkeypatch, engine):
    _studio_torch(monkeypatch, "2.14.1+cu130")
    pins = {name: version for name, (version, _) in install._pins(engine).items()}
    runtime = {"torch", "triton", "nvidia-cublas", "nvidia-nccl-cu13", "nvidia-cudnn-cu13"}
    studio = {name: pins[name] for name in runtime}
    studio["torch"] = "2.14.1+cu130"
    monkeypatch.setattr(install, "_studio_packages", lambda: dict(studio))
    monkeypatch.setattr(install, "_torch_runtime", lambda: runtime)
    monkeypatch.setattr(install, "_studio_site", lambda: [])
    monkeypatch.setattr(install.sys, "version_info", (3, 13, 0))
    monkeypatch.setattr(install.sys.implementation, "name", "cpython")
    plan = install.install_plan(engine)
    assert plan["shared"] is True
    assert plan["provided"]["torch"] == "2.14.1+cu130"
    assert "\ntorch==" not in "\n" + plan["requirements"]


def test_engine_check_accepts_an_overridden_pin_only_when_asked(tmp_path):
    site = tmp_path / "site"
    for name, version, requires in (
        ("vllm", "0.35.0", "torch==2.14.0"),
        ("torch", "2.14.1+cu130", None),
    ):
        info = site / f"{name}-{version}.dist-info"
        info.mkdir(parents = True)
        (info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
            + (f"Requires-Dist: {requires}\n" if requires else "")
        )
    lock = tmp_path / "lock.txt"
    env = {**os.environ, "PYTHONPATH": str(site)}

    def check(pins, *extra):
        lock.write_text(pins)
        return subprocess.run(
            [sys.executable, "-c", install._CHECK, str(lock), "", "cu130", "{}", *extra],
            capture_output = True,
            text = True,
            env = env,
        )

    pins = "vllm==0.35.0\ntorch==2.14.1\n"
    assert "vllm requires torch==2.14.0, found 2.14.1+cu130" in check(pins).stderr
    assert check(pins, "").returncode == 1
    assert check(pins, "torch").returncode == 0, check(pins, "torch").stderr
    # An override never excuses the overridden package's own pin.
    assert "torch==2.14.2 is required" in check("vllm==0.35.0\ntorch==2.14.2\n", "torch").stderr


@_LINUX
def test_install_passes_the_release_overrides_to_the_check(monkeypatch, tmp_path):
    monkeypatch.setattr(install, "engine_root", lambda: tmp_path)
    monkeypatch.setattr(install, "support_reason", lambda engine = "vllm", **_: None)
    monkeypatch.setattr(install, "_jobs", {})
    monkeypatch.setattr(install, "_cancels", {})
    monkeypatch.setattr(install, "flashinfer_kernel_wheel", lambda *a, **k: None)
    monkeypatch.setattr(install.shutil, "which", lambda _: "/uv")
    monkeypatch.setattr(install, "_uv_executable", lambda: "/uv")
    calls = []

    def run(engine, argv, cancel):
        calls.append(argv)
        if argv[1] == "venv":
            destination = Path(argv[-1])
            (destination / "bin").mkdir(parents = True)
            (destination / "bin" / "python").touch()
            (destination / "lib" / "python3.13" / "site-packages").mkdir(parents = True)

    monkeypatch.setattr(install, "_run", run)
    for torch, engine, expected in (
        ("2.14.1+cu130", "vllm", "torch"),
        ("2.14.1+cu130", "sglang", ""),
        ("2.13.0+cu130", "vllm", ""),
    ):
        calls.clear()
        _studio_torch(monkeypatch, torch)
        install._install(engine, threading.Event())
        assert install.status(engine)["job"]["state"] == "success", install.status(engine)
        check = next(a for a in calls if install._CHECK in a)
        assert check[check.index(install._CHECK) + 1] == str(install.requirements(engine))
        assert check[-1] == expected, (torch, engine)


@_LINUX
@pytest.mark.parametrize(
    ("rows", "vllm"),
    [
        # Colab RTX PRO 6000 (sm_120) on driver 580: vLLM 0.35.0 fails to JIT its FlashAttention PTX.
        ([["580.82.07", "12.0"]], "0.30.0"),
        ([["590.44.01", "10.0"]], "0.30.0"),
        ([["580.82.07", "9.0"]], "0.30.0"),
        # One such GPU in a mixed host is enough.
        ([["580.82.07", "8.9"], ["580.82.07", "12.1"]], "0.30.0"),
        # Ampere / Ada run the sm_80 SASS; an R595 driver JITs the CUDA 13.2 PTX.
        ([["580.82.07", "8.9"]], "0.35.0"),
        ([["580.82.07", "7.5"]], "0.35.0"),
        ([["595.45.04", "12.0"]], "0.35.0"),
        ([["616.10", "12.0"]], "0.35.0"),
        # Unknown driver (probe pending or nvidia-smi missing): the lock matches; installs probe first.
        (install._PENDING, "0.35.0"),
        (None, "0.35.0"),
    ],
)
def test_vllm_035_needs_a_cuda_132_driver_from_hopper_on(monkeypatch, rows, vllm):
    _studio_torch(monkeypatch, "2.14.1+cu130")
    monkeypatch.setattr(install, "_driver_rows", lambda gpu_id, wait = True: rows)
    assert install.profile("vllm")["version"] == vllm
    # SGLang 1.0.0 (Triton attention) has no such gate.
    assert install.profile("sglang")["version"] == "1.0.0"


def test_platforms_without_x86_64_engine_wheels_never_reach_the_torch214_locks(monkeypatch):
    # Linux aarch64 (DGX Spark) and Windows ARM64 Studios on torch 2.14.1 get no managed vLLM / SGLang;
    # Windows x64 runs them in WSL on the fallback release (covered above).
    _studio_torch(monkeypatch, "2.14.1+cu130")
    for release in ("vllm-linux-cu130-torch214", "sglang-linux-cu130-torch214"):
        header = (install._REQUIREMENTS / f"{release}.txt").read_text(encoding = "utf-8")[:600]
        assert "--python-platform x86_64-manylinux" in header
    monkeypatch.setattr(install.platform, "system", lambda: "Linux")
    monkeypatch.setattr(install.platform, "machine", lambda: "aarch64")
    assert "x86_64" in install.support_reason("vllm", wait = False)
    monkeypatch.setattr(wsl_host, "active", lambda: True)
    monkeypatch.setattr(wsl_host, "native_machine", lambda: "ARM64")
    assert "x64" in wsl_host.support_reason()
