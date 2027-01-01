# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The optional int8 GEMM wheel step must not import torch where no wheel is published."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

STUDIO_DIR = Path(__file__).resolve().parents[2] / "studio"
sys.path.insert(0, str(STUDIO_DIR))
sys.path.insert(0, str(STUDIO_DIR / "backend"))

import install_python_stack as ips
import pytest

_HOSTS = {
    "linux_x86_64": ("linux", "x86_64"),
    "linux_aarch64": ("linux", "aarch64"),
    "win_amd64": ("win32", "AMD64"),
    "win_arm64": ("win32", "ARM64"),
}


def _run(host, probe_env = None):
    sys_platform, machine = _HOSTS[host]
    probe = mock.Mock(return_value = probe_env)
    install = mock.Mock(return_value = "installed")
    with (
        mock.patch.object(sys, "platform", sys_platform),
        mock.patch("platform.machine", return_value = machine),
        mock.patch.object(ips, "IS_WINDOWS", sys_platform == "win32"),
        mock.patch.object(ips, "IS_MACOS", False),
        mock.patch.object(ips, "NO_TORCH", False),
        mock.patch.object(ips, "_int8_gemm_install_disabled", return_value = False),
        mock.patch.object(ips, "_installed_distribution_version", return_value = None),
        mock.patch.object(ips, "probe_torch_wheel_env", probe),
        mock.patch.object(ips, "url_exists", return_value = True),
        mock.patch.object(ips, "install_prebuilt", install),
        mock.patch.object(ips, "_count_install_action"),
    ):
        ips._ensure_int8_gemm()
    return probe, install


@pytest.mark.parametrize("host", ["linux_aarch64", "win_arm64"])
def test_no_torch_probe_where_no_wheel_is_published(host):
    probe, install = _run(host)
    probe.assert_not_called()
    install.assert_not_called()


def test_windows_probe_is_bounded():
    probe, _ = _run("win_amd64")
    assert probe.call_args.kwargs["timeout"] == ips._FLASH_ATTN_IMPORT_PROBE_TIMEOUT


def test_linux_probe_keeps_no_timeout():
    probe, _ = _run("linux_x86_64")
    assert probe.call_args.kwargs.get("timeout") is None


@pytest.mark.parametrize(
    "host, leaf",
    [("linux_x86_64", "manylinux_2_28_x86_64"), ("win_amd64", "win_amd64")],
)
def test_nvidia_x86_64_still_installs_the_same_wheel(host, leaf):
    env = {"cuda_major": "12", "hip_version": "", "platform_tag": host}
    probe, install = _run(host, env)
    probe.assert_called_once()
    url = install.call_args.args[0]
    assert url.endswith(f"unsloth_studio_i8gemm-{ips.I8GEMM_VERSION}-py3-none-{leaf}.whl")


def test_rocm_torch_on_x86_64_installs_nothing():
    env = {"cuda_major": "", "hip_version": "6.4", "platform_tag": "linux_x86_64"}
    _, install = _run("linux_x86_64", env)
    install.assert_not_called()


class _Install:
    """The step on a Linux NVIDIA PC; the network answers `looks`, then `downloads`."""

    def __init__(self, monkeypatch, tmp_path):
        self.version, self.looks, self.downloads = None, [], []
        self.looked, self.tried, self.waits = 0, 0, []
        self.torch = {"cuda": "13.0", "hip": ""}
        for name, value in {
            "IS_WINDOWS": False,
            "IS_MACOS": False,
            "NO_TORCH": False,
            "VERBOSE": False,
            "_int8_gemm_install_disabled": lambda: False,
            "int8_gemm_platform_supported": lambda: True,
            "wheel_platform_tag": lambda: "linux_x86_64",
            "probe_torch_wheel_env": lambda **_: {
                "cuda_major": "13",
                "platform_tag": "linux_x86_64",
            },
            "_torch_version_py_value": self.torch.get,
            "_bootstrap_uv": lambda: False,
            "_installed_distribution_version": lambda _name: self.version,
            "url_exists": self._look,
            "install_wheel": self._download,
        }.items():
            monkeypatch.setattr(ips, name, value)
        monkeypatch.setattr(ips.time, "sleep", self.waits.append)
        monkeypatch.setattr(ips.install_manifest, "venv_root", lambda: tmp_path)
        for name in ("UV_OFFLINE", "UV_HTTP_RETRIES", "PIP_RETRIES"):
            monkeypatch.delenv(name, raising = False)
        # Messages wrap at the width of the terminal, which would split the words looked for.
        monkeypatch.setenv("COLUMNS", "1000")
        assert ips.install_manifest.write_manifest(
            req_root = ips.REQ_ROOT, steps_total = 1, package_name = "pytest", no_torch = False
        )

    def _look(self, _url):
        self.looked += 1
        return self.looks.pop(0)

    def _download(self, _url, **_kwargs):
        self.tried += 1
        self.retries = [os.environ.get(name) for name in ("UV_HTTP_RETRIES", "PIP_RETRIES")]
        ok = self.downloads.pop(0)
        if ok:
            self.version = ips.I8GEMM_VERSION
        return [("uv", subprocess.CompletedProcess(["uv"], 0 if ok else 1, "dns error"))]


@pytest.fixture
def pc(monkeypatch, tmp_path):
    return _Install(monkeypatch, tmp_path)


@pytest.mark.parametrize("looks", [[None, True], [None, None]])
def test_one_network_fault_does_not_leave_the_wheel_out(pc, capsys, looks):
    pc.looks, pc.downloads = looks, [True]
    ips._ensure_int8_gemm()
    assert pc.version == ips.I8GEMM_VERSION
    assert "Continuing without" not in capsys.readouterr().out


def test_a_wheel_left_out_is_said_once_with_the_repair(pc, capsys):
    pc.looks, pc.downloads = [None, None], [False]
    ips._ensure_int8_gemm()
    out = " ".join(capsys.readouterr().out.split())
    assert (pc.tried, out.count("warning")) == (1, 1)
    assert "slower" in out and "`unsloth studio update` tries again" in out


@pytest.mark.parametrize("looks", [[False], [None, False]])
def test_a_wheel_that_is_not_published_stays_quiet(pc, capsys, looks):
    pc.looks = looks
    ips._ensure_int8_gemm()
    assert (pc.tried, capsys.readouterr().out) == (0, "")


def test_a_failed_check_of_a_reachable_wheel_is_shown_and_not_repeated(pc, capsys):
    pc.looks, pc.downloads = [True], [False]
    ips._ensure_int8_gemm()
    assert (pc.tried, pc.waits) == (1, [])
    assert "dns error" in capsys.readouterr().out


def test_an_update_adds_the_missing_wheel_and_then_asks_nothing(pc, capsys):
    pc.looks, pc.downloads = [None, True], [True]
    ips._add_missing_wheels()
    assert (pc.version, pc.looked, pc.tried, pc.waits) == (None, 1, 0, [])
    assert "Continuing without" in capsys.readouterr().out
    ips._add_missing_wheels()
    ips._add_missing_wheels()
    assert (pc.version, pc.looked, pc.tried) == (ips.I8GEMM_VERSION, 2, 1)


def test_an_update_tries_a_wheel_that_does_not_fit_once(pc, capsys):
    pc.looks, pc.downloads = [True], [False]
    ips._add_missing_wheels()
    ips._add_missing_wheels()
    assert (pc.looked, pc.tried) == (1, 1)
    assert ips._FULL_DEPS_ENV in capsys.readouterr().out.splitlines()[-1]


@pytest.mark.parametrize("torch", [{"cuda": ""}, {"cuda": "", "hip": "6.4"}])
def test_an_update_without_cuda_torch_asks_nothing(pc, capsys, torch):
    pc.torch.update(torch)
    ips._add_missing_wheels()
    assert (pc.looked, capsys.readouterr().out) == (0, "")


@pytest.mark.parametrize("looks, retries", [([True], [None, None]), ([None, None], ["0", "0"])])
def test_a_download_without_an_answer_does_not_retry_for_minutes(pc, looks, retries):
    pc.looks, pc.downloads = looks, [False]
    ips._ensure_int8_gemm()
    assert pc.retries == retries
    assert not {"UV_HTTP_RETRIES", "PIP_RETRIES"} & set(os.environ)


def test_a_new_wheel_version_is_tried_again(pc, monkeypatch):
    pc.looks, pc.downloads = [True, True], [False, True]
    ips._add_missing_wheels()
    monkeypatch.setattr(ips, "I8GEMM_VERSION", "99.0")
    ips._add_missing_wheels()
    assert (pc.tried, pc.version) == (2, "99.0")


@pytest.mark.parametrize("flag", ["--add-missing-wheels", "--add-missing-triton-helper"])
def test_the_flag_of_an_older_setup_script_still_works(flag):
    done = subprocess.run(
        [sys.executable, ips.__file__, flag],
        capture_output = True,
        text = True,
        env = {**os.environ, "UV_OFFLINE": "1"},
    )
    assert (done.returncode, "Unknown argument" in done.stdout) == (0, False), done.stderr
