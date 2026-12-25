# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
import sys
from pathlib import Path
from unittest import mock

import pytest

STUDIO_DIR = Path(__file__).resolve().parents[2] / "studio"
sys.path.insert(0, str(STUDIO_DIR))
sys.path.insert(0, str(STUDIO_DIR / "backend"))

import install_python_stack as ips  # noqa: E402
from unsloth_pwsh_runner import PWSH, run_pwsh  # noqa: E402


def _installs(sys_platform, machine, versions):
    install = mock.Mock(return_value = "installed")
    with (
        mock.patch.object(sys, "platform", sys_platform),
        mock.patch("platform.machine", return_value = machine),
        mock.patch.object(ips, "IS_WINDOWS", sys_platform == "win32"),
        mock.patch.object(ips, "NO_TORCH", False),
        mock.patch.object(ips, "_installed_distribution_version", side_effect = versions.get),
        mock.patch.object(ips, "url_exists", return_value = True),
        mock.patch.object(ips, "install_prebuilt", install),
        mock.patch.object(ips, "_count_install_action"),
    ):
        ips._ensure_triton_helper()
    return [
        (call.args[0].rsplit("/", 1)[-1], call.kwargs["reinstall"])
        for call in install.call_args_list
    ]


@pytest.mark.parametrize("machine, tag", [("AMD64", "win_amd64"), ("ARM64", "win_arm64")])
def test_windows_with_triton_gets_the_wheel_of_its_platform(machine, tag):
    wheel = f"unsloth_triton_helper-{ips.TRITON_HELPER_VERSION}-py3-none-{tag}.whl"
    triton = {"triton-windows": "3.9.0.post30"}
    assert _installs("win32", machine, triton) == [(wheel, False)]
    assert _installs("win32", machine, {**triton, "unsloth-triton-helper": "0.9"}) == [
        (wheel, True)
    ]
    current = {**triton, "unsloth-triton-helper": ips.TRITON_HELPER_VERSION}
    assert _installs("win32", machine, current) == []


def test_nothing_is_installed_without_triton_or_off_windows():
    assert _installs("win32", "AMD64", {}) == []
    assert _installs("linux", "x86_64", {"triton-windows": "3.9.0.post30"}) == []


def test_the_installer_asks_for_the_version_the_build_script_packs():
    build = (STUDIO_DIR / "native_kernels" / "triton_helper" / "build.py").read_text(
        encoding = "utf-8"
    )
    assert f'VERSION = "{ips.TRITON_HELPER_VERSION}"' in build


class _Venv:
    """A Windows install whose dependency pass is done and left no signed helper."""

    def __init__(self, monkeypatch, tmp_path):
        self.versions = {"triton-windows": "3.9.0.post30"}
        self.reachable, self.installs, self.tries = True, True, 0
        self._monkeypatch = monkeypatch
        for name, value in {
            "IS_WINDOWS": True,
            "NO_TORCH": False,
            "_bootstrap_uv": lambda: False,
            "_installed_distribution_version": self.versions.get,
            "triton_helper_wheel_url": lambda: "https://example.invalid/helper.whl",
            "url_exists": lambda url: self.reachable,
            "install_prebuilt": self._install,
        }.items():
            monkeypatch.setattr(ips, name, value)
        monkeypatch.setattr(ips.install_manifest, "venv_root", lambda: tmp_path)
        monkeypatch.delenv("UV_OFFLINE", raising = False)
        self.dependency_pass()

    def _install(self, *args, **kwargs):
        self.tries += 1
        if self.installs:
            self.versions["unsloth-triton-helper"] = ips.TRITON_HELPER_VERSION
        return "installed" if self.installs else "failed"

    def dependency_pass(self):
        ips.install_manifest.remove_manifest()
        assert ips.install_manifest.write_manifest(
            req_root = ips.REQ_ROOT, steps_total = 1, package_name = "pytest", no_torch = False
        )

    def update(self):
        """The update of a current version, each in a process of its own."""
        self._monkeypatch.setattr(ips, "_INSTALL_ACTIONS", 0)
        before = self.tries
        ips._add_missing_triton_helper()
        return self.tries - before


@pytest.fixture
def venv(monkeypatch, tmp_path):
    return _Venv(monkeypatch, tmp_path)


def test_an_update_adds_the_missing_helper(venv):
    assert [venv.update(), venv.update()] == [1, 0]
    assert venv.versions["unsloth-triton-helper"] == ips.TRITON_HELPER_VERSION


def test_a_helper_that_cannot_be_installed_is_tried_once_per_version(venv, capsys):
    venv.installs = False
    assert [venv.update() for _ in range(3)] == [1, 0, 0]
    assert ips._FULL_DEPS_ENV in capsys.readouterr().out
    venv.dependency_pass()
    assert [venv.update(), venv.update()] == [1, 0]


def test_a_helper_the_user_removes_comes_back_once_per_version(venv):
    assert venv.update() == 1
    del venv.versions["unsloth-triton-helper"]
    assert [venv.update(), venv.update()] == [0, 0]


def test_an_unreachable_download_is_not_a_try(venv, monkeypatch):
    venv.reachable = None
    assert venv.update() == 0
    venv.reachable = True
    monkeypatch.setenv("UV_OFFLINE", "1")
    assert venv.update() == 0
    monkeypatch.delenv("UV_OFFLINE")
    assert venv.update() == 1


@pytest.mark.parametrize("changed", [{"IS_WINDOWS": False}, {"NO_TORCH": True}])
def test_no_helper_is_added_where_none_is_used(venv, monkeypatch, changed):
    for name, value in changed.items():
        monkeypatch.setattr(ips, name, value)
    assert venv.update() == 0


def test_no_helper_is_added_without_triton(venv):
    del venv.versions["triton-windows"]
    assert venv.update() == 0


@pytest.mark.skipif(PWSH is None, reason = "pwsh unavailable")
def test_a_current_install_adds_the_helper_without_the_dependency_pass(tmp_path):
    text = (STUDIO_DIR / "setup.ps1").read_text(encoding = "utf-8")
    start = text.index('    step "python" "dependencies up to date"')
    branch = text[start : text.index("\n}\nComplete-FrontendBuildBackground -IfDone", start)]
    script = tmp_path / "branch.ps1"
    script.write_text(
        "$prevEAP = 'Stop'\nfunction step {}\nfunction Invoke-HnswBackfill {}\n"
        f"function python {{ $args | Select-Object -Skip 1 }}\n{branch}\n",
        encoding = "utf-8",
    )
    done = run_pwsh(
        [PWSH, "-NoProfile", "-File", str(script)],
        capture_output = True,
        text = True,
        env = {**os.environ, "UNSLOTH_FORCE_ROCM_TORCH": ""},
    )
    assert done.stdout.split() == ["--add-missing-triton-helper"], done.stderr
