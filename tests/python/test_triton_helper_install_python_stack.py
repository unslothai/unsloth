# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows installs the signed Triton helper beside triton-windows, once, and nothing else does."""

import sys
from pathlib import Path
from unittest import mock

import pytest

STUDIO_DIR = Path(__file__).resolve().parents[2] / "studio"
sys.path.insert(0, str(STUDIO_DIR))
sys.path.insert(0, str(STUDIO_DIR / "backend"))

import install_python_stack as ips  # noqa: E402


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
