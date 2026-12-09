# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An existing Apple Silicon home on MPS gets a Repair recommendation when its torch predates the fused MPS
attention kernel (2.13); Repair moves it to install.sh's managed 2.14.1."""

from __future__ import annotations

import re
import sys
import types
from pathlib import Path

import pytest

from utils.hardware import mac_repair as mr
from utils.hardware import windows_repair as wr

INSTALL_SH = Path(__file__).resolve().parents[3] / "install.sh"


def _rec(
    torch = "2.10.0",
    platform = "darwin",
    machine = "arm64",
    mps = True,
    route_host = True,
):
    return mr.mac_repair_recommendation(
        platform = platform,
        machine = lambda: machine,
        dist_version = {"torch": torch}.get,
        mps_device = lambda: mps,
        managed_route_host = lambda: route_host,
    )


def test_an_old_torch_on_mps_recommends_repair():
    rec = _rec()
    assert rec == {
        "reason": "mps_torch_older_than_managed",
        "torch": "2.10.0",
        "managed_torch": "2.14.1",
    }


@pytest.mark.parametrize("torch", ["2.12.1", "2.4.1", "2.10.0+cpu"])
def test_every_torch_without_the_fused_kernel_gets_the_hint(torch):
    assert _rec(torch = torch)["torch"] == torch


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(torch = "2.14.1"),  # the managed torch
        dict(torch = "2.13.0"),  # already has the fused MPS kernel
        dict(torch = None),  # Chat only (--no-torch)
        dict(torch = "garbage"),
        dict(machine = "x86_64"),  # Intel Mac, or a Rosetta Python
        dict(mps = False),  # CPU-only torch
        dict(route_host = False),  # Repair would keep the old torch
        dict(platform = "linux"),
        dict(platform = "win32"),
    ],
)
def test_nothing_is_recommended_otherwise(kwargs):
    assert _rec(**kwargs) is None


def test_mps_is_read_from_an_imported_torch_and_never_imports_it(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising = False)
    assert mr._mps_device() is True
    assert "torch" not in sys.modules
    fake = types.SimpleNamespace(
        backends = types.SimpleNamespace(mps = types.SimpleNamespace(is_available = lambda: False))
    )
    monkeypatch.setitem(sys.modules, "torch", fake)
    assert mr._mps_device() is False


def _route(
    monkeypatch,
    env,
    machine = "arm64",
    mac = "15.5",
    gil_disabled = 0,
    py = (3, 12),
):
    monkeypatch.setattr(mr._platform, "machine", lambda: machine)
    monkeypatch.setattr(mr._platform, "mac_ver", lambda: (mac, ("", "", ""), "arm64"))
    monkeypatch.setattr(
        mr.sysconfig,
        "get_config_var",
        lambda name: gil_disabled if name == "Py_GIL_DISABLED" else None,
    )
    monkeypatch.setattr(mr.sys, "version_info", py + (0, "final", 0))
    return mr._managed_route_host(env)


def test_the_route_host_needs_arm64_macos14_and_a_gil_python(monkeypatch, tmp_path):
    env = {"HOME": str(tmp_path)}
    assert _route(monkeypatch, env) is True
    assert _route(monkeypatch, env, mac = "13.6") is False  # torch 2.13+ wheels are macosx_14_0
    assert _route(monkeypatch, env, mac = "") is False
    assert _route(monkeypatch, env, machine = "x86_64") is False
    assert _route(monkeypatch, env, gil_disabled = 1) is False  # no cp313t build
    assert _route(monkeypatch, env, py = (3, 9)) is False


@pytest.mark.parametrize(
    "extra",
    [
        {"UNSLOTH_TORCH_INDEX_URL": "https://download.pytorch.org/whl/cpu"},
        {"UNSLOTH_TORCH_INDEX_FAMILY": "cpu"},
        {"UV_INDEX_URL": "https://mirror.example/simple"},
        {"UV_DEFAULT_INDEX": "https://mirror.example/simple"},
        {"UV_OFFLINE": "1"},
        {"UV_EXCLUDE_NEWER": "2026-01-01"},
    ],
)
def test_an_index_pin_mirror_or_offline_uv_closes_the_route(monkeypatch, tmp_path, extra):
    # install.sh keeps the resident torch here (_torch_index_pinned, _pypi_unsloth_admits_torch).
    assert _route(monkeypatch, {"HOME": str(tmp_path), **extra}) is False


@pytest.mark.parametrize(
    "where",
    ["user", "explicit", "project", "xdg_dirs"],
)
def test_an_index_in_a_uv_config_file_closes_the_route(monkeypatch, tmp_path, where):
    home = tmp_path / "home"
    (home / ".unsloth").mkdir(parents = True)
    env = {"HOME": str(home)}
    if where == "user":
        target = home / ".config" / "uv" / "uv.toml"
    elif where == "explicit":
        target = tmp_path / "custom.toml"
        env["UV_CONFIG_FILE"] = str(target)
    elif where == "project":
        target = home / "uv.toml"  # found walking up from ~/.unsloth
    else:
        target = tmp_path / "xdg" / "uv" / "uv.toml"
        env["XDG_CONFIG_DIRS"] = str(tmp_path / "xdg")
    target.parent.mkdir(parents = True, exist_ok = True)
    target.write_text('index-url = "https://mirror.example/simple"\n')
    assert _route(monkeypatch, env) is False
    target.write_text("cache-dir = '/tmp/uv'\n")
    assert _route(monkeypatch, env) is True


def test_the_versions_match_install_sh():
    """Bumping install.sh's macOS new-install torch must bump the hint, and the fused-kernel floor is the one
    diffusion attention reads."""
    text = INSTALL_SH.read_text(encoding = "utf-8")
    spec = re.search(r'_MACOS_NEW_INSTALL_TORCH="torch>=([\d.]+),', text)
    assert spec and spec.group(1) == mr.MAC_MANAGED_TORCH
    attention = (
        Path(__file__).resolve().parents[1] / "core" / "inference" / "diffusion_attention.py"
    ).read_text(encoding = "utf-8")
    assert ">= (2, 13)" in attention and mr.MAC_FUSED_ATTENTION_TORCH == (2, 13)


def test_the_route_gates_match_install_sh():
    text = INSTALL_SH.read_text(encoding = "utf-8")
    body = re.search(r"_macos_torch213_platform\(\) \{.*?\n\}", text, re.S).group(0)
    assert "3.10|3.11|3.12|3.13|3.14" in body and '"$_ARCH" = "arm64"' in body
    host = re.search(r"_macos_torch213_host_ok\(\) \{.*?\n\}", text, re.S).group(0)
    assert "-ge 14" in host and "gil-enabled" in host
    assert '${_torch_index_pinned:-false}" = false' in text


def test_system_route_ships_the_mac_hint_and_windows_wins(monkeypatch):
    import main

    mac = {"reason": "mps_torch_older_than_managed"}
    monkeypatch.setattr(wr, "windows_repair_recommendation", lambda: None)
    monkeypatch.setattr(mr, "mac_repair_recommendation", lambda: mac)
    assert main._repair_recommendation() == mac

    win = {"reason": "torch_older_than_managed"}
    monkeypatch.setattr(wr, "windows_repair_recommendation", lambda: win)
    assert main._repair_recommendation() == win

    def boom():
        raise RuntimeError("probe failed")

    monkeypatch.setattr(wr, "windows_repair_recommendation", boom)
    assert main._repair_recommendation() == mac
    monkeypatch.setattr(mr, "mac_repair_recommendation", boom)
    assert main._repair_recommendation() is None


def test_the_module_stays_torch_free():
    assert "import torch" not in Path(mr.__file__).read_text(encoding = "utf-8")
