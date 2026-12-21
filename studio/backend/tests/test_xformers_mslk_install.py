# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Studio installer repairs PyPI xFormers 0.0.36+ when PyPI left mslk==0.0.0 or absent (#24761)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_STUDIO_DIR = Path(__file__).resolve().parents[2]
_INSTALL_SCRIPT = _STUDIO_DIR / "install_python_stack.py"

_LINUX_TORCH213 = {
    "python_tag": "cp313",
    "torch_mm": "2.13",
    "torch_version": "2.13.0+cu130",
    "cuda_version": "13.0",
    "cuda_major": "13",
    "hip_version": "",
    "cxx11abi": "TRUE",
    "platform_tag": "linux_x86_64",
}
_LINUX_TORCH214 = {
    **_LINUX_TORCH213,
    "torch_mm": "2.14",
    "torch_version": "2.14.0+cu130",
}
_PT = "https://download.pytorch.org/whl"


@pytest.fixture
def ips(monkeypatch):
    sys.modules.pop("install_python_stack", None)
    monkeypatch.syspath_prepend(str(_STUDIO_DIR))
    import install_python_stack

    return install_python_stack


def _setup_ips(
    ips,
    monkeypatch,
    *,
    env: dict[str, str] | None,
    requires_mslk: bool = True,
    mslk_importable_seq: list[bool] = (False, True),
    mslk_dist_version: str | None = "0.0.0",
    exists_map: dict[str, bool] | None = None,
    no_torch: bool = False,
    is_macos: bool = False,
):
    actions: list[int] = []
    notes: list[str] = []
    installed_urls: list[tuple[str, bool]] = []
    failures: list[str] = []
    seq = iter(mslk_importable_seq)
    current = {"importable": False, "requires_mslk": requires_mslk}

    def _mslk_ok() -> bool:
        try:
            current["importable"] = next(seq)
        except StopIteration:
            pass
        return current["importable"]

    def _fake_install_wheel(
        wheel_url: str,
        *,
        python_executable: str,
        use_uv: bool,
        uv_needs_system: bool = False,
        reinstall: bool = False,
        **_kwargs,
    ):
        installed_urls.append((wheel_url, reinstall))
        if "/xformers-" in wheel_url:
            current["requires_mslk"] = False
        return [("pip", SimpleNamespace(returncode = 0, stdout = "", stderr = ""))]

    monkeypatch.setattr(ips, "NO_TORCH", no_torch)
    monkeypatch.setattr(ips, "IS_MACOS", is_macos)
    monkeypatch.setattr(ips, "IS_WINDOWS", False)
    monkeypatch.setattr(ips, "USE_UV", True)
    monkeypatch.setattr(ips, "UV_NEEDS_SYSTEM", False)
    monkeypatch.setattr(ips, "xformers_requires_mslk", lambda: current["requires_mslk"])
    monkeypatch.setattr(ips, "_mslk_importable", _mslk_ok)
    monkeypatch.setattr(ips, "probe_torch_wheel_env", lambda **_: dict(env) if env else None)
    monkeypatch.setattr(
        ips,
        "url_exists",
        lambda url: True if exists_map is None else exists_map.get(url, False),
    )
    monkeypatch.setattr(ips, "install_wheel", _fake_install_wheel)
    monkeypatch.setattr(ips, "_count_install_action", lambda: actions.append(1))
    monkeypatch.setattr(
        ips,
        "_installed_distribution_version",
        lambda name: mslk_dist_version if name == "mslk" else "0.0.36",
    )
    monkeypatch.setattr(ips, "_note", lambda msg, *a, **k: notes.append(msg))
    monkeypatch.setattr(
        ips, "_print_optional_install_failure", lambda label, res: failures.append(label)
    )
    return installed_urls, notes, actions


@pytest.mark.parametrize(
    "kwargs",
    [
        {"no_torch": True},
        {"is_macos": True},
        {"requires_mslk": False},
        {"mslk_importable_seq": [True]},
        {"env": None},
    ],
    ids = ["no-torch", "macos", "no-mslk-req", "already-importable", "probe-none"],
)
def test_ensure_xformers_mslk_noops_when_unneeded(ips, monkeypatch, kwargs):
    opts = dict(kwargs)
    installed, notes, actions = _setup_ips(
        ips,
        monkeypatch,
        env = opts.pop("env", _LINUX_TORCH213),
        **opts,
    )
    ips._ensure_xformers_mslk()
    assert installed == []
    assert notes == []
    assert actions == []


@pytest.mark.parametrize("mslk_dist_version", ["0.0.0", None])
def test_ensure_xformers_mslk_installs_matching_wheel_and_replaces_placeholder(
    ips, monkeypatch, mslk_dist_version
):
    installed, notes, actions = _setup_ips(
        ips,
        monkeypatch,
        env = _LINUX_TORCH213,
        mslk_dist_version = mslk_dist_version,
        mslk_importable_seq = [False, True],
    )
    ips._ensure_xformers_mslk()
    assert installed == [
        (
            f"{_PT}/cu130/mslk-1.3.0%2Bcu130-cp313-cp313-manylinux_2_28_x86_64.whl",
            mslk_dist_version is not None,
        )
    ]
    assert len(actions) == 1
    assert any("installed mslk" in n for n in notes)


def test_ensure_xformers_mslk_falls_back_to_matching_xformers_when_no_mslk_wheel(ips, monkeypatch):
    # torch 2.14 publishes no mslk wheel, so installer swaps PyPI xformers 0.0.36 for 0.0.35.
    installed, notes, actions = _setup_ips(
        ips,
        monkeypatch,
        env = _LINUX_TORCH214,
        mslk_importable_seq = [False],
    )
    ips._ensure_xformers_mslk()
    assert installed == [
        (
            f"{_PT}/cu130/xformers-0.0.35-py39-none-manylinux_2_28_x86_64.whl",
            True,
        )
    ]
    assert len(actions) == 1
    assert any("without an mslk requirement" in n for n in notes)


def test_ensure_xformers_mslk_falls_back_to_xformers_when_mslk_wheel_fails_verify(ips, monkeypatch):
    # If the installed mslk wheel fails verification, fall back to xformers 0.0.35.
    installed, notes, actions = _setup_ips(
        ips,
        monkeypatch,
        env = _LINUX_TORCH213,
        mslk_importable_seq = [False, False],
    )
    ips._ensure_xformers_mslk()
    assert installed == [
        (f"{_PT}/cu130/mslk-1.3.0%2Bcu130-cp313-cp313-manylinux_2_28_x86_64.whl", True),
        (f"{_PT}/cu130/xformers-0.0.35-py39-none-manylinux_2_28_x86_64.whl", True),
    ]
    assert len(actions) == 2
    assert any("without an mslk requirement" in n for n in notes)


def test_mslk_importable_probes_disk_and_isolation(ips, monkeypatch):
    monkeypatch.setattr(ips.importlib.util, "find_spec", lambda name: None)
    called = []
    monkeypatch.setattr(ips.subprocess, "run", lambda *a, **k: called.append(a))
    assert ips._mslk_importable() is False
    assert called == []

    monkeypatch.setattr(ips.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(
        ips.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode = 0),
    )
    assert ips._mslk_importable() is True

    def _timeout(*a, **k):
        raise subprocess.TimeoutExpired(cmd = "python", timeout = 1)

    monkeypatch.setattr(ips.subprocess, "run", _timeout)
    assert ips._mslk_importable() is False
