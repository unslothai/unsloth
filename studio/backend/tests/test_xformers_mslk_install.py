# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Studio setup repairs an xFormers 0.0.36+ that PyPI left with an empty mslk (#24761)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_STUDIO_DIR = Path(__file__).resolve().parents[2]
_TAG = f"cp{sys.version_info.major}{sys.version_info.minor}"
_CU130 = "https://download.pytorch.org/whl/cu130"
_MSLK = f"{_CU130}/mslk-1.3.0%2Bcu130-{_TAG}-{_TAG}-manylinux_2_28_x86_64.whl"
_XFORMERS = f"{_CU130}/xformers-0.0.35-py39-none-manylinux_2_28_x86_64.whl"


@pytest.fixture
def ips(monkeypatch):
    sys.modules.pop("install_python_stack", None)
    monkeypatch.syspath_prepend(str(_STUDIO_DIR))
    import install_python_stack

    return install_python_stack


class _Venv:
    def __init__(
        self,
        ips,
        monkeypatch,
        *,
        torch = "2.13.0+cu130",
        cuda = "13.0",
        mslk = "0.0.0",
    ):
        self.mslk, self.loads, self.requires_mslk = mslk, False, True
        self.wheel_loads = True
        self.installed: list[tuple[str, bool]] = []
        self.uninstalled: list[str] = []
        self.imports = 0
        for name in ("UV_OFFLINE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
            monkeypatch.delenv(name, raising = False)
        for name in ("NO_TORCH", "IS_MACOS", "IS_WINDOWS", "UV_NEEDS_SYSTEM"):
            monkeypatch.setattr(ips, name, False)
        monkeypatch.setattr(ips, "wheel_platform_tag", lambda: "linux_x86_64")
        monkeypatch.setattr(ips, "xformers_requires_mslk", lambda: self.requires_mslk)
        monkeypatch.setattr(ips, "_probe_torch_runtime", lambda: (True, True, torch, "", cuda))
        monkeypatch.setattr(ips, "url_exists", lambda url: True)
        monkeypatch.setattr(ips, "install_wheel", self._install)
        monkeypatch.setattr(ips, "_uninstall_distribution", self._uninstall)
        monkeypatch.setattr(ips, "_installed_distribution_version", lambda _name: self.mslk)
        monkeypatch.setattr(ips, "_count_install_action", lambda: None)
        monkeypatch.setattr(ips, "_note", lambda *a, **k: None)
        monkeypatch.setattr(ips.subprocess, "run", self._import)
        real_find_spec = ips.importlib.util.find_spec
        monkeypatch.setattr(
            ips.importlib.util,
            "find_spec",
            lambda name, package = None: (
                (object() if self.mslk not in (None, "0.0.0") else None)
                if name == "mslk"
                else real_find_spec(name, package)
            ),
        )

    def _install(self, url, *, reinstall, **_kwargs):
        self.installed.append((url, reinstall))
        if "/xformers-" in url:
            self.requires_mslk = False
        else:
            self.mslk, self.loads = "1.3.0+cu130", self.wheel_loads
        return [("uv", SimpleNamespace(returncode = 0, stdout = "", stderr = ""))]

    def _uninstall(self, name):
        self.uninstalled.append(name)
        self.mslk = None
        return True

    def _import(self, cmd, **_kwargs):
        assert "mslk" in cmd[-1]
        self.imports += 1
        return subprocess.CompletedProcess(cmd, 0 if self.loads else 1)


@pytest.mark.parametrize("mslk", ["0.0.0", None])
def test_installs_the_matching_mslk_once(ips, monkeypatch, mslk):
    venv = _Venv(ips, monkeypatch, mslk = mslk)
    ips._ensure_xformers_mslk()
    assert venv.installed == [(_MSLK, mslk is not None)]
    assert venv.imports == 1  # the verify
    # A repeat setup reads metadata only: no wheel, no `import mslk` child.
    ips._ensure_xformers_mslk()
    assert len(venv.installed) == 1
    assert venv.imports == 1


@pytest.mark.parametrize(
    "answer, installed", [(None, [(_MSLK, True)]), (False, [])], ids = ["unchecked", "404"]
)
def test_only_a_404_skips_the_wheel(ips, monkeypatch, answer, installed):
    venv = _Venv(ips, monkeypatch)
    monkeypatch.setattr(ips, "url_exists", lambda url: answer)
    ips._ensure_xformers_mslk()
    assert venv.installed == installed


@pytest.mark.parametrize("loaded", [True, False])
@pytest.mark.parametrize("linked", [False, True], ids = ["plain", "symlinked-venv"])
def test_an_mslk_that_skips_its_library_is_not_loaded(ips, tmp_path, loaded, linked):
    site = tmp_path / "site"
    (site / "mslk").mkdir(parents = True)
    (site / "mslk" / "mslk.so").write_bytes(b"")
    load = "torch.ops.load_library(os.path.join(os.path.dirname(__file__), 'mslk.so'))\n"
    (site / "mslk" / "__init__.py").write_text("import os, torch\n" + (load if loaded else ""))
    # torch.ops.load_library records the resolved path.
    (site / "torch.py").write_text(
        "import os\nclass ops:\n    loaded_libraries = set()\n"
        "    def load_library(path):\n"
        "        ops.loaded_libraries.add(os.path.realpath(path))\n"
    )
    if linked:
        link = tmp_path / "link"
        try:
            link.symlink_to(site, target_is_directory = True)
        except OSError:
            pytest.skip(reason = "this Windows account cannot create symlinks")
        site = link
    code = f"import sys; sys.path.insert(0, {str(site)!r}); " + ips._MSLK_LOAD_CHECK
    assert (subprocess.run([sys.executable, "-c", code]).returncode == 0) is loaded


def test_an_offline_setup_downloads_nothing(ips, monkeypatch):
    venv = _Venv(ips, monkeypatch)
    monkeypatch.setenv("UV_OFFLINE", "1")
    ips._ensure_xformers_mslk()
    assert venv.installed == []


def test_another_mslk_that_loads_is_kept(ips, monkeypatch):
    venv = _Venv(ips, monkeypatch, mslk = "1.3.1+cu130")
    venv.loads = True
    ips._ensure_xformers_mslk()
    assert venv.installed == []


def test_an_mslk_left_by_another_torch_is_replaced(ips, monkeypatch):
    venv = _Venv(ips, monkeypatch, mslk = "1.1.1+cu128")
    ips._ensure_xformers_mslk()
    assert venv.installed == [(_MSLK, True)]
    assert venv.uninstalled == []


@pytest.mark.parametrize(
    "torch, mslk, installed, uninstalled",
    [
        ("2.14.0+cu130", "0.0.0", [(_XFORMERS, True)], []),
        ("2.14.0+cu130", "1.3.0+cu130", [(_XFORMERS, True)], ["mslk"]),
        ("2.13.0+cu130", "0.0.0", [(_MSLK, True), (_XFORMERS, True)], ["mslk"]),
    ],
    ids = ["no-mslk-for-torch", "stale-mslk", "mslk-does-not-load"],
)
def test_falls_back_to_an_xformers_without_mslk(
    ips, monkeypatch, torch, mslk, installed, uninstalled
):
    venv = _Venv(ips, monkeypatch, torch = torch, mslk = mslk)
    venv.wheel_loads = False
    ips._ensure_xformers_mslk()
    assert venv.installed == installed
    # torchao imports a resident mslk unguarded, so a broken one never stays behind.
    assert venv.uninstalled == uninstalled


@pytest.mark.parametrize("flag", ["NO_TORCH", "IS_MACOS", "IS_WINDOWS", "requires", "rocm"])
def test_other_platforms_are_left_alone(ips, monkeypatch, flag):
    rocm = flag == "rocm"
    venv = _Venv(
        ips,
        monkeypatch,
        torch = "2.13.0+rocm7.2" if rocm else "2.13.0+cu130",
        cuda = "" if rocm else "13.0",
    )
    if flag == "requires":
        venv.requires_mslk = False
    elif not rocm:
        monkeypatch.setattr(ips, flag, True)
    ips._ensure_xformers_mslk()
    assert venv.installed == [] and venv.uninstalled == [] and venv.imports == 0
