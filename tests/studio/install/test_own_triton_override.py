# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""torch for ROCm and XPU brings its own triton: PyPI's is not downloaded only to be swapped back."""

import importlib.metadata
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from studio import install_python_stack as ips

ROOT = Path(__file__).resolve().parents[3]
NEVER = "triton; sys_platform == 'never'"

CASES = [
    pytest.param("2.9.1+rocm6.4", "pytorch-triton-rocm==3.5.1", True, True, id = "rocm"),
    pytest.param("2.12.0+rocm7.2", "triton-rocm==3.7.0", True, True, id = "rocm-new-name"),
    pytest.param("2.9.1+xpu", "pytorch-triton-xpu==3.5.0", True, True, id = "xpu"),
    # AMD's own index and CUDA name it triton: torch needs that one.
    pytest.param("2.9.1+rocm7.0", "triton==3.5.1", True, False, id = "amd-index"),
    pytest.param("2.11.0+cu128", "triton==3.6.0", True, False, id = "cuda"),
    pytest.param("2.11.0+cpu", None, False, False, id = "cpu"),
    pytest.param(
        "2.9.1+rocm6.4", "pytorch-triton-rocm==3.5.1", False, False, id = "own-triton-missing"
    ),
]


def _site(tmp_path, torch, needs, present):
    """A folder with the metadata of an environment."""
    rows = [("torch", torch, [needs] if needs else [])]
    if present:
        rows.append((*needs.split("=="), []))
    for name, version, requires in rows:
        info = tmp_path / "site" / f"{name.replace('-', '_')}-{version}.dist-info"
        info.mkdir(parents = True)
        lines = ["Metadata-Version: 2.1", f"Name: {name}", f"Version: {version}"]
        # The space and the marker are how the real wheels write it.
        lines += [f'Requires-Dist: {r}; platform_system == "Linux"' for r in requires]
        (info / "METADATA").write_text("\n".join(lines) + "\n", encoding = "utf-8")
    return tmp_path / "site"


@pytest.mark.skipif(os.name == "nt", reason = "install.sh does not run on Windows")
@pytest.mark.parametrize("torch, needs, present, dropped", CASES)
def test_install_sh_leaves_pypi_triton_out(tmp_path, torch, needs, present, dropped):
    source = (ROOT / "install.sh").read_text("utf-8")
    helper = re.search(r"(?ms)^_build_unsloth_torch_overrides\(\) \{\n.*?^\}\n", source)[0]
    python = tmp_path / "python"
    # -I keeps PYTHONPATH out, so this stands in for an interpreter with these packages.
    python.write_text(
        f"#!{sys.executable}\nimport sys\n"
        f"sys.path[:] = [{str(_site(tmp_path, torch, needs, present))!r}] + "
        "[p for p in sys.path if not p.endswith('-packages')]\n"
        "assert sys.argv[1:3] == ['-I', '-c']\nexec(sys.argv[3])\n"
    )
    python.chmod(0o755)
    mine = tmp_path / "mine.txt"
    mine.write_text("idna==3.6\n")
    done = subprocess.run(
        [
            "sh",
            "-c",
            f'set -e\n_warn_torch_shadowed() {{ :; }}\n{helper}_build_unsloth_torch_overrides\ncat "$_UNSLOTH_TORCH_OVERRIDES"',
        ],
        env = {
            **os.environ,
            "SKIP_TORCH": "false",
            "_VENV_PY": str(python),
            "UV_OVERRIDE": str(mine),
        },
        capture_output = True,
        text = True,
    )
    assert done.returncode == 0, done.stderr
    lines = done.stdout.splitlines()
    assert lines[0] == f"torch=={torch}" and lines[-1] == "idna==3.6"
    assert lines[1:-1] == ([NEVER] if dropped else [])


def _use(monkeypatch, site):
    def distribution(name):
        for found in importlib.metadata.distributions(path = [str(site)]):
            if found.metadata["Name"] == name:
                return found
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "distribution", distribution)


@pytest.fixture
def resident(monkeypatch, tmp_path):
    def set_up(torch, needs, present):
        _use(monkeypatch, _site(tmp_path, torch, needs, present))
        monkeypatch.setattr(ips, "IS_LINUX", True)
        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.delenv("UV_OVERRIDE", raising = False)

    return set_up


@pytest.mark.parametrize("torch, needs, present, dropped", CASES)
def test_the_core_update_leaves_pypi_triton_out(resident, torch, needs, present, dropped):
    resident(torch, needs, present)
    with ips._FreezeNewTorchForCoreUpdate():
        path = os.environ.get("UV_OVERRIDE")
        text = Path(path).read_text("utf-8").splitlines() if path else []
        # Only a held torch forbids the pip fallback.
        assert not ips._TORCH_FREEZE_ACTIVE
    assert text == ([NEVER] if dropped else [])
    assert "UV_OVERRIDE" not in os.environ


def test_a_held_torch_and_its_triton_share_one_file(resident, monkeypatch, tmp_path):
    resident("2.14.0+rocm7.2", "triton-rocm==3.8.0", True)
    mine = tmp_path / "mine.txt"
    mine.write_text("torch<2.13\nidna==3.6\n")
    monkeypatch.setenv("UV_OVERRIDE", str(mine))
    with ips._FreezeNewTorchForCoreUpdate():
        text = Path(os.environ["UV_OVERRIDE"]).read_text("utf-8").splitlines()
        assert ips._TORCH_FREEZE_ACTIVE
    assert text == ["torch==2.14.0+rocm7.2", NEVER, "idna==3.6"]


def test_an_own_torch_override_stays_when_torch_is_not_held(resident, monkeypatch, tmp_path):
    resident("2.9.1+rocm6.4", "pytorch-triton-rocm==3.5.1", True)
    mine = tmp_path / "mine.txt"
    mine.write_text("torch<2.13\nidna==3.6\n")
    monkeypatch.setenv("UV_OVERRIDE", str(mine))
    with ips._FreezeNewTorchForCoreUpdate():
        text = Path(os.environ["UV_OVERRIDE"]).read_text("utf-8").splitlines()
    assert text == [NEVER, "torch<2.13", "idna==3.6"]
    assert os.environ["UV_OVERRIDE"] == str(mine)


def test_no_folder_without_a_space_resolves_as_before(resident, monkeypatch):
    resident("2.9.1+rocm6.4", "pytorch-triton-rocm==3.5.1", True)
    monkeypatch.setattr(ips, "_write_space_free_override", lambda text: ("", None))
    with ips._FreezeNewTorchForCoreUpdate():
        assert "UV_OVERRIDE" not in os.environ


@pytest.mark.parametrize(
    "torch, needs, present, installed",
    [
        ("2.11.0+cu128", "triton==3.6.0", False, ["triton==3.6.0"]),
        ("2.11.0+cpu", None, False, ["triton"]),
        ("2.11.0+cu128", "triton==3.6.0", True, []),
        ("2.11.0+rocm7.2", "triton-rocm==3.6.0", True, []),
    ],
)
def test_a_pass_that_changes_the_kind_of_torch_gets_pypi_triton_back(
    resident, monkeypatch, tmp_path, torch, needs, present, installed
):
    calls = []
    monkeypatch.setattr(ips, "pip_install", lambda label, *args, **kw: calls.append(args[-1]))
    monkeypatch.setattr(ips, "_PYPI_TRITON_LEFT_OUT", False)
    resident("2.9.1+rocm6.4", "pytorch-triton-rocm==3.5.1", True)
    with ips._FreezeNewTorchForCoreUpdate():
        pass
    moved = tmp_path / "moved"
    moved.mkdir()
    _use(monkeypatch, _site(moved, torch, needs, present))
    ips._restore_pypi_triton()
    assert calls == installed


def test_other_environments_never_get_triton_added(resident, monkeypatch):
    calls = []
    monkeypatch.setattr(ips, "pip_install", lambda *args, **kw: calls.append(args))
    monkeypatch.setattr(ips, "_PYPI_TRITON_LEFT_OUT", False)
    resident("2.11.0+cpu", None, False)
    with ips._FreezeNewTorchForCoreUpdate():
        pass
    ips._restore_pypi_triton()
    assert calls == []
