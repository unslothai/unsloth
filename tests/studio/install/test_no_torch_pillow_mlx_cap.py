# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-Present the Unsloth team. See /studio/LICENSE.AGPL-3.0

"""The no-torch runtime picks exactly one Pillow per environment, and on Apple Silicon it stays
inside the MLX image engine's Pillow range: 13 from Python 3.11, below 13 on 3.10 (mflux 0.22)."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
from packaging.requirements import Requirement

REPO_ROOT = Path(__file__).resolve().parents[3]
NO_TORCH = REPO_ROOT / "studio" / "backend" / "requirements" / "no-torch-runtime.txt"
INSTALLER = REPO_ROOT / "studio" / "install_python_stack.py"


def _pillow_pins() -> list[Requirement]:
    reqs = []
    for line in NO_TORCH.read_text(encoding = "utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line and Requirement(line).name.lower() == "pillow":
            reqs.append(Requirement(line))
    return reqs


def _mlx_pillow_range(python: str) -> Requirement:
    """The pillow entry of _MLX_DIFFUSION_DEPS as the installer builds it on that Python."""
    names = {"sys": SimpleNamespace(version_info = tuple(map(int, python.split("."))))}
    wanted = ("_MLX_PILLOW_SPEC", "_MLX_PILLOW_PY310_SPEC", "_MLX_DIFFUSION_DEPS")
    for node in ast.parse(INSTALLER.read_text(encoding = "utf-8")).body:
        target = node.targets[0] if isinstance(node, ast.Assign) else getattr(node, "target", None)
        if getattr(target, "id", "") in wanted:
            names[target.id] = eval(compile(ast.Expression(node.value), "installer", "eval"), names)
    (pillow,) = [
        r for r in map(Requirement, names["_MLX_DIFFUSION_DEPS"]) if r.name.lower() == "pillow"
    ]
    return pillow


def _env(python: str, sys_platform: str, machine: str) -> dict[str, str]:
    return {
        "python_version": python,
        "python_full_version": python + ".0",
        "sys_platform": sys_platform,
        "platform_machine": machine,
        "platform_system": {"darwin": "Darwin", "win32": "Windows"}.get(sys_platform, "Linux"),
        "os_name": "nt" if sys_platform == "win32" else "posix",
        "implementation_name": "cpython",
        "platform_python_implementation": "CPython",
    }


@pytest.mark.parametrize("python", ["3.9", "3.10", "3.11", "3.12", "3.13", "3.14"])
@pytest.mark.parametrize(
    "sys_platform, machine",
    [
        ("linux", "x86_64"),
        ("linux", "aarch64"),
        ("win32", "AMD64"),
        ("darwin", "arm64"),
        ("darwin", "x86_64"),
    ],
)
def test_one_pillow_pin_applies(python, sys_platform, machine):
    env = _env(python, sys_platform, machine)
    applying = [r for r in _pillow_pins() if r.marker is None or r.marker.evaluate(env)]
    assert len(applying) == 1, (env, [str(r) for r in applying])


@pytest.mark.parametrize("python", ["3.10", "3.11", "3.12", "3.13", "3.14"])
def test_apple_silicon_pillow_stays_inside_the_mlx_image_range(python):
    env = _env(python, "darwin", "arm64")
    (pin,) = [r for r in _pillow_pins() if r.marker is None or r.marker.evaluate(env)]
    version = next(iter(pin.specifier)).version
    allowed = _mlx_pillow_range(python)
    assert allowed.specifier.contains(version), (str(pin), str(allowed))
    # Pillow 12 has known security flaws; 13 needs Python 3.11 and breaks the mflux 3.10 gets.
    assert version.split(".")[0] == ("12" if python == "3.10" else "13")
    assert allowed.specifier.contains("12.3.0") == (python == "3.10")
    assert allowed.specifier.contains("13.0.0") == (python != "3.10")
