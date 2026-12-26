# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""bitsandbytes for ROCm / XPU comes from PyPI, never from bnb's continuous-release_main.

That release is deleted and re-uploaded under the same file names on every push to bnb main,
so installing from it ran whatever bnb main last built.
"""

import ast
import os
import re
import shutil
import subprocess
import venv
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MOVING = "releases/download/continuous-release"


@pytest.mark.parametrize(
    "rel",
    [
        "install.sh",
        "studio/install_python_stack.py",
        "pyproject.toml",
        "docker/Dockerfile.rocm",
        "studio/setup.ps1",
        "install.ps1",
    ],
)
def test_no_installer_pulls_bnb_from_the_moving_release(rel):
    text = (ROOT / rel).read_text(encoding = "utf-8")
    assert not re.search(r"https?://[^\s\"']*" + MOVING, text)


def test_rocm_bnb_falls_back_to_the_pypi_release_with_the_fix():
    tree = ast.parse((ROOT / "studio/install_python_stack.py").read_text(encoding = "utf-8"))
    values = {}
    for node in tree.body:
        target = getattr(node, "target", None) or (
            node.targets[0] if isinstance(node, ast.Assign) else None
        )
        if isinstance(target, ast.Name) and target.id in (
            "_BNB_ROCM_PRERELEASE_URLS",
            "_BNB_ROCM_PYPI_FALLBACK",
        ):
            values[target.id] = ast.literal_eval(node.value)
    assert values["_BNB_ROCM_PRERELEASE_URLS"] == {}
    assert values["_BNB_ROCM_PYPI_FALLBACK"] == "bitsandbytes>=0.50.2"


@pytest.mark.skipif(
    os.name == "nt" or not shutil.which("bash"), reason = "install.sh runs on POSIX shells only"
)
@pytest.mark.parametrize(
    "direct_url,forced",
    [
        (f"https://github.com/bitsandbytes-foundation/bitsandbytes/{MOVING}_main/bnb.whl", True),
        ("file:///home/me/bitsandbytes", False),
        (None, False),
        ("absent", False),
    ],
)
def test_install_sh_forces_a_reinstall_only_over_the_moving_release(tmp_path, direct_url, forced):
    """Without --force-reinstall pip keeps an installed build that meets the floor."""
    env_dir = tmp_path / "venv"
    venv.create(env_dir, with_pip = False)
    if direct_url != "absent":
        site = next(env_dir.glob("lib/python*/site-packages"))
        info = site / "bitsandbytes-0.52.0.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: bitsandbytes\nVersion: 0.52.0\n"
        )
        if direct_url:
            (info / "direct_url.json").write_text('{"url": "%s"}' % direct_url)
    # Real interpreter for the probe; `-m pip` is only logged.
    log = tmp_path / "pip.log"
    shim = tmp_path / "python"
    shim.write_text(
        f'#!/bin/sh\n[ "$1" = -m ] && {{ echo "$@" >> "{log}"; exit 0; }}\n'
        f'exec "{env_dir}/bin/python" "$@"\n'
    )
    shim.chmod(0o755)
    sh = (ROOT / "install.sh").read_text(encoding = "utf-8")
    body = re.search(r"^_install_bnb_rocm\(\) \{.*?^\}", sh, re.S | re.M).group(0)
    spec = re.search(r"^_BNB_ROCM_PYPI_FALLBACK=.*$", sh, re.M).group(0)
    script = (
        "substep() { :; }; _warn_bnb_no_rocm_binary() { :; }\n"
        f'run_install_cmd() {{ shift; "$@"; }}\n{spec}\n{body}\n_install_bnb_rocm label "{shim}"\n'
    )
    subprocess.run(["bash", "-eu", "-c", script], check = True)
    installs = [line for line in log.read_text().splitlines() if " install " in line]
    assert len(installs) == 1 and installs[0].endswith("--no-deps bitsandbytes>=0.50.2")
    assert ("--force-reinstall" in installs[0]) is forced
