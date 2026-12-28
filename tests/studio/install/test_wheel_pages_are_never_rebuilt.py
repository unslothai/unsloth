# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""A wheel has the finished pages but no frontend/src: an update that builds there fails, and so does every later one.

uv copies files with new times when its cache is on another drive, and a stray pyproject.toml in site-packages hides
that this is a wheel. The decision block of each script runs here in real folders."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from unsloth_pwsh_runner import run_pwsh

STUDIO = Path(__file__).resolve().parents[3] / "studio"
OLD = 1_577_836_800
PWSH = shutil.which("pwsh")
CASES = {
    # name: (files, files with old times, local install, build wanted)
    "wheel": (["pyproject.toml", "studio/frontend/package.json"], ["dist"], "0", False),
    "wheel after a failed build": (
        ["pyproject.toml", "studio/frontend/.unsloth-build.local"],
        [],
        "0",
        False,
    ),
    "checkout with newer source": (
        ["pyproject.toml", "studio/frontend/src/a.ts"],
        ["dist"],
        "1",
        True,
    ),
    "checkout as built": (["pyproject.toml", "studio/frontend/src/a.ts"], ["src"], "1", False),
}


def _between(text: str, start: str, end: str) -> str:
    found = re.search(rf"^{re.escape(start)}.*?(?=^{re.escape(end)})", text, re.S | re.M)
    assert found, f"{start!r} is gone"
    return found.group(0)


def _sh() -> str:
    text = (STUDIO / "setup.sh").read_text(encoding = "utf-8")
    return "\n".join(
        [
            "step() { :; }; verbose_substep() { :; }",
            _between(text, "_packaged_frontend_available() {", "_install_oxc_runtime() {"),
            _between(
                text, 'if [ "${SKIP_STUDIO_FRONTEND:-0}" = "1" ]; then', "# OXC validator needs"
            ),
            'echo "build=$_NEED_FRONTEND_BUILD"',
        ]
    )


def _ps1() -> str:
    text = (STUDIO / "setup.ps1").read_text(encoding = "utf-8-sig").replace("\r\n", "\n")
    return "\n".join(
        [
            "$PackageDir = $env:REPO_ROOT; $FrontendDir = Join-Path $env:SCRIPT_DIR 'frontend'",
            "$FrontendBuildMark = Join-Path $FrontendDir '.unsloth-build.local'",
            "$IsPipInstall = $false; $SkipFrontend = $false",
            "function step { }; function substep { }",
            _between(text, "function Test-PackagedFrontend {", "$SkipFrontend = "),
            _between(text, '$DistDir = Join-Path $FrontendDir "dist"', "# Provision Node "),
            'Write-Output "build=$($NeedFrontendBuild.ToString().ToLower())"',
        ]
    )


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("script", ["setup.sh", "setup.ps1"])
def test_only_a_checkout_builds_the_pages(tmp_path, script, name):
    shell = "bash" if script == "setup.sh" else PWSH
    if not shell or (script == "setup.sh" and os.name == "nt"):
        pytest.skip(f"no shell for {script} here")
    files, old, local, build = CASES[name]
    frontend = tmp_path / "studio/frontend"
    for file in ["studio/frontend/dist/index.html", *files]:
        path = tmp_path / file
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_text("x")
    for folder in old:
        for path in [*(frontend / folder).rglob("*"), frontend / folder]:
            os.utime(path, (OLD, OLD))
    code = tmp_path / f"block{Path(script).suffix}"
    code.write_text(_sh() if script == "setup.sh" else _ps1(), encoding = "utf-8")
    env = {
        **os.environ,
        "SCRIPT_DIR": str(tmp_path / "studio"),
        "REPO_ROOT": str(tmp_path),
        "STUDIO_LOCAL_INSTALL": local,
        "_FRONTEND_BUILD_MARK": str(frontend / ".unsloth-build.local"),
    }
    env.pop("SKIP_STUDIO_FRONTEND", None)
    run = [shell, str(code)] if script == "setup.sh" else [shell, "-NoProfile", "-File", str(code)]
    start = subprocess.run if script == "setup.sh" else run_pwsh
    done = start(run, env = env, capture_output = True, text = True, timeout = 120)
    assert done.stdout.split() == [f"build={str(build).lower()}"], done.stdout + done.stderr
