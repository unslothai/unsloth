# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Source builds configure llama.cpp examples in before building the DiffusionGemma visual server."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

# All pwsh spawns go through run_pwsh: parallel startups race on the shared cache and SIGABRT.
from unsloth_pwsh_runner import run_pwsh

_STUDIO = Path(__file__).resolve().parents[2]
_SETUP_SH = _STUDIO / "setup.sh"
_SETUP_PS1 = _STUDIO / "setup.ps1"
_TARGET = "llama-diffusion-gemma-visual-server"


def _sh_calls(configure_rc: int) -> list[str]:
    text = _SETUP_SH.read_text(encoding = "utf-8")
    m = re.search(r"^_build_diffusion_visual_server\(\) \{.*?^\}", text, re.DOTALL | re.MULTILINE)
    assert m, "_build_diffusion_visual_server not found in setup.sh"
    harness = (
        "set -euo pipefail\n_BUILD_TMP=/src\nNCPU=2\n"
        'run_quiet_no_exit() { shift; printf "%s\\n" "$*"; '
        f'case "$*" in *EXAMPLES=ON*) return {configure_rc};; esac; }}\n'
        f"{m.group(0)}\n_build_diffusion_visual_server\necho done\n"
    )
    out = subprocess.run(["bash", "-c", harness], capture_output = True, text = True, check = True)
    return out.stdout.splitlines()


_needs_bash = pytest.mark.skipif(
    os.name == "nt" or shutil.which("bash") is None,
    reason = "setup.sh never runs on Windows, whose PATH bash may be the WSL stub",
)


@_needs_bash
def test_setup_sh_configures_examples_before_building_the_target():
    calls = _sh_calls(0)
    assert calls[0] == "cmake -S /src -B /src/build -DLLAMA_BUILD_EXAMPLES=ON"
    assert calls[1].startswith("cmake --build /src/build") and f"--target {_TARGET}" in calls[1]
    assert calls[2] == "done"


@_needs_bash
def test_setup_sh_skips_the_target_when_examples_fail_to_configure():
    assert _sh_calls(1) == ["cmake -S /src -B /src/build -DLLAMA_BUILD_EXAMPLES=ON", "done"]


def test_setup_sh_builds_the_target_last_on_every_source_build_path():
    text = _SETUP_SH.read_text(encoding = "utf-8")
    sites = [m.start() for m in re.finditer(r"^\s+_build_diffusion_visual_server\b", text, re.M)]
    assert len(sites) == 2
    for site in sites:
        block = text[text.rfind("\n\n", 0, site) : site]
        assert "--target llama-bench" in block
    assert text.count(f"--target {_TARGET}") == 1  # only inside the helper


def _ps1_calls(configure_rc: int) -> list[str]:
    text = _SETUP_PS1.read_text(encoding = "utf-8")
    m = re.search(
        r"    # -- Step F: Build the DiffusionGemma visual server.*?\n    }\n", text, re.DOTALL
    )
    assert m, "the DiffusionGemma step not found in setup.ps1"
    script = (
        "$BuildOk = $true; $LlamaCppDir = '/src'; $BuildDir = '/src/build'; $NumCpu = 2\n"
        "function cmake { Write-Host ($args -join ' ')\n"
        f"  $global:LASTEXITCODE = $(if ($args -contains '-DLLAMA_BUILD_EXAMPLES=ON') {{ {configure_rc} }} else {{ 0 }}) }}\n"
        f"{m.group(0)}"
    )
    out = run_pwsh(
        ["pwsh", "-NoProfile", "-Command", script], capture_output = True, text = True, check = True
    )
    return out.stdout.splitlines()


@pytest.mark.skipif(shutil.which("pwsh") is None, reason = "pwsh unavailable")
@pytest.mark.parametrize("configure_rc, builds", [(0, True), (1, False)])
def test_setup_ps1_builds_the_target_only_after_examples_configure(configure_rc, builds):
    calls = _ps1_calls(configure_rc)
    assert calls[0] == "-S /src -B /src/build -DLLAMA_BUILD_EXAMPLES=ON"
    assert any(f"--target {_TARGET}" in c for c in calls[1:]) is builds


def test_setup_ps1_builds_the_target_after_llama_bench():
    text = _SETUP_PS1.read_text(encoding = "utf-8")
    assert text.index("--target llama-bench") < text.index(f"--target {_TARGET}")
    assert text.count(f"--target {_TARGET}") == 1
