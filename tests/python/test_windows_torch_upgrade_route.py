# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""install.ps1: a PyPI mirror the installer picked itself must not close the route to the managed torch."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest

from unsloth_pwsh_runner import run_pwsh


INSTALL_PS1 = Path(__file__).resolve().parents[2] / "install.ps1"
CERNET = "https://tuna.mirrors.cernet.edu.cn/pypi/web/simple"


def _extract(pattern: str) -> str:
    match = re.search(pattern, INSTALL_PS1.read_text(encoding = "utf-8"), re.DOTALL | re.MULTILINE)
    assert match is not None, f"installer block not found: {pattern}"
    return match.group(0)


@pytest.mark.skipif(shutil.which("pwsh") is None, reason = "needs pwsh")
@pytest.mark.parametrize(
    ("user_index", "admits"),
    [("", "True"), ("https://mirror.example/simple", "False")],
    ids = ["installer-mirror", "user-index"],
)
def test_only_a_user_index_closes_the_route(tmp_path, user_index, admits):
    metadata = json.dumps({"info": {"requires_dist": ["torch<2.15.0,>=2.4.0"]}})
    functions = "\n".join(
        _extract(rf"^    function {name} \{{.*?^    \}}")
        for name in (
            "Test-UvEnvFlag",
            "Test-MirrorConfigured",
            "Test-RequiresDistAdmitsTorch",
            "Test-PypiUnslothAdmitsTorch",
        )
    )
    # install.ps1's own lines around the fallback, with a fallback that finds PyPI slow.
    call = _extract(r"^(    [$]script:UvIndexByUser = [^\n]*\n)?    Invoke-MirrorFallback$")
    script = f"""
Set-Location -LiteralPath '{tmp_path}'
foreach ($name in 'UV_INDEX_URL', 'UV_INDEX', 'UV_EXTRA_INDEX_URL', 'UV_OFFLINE', 'UV_EXCLUDE_NEWER',
    'UV_EXCLUDE_NEWER_PACKAGE', 'UV_PROJECT', 'UV_WORKING_DIR', 'UV_WORKING_DIRECTORY', 'UV_CONFIG_FILE') {{
    Remove-Item "Env:$name" -ErrorAction SilentlyContinue
}}
$env:UV_NO_CONFIG = '1'
$env:UV_DEFAULT_INDEX = '{user_index}'
{functions}
function Invoke-RestMethod {{ '{metadata}' | ConvertFrom-Json }}
function Invoke-MirrorFallback {{ if (-not $env:UV_DEFAULT_INDEX) {{ $env:UV_DEFAULT_INDEX = '{CERNET}' }} }}
{call}
Test-PypiUnslothAdmitsTorch -Want '2.14.0'
"""
    result = run_pwsh(
        ["pwsh", "-NoProfile", "-NonInteractive", "-Command", script],
        check = True,
        capture_output = True,
        text = True,
    )
    assert result.stdout.strip() == admits
