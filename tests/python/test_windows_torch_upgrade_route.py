# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""install.ps1: a PyPI mirror the installer picked itself must not close the route to the managed torch."""

from __future__ import annotations

import gzip
import json
import re
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from unsloth_pwsh_runner import run_pwsh


INSTALL_PS1 = Path(__file__).resolve().parents[2] / "install.ps1"
CERNET = "https://tuna.mirrors.cernet.edu.cn/pypi/web/simple"
POWERSHELLS = [shell for shell in ("pwsh", "powershell") if shutil.which(shell)]
needs_powershell = pytest.mark.skipif(not POWERSHELLS, reason = "PowerShell is unavailable")


def _extract(pattern: str) -> str:
    match = re.search(pattern, INSTALL_PS1.read_text(encoding = "utf-8"), re.DOTALL | re.MULTILINE)
    assert match is not None, f"installer block not found: {pattern}"
    return match.group(0)


def _function(name: str) -> str:
    return _extract(rf"^    function {name} \{{.*?^    \}}")


def _run(shell: str, script: str) -> str:
    result = run_pwsh(
        [shell, "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output = True,
        text = True,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


@needs_powershell
@pytest.mark.parametrize("shell", POWERSHELLS)
@pytest.mark.parametrize(
    ("user_index", "probed", "mirror_answers", "expected"),
    [
        ("", "", True, "True"),
        (CERNET, "1", True, "True"),
        ("", "", False, "False neither the PyPI mirror nor PyPI answered"),
        (
            "https://mirror.example/simple",
            "",
            True,
            "False uv is set to use your own package index",
        ),
        (
            "https://mirror.example/simple",
            "1",
            True,
            "False uv is set to use your own package index",
        ),
        (CERNET, "", True, "False uv is set to use your own package index"),
        (CERNET, "user", True, "False uv is set to use your own package index"),
    ],
    ids = [
        "installer-mirror",
        "mirror-inherited-from-an-installer",
        "nothing-answers",
        "user-index",
        "user-index-inherited",
        "same-mirror-set-by-user",
        "same-mirror-set-by-user-inherited",
    ],
)
def test_only_a_user_index_closes_the_route(
    tmp_path, shell, user_index, probed, mirror_answers, expected
):
    metadata = json.dumps({"info": {"requires_dist": ["torch<2.15.0,>=2.4.0"]}})
    functions = "\n".join(
        _function(name)
        for name in (
            "Test-UvEnvFlag",
            "Test-MirrorConfigured",
            "Get-TorchRequirementHere",
            "Test-RequiresDistAdmitsTorch",
            "Test-PypiUnslothAdmitsTorch",
        )
    )
    # install.ps1's own lines around the fallback, with a fallback that finds PyPI slow.
    call = _extract(
        r"^(    [$]pickedIndex = [^\n]*\n(    [^\n]*\n){3})?    Invoke-MirrorFallback(\n    #[^\n]*\n    if [^\n]*PROBED[^\n]*)?$"
    )
    script = f"""
Set-Location -LiteralPath '{tmp_path}'
foreach ($name in 'UV_INDEX_URL', 'UV_INDEX', 'UV_EXTRA_INDEX_URL', 'UV_OFFLINE', 'UV_EXCLUDE_NEWER',
    'UV_EXCLUDE_NEWER_PACKAGE', 'UV_PROJECT', 'UV_WORKING_DIR', 'UV_WORKING_DIRECTORY', 'UV_CONFIG_FILE',
    'UNSLOTH_PYPI_JSON_URL') {{
    Remove-Item "Env:$name" -ErrorAction SilentlyContinue
}}
$env:UV_NO_CONFIG = '1'
$env:UV_DEFAULT_INDEX = '{user_index}'
$env:_UNSLOTH_MIRROR_PROBED = '{probed}'
{functions}
# pypi.org is blocked; only the mirror's file that follows PyPI can answer.
function Get-UnslothReleaseJson {{ param($Url)
    if ('{mirror_answers}' -ne 'True' -or $Url -ne '{CERNET.removesuffix("simple")}json/unsloth') {{ throw 'blocked' }}
    '{metadata}' | ConvertFrom-Json
}}
function Invoke-MirrorFallback {{ if (-not $env:_UNSLOTH_MIRROR_PROBED) {{ $env:_UNSLOTH_MIRROR_PROBED = '1' }}; if (-not $env:UV_DEFAULT_INDEX) {{ $env:UV_DEFAULT_INDEX = '{CERNET}' }} }}
{call}
"$(Test-PypiUnslothAdmitsTorch -Want '2.14.0') $script:TorchRouteClosed".Trim()
$env:_UNSLOTH_MIRROR_PROBED
"""
    owner = "user" if "your own" in expected else "1"
    assert _run(shell, script).splitlines() == [expected, owner]


class _Release(BaseHTTPRequestHandler):
    """/moved redirects, /trickle never ends, anything else answers only a compressed, named request."""

    def do_GET(self):
        if self.path == "/moved":
            self.send_response(302)
            self.send_header("Location", "/json")
            self.end_headers()
            return
        named = self.headers["User-Agent"] == "unsloth-installer"
        self.send_response(
            200 if named and "gzip" in self.headers.get("Accept-Encoding", "") else 403
        )
        if self.path == "/trickle":
            self.end_headers()
            try:
                for _ in range(100):
                    self.wfile.write(b" ")
                    self.wfile.flush()
                    time.sleep(0.2)
            except OSError:
                pass
            return
        self.send_header("Content-Encoding", "gzip")
        self.end_headers()
        self.wfile.write(gzip.compress(b'{"info": {"version": "2026.12.16"}}'))

    def log_message(self, *args):
        pass


@needs_powershell
@pytest.mark.parametrize("shell", POWERSHELLS)
def test_the_release_is_fetched_compressed_and_in_bounded_time(shell):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Release)
    server.daemon_threads = True
    threading.Thread(target = server.serve_forever, daemon = True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    script = f"""
{_function("Get-UnslothReleaseJson")}
(Get-UnslothReleaseJson -Url '{base}/moved').info.version
$clock = [System.Diagnostics.Stopwatch]::StartNew()
try {{ $null = Get-UnslothReleaseJson -Url '{base}/trickle' -Seconds 2; 'answered' }} catch {{ 'gave up' }}
$clock.Elapsed.TotalSeconds -lt 10
"""
    try:
        assert _run(shell, script).split() == ["2026.12.16", "gave", "up", "True"]
    finally:
        server.shutdown()
        server.server_close()
