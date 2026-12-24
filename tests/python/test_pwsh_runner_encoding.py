# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""run_pwsh must round-trip text: PowerShell 5.1 writes OEM code page, pwsh 7 writes UTF-8."""

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "_shared"))

from unsloth_pwsh_runner import _UTF8_PROLOGUE, _agree_on_utf8, pwsh_env, run_pwsh  # noqa: E402

# pwsh and Windows PowerShell disagree on redirected pipe encoding, so test both.
POWERSHELLS = [p for p in (shutil.which("pwsh"), shutil.which("powershell")) if p]

# One char per width: 1 vs 2 bytes, no code-page mapping, and a UTF-16 surrogate pair.
SAMPLES = {
    "latin1": "käffee",
    "cjk": "中文",
    "astral": "\U0001f600",
    "mixed": "café 中 \U0001f600",
}


@pytest.mark.skipif(not POWERSHELLS, reason = "PowerShell is unavailable")
@pytest.mark.parametrize("shell", POWERSHELLS)
@pytest.mark.parametrize("name", sorted(SAMPLES), ids = sorted(SAMPLES))
def test_a_non_ascii_string_survives_the_round_trip(shell: str, name: str):
    """Built from code points so the script stays ASCII, else it would test -Command encoding instead."""
    text = SAMPLES[name]
    literal = " + ".join(f"[char]::ConvertFromUtf32({ord(c)})" for c in text)
    done = run_pwsh(
        [
            shell,
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            f"Write-Output ('<' + {literal} + '>')",
        ],
        check = True,
        capture_output = True,
        text = True,
        timeout = 60,
    )
    out = done.stdout
    assert out[out.index("<") + 1 : out.rindex(">")] == text


@pytest.mark.skipif(not POWERSHELLS, reason = "PowerShell is unavailable")
@pytest.mark.parametrize("shell", POWERSHELLS)
def test_the_prologue_adds_no_bom(shell: str):
    """The UTF-8 encoding we set must have no BOM, or every caller sees a stray U+FEFF first."""
    done = run_pwsh(
        [shell, "-NoProfile", "-NonInteractive", "-Command", "Write-Output 'plain'"],
        check = True,
        capture_output = True,
        text = True,
        timeout = 60,
    )
    assert done.stdout.startswith("plain"), repr(done.stdout)


@pytest.mark.skipif(not POWERSHELLS, reason = "PowerShell is unavailable")
@pytest.mark.parametrize("shell", POWERSHELLS)
def test_without_the_fix_the_same_string_does_not_survive(shell: str):
    """Old call may pass on UTF-8 consoles, but must then match the fix; the fix must be right."""
    script = "Write-Output ('<' + [char]::ConvertFromUtf32(0x00e4) + '>')"
    argv = [shell, "-NoProfile", "-NonInteractive", "-Command", script]
    # pwsh_env, not run_pwsh: the control must call pwsh as call sites did before the prologue.
    old = subprocess.run(argv, capture_output = True, text = True, timeout = 60, env = pwsh_env()).stdout
    new = run_pwsh(argv, check = True, capture_output = True, text = True, timeout = 60).stdout
    assert new[new.index("<") + 1 : new.rindex(">")] == "ä"
    if "ä" in old:
        assert old.strip() == new.strip()


@pytest.mark.skipif(not POWERSHELLS, reason = "PowerShell is unavailable")
@pytest.mark.parametrize("shell", POWERSHELLS)
def test_a_test_id_too_long_for_one_variable_does_not_stop_the_shell(shell: str):
    env = {**os.environ, "PYTEST_CURRENT_TEST": "x" * 140_000}
    argv = [shell, "-NoProfile", "-NonInteractive", "-Command", "Write-Output 'started'"]
    done = run_pwsh(argv, check = True, capture_output = True, text = True, timeout = 60, env = env)
    assert done.stdout.strip() == "started"
    assert len(env["PYTEST_CURRENT_TEST"]) == 140_000


def test_a_command_script_is_prefixed_once():
    kwargs = {"text": True}
    argv = _agree_on_utf8(["pwsh", "-Command", "Write-Output 1"], kwargs)
    assert argv[-1] == _UTF8_PROLOGUE + "Write-Output 1"
    assert kwargs["encoding"] == "utf-8"


def test_the_call_sites_own_list_is_not_written_to():
    """A caller that reuses its argv, or reports it on failure, must see what it built."""
    original = ["pwsh", "-Command", "Write-Output 1"]
    argv = _agree_on_utf8(original, {"text": True})
    assert original == ["pwsh", "-Command", "Write-Output 1"]
    assert argv is not original


@pytest.mark.parametrize(
    ("kwargs", "why"),
    [
        ({}, "bytes mode: the caller decodes, and a prologue would change the bytes"),
        ({"text": False}, "the same, spelled out"),
        ({"text": True, "encoding": "cp1252"}, "an encoding the caller chose is the answer"),
        ({"text": True, "encoding": "latin-1"}, "the same for one that cannot fail"),
    ],
    ids = ["bytes", "text-false", "explicit-cp1252", "explicit-latin1"],
)
def test_a_caller_that_already_decided_is_left_alone(kwargs, why):
    before = dict(kwargs)
    argv = _agree_on_utf8(["pwsh", "-Command", "Write-Output 1"], kwargs)
    assert argv[-1] == "Write-Output 1", why
    assert kwargs == before, why


@pytest.mark.parametrize("spelling", ["utf-8", "utf8", "UTF-8", "utf_8", "U8", "cp65001"])
def test_a_caller_that_asked_for_utf8_still_gets_the_writing_end(spelling):
    """The half-fix this replaces. Naming the decode alone is what turns 5.1's OEM byte into
    a decode error inside subprocess's reader thread and a silent `stdout is None`, so the
    call sites that already spell it must pick up the prologue rather than be skipped."""
    kwargs = {"text": True, "encoding": spelling}
    argv = _agree_on_utf8(["pwsh", "-Command", "Write-Output 1"], kwargs)
    assert argv[-1] == _UTF8_PROLOGUE + "Write-Output 1"
    assert kwargs["encoding"] == "utf-8"


def test_errors_alone_does_not_count_as_choosing_an_encoding():
    kwargs = {"text": True, "errors": "replace"}
    argv = _agree_on_utf8(["pwsh", "-Command", "Write-Output 1"], kwargs)
    assert argv[-1] == _UTF8_PROLOGUE + "Write-Output 1"
    assert kwargs == {"text": True, "errors": "replace", "encoding": "utf-8"}


@pytest.mark.parametrize(
    "argv",
    [
        ["pwsh", "-NoProfile", "-File", "script.ps1"],
        ["pwsh", "-NoProfile"],
        ["pwsh", "-NoProfile", "-Command"],
    ],
    ids = ["-File", "no-command", "trailing-command"],
)
def test_an_invocation_with_no_script_string_still_gets_the_decode_half(argv):
    """With -File there is no string to prepend to; only the UTF-8 decode half applies."""
    kwargs = {"text": True}
    assert _agree_on_utf8(list(argv), kwargs) == argv
    assert kwargs["encoding"] == "utf-8"
