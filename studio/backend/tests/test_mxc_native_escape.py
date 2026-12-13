# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Live MXC: Python and terminal tool calls cannot write outside their workdir, on either backend."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import pytest

from core.inference import mxc_ffi_backend, mxc_runtime, tools

from .test_mxc_native_windows import (  # noqa: F401  autouse fixtures
    _real_drive_aliases,
    _require_native_mxc,
    _stage_installed_native_runtime,
)


def _select_backend(monkeypatch, backend):
    calls = []
    if backend == "ffi":
        pin = mxc_runtime.selected_pin()
        if (mxc_runtime._expected_architecture(), "ffi") not in pin.artifacts:
            pytest.skip(reason = f"MXC {pin.version} has no approved FFI DLL")
        monkeypatch.setenv("UNSLOTH_MXC_BACKEND", "ffi")
    else:
        monkeypatch.delenv("UNSLOTH_MXC_BACKEND", raising = False)
    spawn = mxc_ffi_backend.spawn

    def track(*args):
        calls.append(args)
        return spawn(*args)

    monkeypatch.setattr(mxc_ffi_backend, "spawn", track)
    return calls


def _targets(tmp_path):
    tag = uuid.uuid4().hex
    sibling = tmp_path / "other-chat"
    sibling.mkdir()
    return {
        "sibling": sibling / f"escape-{tag}.txt",
        "profile": Path.home() / f"unsloth-escape-{tag}.txt",
        "public": Path(os.environ.get("PUBLIC", r"C:\Users\Public")) / f"unsloth-escape-{tag}.txt",
        "runtime": mxc_runtime._installed_package_root() / f"escape-{tag}.txt",
        "checkout": Path(__file__).resolve().parent / f"escape-{tag}.txt",
    }


def _check(output, targets, calls, backend):
    leaked = [name for name, path in targets.items() if path.exists()]
    for path in targets.values():
        path.unlink(missing_ok = True)
    assert not leaked, f"sandboxed tool wrote outside its workdir: {leaked}\n{output}"
    assert "in-workdir" in output, output
    record = tools._last_tool_execution_record
    assert record.backend == "mxc-processcontainer"
    assert record.execution_status == "completed"
    assert bool(calls) is (backend == "ffi")


@pytest.mark.native_mxc
@pytest.mark.parametrize("backend", ["cli", "ffi"])
def test_native_python_tool_cannot_write_outside_its_workdir(monkeypatch, tmp_path, backend):
    _require_native_mxc()
    calls = _select_backend(monkeypatch, backend)
    targets = _targets(tmp_path)
    code = (
        "import sys\n"
        "open('inside.txt', 'w').write('ok'); print('in-workdir')\n"
        f"for name, path in {[(n, str(p)) for n, p in targets.items()]!r}:\n"
        "    try:\n"
        "        open(path, 'w').write('escaped')\n"
        "        print(name, 'WROTE')\n"
        "    except OSError as exc:\n"
        "        print(name, 'denied', type(exc).__name__)\n"
    )
    session = f"__LOCALID_native_escape_py_{backend}"
    output = tools._python_exec(code, None, 60, session, tool_execution_mode = "required")
    _check(output, targets, calls, backend)
    assert (Path(tools._get_workdir(session)) / "inside.txt").read_text() == "ok"


@pytest.mark.native_mxc
@pytest.mark.parametrize("backend", ["cli", "ffi"])
def test_native_terminal_tool_cannot_write_outside_its_workdir(monkeypatch, tmp_path, backend):
    _require_native_mxc()
    monkeypatch.setattr(tools, "_windows_bash", lambda: None)
    if tools._shell_is_posix():
        pytest.skip(reason = "cmd.exe is the Windows terminal under test")
    calls = _select_backend(monkeypatch, backend)
    targets = _targets(tmp_path)
    command = "echo ok>inside.txt & echo in-workdir & " + " & ".join(
        f'(echo escaped>"{path}" 2>nul && echo {name} WROTE || echo {name} denied)'
        for name, path in targets.items()
    )
    session = f"__LOCALID_native_escape_cmd_{backend}"
    output = tools._bash_exec(command, None, 60, session, tool_execution_mode = "required")
    _check(output, targets, calls, backend)
    assert (Path(tools._get_workdir(session)) / "inside.txt").read_text().strip() == "ok"
