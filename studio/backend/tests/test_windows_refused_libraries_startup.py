# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
import subprocess
import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
CALL = "survive_refused_windows_libraries()"


def test_installs_unsloths_module_without_importing_unsloth():
    code = (
        "import sys, ctypes\n"
        "from importlib.machinery import ExtensionFileLoader as E\n"
        "from utils.subprocess_compat import survive_refused_windows_libraries as survive\n"
        "before = E.create_module\n"
        "real = sys.platform\n"
        "sys.platform = 'linux'; survive(); assert E.create_module is before\n"
        "sys.platform = 'win32'; survive(); after = E.create_module; survive()\n"
        "sys.platform = real\n"
        "assert after is not before and E.create_module is after\n"
        "assert not {'unsloth', 'torch', 'transformers'} & set(sys.modules)\n"
        "assert sum(hasattr(f, 'unsloth_without_scipy') for f in sys.meta_path) == 1\n"
        "import _decimal, select; print('ok')\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd = BACKEND,
        env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(BACKEND), str(BACKEND.parents[1])]),
        },
        capture_output = True,
        text = True,
        timeout = 120,
    )
    assert done.returncode == 0 and done.stdout.strip() == "ok", done.stderr


@pytest.mark.parametrize("state, left_out", [(1, True), (0, False), (2, False)])
def test_smart_app_control_leaves_scipy_of_an_older_install_out(state, left_out):
    """State 2 is the evaluation mode: it refuses nothing."""
    code = f"""if True:
        import contextlib, sys, types
        sys.modules["winreg"] = types.SimpleNamespace(
            HKEY_LOCAL_MACHINE = 0,
            OpenKey = lambda *a: contextlib.nullcontext(),
            QueryValueEx = lambda key, name: ({state}, 4),
        )
        from utils.subprocess_compat import survive_refused_windows_libraries as survive
        real, sys.platform = sys.platform, "win32"
        survive()
        sys.platform = real
        names = ("scipy", "sklearn", "numba", "librosa")
        assert [name in sys.modules for name in names] == [{left_out}] * 4
        assert not any(sys.modules.get(name) for name in names)
    """
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd = BACKEND,
        env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(BACKEND), str(BACKEND.parents[1])]),
        },
        capture_output = True,
        text = True,
        timeout = 120,
    )
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize(
    "file, before",
    [
        ("main.py", "\nimport functools\n"),
        ("utils/native_path_leases.py", "import_module(target), function_name)"),
        ("hub/workers/hf_download.py", "\nfrom hub.utils.snapshot_filters import"),
    ],
)
def test_every_process_installs_it_before_its_native_imports(file, before):
    source = (BACKEND / file).read_text(encoding = "utf-8")
    assert source.index(CALL) < source.index(before)
