# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""The conftest torch-mode guard must be inert when torch is absent or blocked (sys.modules["torch"] = None)."""

import subprocess
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent


@pytest.mark.parametrize("blocked", [True, False])
def test_guard_is_inert_without_torch(tmp_path, blocked):
    probe = tmp_path / "test_probe.py"
    probe.write_text("def test_probe():\n    assert True\n")
    prelude = "sys.modules['torch'] = None\n" if blocked else "sys.modules.pop('torch', None)\n"
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(TESTS)!r})\n"
        + prelude
        + "import pytest\n"
        + f"sys.exit(pytest.main(['-q', '-p', 'no:cacheprovider', '-p', 'conftest', '--rootdir', {str(tmp_path)!r}, {str(probe)!r}]))\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output = True, text = True, timeout = 300)
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0 and "1 passed" in out, out[-3000:]
