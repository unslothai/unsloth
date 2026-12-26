# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A script or notebook without a visible window keeps the fast cores: `import unsloth` asks Windows for them."""

import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason = "calls the Windows API")

CODE = """
import unsloth
from studio.backend.utils import windows_power as P
dll = P._kernel32()
print("SPEED", P._controlled(dll, dll.GetCurrentProcess()), P.saving_power())
"""


@pytest.mark.parametrize("switch", ["", "0"])
def test_import_unsloth_asks_for_the_fast_cores(switch):
    environment = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_")}
    if switch:
        environment["UNSLOTH_WIN_NO_POWER_THROTTLE"] = switch
    run = subprocess.run(
        [sys.executable, "-c", CODE],
        env = environment,
        capture_output = True,
        text = True,
        encoding = "utf-8",
        errors = "replace",
        timeout = 900,
        creationflags = subprocess.CREATE_NO_WINDOW,
    )
    line = [x.split()[1:] for x in run.stdout.splitlines() if x.startswith("SPEED")]
    assert line, run.stdout[-2000:] + run.stderr[-3000:]
    asked, on_battery = (x == "True" for x in line[0])
    assert asked is (not switch and not on_battery)
