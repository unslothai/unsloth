# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows-only isolated probe supervisor; invoked through trusted Python -I -S."""
import runpy
from pathlib import Path
import subprocess
import sys


def main():
    if sys.platform != "win32" or len(sys.argv) < 2:
        return 1
    # Load only Studio's stdlib-only lifetime helper from its absolute path.
    lifetime = runpy.run_path(str(Path(__file__).with_name("process_lifetime.py")))
    lifetime["_install_windows_job"]()
    if not lifetime["windows_job_status"]()[0]:
        print("Runtime probe could not establish an isolated process job", file = sys.stderr)
        return 1
    # The worker alone holds a non-inheritable job handle. Closing it on
    # exit or forced termination reaps only this probe and its descendants.
    # Explicitly forward the outer worker's two bounded output handles.
    # Do not rely on platform-specific implicit inheritance or give the
    # selected executable an interactive stdin.
    return subprocess.call(sys.argv[1:], shell = False, stdin = subprocess.DEVNULL,
                           stdout = sys.stdout, stderr = sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
