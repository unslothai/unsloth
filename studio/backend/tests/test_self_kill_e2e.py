# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""#20495 end to end, apart from the guard's unit tests so it also runs (and fails) on a tree without the guard."""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
import textwrap

_BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_full_access_terminal_no_longer_kills_the_server(tmp_path):
    """End to end: a stand-in server runs the reported kill in the Full access Terminal and must survive.
    Windows runs a renamed interpreter copy, so `taskkill /IM` reaches only the stand-in."""
    interpreter, marker = sys.executable, f"unsloth-self-kill-probe-{os.getpid()}"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([_BACKEND, *sys.path])}
    if sys.platform == "win32":
        base = getattr(sys, "_base_executable", sys.executable)
        for dll in glob.glob(os.path.join(os.path.dirname(base), "*.dll")):
            shutil.copy(dll, tmp_path)
        interpreter = str(tmp_path / f"{marker}.exe")
        shutil.copyfile(base, interpreter)
        env["PYTHONHOME"] = sys.base_prefix
        command = f"taskkill //F //IM {marker}.exe"
    else:
        command = f"pkill -f {marker}"
    script = tmp_path / "server.py"
    script.write_text(
        textwrap.dedent(
            f"""
            import os
            os.environ["UNSLOTH_STUDIO_HOME"] = {str(tmp_path / "home")!r}
            from core.inference import tools
            out = tools._bash_exec({command!r}, None, 60, "probe", disable_sandbox = True)
            print("SURVIVED", out.splitlines()[0])
            """
        ),
        encoding = "utf-8",
    )
    result = subprocess.run(
        [interpreter, str(script), marker],
        cwd = _BACKEND,
        env = env,
        capture_output = True,
        text = True,
        timeout = 300,
    )
    assert result.returncode == 0, (result.returncode, result.stdout[-2000:], result.stderr[-2000:])
    assert "SURVIVED Blocked: this command would also stop Unsloth Studio itself" in result.stdout
