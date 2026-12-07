# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-Present the Unsloth team. See /studio/LICENSE.AGPL-3.0

import importlib.util
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest


DOCKER = Path(__file__).resolve().parents[2] / "docker"
IMPORT_PROBE = """
import sys

compiled = []

def record_compile(event, args):
    if event == "compile" and args[1].endswith("uncached_demo.py"):
        compiled.append(args[1])

sys.addaudithook(record_compile)
import uncached_demo
print(uncached_demo.VALUE, len(compiled))
"""


@pytest.mark.parametrize(
    "filename", ["Dockerfile", "Dockerfile.rocm", "Dockerfile.studio", "Dockerfile.studio-rocm"]
)
def test_docker_build_caches_imports(filename, tmp_path):
    dockerfile = (DOCKER / filename).read_text(encoding = "utf-8")
    recipe = dockerfile.replace("\\\n", " ")
    compileall = re.search(r"-m compileall .*?(?=\s+\|\|)", recipe)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("PYTHONPYCACHEPREFIX", None)
    source = tmp_path / "uncached_demo.py"
    source.write_text("VALUE = 1\n", encoding = "utf-8")
    cache = Path(importlib.util.cache_from_source(str(source)))

    if compileall:
        args = shlex.split(compileall.group())
        subprocess.run([sys.executable, *args[:-1], str(tmp_path)], env = env, check = True)

    def import_result():
        return subprocess.check_output(
            [sys.executable, "-c", IMPORT_PROBE],
            cwd = tmp_path,
            env = env,
            text = True,
        ).strip()

    assert import_result() == "1 0"
    original = cache.read_bytes()
    assert int.from_bytes(original[4:8], "little") == 3

    stamp = source.stat()
    source.write_text("VALUE = 2\n", encoding = "utf-8")
    os.utime(source, ns = (stamp.st_atime_ns, stamp.st_mtime_ns))
    assert import_result() == "2 1"
    assert cache.read_bytes() == original
