# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

UNSLOTH = Path(__file__).resolve().parents[1] / "unsloth"

_CACHE = """
import functools, hashlib, os
__version__ = "3.8.0"
hashed = []

@functools.lru_cache()
def triton_key():
    hashed.append(1)
    library = os.path.join(os.path.dirname(os.path.dirname(__file__)), "_C", "libtriton.so")
    with open(library, "rb") as file:
        return __version__ + hashlib.sha256(file.read()).hexdigest()
"""

_SCRIPT = """
import importlib, json, sys, types
package = types.ModuleType("u"); package.__path__ = [sys.argv[1]]; sys.modules["u"] = package
importlib.import_module("u._triton_key").install()
import triton.runtime.cache as cache, triton.runtime.autotuner as autotuner, triton.compiler.compiler as compiler
assert cache.triton_key is autotuner.triton_key is compiler.triton_key
keys = {cache.triton_key(), autotuner.triton_key()}
assert len(keys) == 1
print("RESULT " + json.dumps([keys.pop(), len(cache.hashed), hasattr(cache.triton_key, "cache_clear")]))
"""


@pytest.fixture
def triton(tmp_path):
    folder = tmp_path / "site" / "triton"
    for name in ("_C", "backends", "compiler", "language", "runtime"):
        (folder / name).mkdir(parents = True)
        (folder / name / "__init__.py").write_text("")
    (folder / "__init__.py").write_text("")
    (folder / "_C" / "libtriton.so").write_bytes(b"one")
    (folder / "runtime" / "cache.py").write_text(_CACHE)
    (folder / "runtime" / "autotuner.py").write_text("from .cache import triton_key\n")
    (folder / "compiler" / "compiler.py").write_text("from ..runtime.cache import triton_key\n")
    return folder


def _run(
    triton,
    tmp_path,
    script = _SCRIPT,
    **env,
):
    env = dict(
        os.environ,
        PYTHONPATH = str(triton.parent),
        XDG_CACHE_HOME = str(tmp_path / "cache"),
        PYTHONDONTWRITEBYTECODE = "1",
        **env,
    )
    out = subprocess.run(
        [sys.executable, "-c", script, str(UNSLOTH)],
        env = env,
        cwd = tmp_path,
        capture_output = True,
        text = True,
        timeout = 600,
    )
    assert out.returncode == 0, out.stderr[-3000:]
    return json.loads(out.stdout.splitlines()[-1][len("RESULT ") :])


def test_the_second_process_does_not_read_the_installation(triton, tmp_path):
    key, hashed, lru = _run(triton, tmp_path)
    assert hashed == 1 and lru and key.startswith("3.8.0")
    assert _run(triton, tmp_path) == [key, 0, True]


def test_a_new_library_gives_a_new_key_even_with_the_old_size_and_date(triton, tmp_path):
    key, _, _ = _run(triton, tmp_path)
    library = triton / "_C" / "libtriton.so"
    stat = os.stat(library)
    fresh = library.with_name("fresh")
    fresh.write_bytes(b"two")
    os.utime(fresh, ns = (stat.st_atime_ns, stat.st_mtime_ns))
    os.replace(fresh, library)
    other, hashed, _ = _run(triton, tmp_path)
    assert hashed == 1 and other != key


@pytest.mark.parametrize("content", ["", "[]", '{"signature": 1, "key": 2}', "\x00"])
def test_a_broken_file_is_replaced(triton, tmp_path, content):
    key, _, _ = _run(triton, tmp_path)
    (stored,) = (tmp_path / "cache" / "unsloth" / "import_index").glob("triton-*.json")
    stored.write_text(content)
    assert _run(triton, tmp_path) == [key, 1, True]
    assert _run(triton, tmp_path) == [key, 0, True]


def test_without_a_writable_cache_and_when_switched_off(triton, tmp_path):
    key, _, _ = _run(triton, tmp_path, UNSLOTH_IMPORT_INDEX = "0")
    assert not (tmp_path / "cache").exists()
    (tmp_path / "cache").write_text("a file, not a folder")
    assert _run(triton, tmp_path) == [key, 1, True]


def test_the_key_of_the_installed_triton_is_unchanged(tmp_path):
    pytest.importorskip("triton")
    script = """
import importlib, json, sys, types
package = types.ModuleType("u"); package.__path__ = [sys.argv[1]]; sys.modules["u"] = package
importlib.import_module("u._triton_key").install()
from triton.compiler import compiler
from triton.runtime import cache
key = getattr(cache, "triton_key", None) or compiler.triton_key
print("RESULT " + json.dumps([key.__wrapped__.__closure__ is not None, key() == key.__wrapped__.__wrapped__()]))
"""
    import triton

    folder = Path(triton.__file__).parent
    assert _run(folder, tmp_path, script) == [True, True]
    assert _run(folder, tmp_path, script) == [True, True]
