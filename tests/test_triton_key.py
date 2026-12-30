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
        PYTHONDONTWRITEBYTECODE = "1",
        **{"XDG_CACHE_HOME": str(tmp_path / "cache"), **env},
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


@pytest.mark.parametrize("file", ["_C/libtriton.so", "language/core.py"])
def test_a_file_system_that_repeats_every_stat_still_gives_a_new_key(triton, tmp_path, file):
    # Windows has no change time, read-only images number their files anew: only the content differs.
    script = (
        "import os\n"
        "same = lambda real: lambda *a, **k: (lambda s: type('S', (), dict(st_mode = s.st_mode, st_size = s.st_size, "
        "st_mtime_ns = 1, st_ctime_ns = 1, st_ino = 1)))(real(*a, **k))\n"
        "os.stat, os.fstat = same(os.stat), same(os.fstat)\n"
    ) + _SCRIPT.replace("import importlib,", "import functools, hashlib, importlib,", 1)
    (triton / file).write_bytes(b"# one" + b" " * 9000)
    assert _run(triton, tmp_path, script)[1] == 1
    assert _run(triton, tmp_path, script)[1] == 0
    (triton / file).write_bytes(b"# two" + b" " * 9000)
    assert _run(triton, tmp_path, script)[1] == 1


def test_an_update_while_the_key_is_computed_is_not_kept(triton, tmp_path):
    cache = triton / "runtime" / "cache.py"
    cache.write_text(
        _CACHE.replace(
            "    hashed.append(1)\n",
            "    hashed.append(1)\n    open(os.path.join(os.path.dirname(__file__), 'new.py'), 'a').close()\n",
        )
    )
    assert _run(triton, tmp_path)[1] == 1
    assert not list((tmp_path / "cache").rglob("*.json"))
    assert _run(triton, tmp_path)[1] == 1 and _run(triton, tmp_path)[1] == 0


def test_many_processes_at_once_and_nothing_private_is_written(triton, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(8) as pool:
        keys = {x[0] for x in pool.map(lambda _: _run(triton, tmp_path), range(8))}
    assert len(keys) == 1
    (stored,) = (tmp_path / "cache" / "unsloth" / "import_index").iterdir()
    text = stored.read_text()
    kept = json.loads(text)
    assert set(kept) == {"signature", "key"} and len(kept["signature"]) == 64
    assert tmp_path.name not in text and "triton" not in text.replace(kept["key"], "")


@pytest.mark.skipif(os.name == "nt", reason = "Windows finds the home folder without HOME")
def test_without_a_home_nothing_is_written_to_the_working_folder(triton, tmp_path):
    script = "import os\nos.path.expanduser = lambda path: path\n" + _SCRIPT
    work = tmp_path / "work"
    work.mkdir()
    assert _run(triton, work, script, XDG_CACHE_HOME = "")[1] == 1
    assert not list(work.iterdir())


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
