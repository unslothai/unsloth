# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""unsloth/_windows_clean_exit.py: the guard option behind the crash at the end of Python is off, once it loads."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "unsloth" / "_windows_clean_exit.py"

RUN = """
import importlib.util, json, sys
def load(name):
    spec = importlib.util.spec_from_file_location(name, sys.argv[1])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
def finders():
    return sum(bool(getattr(f, "_unsloth_clean_exit", False)) for f in sys.meta_path)
real, sys.platform = sys.platform, sys.argv[2]
out = {}
"""


def run(
    code,
    platform = "win32",
    folder = None,
):
    done = subprocess.run(
        [sys.executable, "-c", RUN + code, str(MODULE), platform],
        capture_output = True,
        text = True,
        cwd = folder,
        timeout = 600,
    )
    lines = [line[4:] for line in done.stdout.splitlines() if line.startswith("OUT ")]
    assert lines, done.stderr[-3000:]
    return json.loads(lines[-1])


@pytest.fixture
def old_torch(tmp_path):
    folder = tmp_path / "torch" / "_dynamo"
    folder.mkdir(parents = True)
    (tmp_path / "torch" / "__init__.py").write_text("__version__ = '2.11.0+rocm7.14.0'\n")
    (folder / "__init__.py").write_text("from . import config\n")
    (folder / "config.py").write_text("use_recursive_dict_tags_for_guards = True\nother = True\n")
    return tmp_path


LATER = """
out["installed"] = [load("one").install(), load("two").install()]
out["loaded"] = "torch" in sys.modules
out["finders"] = finders()
import torch._dynamo
config = torch._dynamo.config
out["option"], out["other"] = config.use_recursive_dict_tags_for_guards, config.other
out["left"] = finders()
import copy, pickle
pickle.dumps(copy.deepcopy(config.__spec__))
out["loaders"] = [type(config.__spec__.loader).__module__, type(config.__loader__).__module__]
print("OUT " + json.dumps(out))
"""


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_the_option_is_off_once_the_compiler_loads(old_torch, platform):
    windows = platform == "win32"
    assert run(LATER, platform, old_torch) == {
        "installed": [windows, windows],
        "loaded": False,
        "finders": int(windows),
        "option": not windows,
        "other": True,
        "left": 0,
        "loaders": ["_frozen_importlib_external"] * 2,
    }


@pytest.mark.parametrize("version, on", [("2.9.1", False), ("2.12.0", True), ("3.1.0a0", True)])
def test_only_the_versions_that_crash(old_torch, version, on):
    (old_torch / "torch" / "__init__.py").write_text(f"__version__ = '{version}'\n")
    assert run(LATER, folder = old_torch)["option"] is on


def test_it_also_works_after_the_compiler_loaded(old_torch):
    code = """
import torch._dynamo.config as config
out["before"] = config.use_recursive_dict_tags_for_guards
load("one").install()
print("OUT " + json.dumps([out["before"], config.use_recursive_dict_tags_for_guards, finders()]))
"""
    assert run(code, folder = old_torch) == [True, False, 0]


def test_the_real_torch_still_compiles():
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "compile"):
        pytest.skip("this torch build has no torch.compile, so it never loads the option")
    code = """
load("one").install()
sys.platform = real
import torch
f = torch.compile(lambda x: x * 2 + 1, backend = "eager")
y = f(torch.ones(3)).tolist()
config = sys.modules["torch._dynamo.config"]
print("OUT " + json.dumps([y, getattr(config, "use_recursive_dict_tags_for_guards", False), finders()]))
"""
    assert run(code) == [[3.0, 3.0, 3.0], False, 0]


def test_unsloth_and_studio_install_it_before_torch():
    init = (ROOT / "unsloth" / "__init__.py").read_text(encoding = "utf-8")
    assert init.index("_close_python_cleanly()") < init.index("_configure_amdgpu_ids()")
    compat = (ROOT / "studio" / "backend" / "utils" / "subprocess_compat.py").read_text(
        encoding = "utf-8"
    )
    body = compat[compat.index("def survive_refused_windows_libraries") :]
    assert '"_windows_clean_exit"' in body
