# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import logging
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

_backend = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, _backend)

from core import _linux_cc

_INSTALL_SCRIPT = Path(__file__).resolve().parents[2] / "install_python_stack.py"
_log = logging.getLogger("test_linux_cc")


# The shim path needs os.getuid and /bin/sh; on Windows the product code never reaches it (test_non_linux_is_a_no_op).
posix_shim = pytest.mark.skipif(os.name == "nt", reason = "writes and runs a POSIX shell shim")


def _which_only(monkeypatch, tools: dict):
    monkeypatch.setattr(_linux_cc.shutil, "which", lambda name: tools.get(name))


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    monkeypatch.delenv("CC", raising = False)
    monkeypatch.delenv(_linux_cc.USER_CC_FALLBACK_ENV, raising = False)
    monkeypatch.setattr(_linux_cc.sys, "platform", "linux")
    monkeypatch.setattr(_linux_cc, "_shim_dirs", lambda: [str(tmp_path / "venv_bin")])
    monkeypatch.setattr(_linux_cc, "_clear_triton_compiler_cache", lambda: None)
    return tmp_path


def _fake_zig(tmp_path: Path) -> str:
    zig = tmp_path / "ziglang" / "zig"
    zig.parent.mkdir(parents = True)
    zig.write_text('#!/bin/sh\necho "zig $*"\n')
    zig.chmod(0o755)
    return str(zig)


@pytest.mark.parametrize("tool", ["gcc", "clang"])
def test_system_compiler_is_left_alone(clean_env, monkeypatch, tool):
    _which_only(monkeypatch, {tool: f"/usr/bin/{tool}", "cc": "/usr/bin/cc"})
    monkeypatch.setattr(_linux_cc, "ziglang_binary", lambda: pytest.fail("zig consulted"))
    assert _linux_cc.ensure_linux_c_compiler(_log) == f"/usr/bin/{tool}"
    assert "CC" not in os.environ


def test_explicit_cc_is_left_alone(clean_env, monkeypatch):
    monkeypatch.setenv("CC", "/opt/my/cc")
    _which_only(monkeypatch, {})
    monkeypatch.setattr(_linux_cc, "ziglang_binary", lambda: pytest.fail("zig consulted"))
    assert _linux_cc.ensure_linux_c_compiler(_log) == "/opt/my/cc"
    assert os.environ["CC"] == "/opt/my/cc"


def test_plain_cc_only_is_named_for_triton(clean_env, monkeypatch):
    _which_only(monkeypatch, {"cc": "/usr/bin/cc"})
    assert _linux_cc.ensure_linux_c_compiler(_log) == "/usr/bin/cc"
    assert os.environ["CC"] == "/usr/bin/cc"


@posix_shim
def test_no_compiler_uses_zig_cc_shim(clean_env, monkeypatch):
    _which_only(monkeypatch, {})
    zig = _fake_zig(clean_env)
    monkeypatch.setattr(_linux_cc, "ziglang_binary", lambda: zig)
    shim = _linux_cc.ensure_linux_c_compiler(_log)
    assert shim == str(clean_env / "venv_bin" / _linux_cc.SHIM_NAME)
    assert os.environ["CC"] == shim
    out = subprocess.run([shim, "-O3", "-shared", "a b.c"], capture_output = True, text = True)
    assert out.returncode == 0
    assert out.stdout.strip() == "zig cc -O3 -shared a b.c"
    mtime = os.stat(shim).st_mtime_ns
    monkeypatch.delenv("CC")
    assert _linux_cc.ensure_linux_c_compiler(_log) == shim
    assert os.stat(shim).st_mtime_ns == mtime


@posix_shim
def test_zig_on_a_headerless_python_warns(clean_env, monkeypatch, caplog):
    _which_only(monkeypatch, {})
    zig = _fake_zig(clean_env)
    monkeypatch.setattr(_linux_cc, "ziglang_binary", lambda: zig)
    monkeypatch.setattr(_linux_cc, "python_headers_present", lambda: False)
    with caplog.at_level(logging.WARNING, logger = "test_linux_cc"):
        assert _linux_cc.ensure_linux_c_compiler(_log)
    assert "Python.h" in caplog.text and "python3-dev" in caplog.text


@posix_shim
def test_shim_quotes_paths_with_quotes(clean_env):
    weird = clean_env / "it's here" / "zig"
    weird.parent.mkdir()
    weird.write_text('#!/bin/sh\necho "ok $*"\n')
    weird.chmod(0o755)
    shim = _linux_cc.write_shim(str(weird), "cc")
    out = subprocess.run([shim, "x"], capture_output = True, text = True)
    assert out.stdout.strip() == "ok cc x"


@posix_shim
def test_unwritable_first_dir_falls_back(clean_env, monkeypatch):
    blocked = clean_env / "blocked"
    blocked.write_text("a file, not a directory")
    monkeypatch.setattr(
        _linux_cc, "_shim_dirs", lambda: [str(blocked / "bin"), str(clean_env / "tmpdir")]
    )
    shim = _linux_cc.write_shim(_fake_zig(clean_env), "cc")
    assert shim == str(clean_env / "tmpdir" / _linux_cc.SHIM_NAME)


@posix_shim
def test_shared_dir_writable_by_others_is_skipped(clean_env, monkeypatch):
    squatted = clean_env / "squatted"
    squatted.mkdir()
    squatted.chmod(0o777)
    monkeypatch.setattr(
        _linux_cc, "_shim_dirs", lambda: [str(squatted), str(clean_env / "private")]
    )
    shim = _linux_cc.write_shim(_fake_zig(clean_env), "cc")
    assert shim == str(clean_env / "private" / _linux_cc.SHIM_NAME)
    assert not (squatted / _linux_cc.SHIM_NAME).exists()


def test_no_compiler_no_zig_warns_with_fix(clean_env, monkeypatch, caplog):
    _which_only(monkeypatch, {})
    monkeypatch.setattr(_linux_cc, "ziglang_binary", lambda: None)
    with caplog.at_level(logging.WARNING, logger = "test_linux_cc"):
        assert _linux_cc.ensure_linux_c_compiler(_log) is None
    assert "CC" not in os.environ
    assert "apt install gcc" in caplog.text and "ziglang" in caplog.text


def test_kill_switch(clean_env, monkeypatch):
    monkeypatch.setenv(_linux_cc.USER_CC_FALLBACK_ENV, "0")
    _which_only(monkeypatch, {"cc": "/usr/bin/cc"})
    monkeypatch.setattr(_linux_cc, "ziglang_binary", lambda: pytest.fail("zig consulted"))
    assert _linux_cc.ensure_linux_c_compiler(_log) is None
    assert "CC" not in os.environ


@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_non_linux_is_a_no_op(clean_env, monkeypatch, platform):
    monkeypatch.setattr(_linux_cc.sys, "platform", platform)
    _which_only(monkeypatch, {})
    monkeypatch.setattr(_linux_cc, "ziglang_binary", lambda: pytest.fail("zig consulted"))
    assert _linux_cc.ensure_linux_c_compiler(_log) is None
    assert "CC" not in os.environ


def test_ziglang_binary_found_without_import(monkeypatch, tmp_path):
    zig = _fake_zig(tmp_path)
    spec = types.SimpleNamespace(submodule_search_locations = [os.path.dirname(zig)])
    monkeypatch.setattr(_linux_cc.importlib.util, "find_spec", lambda name: spec)
    assert _linux_cc.ziglang_binary() == zig
    monkeypatch.setattr(_linux_cc.importlib.util, "find_spec", lambda name: None)
    assert _linux_cc.ziglang_binary() is None


def test_triton_error_gets_the_fix():
    raw = "Failed to find C compiler. Please specify via CC environment variable"
    explained = _linux_cc.explain_missing_c_compiler(raw)
    assert explained.startswith(raw) and _linux_cc.MISSING_COMPILER_HINT in explained
    assert _linux_cc.explain_missing_c_compiler(explained) == explained
    assert _linux_cc.explain_missing_c_compiler("CUDA error") == "CUDA error"


def test_workers_wire_the_linux_compiler():
    for rel in ("core/training/worker.py", "core/inference/worker.py", "core/export/worker.py"):
        src = Path(_backend, rel).read_text(encoding = "utf-8")
        assert "ensure_linux_c_compiler(logger)" in src, rel
    train = Path(_backend, "core/training/worker.py").read_text(encoding = "utf-8")
    assert '"error": explain_missing_c_compiler(str(exc))' in train


@pytest.fixture
def ips(monkeypatch):
    sys.modules.pop("install_python_stack", None)
    monkeypatch.syspath_prepend(str(_INSTALL_SCRIPT.parent))
    import install_python_stack

    calls = []
    monkeypatch.setattr(install_python_stack, "IS_LINUX", True)
    monkeypatch.setattr(
        install_python_stack, "pip_install_try", lambda *a, **k: calls.append(a) or True
    )
    monkeypatch.setattr(install_python_stack, "_installed_distribution_version", lambda n: None)
    monkeypatch.delenv("CC", raising = False)
    monkeypatch.delenv("UNSLOTH_USER_CC_FALLBACK", raising = False)
    install_python_stack._calls = calls
    return install_python_stack


@pytest.mark.parametrize("tool", ["gcc", "clang", "cc"])
def test_installer_skips_ziglang_with_a_compiler(ips, monkeypatch, tool):
    monkeypatch.setattr(ips.shutil, "which", lambda n: f"/usr/bin/{n}" if n == tool else None)
    ips._ensure_user_c_compiler()
    assert ips._calls == []


def test_installer_adds_ziglang_without_a_compiler(ips, monkeypatch):
    monkeypatch.setattr(ips.shutil, "which", lambda n: None)
    ips._ensure_user_c_compiler()
    assert ips._calls == [("Installing a user-level C compiler", ips.ZIGLANG_SPEC)]


@pytest.mark.parametrize("present", [True, False])
def test_installer_names_the_missing_python_headers(ips, monkeypatch, tmp_path, present):
    import sysconfig

    if present:
        (tmp_path / "Python.h").write_text("")
    notes = []
    monkeypatch.setattr(ips, "_note", lambda text, *a, **k: notes.append(text))
    monkeypatch.setattr(ips.shutil, "which", lambda n: f"/usr/bin/{n}")
    monkeypatch.setattr(sysconfig, "get_paths", lambda *a, **k: {"include": str(tmp_path)})
    ips._ensure_user_c_compiler()
    assert ips._calls == []
    assert [("Python.h" in n and "-dev" in n) for n in notes] == ([] if present else [True])


def test_installer_respects_kill_switch_and_existing_install(ips, monkeypatch):
    monkeypatch.setattr(ips.shutil, "which", lambda n: None)
    monkeypatch.setenv("UNSLOTH_USER_CC_FALLBACK", "0")
    ips._ensure_user_c_compiler()
    monkeypatch.delenv("UNSLOTH_USER_CC_FALLBACK")
    monkeypatch.setattr(ips, "_installed_distribution_version", lambda n: "0.15.1")
    ips._ensure_user_c_compiler()
    assert ips._calls == []


def test_installer_step_runs_after_triton_kernels_on_linux_only():
    src = _INSTALL_SCRIPT.read_text(encoding = "utf-8")
    block = src[
        src.index("    if not IS_WINDOWS and not IS_MACOS:\n        _triton_kernels_step()") :
    ]
    assert block.splitlines()[2:4] == [
        "        if not NO_TORCH:",
        "            _ensure_user_c_compiler()",
    ]
