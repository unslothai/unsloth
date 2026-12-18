# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
"""check_python_headers_for_triton: name a missing Python.h at import, not at the first training step."""

import types

import pytest

from unsloth import import_fixes


class _Logger:
    def __init__(self):
        self.warnings = []

    def warning(self, message, *args, **kwargs):
        self.warnings.append(message)


@pytest.fixture
def env(monkeypatch, tmp_path):
    include = tmp_path / "include" / "python3.12"
    include.mkdir(parents = True)
    logger = _Logger()
    monkeypatch.setattr(import_fixes, "logger", logger)
    monkeypatch.setattr(import_fixes.sys, "platform", "linux")
    monkeypatch.setattr(import_fixes, "_python_include_dir", lambda: str(include))
    monkeypatch.setattr(
        import_fixes.importlib.util,
        "find_spec",
        lambda name: types.SimpleNamespace() if name == "triton" else None,
    )
    monkeypatch.delenv("UNSLOTH_SKIP_PYTHON_HEADERS_CHECK", raising = False)
    return types.SimpleNamespace(include = include, logger = logger)


def test_missing_header_is_named_with_the_install_command(env):
    import_fixes.check_python_headers_for_triton()
    assert len(env.logger.warnings) == 1
    message = env.logger.warnings[0]
    assert str(env.include) in message
    assert "Python.h: No such file or directory" in message
    assert "-dev`" in message and "python3-devel" in message


def test_present_header_is_silent(env):
    (env.include / "Python.h").write_text("", encoding = "utf-8")
    import_fixes.check_python_headers_for_triton()
    assert env.logger.warnings == []


@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_other_platforms_are_skipped(env, monkeypatch, platform):
    monkeypatch.setattr(import_fixes.sys, "platform", platform)
    import_fixes.check_python_headers_for_triton()
    assert env.logger.warnings == []


def test_without_triton_nothing_needs_the_header(env, monkeypatch):
    monkeypatch.setattr(import_fixes.importlib.util, "find_spec", lambda name: None)
    import_fixes.check_python_headers_for_triton()
    assert env.logger.warnings == []


def test_kill_switch(env, monkeypatch):
    monkeypatch.setenv("UNSLOTH_SKIP_PYTHON_HEADERS_CHECK", "1")
    import_fixes.check_python_headers_for_triton()
    assert env.logger.warnings == []


def test_include_dir_matches_triton_build():
    """Same lookup as triton.runtime.build._build, including Debian's posix_local mapping."""
    import sysconfig

    default_scheme = getattr(sysconfig, "get_default_scheme", None) or sysconfig._get_default_scheme
    scheme = default_scheme()
    if scheme == "posix_local":
        scheme = "posix_prefix"
    assert import_fixes._python_include_dir() == sysconfig.get_paths(scheme = scheme)["include"]


def test_include_dir_without_the_public_scheme_api(monkeypatch):
    """Python 3.9 has only sysconfig._get_default_scheme; the lookup must not fail there."""
    import sysconfig

    private = getattr(sysconfig, "_get_default_scheme", None) or sysconfig.get_default_scheme
    monkeypatch.delattr(sysconfig, "get_default_scheme", raising = False)
    monkeypatch.setattr(sysconfig, "_get_default_scheme", private, raising = False)
    assert import_fixes._python_include_dir()
