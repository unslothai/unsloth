# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""DeepSeek-V4.1-Flash-1214 launches set LLAMA_DSV41_BOS_SINK_GUARD=1 when the llama.cpp build reads it."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

import core.inference.llama_cpp as lc  # noqa: E402

_GUARD = "LLAMA_DSV41_BOS_SINK_GUARD"
_SWITCH = "UNSLOTH_DSV41_BOS_SINK_GUARD"
_NAME_1214 = "DeepSeek-V4.1-Flash-1214"


@pytest.fixture
def lib_dir(tmp_path, monkeypatch):
    """A lib dir beside a fake llama-server; ``write(marker)`` puts libllama.so there."""
    lib = tmp_path / "lib"
    lib.mkdir()
    server = tmp_path / "llama-server"
    server.write_bytes(b"\x7fELF server\0")
    monkeypatch.setattr(lc, "_llama_lib_dir", lambda b: lib)
    monkeypatch.setattr(lc, "_resolve_llama_binary", lambda b, **kw: Path(b))
    for name in (_GUARD, _SWITCH):
        monkeypatch.delenv(name, raising = False)
    lc._lib_matches.cache_clear()

    def write(*names: str, static: bool = False):
        blob = b"x\0" + b"".join(n.encode() + b"\0" for n in names)
        if static:
            server.write_bytes(b"\x7fELF server\0" + blob)
        else:
            (lib / "libllama.so").write_bytes(blob)
        lc._lib_matches.cache_clear()
        return str(server)

    return write


@pytest.mark.parametrize(
    "arch, names, on",
    [
        ("deepseek41", (_NAME_1214,), True),
        ("deepseek41", (None, "DeepSeek-V4.1-Flash-1214-tiny"), True),
        ("deepseek41", ("DeepSeek-V4.1-Flash-1017",), False),
        ("deepseek41", ("DeepSeek V4.1 Flash",), False),
        ("deepseek41", (), False),
        ("deepseek4", (_NAME_1214,), False),
        ("qwen4exp", ("Qwen4-1214",), False),
        (None, (_NAME_1214,), False),
    ],
)
def test_target_is_the_1214_checkpoint_by_its_header(arch, names, on):
    assert lc._dsv41_bos_sink_guard_target(arch, names) is on


@pytest.mark.parametrize(
    "markers, env, switch, on",
    [
        ((_GUARD,), {}, {}, True),
        # the table override alone is not the guard switch
        (("LLAMA_DSV41_BOS_SINK_TABLE",), {}, {}, False),
        ((), {}, {}, False),
        ((_GUARD,), {}, {_SWITCH: "0"}, False),
        ((_GUARD,), {}, {_SWITCH: "off"}, False),
        ((_GUARD,), {}, {_SWITCH: "1"}, True),
        ((_GUARD,), {}, {_SWITCH: "auto"}, True),
        # the user's own value, including 0 and 2, is left alone
        ((_GUARD,), {_GUARD: "0"}, {}, False),
        ((_GUARD,), {_GUARD: "2"}, {}, False),
    ],
)
def test_build_marker_switch_and_user_value(lib_dir, markers, env, switch, on):
    binary = lib_dir(*markers)
    assert lc._dsv41_bos_sink_guard(binary, env, switch) is on


def test_static_server_carries_the_marker(lib_dir):
    binary = lib_dir(_GUARD, static = True)
    assert lc._dsv41_bos_sink_guard(binary, {}, {}) is True


def test_no_binary_and_unreadable_build_fail_closed(lib_dir, monkeypatch):
    assert lc._dsv41_bos_sink_guard(None, {}, {}) is False

    def boom(_b):
        raise OSError("gone")

    monkeypatch.setattr(lc, "_llama_lib_dir", boom)
    assert lc._dsv41_bos_sink_guard("/nowhere/llama-server", {}, {}) is False


def test_switch_defaults_to_the_process_env(lib_dir, monkeypatch):
    binary = lib_dir(_GUARD)
    monkeypatch.setenv(_SWITCH, "0")
    assert lc._dsv41_bos_sink_guard(binary, {}) is False
    monkeypatch.setenv(_SWITCH, "1")
    assert lc._dsv41_bos_sink_guard(binary, {}) is True


def test_env_adds_the_guard_only_for_1214_on_a_build_that_reads_it(lib_dir):
    binary = lib_dir(_GUARD)
    base = {"PATH": "/usr/bin", "LLAMA_ARG_FIT": "on"}
    out = lc._dsv41_bos_sink_guard_env(base, binary, "deepseek41", (_NAME_1214,), {})
    assert out == {**base, _GUARD: "1"}
    assert base == {"PATH": "/usr/bin", "LLAMA_ARG_FIT": "on"}  # not mutated
    assert (
        lc._dsv41_bos_sink_guard_env(base, binary, "deepseek41", ("DeepSeek-V4.1-Flash-1017",), {})
        is None
    )
    assert lc._dsv41_bos_sink_guard_env(base, binary, "qwen4exp", (_NAME_1214,), {}) is None
    assert (
        lc._dsv41_bos_sink_guard_env(base, binary, "deepseek41", (_NAME_1214,), {_SWITCH: "0"})
        is None
    )
    assert (
        lc._dsv41_bos_sink_guard_env({**base, _GUARD: "0"}, binary, "deepseek41", (_NAME_1214,), {})
        is None
    )


def test_old_build_without_the_pin_gets_no_env(lib_dir):
    binary = lib_dir("LLAMA_DSV41_SPARSE")
    assert lc._dsv41_bos_sink_guard_env({}, binary, "deepseek41", (_NAME_1214,), {}) is None


def test_marker_joins_the_shared_libllama_scan():
    src = Path(lc.__file__).read_text()
    tree = ast.parse(src)
    registered = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "register"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "_binary_scan"
            and node.args
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == "_LLAMA_LIB_GLOBS"
        ):
            registered += [a.id for a in node.args[1:] if isinstance(a, ast.Name)]
    assert "_DSV41_BOS_SINK_GUARD_RE" in registered


def test_launch_loop_applies_the_guard_to_the_spawned_env():
    """The llama-server spawn loop routes its per-attempt env through _dsv41_bos_sink_guard_env."""
    src = Path(lc.__file__).read_text()
    tree = ast.parse(src)
    hits = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "_dsv41_bos_sink_guard_env"
        ):
            first = node.value.args[0] if node.value.args else None
            hits.append(isinstance(first, ast.Name) and first.id == "_attempt_env")
    assert hits == [True]
    assert "_attempt_env = _dsv41_env" in src
