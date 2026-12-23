# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A lookup table on disk is read in the background only by a server that has the switches, and only when it stays there."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import core.inference.llama_cpp as lc  # noqa: E402

_AHEAD, _ONCE, _SWITCH = (
    "LLAMA_LAZY_LOOKAHEAD",
    "LLAMA_LAZY_READ_ONCE",
    "UNSLOTH_LOOKUP_TABLE_READ_AHEAD",
)


@pytest.mark.parametrize(
    "env, markers, table, platform, added",
    [
        ({}, (_AHEAD, _ONCE), 10 << 30, "linux", {_AHEAD: "1", _ONCE: "1"}),
        ({}, (_AHEAD, _ONCE), 10 << 30, "win32", {_AHEAD: "1", _ONCE: "1"}),
        ({}, (_AHEAD, _ONCE), 10 << 30, "darwin", None),
        ({}, (_AHEAD,), 10 << 30, "linux", {_AHEAD: "1"}),
        ({}, (), 10 << 30, "linux", None),
        # The table is in RAM: nothing to read.
        ({}, (_AHEAD, _ONCE), 0, "linux", None),
        ({_SWITCH: "off"}, (_AHEAD, _ONCE), 10 << 30, "linux", None),
        # The user's own values stay.
        ({_ONCE: "0"}, (_AHEAD, _ONCE), 10 << 30, "linux", {_AHEAD: "1"}),
        ({_ONCE: "8192", _AHEAD: "0"}, (_AHEAD, _ONCE), 10 << 30, "linux", None),
    ],
)
def test_the_build_the_table_and_the_user_decide(
    tmp_path, monkeypatch, env, markers, table, platform, added
):
    name = "llama.dll" if platform == "win32" else "libllama.so"
    (tmp_path / name).write_bytes(b"x\0" + b"".join(m.encode() + b"\0" for m in markers))
    monkeypatch.setattr(lc, "_llama_lib_dir", lambda b: tmp_path)
    monkeypatch.setattr(lc.sys, "platform", platform)
    got = lc._lazy_table_read_env(env, "/x/llama-server", table)
    assert got == (None if added is None else {**env, **added})


def test_no_server_no_change():
    assert lc._lazy_table_read_env({}, None, 10 << 30) is None
