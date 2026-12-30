# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Tests share one imported Studio for their launch plans; a plan must not notice it."""

from __future__ import annotations

import os
import sys

import pytest

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import _launch_plan_harness as H  # noqa: E402

pytestmark = [
    pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "Linux launch harness"),
    pytest.mark.xdist_group("launch_plan_server"),
]

CELL = "cuda-linux|qwen38_27b_q4kxl|v24|g4|r32|auto"
WIN = "cuda-win|qwen38_27b_q4kxl|v24|g4|r32|auto"


def _plan(
    root,
    cells = (CELL,),
    env = None,
):
    rows = H.plan_variants(root, [(list(cells), env or {})])[0]
    return {cid: (summary, row["env_added"]) for cid, (row, summary, _argv) in rows.items()}


def test_a_plan_is_the_same_alone_and_after_others(tmp_path):
    H._Server.get().close()
    alone = _plan(tmp_path / "a")
    server = H._Server.current
    _plan(tmp_path / "b", (WIN,), {"UNSLOTH_MOE_CACHE": "0", "LLAMA_ARG_CTX_SIZE": "8192"})
    assert _plan(tmp_path / "c") == alone
    assert H._Server.current is server


def test_a_changed_environment_gets_a_studio_of_its_own(tmp_path, monkeypatch):
    _plan(tmp_path / "a")
    server = H._Server.current
    monkeypatch.setenv("ZZ_LAUNCH_PLAN_PROBE", "1")
    _plan(tmp_path / "b")
    assert H._Server.current is not server


def test_a_failed_plan_says_why_and_the_next_one_works(tmp_path):
    with pytest.raises(RuntimeError, match = "no_such_model"):
        H.plan_variants(tmp_path / "a", [([CELL.replace("qwen38_27b_q4kxl", "no_such_model")], {})])
    assert H._Server.current is None
    assert _plan(tmp_path / "b")[CELL][0]


def test_a_plan_that_fails_after_the_import_says_why(tmp_path):
    _plan(tmp_path / "a")
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "home").write_text("not a folder")
    with pytest.raises(RuntimeError, match = r"(?s)launch plans failed:.*Traceback"):
        _plan(tmp_path / "b")
    assert _plan(tmp_path / "c")[CELL][0]


def test_a_server_that_ended_by_itself_is_replaced(tmp_path, monkeypatch):
    before = _plan(tmp_path / "a")
    monkeypatch.setenv("LAUNCH_PLAN_IDLE_S", "0.2")
    assert _plan(tmp_path / "b") == before
    server = H._Server.current
    assert H._readable(server.process.stdout, 60)
    assert _plan(tmp_path / "c") == before
    assert H._Server.current is not server
