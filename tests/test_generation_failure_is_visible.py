# SPDX-License-Identifier: AGPL-3.0-only

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = (ROOT / "unsloth" / "models" / "rl.py").read_text(encoding = "utf-8")


def _handler():
    for node in ast.walk(ast.parse(SRC)):
        if isinstance(node, ast.FunctionDef) and node.name == "_patch_trl_rl_trainers":
            return ast.get_source_segment(SRC, node)
    raise AssertionError("_patch_trl_rl_trainers not found")


def test_generation_failure_warns_rather_than_whispers():
    body = _handler()
    assert "logger.warning_once(" in body
    assert "logger.info(" not in body, "info level is how this hid for a day"


def test_the_message_says_what_the_user_loses():
    body = _handler()
    assert "trl's own trainer" in body


def test_the_message_carries_the_exception():
    body = _handler()
    assert "type(e).__name__" in body and "{e}" in body


def test_it_still_swallows():
    """Raising would break TRL versions that rename a trainer."""
    body = _handler()
    assert "except Exception" in body
    assert "raise" not in body


def test_the_benign_case_never_reaches_the_handler():
    for node in ast.walk(ast.parse(SRC)):
        if isinstance(node, ast.FunctionDef) and node.name == "_patch_trl_rl_trainers_impl":
            body = ast.get_source_segment(SRC, node)
            break
    else:
        raise AssertionError("impl not found")
    head = body[: body.index("Patch for vLLM") + 2000] if "Patch for vLLM" in body else body[:2000]
    assert "Could not import trl.trainer" in head
    i = head.index("Could not import trl.trainer")
    assert "return" in head[i : i + 200], "the benign path must return, not raise"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
