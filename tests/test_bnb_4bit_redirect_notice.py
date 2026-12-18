# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A -bnb-4bit request that loads from a 16-bit repo (BAD_MAPPINGS: Qwen3-30B-A3B) says so once, since the download is
the 16-bit checkpoint's size; a name that stays pre-quantized prints nothing. Reads the helper from source (CPU only)."""

import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "unsloth" / "models" / "loader_utils.py").read_text()


def _helper():
    tree = ast.parse(SOURCE)
    nodes = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name == "_note_16bit_redirect")
        or (
            isinstance(node, ast.Assign)
            and any(getattr(t, "id", None) == "_NOTED_16BIT_REDIRECTS" for t in node.targets)
        )
    ]
    assert (
        len(nodes) == 2
    ), "loader_utils must define _NOTED_16BIT_REDIRECTS and _note_16bit_redirect"
    namespace = {}
    exec(compile(ast.Module(body = nodes, type_ignores = []), "loader_utils", "exec"), namespace)
    return namespace["_note_16bit_redirect"]


def test_qwen3_moe_bnb_4bit_redirect_is_announced_once(capsys):
    note = _helper()
    note("unsloth/Qwen3-30B-A3B-bnb-4bit", "unsloth/Qwen3-30B-A3B", True)
    note("unsloth/Qwen3-30B-A3B-bnb-4bit", "unsloth/Qwen3-30B-A3B", True)
    out = capsys.readouterr().out
    assert out.count("loads from the 16-bit `unsloth/Qwen3-30B-A3B`") == 1


def test_no_notice_when_the_repo_stays_quantized_or_16bit_was_asked(capsys):
    note = _helper()
    note("unsloth/gpt-oss-20b-unsloth-bnb-4bit", "unsloth/gpt-oss-20b-unsloth-bnb-4bit", True)
    note("unsloth/Qwen3-30B-A3B", "unsloth/Qwen3-30B-A3B", True)
    note("unsloth/Qwen3-30B-A3B-bnb-4bit", "unsloth/Qwen3-30B-A3B", False)
    note("unsloth/Qwen3-30B-A3B-bnb-4bit", None, True)
    assert capsys.readouterr().out == ""


def test_get_model_name_calls_the_notice_after_bad_mappings():
    body = SOURCE[SOURCE.index("def get_model_name(") :]
    remap = body.index("new_model_name = BAD_MAPPINGS[model_name.lower()]")
    assert body.index("_note_16bit_redirect(model_name, new_model_name, load_in_4bit)") > remap
