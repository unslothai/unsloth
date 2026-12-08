# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ast
import re
from pathlib import Path

import pytest

LOADER = Path(__file__).resolve().parents[1] / "unsloth" / "models" / "loader.py"
_NAMES = {
    "_MIN_TRANSFORMERS_FOR_MODEL_TYPE",
    "_transformers_model_types",
    "_raise_if_transformers_too_old",
}


def _load_helper(registered = ()):
    """The real helper compiled from loader.py source, without importing unsloth (pulls in torch)."""
    tree = ast.parse(LOADER.read_text(encoding = "utf-8"))
    nodes = [
        n
        for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name in _NAMES)
        or (
            isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id in _NAMES for t in n.targets)
        )
    ]
    assert len(nodes) == 3
    ns = {"re": re, "transformers_version": "5.18.0"}
    exec(compile(ast.Module(body = nodes, type_ignores = []), str(LOADER), "exec"), ns)
    ns["_transformers_model_types"] = lambda: frozenset(registered)
    return ns["_raise_if_transformers_too_old"]


def _unrecognized(model_type):
    # transformers' AutoConfig wording (4.57 through 5.26).
    return (
        f"The checkpoint you are trying to load has model type `{model_type}` but Transformers "
        "does not recognize this architecture."
    )


@pytest.mark.parametrize(
    "model_type, name, minimum",
    [
        ("qwen4_moe", "Qwen4", "5.26.0"),
        ("qwen4", "Qwen4", "5.26.0"),
        ("qwen4_moe_text", "Qwen4", "5.26.0"),
        ("qwen3_5", "Qwen3.5", "5.2.0"),
        ("qwen3_5_moe", "Qwen3.5", "5.2.0"),
        ("inkling2", "Inkling 2", "5.24.0"),
        ("inkling2_text", "Inkling 2", "5.24.0"),
        ("inkling2_loop", "Inkling 2", "5.24.0"),
        ("inkling2_loop_text", "Inkling 2", "5.24.0"),
    ],
)
def test_names_minimum_version(model_type, name, minimum):
    with pytest.raises(ImportError) as info:
        _load_helper()(_unrecognized(model_type))
    message = str(info.value)
    assert f"5.18.0 does not support {name}." in message
    assert f"The minimum required version is {minimum}." in message
    assert f'"transformers>={minimum}"' in message


@pytest.mark.parametrize(
    "model_type", ["qwen4_exp", "qwen4_exp_text", "qwen3_moe", "llama", "inkling_text"]
)
def test_other_model_types_fall_through(model_type):
    _load_helper()(_unrecognized(model_type))


@pytest.mark.parametrize("model_type", ["inkling2", "inkling2_loop", "qwen4_moe"])
def test_registered_type_falls_through(model_type):
    # transformers >= 5.24 registers Inkling 2 but its GGUF loader still refuses the architecture.
    gguf = f"GGUF model with architecture {model_type} is not supported yet."
    _load_helper(registered = {model_type})(gguf)
    _load_helper(registered = {model_type})(_unrecognized(model_type))


def test_registry_probe_reads_transformers():
    ns = {}
    tree = ast.parse(LOADER.read_text(encoding = "utf-8"))
    node = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_transformers_model_types"
    )
    exec(compile(ast.Module(body = [node], type_ignores = []), str(LOADER), "exec"), ns)
    assert "llama" in ns["_transformers_model_types"]()


def test_both_loaders_call_helper_before_generic_error():
    tree = ast.parse(LOADER.read_text(encoding = "utf-8"))
    for cls in ("FastLanguageModel", "FastModel"):
        node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
        method = next(
            n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "from_pretrained"
        )
        calls = [
            n
            for n in ast.walk(method)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "_raise_if_transformers_too_old"
        ]
        assert len(calls) == 1, cls
