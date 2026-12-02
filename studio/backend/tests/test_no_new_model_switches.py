# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Studio's training, export and transformers-load paths must not grow new per-model switches.

A model that trains in Unsloth Core should train in Studio with no Studio change. Every hard-coded
model type or model-name literal that these paths compare against is a place a new architecture can
be treated differently from Core (Inkling 2 needed a Studio 4-bit allow-list this way). This test
lists them and fails on any that is not in the baseline: ask Core instead
(unsloth/model_capabilities.py through utils/core_capabilities.py), or derive it from config.json /
the tokenizer. A switch that really is per-model (an audio codec protocol) goes into the baseline in
the same PR, which makes it a reviewed decision.

Regenerate after removing switches: UNSLOTH_WRITE_MODEL_SWITCH_BASELINE=1 pytest this file."""

import ast
import json
import os
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent
BASELINE = Path(__file__).resolve().parent / "fixtures" / "studio_model_switch_baseline.json"

# Paths that decide how a model loads, trains, masks and exports. The llama.cpp GGUF runtime is out of
# scope: it sizes llama.cpp's own per-architecture kernels.
SCOPES = (
    "core/training",
    "core/export",
    "utils/datasets",
    "utils/models/model_config.py",
    "utils/transformers_version.py",
    "utils/transformers_latest.py",
    "core/inference/worker.py",
    "routes/training.py",
)
# An operand whose source names one of these is the model side of a comparison.
_MODEL_KEYS = ("model_type", "model_name", "model_id", "architecture", "arch_name")


def _scope_files():
    for scope in SCOPES:
        path = BACKEND / scope
        if path.is_file():
            yield path
        elif path.is_dir():
            yield from sorted(p for p in path.rglob("*.py") if "tests" not in p.parts)


def _strings(node, constants):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return [s for elt in node.elts for s in _strings(elt, constants)]
    if isinstance(node, ast.Call) and getattr(node.func, "id", None) in (
        "frozenset",
        "set",
        "tuple",
    ):
        return [s for arg in node.args for s in _strings(arg, constants)]
    if isinstance(node, ast.Name):
        return constants.get(node.id, [])
    return []


def _module_constants(tree):
    """Module-level names bound to a literal collection of strings."""
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            target, value = node.target, node.value
        else:
            continue
        if isinstance(target, ast.Name) and not isinstance(value, ast.Constant):
            found = _strings(value, {})
            if found:
                out[target.id] = found
    return out


def _is_model_side(node, constants):
    if isinstance(node, ast.Name) and node.id in constants:
        return False
    source = ast.unparse(node).lower()
    return any(key in source for key in _MODEL_KEYS)


def model_switch_literals(path):
    tree = ast.parse(path.read_text(encoding = "utf-8"))
    constants = _module_constants(tree)
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            operands = [node.left, *node.comparators]
            if any(_is_model_side(o, constants) for o in operands):
                for operand in operands:
                    if not _is_model_side(operand, constants):
                        found.update(_strings(operand, constants))
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("startswith", "endswith")
            and node.args
            and _is_model_side(node.func.value, constants)
        ):
            found.update(_strings(node.args[0], constants))
    return {s for s in found if len(s) > 2}


def current_switches():
    out = {}
    for path in _scope_files():
        literals = model_switch_literals(path)
        if literals:
            out[path.relative_to(BACKEND).as_posix()] = sorted(literals)
    return out


def test_scanner_sees_a_model_type_switch(tmp_path):
    sample = tmp_path / "sample.py"
    sample.write_text(
        "NEW_TYPES = frozenset({'brand_new_moe'})\n"
        "def keeps(model_type):\n"
        "    return model_type in NEW_TYPES\n"
        "def other(model_name):\n"
        "    return 'acme-7b' in model_name.lower() or model_name.startswith('acme/')\n",
        encoding = "utf-8",
    )
    assert model_switch_literals(sample) == {"brand_new_moe", "acme-7b", "acme/"}


def test_no_new_per_model_switches_in_studio():
    current = current_switches()
    if os.environ.get("UNSLOTH_WRITE_MODEL_SWITCH_BASELINE") == "1":
        BASELINE.write_text(json.dumps(current, indent = 1, sort_keys = True) + "\n", encoding = "utf-8")
    baseline = json.loads(BASELINE.read_text(encoding = "utf-8"))
    added = {
        file: sorted(set(literals) - set(baseline.get(file, ())))
        for file, literals in current.items()
        if set(literals) - set(baseline.get(file, ()))
    }
    assert not added, (
        "New per-model switches in Studio's load / train / export paths: "
        f"{added}. Ask Core (unsloth/model_capabilities.py via utils/core_capabilities.py) or derive "
        "the behaviour from config.json / the tokenizer, so a model Core supports works in Studio "
        "unchanged. If it truly is per-model, add it to tests/fixtures/studio_model_switch_baseline.json "
        "in the same PR."
    )
