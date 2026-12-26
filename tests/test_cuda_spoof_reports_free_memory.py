# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import ast
import pathlib

import pytest

_ROOT = pathlib.Path(__file__).resolve().parent
_SPOOFS = ("conftest.py", "_zoo_aggressive_cuda_spoof.py")


def _memory_tuples(path):
    found = []
    tree = ast.parse(path.read_text(encoding = "utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and node.targets:
            name = getattr(node.targets[0], "attr", "") or ""
            values = [node.value]
        elif isinstance(node, ast.FunctionDef):
            name = node.name
            values = [n.value for n in ast.walk(node) if isinstance(n, ast.Return) and n.value]
        else:
            continue
        if "memgetinfo" not in name.lower().replace("_", ""):
            continue
        for value in values:
            if isinstance(value, ast.Lambda):
                value = value.body
            if not (isinstance(value, ast.Tuple) and len(value.elts) == 2):
                continue
            try:
                # literal_eval cannot fold 60 * 1024**3.
                found.append(
                    tuple(eval(ast.unparse(e), {"__builtins__": {}}, {}) for e in value.elts)
                )
            except Exception:
                pass
    return found


@pytest.mark.parametrize("filename", _SPOOFS)
def test_a_spoofed_card_is_not_reported_as_full(filename):
    tuples = _memory_tuples(_ROOT / filename)
    assert tuples, f"no mem_get_info tuple found in {filename}; did it move?"
    for free, total in tuples:
        assert free > 0, f"{filename} reports {free} bytes free, i.e. an exhausted card"
        assert free <= total, f"{filename} reports more free ({free}) than total ({total})"
        # Fused loss chunk target: half of free memory, max 4GB.
        assert free >= 8 * 1024**3, f"{filename} reports only {free} bytes free"
