# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Run functions from unsloth/kernels/utils.py without importing unsloth (which needs a GPU)."""

import ast
from pathlib import Path

SOURCE = Path(__file__).parents[2] / "unsloth" / "kernels" / "utils.py"


def load_function(name, namespace):
    """`name` plus every module-level function of utils.py it calls, directly or through those, exec'd into
    `namespace`. A helper the function starts calling comes along without a test edit; the namespace
    supplies only the non-function globals (constants, flags) the test wants to fix."""
    tree = ast.parse(SOURCE.read_text(encoding = "utf-8"))
    top = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert name in top, f"unsloth/kernels/utils.py no longer defines {name}"
    wanted, queue = set(), [name]
    while queue:
        current = queue.pop()
        if current in wanted:
            continue
        wanted.add(current)
        for node in ast.walk(top[current]):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in top:
                queue.append(node.id)
    module = ast.Module(body = [node for fn, node in top.items() if fn in wanted], type_ignores = [])
    ast.fix_missing_locations(module)
    exec(compile(module, str(SOURCE), "exec"), namespace)
    return namespace[name]
