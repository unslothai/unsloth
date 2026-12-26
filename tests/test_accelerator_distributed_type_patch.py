# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
"""A bare-function patch binds as a method and breaks device_map guards (#10016)."""

import ast
import pathlib
import subprocess
import sys

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_UTILS = _ROOT / "unsloth" / "models" / "_utils.py"

accelerate = pytest.importorskip("accelerate")


def _patch_statement() -> ast.Assign:
    tree = ast.parse(_UTILS.read_text(encoding = "utf-8"))
    matches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and ast.unparse(node.targets[0]).endswith("Accelerator.distributed_type")
    ]
    assert len(matches) == 1, f"expected one assignment, found {len(matches)}"
    return matches[0]


def _getter_source() -> str:
    tree = ast.parse(_UTILS.read_text(encoding = "utf-8"))
    name = ast.unparse(_patch_statement().value.args[0])
    defs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name]
    assert len(defs) == 1, f"expected one {name}, found {len(defs)}"
    return ast.unparse(defs[0])


def _read_distributed_type(state_type):
    script = "\n".join(
        [
            "import types",
            "import accelerate.accelerator",
            "from accelerate.utils.dataclasses import DistributedType",
            _getter_source(),
            ast.unparse(_patch_statement()),
            "accelerator = accelerate.accelerator.Accelerator.__new__(accelerate.accelerator.Accelerator)",
            *(
                []
                if state_type is None
                else [
                    f"accelerator.state = types.SimpleNamespace(distributed_type = DistributedType.{state_type})"
                ]
            ),
            "value = accelerator.distributed_type",
            "print(repr(value))",
            "print(value == DistributedType.NO, value != DistributedType.NO)",
        ]
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output = True, text = True)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip().splitlines()[-2:]


def test_distributed_type_is_replaced_with_a_property():
    value = _patch_statement().value
    assert isinstance(value, ast.Call) and ast.unparse(value.func) == "property", (
        "Accelerator.distributed_type is a property upstream; a bare function binds "
        "as a method and never compares equal to a DistributedType member"
    )


def test_patched_distributed_type_reads_as_no():
    DistributedType = accelerate.utils.dataclasses.DistributedType
    for state_type in (None, "NO", "MULTI_GPU", "FSDP"):
        value, comparisons = _read_distributed_type(state_type)
        assert value == repr(DistributedType.NO), (state_type, value)
        assert comparisons == "True False", (state_type, comparisons)


def test_patched_distributed_type_keeps_deepspeed():
    """NO under DeepSpeed makes accelerate autocast in float16 (#225)."""
    value, comparisons = _read_distributed_type("DEEPSPEED")
    assert value == repr(accelerate.utils.dataclasses.DistributedType.DEEPSPEED), value
    assert comparisons == "False True", comparisons
