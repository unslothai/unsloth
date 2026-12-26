# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""torch 2.6 infer_schema rejects list[int]; use typing.List[int]."""

import ast
import copy
import typing
from pathlib import Path

import pytest
import torch

_FP8 = Path(__file__).resolve().parents[1] / "unsloth" / "kernels" / "fp8.py"
_OPAQUE = {"w8a8_block_fp8_matmul_triton", "torchao_block_matmul"}


def _launchers():
    tree = ast.parse(_FP8.read_text(encoding = "utf-8"))
    found = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in _OPAQUE:
            stub = copy.copy(node)
            stub.decorator_list = []
            stub.body = [ast.Expr(ast.Constant(...))]
            module = ast.fix_missing_locations(ast.Module(body = [stub], type_ignores = []))
            namespace = {"torch": torch, "List": typing.List, "Optional": typing.Optional}
            exec(compile(module, str(_FP8), "exec"), namespace)
            found[node.name] = namespace[node.name]
    assert set(found) == _OPAQUE
    return found


@pytest.mark.skipif(
    not hasattr(torch.library, "infer_schema"), reason = "no infer_schema on this torch"
)
@pytest.mark.parametrize("name", sorted(_OPAQUE))
def test_block_matmul_signature_infers_a_schema(name):
    schema = torch.library.infer_schema(_launchers()[name], mutates_args = ())
    assert "[] block_size" in schema
