# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Kernels must build: Triton 3.3 and older read only the module's names, and NVIDIA wants 8 inner float32 values."""

import ast
import symtable
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "unsloth"


def _enclosed_names(source, name):
    """(kernel, line, names) of every @triton.jit function whose body reads a name of the function around it."""
    kernels = {
        (node.name, node.lineno)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.FunctionDef)
        and any("triton.jit" in ast.unparse(decorator) for decorator in node.decorator_list)
    }
    found, tables = [], [symtable.symtable(source, name, "exec")]
    while tables:
        table = tables.pop()
        tables += table.get_children()
        if table.get_type() == "function" and any(table.get_name() == k for k, _ in kernels):
            if table.get_frees():
                found.append((table.get_name(), table.get_lineno(), sorted(table.get_frees())))
    return found


def test_the_check_sees_an_enclosed_name():
    source = (
        "import triton\ndef make():\n    import triton.language as tl\n"
        "    @triton.jit\n    def k(x):\n        return tl.abs(x)\n    return k\n"
    )
    assert [names for _, _, names in _enclosed_names(source, "x")] == [["tl"]]


def test_kernels_read_only_module_names():
    found, checked = {}, 0
    for path in sorted(ROOT.rglob("*.py")):
        source = path.read_text(encoding = "utf-8")
        if "@triton.jit" not in source:
            continue
        checked += 1
        names = _enclosed_names(source, str(path))
        if names:
            found[str(path.relative_to(ROOT))] = names
    assert checked > 10
    assert not found, f"NameError on Triton 3.3: {found}"


@pytest.mark.parametrize("rank", [1, 2, 4, 5, 8, 16])
def test_dora_norm_of_a_small_rank_builds(rank, monkeypatch):
    pytest.importorskip("triton")
    import unsloth  # noqa: F401
    import torch

    import unsloth.kernels.dora_norm as dora_norm

    tiles = {}
    monkeypatch.setattr(
        dora_norm,
        "launch",
        lambda kernel, grid, args, n, constexprs, *more, **options: tiles.update(constexprs),
    )
    weight = torch.zeros(128, 256, dtype = torch.bfloat16)
    A, B = torch.zeros(rank, 256), torch.zeros(128, rank)
    assert dora_norm.dora_row_norm(weight, A, B, 1.0, torch.float32) is not None
    # Triton refuses a float32 tl.dot over fewer than 8, and the refusal turned the kernel off for every rank.
    assert tiles["BLOCK_R"] >= 8 and tiles["BLOCK_R"] * tiles["R_TILES"] >= rank
