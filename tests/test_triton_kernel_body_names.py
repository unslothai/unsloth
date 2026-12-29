# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Kernels must build: Triton 3.3 and older read only the module's names, and tl.dot has a least inner size."""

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


def _least_inner_size():
    compiler = pytest.importorskip("triton.backends.nvidia.compiler")
    import triton.language as tl
    return compiler.min_dot_size(None)(tl.float32, tl.float32)[2]


@pytest.mark.parametrize("triton_asks_for", [None, 8, 16])
def test_dora_norm_of_mixed_ranks_keeps_the_kernel(triton_asks_for, monkeypatch):
    """Two adapters over a chain of layers: one refused rank would turn the kernel off for every later layer."""
    pytest.importorskip("triton")
    import unsloth  # noqa: F401
    import torch

    import unsloth.kernels.dora as dora
    import unsloth.kernels.dora_norm as dora_norm

    least = _least_inner_size()
    if triton_asks_for is not None:
        from triton.backends.nvidia import compiler
        least = triton_asks_for
        monkeypatch.setattr(compiler, "min_dot_size", lambda target: lambda lhs, rhs: (1, 1, least))
    dora_norm._least_inner_size.cache_clear()
    dora_norm._rows_per_program.cache_clear()
    built = []

    def launch(kernel, grid, args, n, constexprs, *more, **options):
        if "BLOCK_R" in constexprs:
            assert constexprs["BLOCK_R"] >= least, "Triton refuses this tl.dot"
            built.append(constexprs["BLOCK_R"] * constexprs["R_TILES"])

    class OnCard(torch.Tensor):
        device = torch.device("cuda", 0)

    monkeypatch.setattr(dora_norm, "launch", launch)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: (8, 0))
    monkeypatch.setattr(torch.cuda, "device", lambda device: torch.no_grad())
    monkeypatch.setattr(torch, "empty", lambda *a, **k: torch.zeros(()))
    monkeypatch.setattr(dora, "triton", object())
    monkeypatch.setattr(dora, "_ONE_PASS_NORM", True)
    monkeypatch.setattr(dora, "_ROW_NORM", dora_norm.dora_row_norm)
    monkeypatch.setitem(dora.STATS, "one_pass", 0)
    weight = torch.zeros(128, 256, dtype = torch.bfloat16).as_subclass(OnCard)
    chain = [(1, 16), (2, 8), (4, 5), (8, 3), (64, 1), (16, 4)]  # 64: above the limit, never tried
    for rank in (rank for layer in chain for rank in layer):
        A, B = torch.zeros(rank, 256), torch.zeros(128, rank)
        norm = dora._one_pass_norm(weight, A, B, weight, 1.0, torch.float32, None)
        assert (norm is None) == (rank == 64), rank
        assert rank == 64 or built[-1] >= rank
    assert dora.STATS["one_pass"] == len(built) == 11
    dora_norm._least_inner_size.cache_clear()
    dora_norm._rows_per_program.cache_clear()
