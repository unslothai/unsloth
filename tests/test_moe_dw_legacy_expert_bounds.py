# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Legacy grouped GEMM dW kernel (UNSLOTH_MOE_DW_KERNEL=legacy, and the per-expert kernel's fallback) must not
read past an expert's last row: a partial M tile that pulls the next expert's Inf / NaN rows into the dot turns
0 * Inf into NaN in this expert's dW. Covers TMA loads (one sided: permute_x keeps dY on TMA, permute_y keeps X
on TMA; and both) and the masked non-TMA loads, which must fill with zeros."""

import ast
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

BACKWARD = ROOT / "unsloth" / "kernels" / "moe" / "grouped_gemm" / "kernels" / "backward.py"


def _kernel_def(name):
    tree = ast.parse(BACKWARD.read_text(encoding = "utf-8"))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in {BACKWARD}")


def _calls(fn, attr):
    return [
        n for n in ast.walk(fn) if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == attr
    ]


def _kw(call, name):
    return next((k.value for k in call.keywords if k.arg == name), None)


def test_legacy_dW_tma_loads_zero_rows_past_expert():
    fn = _kernel_def("_grouped_gemm_dW_kernel")
    descs = [ast.unparse(c.args[0]) for c in _calls(fn, "make_tensor_descriptor")]
    assert sorted(d for d in descs if d in ("x_ptr", "dY_ptr")) == ["dY_ptr", "x_ptr"], descs
    parent = {child: node for node in ast.walk(fn) for child in ast.iter_child_nodes(node)}
    guarded = set()
    for call in _calls(fn, "load"):
        name = ast.unparse(call.func)
        if name not in ("x_desc.load", "dY_desc.load"):
            continue
        # The descriptors span every expert: a partial M tile's extra rows must never reach the dot.
        node = parent[call]
        if name == "x_desc.load":
            assert isinstance(node, ast.Call) and ast.unparse(node.func) == "tl.where", ast.unparse(
                node
            )
            assert (
                ast.unparse(node.args[0]) == "in_expert" and ast.literal_eval(node.args[2]) == 0.0
            )
        else:
            while not isinstance(node, ast.If):
                node = parent[node]
            assert "m_block_size == BLOCK_SIZE_M" in ast.unparse(node.test), ast.unparse(node.test)
        guarded.add(name)
    assert guarded == {"x_desc.load", "dY_desc.load"}, guarded


def test_legacy_dW_masked_loads_fill_zero():
    fn = _kernel_def("_grouped_gemm_dW_kernel")
    for call in _calls(fn, "load"):
        if ast.unparse(call.func) != "tl.load" or _kw(call, "mask") is None:
            continue
        ptr = ast.unparse(call.args[0])
        if ptr.startswith(("x_ptr", "dY_ptr")):
            other = _kw(call, "other")
            assert other is not None and ast.literal_eval(other) == 0.0, ptr


def _gg():
    pytest.importorskip("triton", reason = "the grouped GEMM is a Triton kernel")
    if not torch.cuda.is_available():
        pytest.skip("grouped GEMM needs a CUDA device")
    import triton.language as tl

    if not hasattr(tl, "make_tensor_descriptor"):
        pytest.skip("the dW kernels call tl.make_tensor_descriptor, which this Triton lacks")
    try:
        from unsloth.kernels.moe.grouped_gemm import interface as gg
    except Exception as exc:  # pragma: no cover - depends on the installed stack
        pytest.skip(f"grouped_gemm is unimportable here: {exc}")
    return gg


def _ref(X, dY, m_sizes, gather, topk, mode, E, N, K):
    X, dY, gather = X.double(), dY.double(), gather.long()
    if mode == "permute_x":
        xs, dys = X[gather // topk], dY
    elif mode == "permute_y":
        xs, dys = X, dY[gather]
    else:
        xs, dys = X, dY
    out = torch.zeros(E, N, K, dtype = torch.float64, device = X.device)
    start = 0
    for e, m in enumerate(m_sizes.tolist()):
        out[e] = dys[start : start + m].T @ xs[start : start + m]
        start += m
    return out


# Ragged counts: an empty expert, 1 row, BLOCK_SIZE_M and +/- 1 (65 = a full tile then a partial one) clean,
# each partial tail followed by a poisoned expert.
M_SIZES = [5, 0, 13, 63, 17, 1, 65, 19, 64, 37, 22]
POISONED = (2, 4, 7, 10)


def _inputs(
    mode,
    dtype,
    poison,
    topk = 1,
):
    E, N, K = len(M_SIZES), 128, 192
    total = sum(M_SIZES)
    m_sizes = torch.tensor(M_SIZES, dtype = torch.int32, device = "cuda")
    g = torch.Generator(device = "cuda").manual_seed(0)
    # Expert-sorted rows map to shuffled token rows (topk = 1, so the gather is a permutation).
    gather = torch.randperm(total, device = "cuda", generator = g).to(torch.int32)
    X = torch.randn(total, K, device = "cuda", generator = g).to(dtype)
    dY = torch.randn(total, N, device = "cuda", generator = g).to(dtype)
    start, sorted_rows = 0, []
    for e, m in enumerate(M_SIZES):
        if e in POISONED:
            sorted_rows.append(torch.arange(start, start + m, device = "cuda"))
        start += m
    rows = torch.cat(sorted_rows)
    # Poison the rows each operand is read at for the poisoned experts: expert-sorted rows are read directly,
    # token rows through the gather.
    x_rows = gather[rows].long() if mode == "permute_x" else rows
    dy_rows = gather[rows].long() if mode == "permute_y" else rows
    X[x_rows] = poison
    dY[dy_rows] = poison
    return E, N, K, m_sizes, gather, X, dY, topk


def _check(gg, monkeypatch, mode, dtype, poison, tma_x, tma_dy):
    E, N, K, m_sizes, gather, X, dY, topk = _inputs(mode, dtype, poison)
    kw = dict(
        BLOCK_SIZE_M = 64, BLOCK_SIZE_N = 64, BLOCK_SIZE_K = 64, num_warps = 4, num_stages = 2,
        permute_x = mode == "permute_x", permute_y = mode == "permute_y",
        use_tma_load_x = tma_x, use_tma_load_dy = tma_dy,
    )  # fmt: skip
    outs = {}
    for kernel in ("legacy", "auto"):
        monkeypatch.setenv("UNSLOTH_MOE_DW_KERNEL", kernel)
        outs[kernel] = gg._grouped_gemm_dW_impl(X, dY, m_sizes, gather, topk, **kw)
    ref = _ref(X, dY, m_sizes, gather, topk, mode, E, N, K)
    clean = [e for e in range(E) if e not in POISONED]
    for kernel, out in outs.items():
        got = out[clean]
        assert torch.isfinite(got).all(), (
            kernel,
            (~torch.isfinite(got)).flatten(1).sum(1).tolist(),
        )
        rel = (got.double() - ref[clean]).norm() / ref[clean].norm()
        assert rel < (3e-3 if dtype == torch.bfloat16 else 5e-4), (kernel, rel)
        assert (out[1] == 0).all(), kernel  # the empty expert
    # Same reduction order per (expert, tile) on the clean experts.
    assert torch.equal(outs["legacy"][clean], outs["auto"][clean])


@pytest.mark.parametrize("poison", [float("inf"), float("nan")])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "mode, tma_x, tma_dy",
    [
        ("permute_x", False, True),
        ("permute_y", True, False),
        ("none", True, False),
        ("none", False, True),
        ("none", True, True),
    ],
)
def test_legacy_dW_one_sided_tma_stays_in_expert(monkeypatch, mode, tma_x, tma_dy, dtype, poison):
    gg = _gg()
    if not gg.supports_tma():
        pytest.skip("TMA loads need sm90+ and a Triton with on-device tensor descriptors")
    _check(gg, monkeypatch, mode, dtype, poison, tma_x, tma_dy)


@pytest.mark.parametrize("poison", [float("inf"), float("nan")])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("mode", ["permute_x", "permute_y", "none"])
def test_legacy_dW_masked_loads_stay_in_expert(monkeypatch, mode, dtype, poison):
    _check(_gg(), monkeypatch, mode, dtype, poison, False, False)
