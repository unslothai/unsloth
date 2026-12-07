# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""FLUX.3 Q / K kernel RoPE: inline ``mul.rn`` / ``add.rn`` on NVIDIA (ptxas contracts the plain ops into FFMA on
sm_100 / sm_120 with Triton 3.6 despite ``enable_fp_fusion=False``), plain ops on ROCm and the interpreter. CPU only."""

from __future__ import annotations

import ast
import inspect
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from core.inference import diffusion_flux2_rope as fr
from core.inference import diffusion_flux3_qk_rope as qr

torch = pytest.importorskip("torch")
from torch.torch_version import TorchVersion  # noqa: E402

_CUDA_TORCH_VERSION = TorchVersion(str(torch.__version__).split("+")[0] + "+cu130")


@pytest.fixture
def cuda_torch(monkeypatch):
    monkeypatch.delenv("TRITON_INTERPRET", raising = False)
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    monkeypatch.setattr(torch, "__version__", _CUDA_TORCH_VERSION, raising = False)


def test_shares_the_flux2_gate(cuda_torch, monkeypatch):
    assert qr.exact_rounding_ptx is fr.exact_rounding_ptx
    assert qr.exact_rounding_ptx() is True
    monkeypatch.setattr(torch.version, "hip", "6.4.0", raising = False)
    assert qr.exact_rounding_ptx() is False
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    assert qr.exact_rounding_ptx() is False


def _kernel_def() -> ast.FunctionDef:
    tree = ast.parse(Path(qr.__file__).read_text(encoding = "utf-8"))
    return next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_f3_qk_norm_rope"
    )


def _calls(nodes) -> list:
    return [
        n.func.id
        for stmt in nodes
        for n in ast.walk(stmt)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    ]


def test_rope_branch_rounds_each_product_and_sum():
    fn = _kernel_def()
    assert "RN" in [a.arg for a in fn.args.args]
    found = [
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.If) and isinstance(n.test, ast.Name) and n.test.id == "RN"
    ]
    assert len(found) == 1, "one RN branch"
    branch = found[0]
    assert {t.id for s in branch.body for t in s.targets} == {"y"}
    assert {t.id for s in branch.orelse for t in s.targets} == {"y"}
    # NVIDIA: two rounded products and one rounded sum, no bare float add / mul left to contract
    body_ops = [
        n
        for s in branch.body
        for n in ast.walk(s)
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Mult))
    ]
    assert [type(o.op).__name__ for o in body_ops] == ["Mult"]  # pn * sign: exact, a sign flip
    calls = _calls(branch.body)
    assert calls.count("_add_rn") == 1 and calls.count("_mul_rn") == 2
    assert not {"_add_rn", "_mul_rn"} & set(_calls(branch.orelse))
    src = inspect.getsource(qr._kernel)
    assert src.count("mul.rn.f32 $0, $1, $2;") == 1 and src.count("add.rn.f32 $0, $1, $2;") == 1
    assert src.count('"=f,f,f"') == 2 and src.count("pack = 1") == 2


def test_launch_passes_the_gate():
    src = inspect.getsource(qr.launch)
    assert "RN = exact_rounding_ptx()," in src


def _compile_sass(arch, x_dtype, w_dtype, dim):
    triton = pytest.importorskip("triton")
    try:
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource
    except Exception:  # noqa: BLE001
        pytest.skip("Triton compiler API not available")
    bin_dir = Path(triton.__file__).parent / "backends" / "nvidia" / "bin"
    cuobjdump = bin_dir / ("cuobjdump.exe" if sys.platform == "win32" else "cuobjdump")
    if not cuobjdump.exists():
        pytest.skip("Triton has no bundled cuobjdump")
    kernel = qr._kernel()
    consts = {"D": dim, "ROWS": qr._ROWS, "G": max(1, dim // 128)}
    if "TREE" in kernel.arg_names:
        consts["TREE"] = qr.explicit_lane_tree()
    if "RN" in kernel.arg_names:
        consts["RN"] = qr.exact_rounding_ptx()
    sig = {}
    for name in kernel.arg_names:
        if name in consts:
            sig[name] = "constexpr"
        elif name.endswith("_ptr"):
            sig[name] = "*fp32"
        else:
            sig[name] = "fp32" if name == "eps" else "i32"
    sig.update(x_ptr = f"*{x_dtype}", out_ptr = f"*{x_dtype}", w_ptr = f"*{w_dtype}")
    if "constexprs" in inspect.signature(ASTSource.__init__).parameters:
        src = ASTSource(
            kernel, sig, constexprs = {(kernel.arg_names.index(k),): v for k, v in consts.items()}
        )
    else:
        src = ASTSource(kernel, sig, constants = consts)
    try:
        compiled = triton.compile(
            src,
            target = GPUTarget("cuda", arch, 32),
            options = {"num_warps": qr._WARPS, "enable_fp_fusion": False},
        )
    except Exception as exc:  # noqa: BLE001
        # skip only when this Triton's ptxas cannot target the arch; a kernel / inline asm error must fail
        if arch == 80 or f"'sm_{arch}" not in str(exc) or "is not defined" not in str(exc):
            raise
        pytest.skip(f"cannot compile for sm_{arch}: {type(exc).__name__}")
    with tempfile.TemporaryDirectory() as tmp:
        cubin = Path(tmp) / "k.cubin"
        cubin.write_bytes(compiled.asm["cubin"])
        return subprocess.run(
            [str(cuobjdump), "-sass", str(cubin)], capture_output = True, text = True, check = True
        ).stdout


def _ffma(sass: str) -> int:
    return len(re.findall(r"\bFFMA\b", sass)) + 2 * len(re.findall(r"\bFFMA2\b", sass))


@pytest.mark.parametrize("arch", [90, 100, 120])
@pytest.mark.parametrize(
    "x_dtype,w_dtype,dim",
    [
        ("bf16", "fp32", 128),
        ("fp16", "fp32", 128),
        ("bf16", "bf16", 128),
        ("fp16", "fp16", 64),
        ("bf16", "bf16", 256),
    ],
)
def test_no_rope_contraction_on_hopper_or_blackwell(arch, x_dtype, w_dtype, dim, cuda_torch):
    """As launched on NVIDIA: no FFMA beyond sm_80's except the sum of squares (3 adds per lane slot per warp of
    data; a 16-bit float squared is exact in float32, so fusing those cannot change the sum).

    Fails before the change on Triton 3.6 / sm_120: one extra FFMA per RoPE output (D=128: 28 > 12)."""
    base = _ffma(_compile_sass(80, x_dtype, w_dtype, dim))
    sass = _compile_sass(arch, x_dtype, w_dtype, dim)
    assert re.search(r"\bFMUL2?\b", sass), "SASS not parsed"
    squares = 3 * (qr._ROWS * 32 // (32 * qr._WARPS)) * max(1, dim // 128)
    assert (
        0 <= _ffma(sass) - base <= squares
    ), f"sm_{arch} RoPE contracted into FMA (Triton {sys.modules['triton'].__version__})"
