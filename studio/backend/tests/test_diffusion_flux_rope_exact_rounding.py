# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The FLUX.2 RoPE kernel (also FLUX.3's eager RoPE and the ROCm fused path) rounds every product and sum on its own
with inline ``mul.rn`` / ``add.rn`` PTX on NVIDIA, and keeps the plain float32 ops on ROCm and under the interpreter.

``enable_fp_fusion=False`` alone is not enough: Triton 3.5 / 3.6 emit packed ``mul.rn.f32x2`` / ``add.rn.f32x2`` for
sm_100+, and their ptxas contracts those into FFMA on sm_120 for fp16 / bf16 cos and sin, which rounds once where
stock rounds twice."""

from __future__ import annotations

import ast
import inspect
import os
import re
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import pytest

from core.inference import diffusion_flux2_rope as fr

torch = pytest.importorskip("torch")
from torch.torch_version import TorchVersion  # noqa: E402

_BACKEND = Path(__file__).resolve().parents[1]
_CUDA_TORCH_VERSION = TorchVersion(str(torch.__version__).split("+")[0] + "+cu130")
_MUL = "mul.rn.f32 $0, $1, $2;"
_ADD = "add.rn.f32 $0, $1, $2;"


@pytest.fixture
def cuda_torch(monkeypatch):
    monkeypatch.delenv("TRITON_INTERPRET", raising = False)
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    monkeypatch.setattr(torch, "__version__", _CUDA_TORCH_VERSION, raising = False)


def test_nvidia_uses_inline_ptx_rounding(cuda_torch):
    assert fr.exact_rounding_ptx() is True


def test_rocm_keeps_plain_ops(cuda_torch, monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "6.4.0", raising = False)
    assert fr.exact_rounding_ptx() is False
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    monkeypatch.setattr(torch, "__version__", TorchVersion("2.9.1+rocm6.4"), raising = False)
    assert fr.exact_rounding_ptx() is False


def test_interpreter_keeps_plain_ops(cuda_torch, monkeypatch):
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    assert fr.exact_rounding_ptx() is False


def _func(module, name: str) -> ast.FunctionDef:
    tree = ast.parse(Path(module.__file__).read_text(encoding = "utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(name)


def _rn_if(kernel: ast.FunctionDef) -> ast.If:
    found = [
        n
        for n in ast.walk(kernel)
        if isinstance(n, ast.If) and isinstance(n.test, ast.Name) and n.test.id == "RN"
    ]
    assert len(found) == 1, "one RN branch"
    return found[0]


def _float_ops(nodes) -> list:
    return [
        n
        for stmt in nodes
        for n in ast.walk(stmt)
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Mult))
    ]


def _calls(nodes) -> list:
    return [
        n.func.id
        for stmt in nodes
        for n in ast.walk(stmt)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    ]


def test_rope_branch_rounds_each_product_and_sum():
    module, builder, targets = fr, "_kernel", {"oe", "od"}
    fn = _func(module, "_rope_fwd")
    assert "RN" in [a.arg for a in fn.args.args]
    branch = _rn_if(fn)
    assert {t.id for s in branch.body for t in s.targets} == targets
    assert {t.id for s in branch.orelse for t in s.targets} == targets
    # NVIDIA branch: two rounded products and one rounded sum per output, no bare float add / mul
    ops = _float_ops(branch.body)
    assert not [o for o in ops if isinstance(o.op, ast.Add)]
    assert not [o for o in ops if isinstance(o.op, ast.Mult)]
    calls = _calls(branch.body)
    assert calls.count("_add_rn") == len(targets)
    assert calls.count("_mul_rn") == 2 * len(targets)
    # ROCm / interpreter branch: the plain expression, as before
    assert not {"_add_rn", "_mul_rn"} & set(_calls(branch.orelse))
    src = ast.get_source_segment(
        Path(module.__file__).read_text(encoding = "utf-8"), _func(module, builder)
    )
    assert src.count(_MUL) == 1 and src.count(_ADD) == 1
    assert src.count('"=f,f,f"') == 2 and src.count("pack = 1") == 2


def test_launch_passes_the_gate():
    src = ast.get_source_segment(
        Path(fr.__file__).read_text(encoding = "utf-8"), _func(fr, "_kernel")
    )
    assert "rn = exact_rounding_ptx()" in src and "RN = rn," in src


def test_flux3_and_rocm_fused_reuse_the_gated_kernel():
    from core.inference import diffusion_flux3_rope as f3
    from core.inference import diffusion_rocm_fused as rf
    for fn in (f3._kernel, rf._rope_kernel):
        assert "from .diffusion_flux2_rope import _kernel" in inspect.getsource(fn)


# ---- SASS: compile on CPU for Blackwell with Triton's bundled ptxas, no GPU needed ----


def _triton_sass_tools():
    triton = pytest.importorskip("triton")
    try:
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource
    except Exception:  # noqa: BLE001
        pytest.skip("Triton compiler API not available")
    cuobjdump = Path(triton.__file__).parent / "backends" / "nvidia" / "bin" / "cuobjdump"
    if not cuobjdump.exists():
        pytest.skip("Triton has no bundled cuobjdump")
    return triton, GPUTarget, ASTSource, str(cuobjdump)


def _flux2_jit(triton):
    launch = fr._kernel()
    if launch is None:
        pytest.skip("no Triton")
    for cell in launch.__closure__ or ():
        if isinstance(cell.cell_contents, triton.runtime.jit.JITFunction):
            return cell.cell_contents
    raise AssertionError("no JIT kernel")


@pytest.mark.parametrize("arch", [100, 120])
@pytest.mark.parametrize(
    "x_dtype,freq_dtype", [("fp16", "fp16"), ("fp16", "fp32"), ("fp32", "fp32"), ("fp32", "bf16")]
)
def test_flux2_rope_sass_has_no_fma_on_blackwell(arch, x_dtype, freq_dtype, cuda_torch):
    """The kernel the NVIDIA launch builds has no FMA at all: two products and a sum, each rounded."""
    triton, GPUTarget, ASTSource, cuobjdump = _triton_sass_tools()
    kernel = _flux2_jit(triton)
    consts = {"HALF": 64, "BLOCK": 2048}
    if "RN" in kernel.arg_names:
        consts["RN"] = fr.exact_rounding_ptx()
    sig = {n: ("constexpr" if n in consts else "i32") for n in kernel.arg_names}
    sig.update(X = f"*{x_dtype}", OUT = f"*{x_dtype}", COS = f"*{freq_dtype}", SIN = f"*{freq_dtype}")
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
            options = {"num_warps": 4, "enable_fp_fusion": False},
        )
    except Exception as exc:  # noqa: BLE001 -- this Triton / ptxas cannot target the arch
        pytest.skip(f"cannot compile for sm_{arch}: {type(exc).__name__}")
    with tempfile.TemporaryDirectory() as tmp:
        cubin = Path(tmp) / "k.cubin"
        cubin.write_bytes(compiled.asm["cubin"])
        sass = subprocess.run(
            [cuobjdump, "-sass", str(cubin)], capture_output = True, text = True, check = True
        ).stdout
    assert re.search(r"\bFMUL2?\b", sass), "SASS not parsed"
    assert not re.findall(
        r"\bFFMA2?\b", sass
    ), f"sm_{arch} RoPE contracted into FMA (Triton {triton.__version__})"


def test_interpreter_runs_the_plain_branch_bitwise():
    """Under TRITON_INTERPRET=1 the kernel takes the plain branch (no inline PTX) and still matches stock."""
    pytest.importorskip("triton")
    code = textwrap.dedent(
        """
        import torch
        from core.inference import diffusion_flux2_rope as fr
        import triton
        assert fr.exact_rounding_ptx() is False
        launch = fr._kernel()
        k = [c.cell_contents for c in launch.__closure__ if hasattr(c.cell_contents, "fn")][0]
        g = torch.Generator().manual_seed(0)
        B, S, H, D = 1, 7, 3, 8
        x = torch.randn(B, S, H, D, generator = g).half()
        ang = torch.rand(S, D // 2, generator = g, dtype = torch.float64) * 60
        cos = ang.cos().repeat_interleave(2, -1).float()
        sin = ang.sin().repeat_interleave(2, -1).float()
        out = torch.empty_like(x)
        k[(B * S,)](x, cos, sin, out, S, H, *x.stride()[:3], cos.stride(0), sin.stride(0), *out.stride()[:3],
                    HALF = D // 2, BLOCK = triton.next_power_of_2(H * D // 2), RN = fr.exact_rounding_ptx())
        xr, xi = x.reshape(B, S, H, -1, 2).unbind(-1)
        rot = torch.stack([-xi, xr], dim = -1).flatten(3)
        ref = (x.float() * cos[None, :, None] + rot.float() * sin[None, :, None]).to(x.dtype)
        assert torch.equal(out, ref)
        print("OK")
        """
    )
    env = dict(os.environ, TRITON_INTERPRET = "1", PYTHONPATH = str(_BACKEND))
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output = True, text = True, env = env, cwd = str(_BACKEND)
    )
    assert proc.returncode == 0 and "OK" in proc.stdout, proc.stderr[-2000:]
