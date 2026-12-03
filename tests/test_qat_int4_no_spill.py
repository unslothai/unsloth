# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""kernels/qat_int4.py launches without register spills at every accepted group: the CUDA driver keeps the largest
spilled stack frame reserved for every resident thread until exit. Launch recorded on CPU, cross-compiled with the
Triton wheel's ptxas."""

import contextlib
import os
import re
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

torch = pytest.importorskip("torch")
triton = pytest.importorskip("triton")

PTXAS = Path(triton.__file__).parent / "backends" / "nvidia" / "bin" / "ptxas"
pytestmark = pytest.mark.skipif(not PTXAS.exists(), reason = "no ptxas in the Triton wheel")

GROUPS = [16, 32, 64, 128, 256, 512, 1024]
ARCHES = [75, 80, 89, 90]
TRITON_VERSION = tuple(int(x) for x in re.findall(r"\d+", triton.__version__)[:2])

# Measured residual spills a given Triton leaves at one exact (kernel, GROUP, arch); every other case must be 0.
# Triton 3.2 (the torch 2.6 floor) at sm89, GROUP 256: 8 B stack, 4 B spill stores / loads. Triton 3.3+ is 0 there.
# A real spill regression is far larger (BLOCK_ROWS 64 x GROUP 1024 spills over 1000 B), so the ceiling still fails it.
KNOWN_SPILL = {((3, 2), "symmetric", 256, 89): (8, (4, 4))}


def _assert_no_spill(kind, group, cc, stack, spills):
    max_stack, (max_stores, max_loads) = KNOWN_SPILL.get(
        (TRITON_VERSION, kind, group, cc), (0, (0, 0))
    )
    ok = stack <= max_stack and spills[0] <= max_stores and spills[1] <= max_loads
    assert ok, (
        f"{kind} GROUP {group} sm{cc} Triton {triton.__version__}: {stack} B stack, spills {spills}, "
        f"allowed {max_stack} B stack, spills {(max_stores, max_loads)}"
    )


@pytest.fixture
def qat_int4(monkeypatch):
    for name, path in (
        ("unsloth", ROOT / "unsloth"),
        ("unsloth.kernels", ROOT / "unsloth" / "kernels"),
    ):
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(path)]
        monkeypatch.setitem(sys.modules, name, pkg)
    rocm = types.ModuleType("unsloth.rocm_build")
    rocm.is_rocm_torch = lambda _torch: False
    monkeypatch.setitem(sys.modules, "unsloth.rocm_build", rocm)
    monkeypatch.delitem(sys.modules, "unsloth.kernels.qat_int4", raising = False)
    import importlib

    module = importlib.import_module("unsloth.kernels.qat_int4")
    yield module
    sys.modules.pop("unsloth.kernels.qat_int4", None)


def _launch(
    qat_int4,
    monkeypatch,
    rows,
    group,
    symmetric = False,
):
    seen = {}

    class _Recorder:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                seen.update(grid = grid, args = args, kwargs = kwargs)

            return launch

    name = "_int4_symmetric_kernel" if symmetric else "_int4_residual_kernel"
    monkeypatch.setattr(qat_int4, name, _Recorder())
    monkeypatch.setattr(torch.cuda, "device", lambda _device: contextlib.nullcontext())
    W = torch.empty(rows, 4 * group, dtype = torch.float16, device = "meta")
    merged = torch.empty(rows, 4 * group, dtype = torch.float32, device = "meta")
    if symmetric:
        qat_int4.int4_symmetric_quantized(merged, W, group)
    else:
        qat_int4.int4_residual(merged, W, group)
    return seen


def _ptxas(cc):
    """The ptxas Triton compiles this arch with: its PTX version follows that binary (3.9: ptxas-blackwell from sm90).
    get_ptxas differs per Triton: absent up to 3.2 (one ptxas), get_ptxas(arch) -> (path, version) in 3.3,
    get_ptxas() -> NvidiaTool in 3.4 - 3.5, get_ptxas(arch) -> NvidiaTool from 3.6."""
    try:
        from triton.backends.nvidia.compiler import get_ptxas
    except ImportError:
        return str(PTXAS)
    import inspect

    tool = get_ptxas(cc) if inspect.signature(get_ptxas).parameters else get_ptxas()
    return tool[0] if isinstance(tool, tuple) else tool.path


def _ptxas_report(
    fn,
    constexprs,
    num_warps,
    cc,
    symmetric = False,
):
    from triton.backends.compiler import GPUTarget

    out_dtype = "*fp16" if cc < 80 else "*bf16"
    signature = {
        "M": "*fp32",
        "W": out_dtype,
        "OUT": out_dtype,
        "rows": "i32",
        "stride_m": "i32",
        "stride_w": "i32",
        "stride_o": "i32",
    }
    if symmetric:
        del signature["W"], signature["stride_w"]
    if TRITON_VERSION >= (3, 3):
        signature.update({k: "constexpr" for k in constexprs})
    # Positional: Triton 3.3+ names it constexprs, 3.0 - 3.2 constants (the declared floor is Triton 3.0).
    kernel = triton.compile(
        triton.compiler.ASTSource(fn, signature, constexprs),
        target = GPUTarget("cuda", cc, 32),
        options = dict(num_warps = num_warps),
    )
    with tempfile.TemporaryDirectory() as tmp:
        ptx = os.path.join(tmp, "k.ptx")
        with open(ptx, "w") as f:
            f.write(kernel.asm["ptx"])
        arch = f"sm_{cc}a" if cc >= 90 else f"sm_{cc}"
        run = subprocess.run(
            [_ptxas(cc), "-v", f"--gpu-name={arch}", ptx, "-o", os.devnull],
            capture_output = True,
            text = True,
        )
    report = run.stderr + run.stdout
    stack = re.findall(r"(\d+) bytes stack frame", report)
    spills = re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads", report)
    assert run.returncode == 0 and stack and spills, report
    return int(stack[0]), tuple(map(int, spills[0]))


@pytest.mark.parametrize("cc", ARCHES)
@pytest.mark.parametrize("group", GROUPS)
def test_no_register_spill_at_any_group(qat_int4, monkeypatch, group, cc):
    kernel = qat_int4._int4_residual_kernel
    seen = _launch(qat_int4, monkeypatch, rows = 130, group = group)
    kwargs = dict(seen["kwargs"])
    num_warps = kwargs.pop("num_warps")
    kwargs.pop("enable_fp_fusion")
    block_rows = kwargs["BLOCK_ROWS"]
    assert kwargs["GROUP"] == group
    assert seen["grid"] == (-(-130 // block_rows), 4)
    stack, spills = _ptxas_report(kernel, kwargs, num_warps, cc)
    _assert_no_spill("residual", group, cc, stack, spills)


def test_small_groups_keep_32_rows(qat_int4, monkeypatch):
    """Groups up to 128 (the defaults are 32 and 128) launch exactly as before."""
    for group in (16, 32, 64, 128):
        assert _launch(qat_int4, monkeypatch, rows = 130, group = group)["kwargs"]["BLOCK_ROWS"] == 32


@pytest.mark.parametrize("cc", ARCHES)
@pytest.mark.parametrize("group", GROUPS)
def test_symmetric_kernel_no_register_spill(qat_int4, monkeypatch, group, cc):
    kernel = qat_int4._int4_symmetric_kernel
    seen = _launch(qat_int4, monkeypatch, rows = 130, group = group, symmetric = True)
    kwargs = dict(seen["kwargs"])
    num_warps = kwargs.pop("num_warps")
    kwargs.pop("enable_fp_fusion")
    assert kwargs["GROUP"] == group
    assert seen["grid"] == (-(-130 // kwargs["BLOCK_ROWS"]), 4)
    stack, spills = _ptxas_report(kernel, kwargs, num_warps, cc, symmetric = True)
    _assert_no_spill("symmetric", group, cc, stack, spills)
