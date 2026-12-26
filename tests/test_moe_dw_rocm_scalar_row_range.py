# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""ROCm: vector-loading expert row ranges gave wrong ranges on gfx1151 (Triton 3.6), so loads are scalar."""

import importlib
import sys
import types
from pathlib import Path

import pytest
from real_accelerator import has_real_cuda

ROOT = Path(__file__).resolve().parents[1]

torch = pytest.importorskip("torch")
triton = pytest.importorskip("triton")


def _stub_unsloth(monkeypatch):
    stubs = {
        "unsloth": ROOT / "unsloth",
        "unsloth.kernels": ROOT / "unsloth" / "kernels",
        "unsloth.kernels.moe": ROOT / "unsloth" / "kernels" / "moe",
    }
    for name, path in stubs.items():
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(path)]
        monkeypatch.setitem(sys.modules, name, pkg)
    sys.modules["unsloth"].DEVICE_TYPE = "cuda"
    device_type = types.ModuleType("unsloth.device_type")
    device_type.cuda_visible_capabilities = lambda: ()
    monkeypatch.setitem(sys.modules, device_type.__name__, device_type)
    utils = types.ModuleType("unsloth.kernels.utils")
    utils.torch_gpu_device = lambda device: torch.cuda.device(device)
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    for name in list(sys.modules):
        if name.startswith("unsloth.kernels.moe."):
            monkeypatch.delitem(sys.modules, name)


@pytest.fixture
def gi(monkeypatch):
    _stub_unsloth(monkeypatch)
    module = importlib.import_module("unsloth.kernels.moe.grouped_gemm.interface")
    monkeypatch.delenv("UNSLOTH_MOE_DW_KERNEL", raising = False)
    module._PER_EXPERT_DW_FITS.clear()
    module._DW_CARD_FITS.clear()
    yield module
    for name in list(sys.modules):
        if name.startswith("unsloth.kernels.moe."):
            sys.modules.pop(name, None)


def test_scalar_row_range_compiles_for_gfx1151(monkeypatch):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    import triton.language as tl

    _stub_unsloth(monkeypatch)
    bw = importlib.import_module("unsloth.kernels.moe.grouped_gemm.kernels.backward")
    if not hasattr(tl, "make_tensor_descriptor"):
        pytest.skip(
            reason = f"Triton {triton.__version__} has no tl.make_tensor_descriptor, which the dW kernel source names"
        )
    sig = {
        "x_ptr": "*bf16",
        "dY_ptr": "*bf16",
        "dW_ptr": "*bf16",
        "m_sizes_ptr": "*i32",
        "gather_indices_ptr": "*i64",
        "NUM_TOKENS": "i32",
        "NUM_SMS": "i32",
    }
    const = {
        "TOPK": 4,
        "NUM_EXPERTS": 16,
        "N": 512,
        "K": 512,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 128,
        "BLOCK_SIZE_M": 64,
        "PERMUTE_X": True,
        "PERMUTE_Y": False,
        "USE_TMA_LOAD_dY": False,
        "USE_TMA_LOAD_X": False,
        "USE_TMA_STORE": False,
        "acc_dtype": tl.float32,
        "ACCUMULATE": False,
        "EXPERTS_POW2": 16,
        "SCALAR_ROW_RANGE": True,
    }
    for name in const:
        sig[name] = "constexpr"
    attrs = {(i,): [["tt.divisibility", 16], ["tt.pointer_range", 32]] for i in range(5)}
    try:
        kernel = triton.compile(
            ASTSource(bw._grouped_gemm_dW_per_expert_kernel, sig, const, attrs),
            target = GPUTarget("hip", "gfx1151", 32),
            options = {"num_warps": 8, "num_stages": 2},
        )
    except Exception as e:
        if (
            "hip" in str(e).lower() and "backend" in str(e).lower()
        ):  # pragma: no cover - no AMD backend installed
            pytest.skip(reason = f"no AMD backend: {e}")
        raise
    ttgir = kernel.asm["ttgir"]
    assert "tt.reduce" not in ttgir


def test_kernel_import_error_is_not_a_skip(monkeypatch):
    real_import = importlib.import_module

    def broken(name, *args, **kwargs):
        if name == "unsloth.kernels.moe.grouped_gemm.kernels.backward":
            raise RuntimeError("injected kernel import error")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", broken)
    with pytest.raises(RuntimeError, match = "injected kernel import error"):
        try:
            test_scalar_row_range_compiles_for_gfx1151(monkeypatch)
        except pytest.skip.Exception as e:
            pytest.fail(f"kernel import error reported as a skip: {e}")


def _routing(E, TT, kind):
    if kind == "edges":
        m = torch.tensor([0, 1, 63, 64, 65, 127, 128, 129, 2, 0, 31, 33, 255, 257, 1, 0][:E])
        m[E // 2] += TT - int(m.sum())
    else:
        m = torch.zeros(E, dtype = torch.int64)
        m[-1] = TT
    return m.to(device = "cuda", dtype = torch.int32)


def _ref(X, dY, m_sizes, gather, topk, permute_x, E, N, K):
    X, dY = X.double(), dY.double()
    out = torch.zeros(E, N, K, dtype = torch.float64, device = X.device)
    start = 0
    for e, m in enumerate(m_sizes.tolist()):
        rows = torch.arange(start, start + m, device = X.device)
        xr = gather[rows].long() // topk if permute_x else rows
        dr = rows if permute_x else gather[rows].long()
        out[e] = dY[dr].T @ X[xr]
        start += m
    return out


@pytest.mark.skipif(not has_real_cuda(), reason = "launches the Triton dW kernel, needs a GPU")
@pytest.mark.parametrize("kind", ["edges", "all_last"])
@pytest.mark.parametrize("permute_x", [True, False], ids = ["permute_x", "permute_y"])
def test_rocm_launch_uses_scalar_row_range(gi, monkeypatch, kind, permute_x):
    E, N, K, T, topk = 16, 256, 512, 512, 4
    g = torch.Generator(device = "cuda").manual_seed(0)
    X = torch.randn(T if permute_x else T * topk, K, device = "cuda", generator = g).bfloat16()
    dY = torch.randn(T * topk, N, device = "cuda", generator = g).bfloat16()
    m_sizes = _routing(E, T * topk, kind)
    gather = torch.randperm(T * topk, device = "cuda", generator = g).to(torch.int32)
    kw = dict(
        BLOCK_SIZE_M = 64,
        BLOCK_SIZE_N = 64,
        BLOCK_SIZE_K = 128,
        num_warps = 8,
        num_stages = 2,
        permute_x = permute_x,
        permute_y = not permute_x,
    )
    seen = []
    real = gi._grouped_gemm_dW_per_expert_kernel

    class Recorder:
        def __getitem__(self, grid):
            def launch(**kwargs):
                seen.append(kwargs.get("SCALAR_ROW_RANGE"))
                return real[grid](**kwargs)

            return launch

    real_rocm = gi.is_rocm_torch(torch)
    monkeypatch.setattr(gi, "_grouped_gemm_dW_per_expert_kernel", Recorder())
    if (
        not real_rocm
    ):  # The vector form misbehaves on gfx1151, so compare against it on NVIDIA only.
        monkeypatch.setattr(gi, "is_rocm_torch", lambda torch_mod = None: False)
        vector = gi._grouped_gemm_dW_impl(X, dY, m_sizes, gather, topk, **kw)
    monkeypatch.setattr(gi, "is_rocm_torch", lambda torch_mod = None: True)
    scalar = gi._grouped_gemm_dW_impl(X, dY, m_sizes, gather, topk, **kw)
    torch.cuda.synchronize()
    if not real_rocm:
        assert seen == [None, True]
        assert torch.equal(vector, scalar)  # same rows, same accumulation order
    else:
        assert seen == [True]
    ref = _ref(X, dY, m_sizes, gather, topk, permute_x, E, N, K)
    assert float((scalar.double() - ref).norm() / ref.norm()) < 5e-3


@pytest.mark.skipif(not has_real_cuda(), reason = "launches the Triton dW kernel, needs a GPU")
def test_rocm_lds_fallback_drops_scalar_flag(gi, monkeypatch):
    E, N, K, T, topk = 16, 256, 512, 64, 4
    g = torch.Generator(device = "cuda").manual_seed(7)
    X = torch.randn(T, K, device = "cuda", generator = g).bfloat16()
    dY = torch.randn(T * topk, N, device = "cuda", generator = g).bfloat16()
    m_sizes = torch.full((E,), T * topk // E, device = "cuda", dtype = torch.int32)
    gather = torch.randperm(T * topk, device = "cuda", generator = g).to(torch.int32)
    kw = dict(
        BLOCK_SIZE_M = 64,
        BLOCK_SIZE_N = 64,
        BLOCK_SIZE_K = 256,
        num_warps = 8,
        num_stages = 4,
        permute_x = True,
    )
    monkeypatch.setenv("UNSLOTH_MOE_DW_KERNEL", "legacy")
    legacy = gi._grouped_gemm_dW_impl(X, dY, m_sizes, gather, topk, **kw)
    monkeypatch.delenv("UNSLOTH_MOE_DW_KERNEL")

    class OverLds:
        def __getitem__(self, grid):
            def launch(**kwargs):
                assert kwargs.get("SCALAR_ROW_RANGE") is True
                raise gi.OutOfResources(81920, 65536, "shared memory")

            return launch

    monkeypatch.setattr(gi, "_grouped_gemm_dW_per_expert_kernel", OverLds())
    monkeypatch.setattr(gi, "_card_smem", lambda index: None)
    monkeypatch.setattr(gi, "is_rocm_torch", lambda torch_mod = None: True)
    got = gi._grouped_gemm_dW_impl(X, dY, m_sizes, gather, topk, **kw)
    torch.cuda.synchronize()
    assert torch.equal(got, legacy)
