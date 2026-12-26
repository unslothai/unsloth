# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
"""launch() silently takes the slow path unless the constexprs end the signature."""

import contextlib

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
from unsloth.kernels import large_head_attention as LH  # noqa: E402
from unsloth.kernels import nvfp4 as NVFP4  # noqa: E402
from unsloth.kernels import rope_embedding as ROPE  # noqa: E402
from unsloth.kernels import swiglu as GLU  # noqa: E402
from unsloth.kernels import triton_launch  # noqa: E402


@pytest.fixture
def calls(monkeypatch):
    seen = []

    def record(kernel, grid, args, n_tensors, constexprs, device, **options):
        names = list(kernel.arg_names)
        assert set(names[len(args) :]) == set(constexprs), names[len(args) :]
        assert all(isinstance(a, torch.Tensor) for a in args[:n_tensors])
        assert all(type(g) is int for g in grid)
        assert set(options) <= {"num_warps", "num_stages", "enable_fp_fusion"}
        seen.append((kernel, dict(zip(names, args))))

    for module in (LH, ROPE, GLU, NVFP4):
        monkeypatch.setattr(module, "launch_eager", record)
        if hasattr(module, "torch_gpu_device"):
            monkeypatch.setattr(module, "torch_gpu_device", lambda d: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
    return seen


def test_rope(calls):
    q, k = torch.randn(2, 8, 5, 64), torch.randn(2, 4, 5, 64)
    cos, sin = torch.randn(5, 64), torch.randn(5, 64)
    for key in (k, None):
        ROPE._rope_launch(q, q, key, key, cos, sin, None, False, False, True, ROPE._eager_kernel)
    (kernel, bound), (_, alone) = calls
    assert bound["Q"] is q and bound["K"] is k and bound["cos"] is cos and bound["sin"] is sin
    assert bound["n_heads_K"] == 4 and alone["n_heads_K"] == 0


def test_rope_with_a_wrapper_keeps_triton(calls):
    q, cos, seen = torch.randn(1, 2, 3, 8), torch.randn(3, 8), []

    class Wrapped:
        def __getitem__(self, grid):
            return lambda *a, **k: seen.append((grid, len(a), k))

    ROPE._rope_launch(
        q, q, None, None, cos, cos, None, False, False, True, lambda kernel: Wrapped()
    )
    assert not calls and len(seen) == 1 and seen[0][2]["enable_fp_fusion"] is True


def test_swiglu(calls):
    x = torch.empty(4, 32, device = "meta")
    GLU.swiglu_fg_kernel(x, x)
    GLU.swiglu_DWf_DW_dfg_kernel(x, x, x)
    assert [c[0] for c in calls] == [GLU._fg_kernel, GLU._DWf_DW_dfg_kernel]


def test_nvfp4(calls, monkeypatch):
    monkeypatch.setattr(NVFP4, "_fp8_triton_device_context", lambda t: contextlib.nullcontext())
    monkeypatch.setattr(NVFP4, "_gemv_config", lambda M, device: (2, 4, 512, 2))
    monkeypatch.setattr(NVFP4, "_CONFIG_HOOK", lambda *a: (16, 64, 64, 4, 3, 2))
    out, half, rows = 128, 256, 3
    packed = torch.zeros((out, half), dtype = torch.uint8)
    scale, global_scale = torch.ones((out, half // 8), dtype = torch.float8_e4m3fn), torch.ones(1)
    x, grad = torch.zeros(rows, 2 * half).half(), torch.zeros(rows, out).half()
    NVFP4._nvfp4_dequantize_triton(packed, scale, global_scale, torch.float16)
    assert NVFP4._nvfp4_matmul_fwd_gemv(x, packed, scale, global_scale) is not None
    NVFP4._nvfp4_matmul_fwd_fused(x, packed, scale, global_scale)
    NVFP4._nvfp4_matmul_dx_fused(grad, packed, scale, global_scale)
    assert [c[0] for c in calls] == [
        NVFP4._nvfp4_dequant_kernel,
        NVFP4._nvfp4_gemv_rows_kernel,
        NVFP4._nvfp4_matmul_fwd_kernel,
        NVFP4._split_sum_kernel,
        NVFP4._nvfp4_matmul_dx_kernel,
        NVFP4._split_sum_kernel,
    ]
    bound = calls[0][1]
    assert (bound["rows"], bound["half_cols"], bound["scale_cols"]) == (out, half, half // 8)
    for _, bound in (calls[1], calls[2], calls[4]):
        assert (bound["M"], bound["N"], bound["K"]) == (rows, out, 2 * half)
        assert bound["packed_ptr"] is packed and bound["global_scale_ptr"] is global_scale
        assert (bound["half_cols"], bound["scale_cols"]) == (half, half // 8)
        assert (bound["stride_pr"], bound["stride_sr"]) == (half, half // 8)


@pytest.mark.parametrize("message, kept", [("out of resources", True), ("out of memory", False)])
def test_nvfp4_sees_a_failed_first_launch(monkeypatch, message, kept):
    # The first launch goes through Triton: a refused tile falls back, a driver fault is raised.
    def triton_run(self, *args, **kwargs):
        raise RuntimeError(f"Triton Error [CUDA]: {message}" if not kept else message)

    launch_eager, reached = triton_launch.launch_eager, []

    def on_a_card(*args, **options):
        reached.append(args[0])
        launch_eager(*args[:5], torch.device("cuda", 0), **options)

    monkeypatch.setattr(NVFP4, "launch_eager", on_a_card)
    monkeypatch.setattr(NVFP4, "_fp8_triton_device_context", lambda t: contextlib.nullcontext())
    monkeypatch.setattr(NVFP4, "_gemv_config", lambda M, device: (2, 4, 512, 2))
    monkeypatch.setattr(NVFP4, "_GEMV_BROKEN", set())
    monkeypatch.setattr(triton_launch.triton.runtime.jit.JITFunction, "run", triton_run)
    monkeypatch.setattr(torch.Tensor, "data_ptr", lambda self: 0)
    for name, value in dict(_HIP = False, _ENABLED = True, _CACHE = {}, _KERNELS = {}).items():
        monkeypatch.setattr(triton_launch, name, value)
    operands = torch.zeros((8, 64), dtype = torch.uint8), torch.ones(8, 8), torch.ones(1)
    x = torch.zeros(2, 128).half()
    if kept:
        assert NVFP4._nvfp4_matmul_fwd_gemv(x, *operands) is None
    else:
        with pytest.raises(RuntimeError, match = message):
            NVFP4._nvfp4_matmul_fwd_gemv(x, *operands)
    assert reached == [NVFP4._nvfp4_gemv_rows_kernel]
    assert len(NVFP4._GEMV_BROKEN) == kept and not triton_launch._CACHE


def test_large_head_attention(calls, monkeypatch):
    tile = (32, 32, 4, 1)
    monkeypatch.setattr(LH, "_tiles", lambda device, D: dict(fwd = tile, dkdv = tile, dq = tile))
    monkeypatch.setattr(LH, "_dkdv_splits", lambda *a: 1)
    q, k = torch.randn(1, 2, 6, 512), torch.randn(1, 1, 6, 512)
    lo, hi = torch.zeros(1, 6, dtype = torch.int32), torch.arange(6, dtype = torch.int32)[None]
    o, lse = LH._fwd_impl(q, k, k, lo, hi, 0.1)
    LH._bwd_impl(o, q, k, k, o, lse, lo, hi, 0.1)
    want = [LH._lh_fwd.fn, LH._lh_bwd_pre, LH._lh_bwd_dkdv.fn, LH._lh_bwd_dq.fn]
    assert [c[0] for c in calls] == want


@pytest.mark.parametrize("hip", [True, False], ids = ["rocm", "cuda"])
def test_rope_layers_of_two_layouts_stay_on_the_short_launch(monkeypatch, hip):
    # _rope_embedding_QK's constexprs sit between its runtime arguments.
    own, short = [], []
    baked = ROPE._rope_embedding_QK.constexprs

    class Compiled:
        function = packed_metadata = None

        def __init__(self, args):
            self.args = args

        def run(self, *launched):
            short.append([(self.args[i], a) for i, a in enumerate(launched[9:]) if i in baked])

    def triton_run(self, *args, **kwargs):
        own.append(self)
        return Compiled((*args, *(kwargs[name] for name in self.arg_names[len(args) :])))

    launch_eager = triton_launch.launch_eager
    monkeypatch.setattr(
        ROPE,
        "launch_eager",
        lambda *args, **options: launch_eager(*args[:5], torch.device("cuda", 0), **options),
    )
    monkeypatch.setattr(ROPE.triton.runtime.jit.JITFunction, "run", triton_run)
    monkeypatch.setattr(torch.Tensor, "data_ptr", lambda self: 0)
    for name, value in dict(
        _HIP = hip, _ENABLED = True, _CACHE = {}, _KERNELS = {}, _raw_stream = lambda index: 0
    ).items():
        monkeypatch.setattr(triton_launch, name, value)

    cos = torch.randn(16, 64)
    contiguous, transposed = torch.randn(2, 8, 16, 64), torch.randn(2, 16, 8, 64).transpose(1, 2)
    shapes = (contiguous, transposed, torch.randn(2, 40, 16, 64), torch.randn(2, 56, 16, 64))
    layers, steps = 12, 3
    for _ in range(steps * layers):
        for q in shapes:
            ROPE._rope_launch(q, q, q, q, cos, cos, None, False, False, True, ROPE._eager_kernel)
    assert own == [ROPE._rope_embedding_QK] * len(shapes)
    assert len(short) == (steps * layers - 1) * len(shapes)
    assert all(compiled == launched for call in short for compiled, launched in call)
