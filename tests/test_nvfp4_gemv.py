# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
import pytest
from real_accelerator import has_real_cuda

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not has_real_cuda(), reason = "needs CUDA"),
    pytest.mark.skipif(torch.version.hip is not None, reason = "the decode GEMV is CUDA only"),
]


@pytest.fixture(scope = "module")
def N():
    import os

    os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
    from unsloth.kernels import nvfp4

    return nvfp4


@pytest.fixture(autouse = True)
def live_env(N, monkeypatch):
    # nvfp4 reads its flags once per process; these tests flip them between calls.
    monkeypatch.setattr(N, "_fused_env", N._read_fused_env)
    monkeypatch.setattr(N, "_GEMV_ENV", None)
    monkeypatch.setattr(N, "_GEMV_BROKEN", set())
    monkeypatch.delenv("UNSLOTH_NVFP4_FUSED", raising = False)
    monkeypatch.delenv("UNSLOTH_NVFP4_FUSED_MAX_ROWS", raising = False)
    monkeypatch.setenv("UNSLOTH_NVFP4_GEMV", "8")

    def reread():
        N._GEMV_ENV = None

    return reread


def _dtypes():
    if torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0):
        return [torch.bfloat16, torch.float16]
    return [torch.float16]


def _random_nvfp4(
    rows,
    cols,
    global_scale = 7.3,
    seed = 0,
    scale_dtype = torch.float8_e4m3fn,
):
    g = torch.Generator(device = "cpu").manual_seed(seed)
    packed = torch.randint(0, 256, (rows, cols // 2), dtype = torch.uint8, generator = g)
    scale = (torch.rand(rows, -(-cols // 16), generator = g) * 3 + 0.01).to(scale_dtype)
    return packed.cuda(), scale.cuda(), torch.tensor([global_scale], device = "cuda")


def _gemv(N, X, packed, scale, gs):
    before = N._GEMV_CALLS["fwd"]
    Y = N._nvfp4_matmul_fwd(X, packed, scale, gs)
    assert N._GEMV_CALLS["fwd"] == before + 1, "decode GEMV did not run"
    return Y


def _dense(N, X, packed, scale, gs, monkeypatch, reread):
    monkeypatch.setenv("UNSLOTH_NVFP4_GEMV", "0")
    reread()
    before = dict(N._GEMV_CALLS), dict(N._FUSED_CALLS)
    Y = torch.matmul(X, N.nvfp4_dequantize(packed, scale, gs, X.dtype).t())
    assert N._nvfp4_matmul_fwd(X, packed, scale, gs).shape == Y.shape
    assert dict(N._GEMV_CALLS) == before[0]
    monkeypatch.setenv("UNSLOTH_NVFP4_GEMV", "8")
    reread()
    return Y


@pytest.mark.parametrize("dtype", _dtypes())
@pytest.mark.parametrize("M", [1, 2, 3, 4, 5, 8])
@pytest.mark.parametrize("N_out, K", [(256, 512), (200, 336), (13, 96), (1024, 2048)])
def test_matches_fp64_oracle_like_dense(N, live_env, monkeypatch, dtype, M, N_out, K):
    packed, scale, gs = _random_nvfp4(N_out, K, seed = M + K)
    X = torch.randn(3, M, K, device = "cuda", dtype = dtype)[1]  # a row-strided view
    W = N.nvfp4_dequantize(packed, scale, gs, dtype)
    ref = X.double() @ W.double().t()
    Y = _gemv(N, X, packed, scale, gs)
    D = _dense(N, X, packed, scale, gs, monkeypatch, live_env)
    assert Y.shape == D.shape == (M, N_out) and Y.dtype == dtype
    err = ((Y.double() - ref).abs().max() / ref.abs().max()).item()
    err_dense = ((D.double() - ref).abs().max() / ref.abs().max()).item()
    assert err <= max(2 * err_dense, torch.finfo(dtype).eps), (err, err_dense)


@pytest.mark.parametrize("dtype", _dtypes())
def test_every_e2m1_code_reads_back_exactly(N, dtype):
    packed = torch.arange(256, dtype = torch.uint8, device = "cuda").reshape(16, 16)
    scale = torch.ones(16, 2, device = "cuda").to(torch.float8_e4m3fn)
    gs = torch.ones(1, device = "cuda")
    W = N.nvfp4_dequantize(packed, scale, gs, dtype)
    for M in (1, 4, 8):
        X = torch.eye(32, device = "cuda", dtype = dtype)[:M]
        assert torch.equal(_gemv(N, X, packed, scale, gs), W.t()[:M].contiguous())


@pytest.mark.parametrize("dtype", _dtypes())
@pytest.mark.parametrize("global_scale", [1.0, 1e-3, 3.7e4])
def test_scale_extremes_read_back_like_dense(N, dtype, global_scale):
    codes = torch.tensor([c for c in range(256) if c & 127 != 127], dtype = torch.uint8)
    scale = (
        codes[torch.arange(32 * 16) % len(codes)].reshape(32, 16).cuda().view(torch.float8_e4m3fn)
    )
    packed = torch.full((32, 128), 0x7F, dtype = torch.uint8, device = "cuda")
    packed[:, 1::2] = 0x1A
    gs = torch.tensor([global_scale], device = "cuda")
    W = N.nvfp4_dequantize(packed, scale, gs, dtype)
    if not bool(W.isfinite().all()):
        pytest.skip(reason = "fp16 overflows at these scales; the NaN test covers it")
    for col in (0, 3, 17, 255):
        X = torch.zeros(2, 256, device = "cuda", dtype = dtype)
        X[:, col] = 1
        assert torch.equal(_gemv(N, X, packed, scale, gs), W[:, col][None].expand(2, -1))


def test_nan_block_scale_propagates_like_dense(N, live_env, monkeypatch):
    dtype = _dtypes()[0]
    packed, scale, gs = _random_nvfp4(64, 128)
    raw = scale.view(torch.uint8).clone()
    raw[3, 2] = 0x7F
    raw[9, 0] = 0xFF
    scale = raw.view(torch.float8_e4m3fn)
    X = torch.randn(4, 128, device = "cuda", dtype = dtype)
    Y = _gemv(N, X, packed, scale, gs)
    D = _dense(N, X, packed, scale, gs, monkeypatch, live_env)
    assert torch.equal(Y.isnan(), D.isnan()) and int(Y.isnan().sum()) == 8


def test_float32_scales_and_3d_input(N):
    dtype = _dtypes()[0]
    packed, scale, gs = _random_nvfp4(128, 256, scale_dtype = torch.float32)
    X = torch.randn(2, 3, 256, device = "cuda", dtype = dtype)
    Y = _gemv(N, X, packed, scale, gs)
    ref = X.double() @ N.nvfp4_dequantize(packed, scale, gs, dtype).double().t()
    assert Y.shape == (2, 3, 128)
    assert ((Y.double() - ref).abs().max() / ref.abs().max()).item() <= torch.finfo(dtype).eps


def test_kill_switches_and_row_cap(N, live_env, monkeypatch):
    dtype = _dtypes()[0]
    packed, scale, gs = _random_nvfp4(128, 256)
    X = torch.randn(9, 256, device = "cuda", dtype = dtype)

    def ran(x):
        before = N._GEMV_CALLS["fwd"]
        N._nvfp4_matmul_fwd(x, packed, scale, gs)
        return N._GEMV_CALLS["fwd"] - before

    assert ran(X[:8]) == 1 and ran(X) == 0  # 9 rows: past the cap
    monkeypatch.setenv("UNSLOTH_NVFP4_GEMV", "2")
    live_env()
    assert ran(X[:2]) == 1 and ran(X[:3]) == 0
    for name, value in (
        ("UNSLOTH_NVFP4_GEMV", "0"),
        ("UNSLOTH_NVFP4_FUSED", "0"),
        ("UNSLOTH_NVFP4_FUSED", "1"),
    ):
        monkeypatch.setenv("UNSLOTH_NVFP4_GEMV", "8")
        monkeypatch.setenv(name, value)
        live_env()
        assert ran(X[:1]) == 0, (name, value)
        monkeypatch.delenv("UNSLOTH_NVFP4_FUSED", raising = False)
    # unset: the per-GPU cap; unmeasured GPUs keep their route
    monkeypatch.delenv("UNSLOTH_NVFP4_GEMV")
    live_env()
    expect = int(0 < N._GEMV_ROW_CAP.get(torch.cuda.get_device_capability(), 0))
    assert ran(X[:1]) == expect
    monkeypatch.setenv("UNSLOTH_NVFP4_FUSED_MAX_ROWS", "4")
    assert ran(X[:1]) == 0


def test_old_triton_caps_the_per_gpu_rows_at_four(N, live_env, monkeypatch):
    dtype = _dtypes()[0]
    packed, scale, gs = _random_nvfp4(128, 256)
    X = torch.randn(9, 256, device = "cuda", dtype = dtype)
    monkeypatch.setitem(N._GEMV_ROW_CAP, torch.cuda.get_device_capability(), 8)
    monkeypatch.delenv("UNSLOTH_NVFP4_GEMV")
    for old, last in ((False, 8), (True, 4)):
        monkeypatch.setattr(N, "_GEMV_OLD_TRITON", old)
        live_env()
        assert N._gemv_ok(X[:last], packed, scale, gs), old
        assert not N._gemv_ok(X[: last + 1], packed, scale, gs), old
    # an explicit UNSLOTH_NVFP4_GEMV cap overrides the old-Triton limit
    monkeypatch.setenv("UNSLOTH_NVFP4_GEMV", "8")
    live_env()
    assert N._gemv_ok(X[:8], packed, scale, gs)


def test_failed_launch_falls_back_to_main_route(N, live_env, monkeypatch):
    dtype = _dtypes()[0]
    packed, scale, gs = _random_nvfp4(128, 256)
    X = torch.randn(2, 256, device = "cuda", dtype = dtype)

    class Broken:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                raise RuntimeError("out of resources")

            return launch

    monkeypatch.setattr(N, "_nvfp4_gemv_rows_kernel", Broken())
    before = N._GEMV_CALLS["fwd"]
    Y = N._nvfp4_matmul_fwd(X, packed, scale, gs)
    assert N._GEMV_BROKEN and N._GEMV_CALLS["fwd"] == before
    assert not N._gemv_ok(X, packed, scale, gs)
    monkeypatch.setenv("UNSLOTH_NVFP4_GEMV", "0")
    live_env()
    assert torch.equal(Y, N._nvfp4_matmul_fwd(X, packed, scale, gs))


def test_cuda_graph_replay(N):
    dtype = _dtypes()[0]
    packed, scale, gs = _random_nvfp4(256, 512)
    X = torch.randn(4, 512, device = "cuda", dtype = dtype)
    eager = N._nvfp4_matmul_fwd(X, packed, scale, gs)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = N._nvfp4_matmul_fwd(X, packed, scale, gs)
    X.copy_(X * 2)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, N._nvfp4_matmul_fwd(X, packed, scale, gs))
    assert not torch.equal(out, eager)


def test_compiled_linear_has_no_graph_break(N):
    dtype = _dtypes()[0]
    packed, scale, gs = _random_nvfp4(128, 256)
    X = torch.randn(2, 256, device = "cuda", dtype = dtype)
    eager = N.nvfp4_linear(X, packed, scale, gs)
    torch._dynamo.reset()
    explain = torch._dynamo.explain(lambda x: N.nvfp4_linear(x, packed, scale, gs))(X)
    assert explain.graph_break_count == 0
    compiled = torch.compile(lambda x: N.nvfp4_linear(x, packed, scale, gs), fullgraph = True)
    before = N._GEMV_CALLS["fwd"]
    assert torch.equal(compiled(X), eager)
    assert N._GEMV_CALLS["fwd"] > before


def test_config_table_is_consistent(N):
    # At most two compiled variants per GPU; the buckets cover every row up to the cap.
    assert set(N._GEMV_ROW_CAP) <= set(N._GEMV_CFG)
    for capability, buckets in list(N._GEMV_CFG.items()) + [(None, N._GEMV_DEFAULT)]:
        assert len(buckets) <= 2
        rows = [r for r, _ in buckets]
        assert rows == sorted(rows) and rows[-1] >= N._GEMV_ROW_CAP.get(capability, 0)
        for _, (R, BN, BK, warps) in buckets:
            assert R in (1, 2, 4, 8) and BK % 16 == 0 and warps in (2, 4, 8)


def _table_configs():
    from unsloth.kernels import nvfp4
    buckets = list(nvfp4._GEMV_CFG.values()) + [nvfp4._GEMV_DEFAULT]
    return sorted({cfg for bucket in buckets for _, cfg in bucket})


# Tile shapes are not arch specific: every shipped config runs here, not only the one tuned for this GPU.
@pytest.mark.parametrize("cfg", _table_configs())
@pytest.mark.parametrize("M", [1, 3, 8])
@pytest.mark.parametrize("N_out, K", [(200, 336), (1024, 2048)])
def test_every_table_config_matches_the_fp64_oracle(N, live_env, monkeypatch, cfg, M, N_out, K):
    dtype = _dtypes()[0]
    monkeypatch.setattr(N, "_gemv_config", lambda rows, device: cfg)
    packed, scale, gs = _random_nvfp4(N_out, K, seed = M + K)
    X = torch.randn(M, K, device = "cuda", dtype = dtype)
    ref = X.double() @ N.nvfp4_dequantize(packed, scale, gs, dtype).double().t()
    Y = _gemv(N, X, packed, scale, gs)
    D = _dense(N, X, packed, scale, gs, monkeypatch, live_env)
    err = ((Y.double() - ref).abs().max() / ref.abs().max()).item()
    err_dense = ((D.double() - ref).abs().max() / ref.abs().max()).item()
    assert err <= max(2 * err_dense, torch.finfo(dtype).eps), (cfg, err, err_dense)


@pytest.mark.parametrize("dtype", _dtypes())
@pytest.mark.parametrize("M", [1, 2, 4])
def test_negative_view_reads_its_logical_values(N, dtype, M):
    # A negative view (neg bit, unit stride: torch._neg_view, conj().imag) must not be read by its storage.
    packed, scale, gs = _random_nvfp4(64, 256, seed = M)
    base = torch.randn(M, 256, device = "cuda", dtype = dtype, requires_grad = True)
    X = torch._neg_view(base.detach()).requires_grad_()
    assert X.is_neg() and X.stride(-1) == 1
    want = N.nvfp4_linear(-base.detach(), packed, scale, gs)
    Y = N.nvfp4_linear(X, packed, scale, gs)
    assert torch.equal(Y, want)
    G = torch.randn_like(Y)
    (dX,) = torch.autograd.grad(Y, X, torch._neg_view(G))
    (dW,) = torch.autograd.grad(N.nvfp4_linear(X, packed, scale, gs), X, -G)
    assert torch.equal(dX, dW)


@pytest.mark.parametrize("gemv", ["8", "0"])
def test_bf16_linear_matches_the_fp64_oracle_on_every_gpu(N, live_env, monkeypatch, gemv):
    # bf16 on any card, GEMV or dense route: on T4 with Triton < 3.3 neither may emit a bf16 conversion.
    monkeypatch.setenv("UNSLOTH_NVFP4_GEMV", gemv)
    live_env()
    packed, scale, gs = _random_nvfp4(96, 512, seed = 3)
    X = torch.randn(2, 512, device = "cuda", dtype = torch.bfloat16)
    W = N.nvfp4_dequantize(packed, scale, gs, torch.float32)
    ref = X.double() @ W.double().t()
    before = N._GEMV_CALLS["fwd"]
    Y = N.nvfp4_linear(X, packed, scale, gs)
    assert Y.dtype == torch.bfloat16
    err = ((Y.double() - ref).abs().max() / ref.abs().max()).item()
    assert err <= 2**-6, err
    expect_gemv = gemv == "8" and not (
        N._GEMV_OLD_TRITON and torch.cuda.get_device_capability() < (8, 0)
    )
    assert (N._GEMV_CALLS["fwd"] > before) == expect_gemv
    assert torch.equal(
        N.nvfp4_dequantize(packed, scale, gs, torch.bfloat16), W.to(torch.bfloat16)
    )  # the dense decode rounds once, whichever path stores it


def test_launch_refused_by_the_driver_falls_back_to_main_route(N, live_env, monkeypatch):
    # CUDA 701 refuses the launch before anything ran: keep main's route for this tile.
    packed, scale, gs = _random_nvfp4(128, 256)
    X = torch.randn(2, 256, device = "cuda", dtype = torch.float16)
    real = N._nvfp4_gemv_rows_kernel

    class Refused:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                raise RuntimeError("Triton Error [CUDA]: too many resources requested for launch")

            return launch

    monkeypatch.setattr(N, "_nvfp4_gemv_rows_kernel", Refused())
    before = N._GEMV_CALLS["fwd"]
    got = N._nvfp4_matmul_fwd(X, packed, scale, gs)
    monkeypatch.setattr(N, "_nvfp4_gemv_rows_kernel", real)
    assert N._GEMV_BROKEN and N._GEMV_CALLS["fwd"] == before
    monkeypatch.setenv("UNSLOTH_NVFP4_GEMV", "0")
    live_env()
    assert torch.equal(got, N._nvfp4_matmul_fwd(X, packed, scale, gs))


def test_failed_launch_keeps_the_gemv_for_other_dtypes_and_tiles(N, live_env, monkeypatch):
    packed, scale, gs = _random_nvfp4(128, 256)
    X1 = torch.randn(1, 256, device = "cuda", dtype = torch.float16)
    X8 = torch.randn(8, 256, device = "cuda", dtype = torch.float16)
    real = N._nvfp4_gemv_rows_kernel

    class Broken:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                raise RuntimeError("out of resources")

            return launch

    monkeypatch.setattr(N, "_nvfp4_gemv_rows_kernel", Broken())
    N._nvfp4_matmul_fwd(X8, packed, scale, gs)
    assert not N._gemv_ok(X8, packed, scale, gs)
    monkeypatch.setattr(N, "_nvfp4_gemv_rows_kernel", real)
    _gemv(N, X1, packed, scale, gs)  # another tile of the same dtype still runs
    if torch.cuda.get_device_capability() >= (8, 0):  # and so does the other dtype
        _gemv(N, X8.bfloat16(), packed, scale, gs)


@pytest.mark.parametrize(
    "message",
    [
        "Triton Error [CUDA]: out of memory",
        "Triton Error [CUDA]: an illegal memory access was encountered",
    ],
)
def test_driver_error_is_raised_not_remembered(N, live_env, monkeypatch, message):
    # A driver error must not send the call to the dense route, which materializes the whole weight.
    packed, scale, gs = _random_nvfp4(128, 256)
    X = torch.randn(2, 256, device = "cuda", dtype = torch.float16)
    real = N._nvfp4_gemv_rows_kernel

    class DriverError:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                raise RuntimeError(message)

            return launch

    monkeypatch.setattr(N, "_nvfp4_gemv_rows_kernel", DriverError())
    with pytest.raises(RuntimeError, match = "Triton Error"):
        N._nvfp4_matmul_fwd(X, packed, scale, gs)
    monkeypatch.setattr(N, "_nvfp4_gemv_rows_kernel", real)
    assert not N._GEMV_BROKEN and N._gemv_ok(X, packed, scale, gs)
    _gemv(N, X, packed, scale, gs)


def test_failed_launch_keeps_the_gemv_for_another_global_scale_dtype(N, live_env, monkeypatch):
    packed, scale, gs = _random_nvfp4(128, 256)
    X = torch.randn(2, 256, device = "cuda", dtype = torch.float16)
    real = N._nvfp4_gemv_rows_kernel

    class Broken:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                raise RuntimeError("PTXAS error")

            return launch

    monkeypatch.setattr(N, "_nvfp4_gemv_rows_kernel", Broken())
    N._nvfp4_matmul_fwd(X, packed, scale, gs.half())
    monkeypatch.setattr(N, "_nvfp4_gemv_rows_kernel", real)
    assert not N._gemv_ok(X, packed, scale, gs.half())
    _gemv(N, X, packed, scale, gs)


@pytest.mark.parametrize("which", ["scale", "global_scale"])
def test_bf16_scales_decode_and_route_on_every_gpu(N, live_env, monkeypatch, which):
    # On T4 with Triton < 3.3 a bf16 scale cannot be read by either kernel: the dense decode widens it, the GEMV declines.
    packed, scale, gs = _random_nvfp4(96, 512, seed = 5, scale_dtype = torch.float32)
    bf_scale, bf_gs = (scale.bfloat16(), gs) if which == "scale" else (scale, gs.bfloat16())
    W = N.nvfp4_dequantize(packed, bf_scale.float(), bf_gs.float(), torch.float32)
    assert torch.equal(N.nvfp4_dequantize(packed, bf_scale, bf_gs, torch.float16), W.half())
    X = torch.randn(2, 512, device = "cuda", dtype = torch.float16)
    ref = X.double() @ W.double().t()
    before = N._GEMV_CALLS["fwd"]
    Y = N.nvfp4_linear(X, packed, bf_scale, bf_gs)
    err = ((Y.double() - ref).abs().max() / ref.abs().max()).item()
    assert err <= 2**-9, err
    old_t4 = N._GEMV_OLD_TRITON and torch.cuda.get_device_capability() < (8, 0)
    assert (N._GEMV_CALLS["fwd"] > before) == (not old_t4)
