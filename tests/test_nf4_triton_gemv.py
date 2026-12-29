# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import pytest
import torch
from real_accelerator import (
    accel,
    device_module,
    has_real_cuda,
    has_real_unsloth_accelerator,
    unsloth_device_type,
)  # tests/_shared, on sys.path via tests/conftest.py

# GPU CI selects -m "gpu or slow", so this file needs the gpu mark.
pytestmark = pytest.mark.gpu

if not has_real_unsloth_accelerator():
    pytest.skip("needs a supported accelerator", allow_module_level = True)
pytest.importorskip("triton")
F = pytest.importorskip("bitsandbytes.functional")

from unsloth.kernels import nf4_gemv
from unsloth.kernels.nf4_gemv import gemv_nf4

try:
    from unsloth.kernels.utils import _fast_gemv_ctypes
except ImportError:  # _fast_gemv_ctypes exists on CUDA / ROCm only
    _fast_gemv_ctypes = None

DEVICE = unsloth_device_type()

# The NF4 GEMV launcher selects its device through torch.cuda.current_device() / torch.cuda.device.
needs_cuda = pytest.mark.skipif(
    not has_real_cuda(), reason = "the NF4 GEMV launcher uses the torch.cuda API (CUDA / ROCm)"
)
# These mock an sm_XX or gfx capability through torch.cuda to test per-architecture routing.
mocks_cuda_capability = pytest.mark.skipif(
    not has_real_cuda(), reason = "mocks the torch.cuda compute capability"
)

SHAPES = [(4096, 4096), (14336, 4096), (4096, 14336), (1024, 4096), (8192, 3072), (9728, 2560)]
DTYPES = [torch.float16, torch.bfloat16]


def _quant(
    n,
    k,
    dtype,
    nested = True,
    seed = 0,
):
    g = torch.Generator(device = DEVICE).manual_seed(seed)
    W = torch.randn(n, k, dtype = dtype, device = DEVICE, generator = g)
    return F.quantize_4bit(W, quant_type = "nf4", compress_statistics = nested)


def _args(q, s):
    if s.nested:
        return (
            q,
            s.absmax,
            s.state2.code,
            s.state2.absmax,
            s.offset,
            s.code,
            s.blocksize,
            s.state2.blocksize,
            s.shape,
            s.dtype,
        )
    return (q, s.absmax, None, None, None, s.code, s.blocksize, None, s.shape, s.dtype)


def _reference(X, q, s):
    n, k = s.shape
    return (X.float().view(1, k) @ F.dequantize_4bit(q, s).float().t()).view(1, 1, n)


def _rel_err(a, ref):
    return ((a.float() - ref).abs().max() / ref.abs().max()).item()


# bf16 output rounding alone is about 4e-3 relative.
TOL = {torch.float16: 2e-3, torch.bfloat16: 1.2e-2}


@pytest.fixture(
    params = [None, "narrow", "one row", "bytes", "words"],
    ids = ["auto", "narrow", "one row", "bytes", "words"],
)
def kernel(request, monkeypatch):
    # "narrow" forces the T4 / L4 large-weight config on this GPU.
    if request.param == "narrow":
        capability = torch.cuda.get_device_capability()
        monkeypatch.setattr(nf4_gemv, "_NARROW_CAPS", (capability,))
        nf4_gemv._gemv_config.cache_clear()
        request.addfinalizer(nf4_gemv._gemv_config.cache_clear)
    elif request.param == "one row":
        monkeypatch.setattr(
            nf4_gemv, "_ONE_ROW_CARDS", {nf4_gemv._card(torch.cuda.current_device())}
        )
        nf4_gemv._one_row_tile.cache_clear()
        request.addfinalizer(nf4_gemv._one_row_tile.cache_clear)
    else:
        monkeypatch.setattr(nf4_gemv, "_FORCE_KERNEL", request.param)
    return request.param


@needs_cuda
@pytest.mark.parametrize("nested", [True, False], ids = ["nested", "flat"])
@pytest.mark.parametrize("dtype", DTYPES, ids = str)
@pytest.mark.parametrize("shape", SHAPES, ids = lambda s: f"{s[0]}x{s[1]}")
def test_matches_fp32_reference_and_bitsandbytes(shape, dtype, nested, kernel):
    n, k = shape
    q, s = _quant(n, k, dtype, nested)
    X = torch.randn(1, 1, k, dtype = dtype, device = DEVICE)
    ref = _reference(X, q, s)
    out = gemv_nf4(X, *_args(q, s))
    assert out.shape == (1, 1, n) and out.dtype == dtype
    assert _rel_err(out, ref) < TOL[dtype]
    if nested:  # the ctypes GEMV only takes double quantized states
        assert _rel_err(out, ref) <= _rel_err(_fast_gemv_ctypes(X, q, s), ref) + 4e-3


@needs_cuda
def test_unaligned_weight_view_uses_the_byte_kernel(monkeypatch):
    # The words kernel reads int32; a view off a 4 byte boundary must not reach it.
    monkeypatch.setattr(nf4_gemv, "_FORCE_KERNEL", "words")
    q, s = _quant(1024, 4096, torch.float16)
    buf = torch.empty(q.numel() + 2, dtype = torch.uint8, device = DEVICE)
    buf[2:].copy_(q.view(-1))
    Wv = buf[2:].view(q.shape)
    assert not nf4_gemv._word_aligned(Wv)
    X = torch.randn(1, 1, 4096, dtype = torch.float16, device = DEVICE)
    assert _rel_err(gemv_nf4(X, Wv, *_args(q, s)[1:]), _reference(X, q, s)) < TOL[torch.float16]


@needs_cuda
def test_vocab_sized_weight():
    q, s = _quant(128256, 4096, torch.bfloat16)
    X = torch.randn(1, 1, 4096, dtype = torch.bfloat16, device = DEVICE)
    assert _rel_err(gemv_nf4(X, *_args(q, s)), _reference(X, q, s)) < TOL[torch.bfloat16]


@needs_cuda
def test_explicit_out_is_written_and_returned():
    q, s = _quant(1024, 4096, torch.bfloat16)
    X = torch.randn(1, 1, 4096, dtype = torch.bfloat16, device = DEVICE)
    out = torch.empty(1, 1, 1024, dtype = torch.bfloat16, device = DEVICE)
    assert gemv_nf4(X, *_args(q, s), out = out).data_ptr() == out.data_ptr()
    assert torch.equal(out, gemv_nf4(X, *_args(q, s)))


def _utils_with_kernels():
    from unsloth.kernels import utils
    if not (utils._USE_NF4_KERNELS and utils._TRITON_GEMV_EAGER):
        pytest.skip("eager decode does not take the Triton GEMV here")
    return utils


@pytest.mark.parametrize("nested", [True, False], ids = ["nested", "flat"])
def test_decode_plan_reruns_match_the_kernel(nested):
    from unsloth.kernels import triton_launch

    utils = _utils_with_kernels()
    weights = [
        _quant(n, k, torch.bfloat16, nested = nested, seed = i)
        for i, (n, k) in enumerate([(512, 256), (256, 1024), (768, 512)])
    ]
    for step in range(3):
        for i, (q, s) in enumerate(weights):
            X = torch.randn(1, 1, s.shape[1], dtype = torch.bfloat16, device = DEVICE)
            got = utils.fast_gemv(X, q, s)
            want = gemv_nf4(X, *_args(q, s))
            assert torch.equal(got, want), (step, i)
    if triton_launch._ENABLED and not triton_launch._HIP:
        assert all(getattr(s, "_unsloth_gemv_plan", None) for _, s in weights)


def test_decode_plan_is_rebuilt_or_bypassed_when_inputs_change():
    import copy
    import pickle

    utils = _utils_with_kernels()
    q, s = _quant(512, 256, torch.bfloat16, nested = False)
    X = torch.randn(1, 1, 256, dtype = torch.bfloat16, device = DEVICE)
    for _ in range(2):
        utils.fast_gemv(X, q, s)
    s.absmax = s.absmax * 2
    assert torch.equal(utils.fast_gemv(X, q, s), gemv_nf4(X, *_args(q, s)))
    X16 = X.half()
    assert torch.equal(utils.fast_gemv(X16, q, s), gemv_nf4(X16, *_args(q, s)))
    base = torch.randn(1, 1, 257, dtype = torch.bfloat16, device = DEVICE)
    Xm = base[:, :, 1:]  # 2 bytes past a 16 byte boundary
    assert torch.equal(utils.fast_gemv(Xm, q, s), gemv_nf4(Xm.contiguous(), *_args(q, s)))
    assert getattr(copy.deepcopy(s), "_unsloth_gemv_plan", None) is None
    assert getattr(pickle.loads(pickle.dumps(s)), "_unsloth_gemv_plan", None) is None


@pytest.mark.parametrize("bsz", [1, 3])
@pytest.mark.parametrize("field", ["offset", "code", "state2.absmax", "state2.code"])
def test_decode_plan_is_rebuilt_when_a_nested_input_is_replaced(field, bsz):
    utils = _utils_with_kernels()
    q, s = _quant(512, 256, torch.bfloat16)
    X = torch.randn(bsz, 1, 256, dtype = torch.bfloat16, device = DEVICE)

    def run():
        if bsz == 1:
            return utils.fast_gemv(X, q, s).clone()
        return utils._gemv_rows(X, q, s, None, max_rows = 4).clone()

    for _ in range(2):
        before = run()
    owner, name = (s.state2, field[7:]) if field.startswith("state2.") else (s, field)
    setattr(owner, name, getattr(owner, name) * 2)
    got = run()
    assert not torch.equal(got, before)
    s._unsloth_gemv_plan = s._unsloth_gemv_rows = None
    assert torch.equal(got, run())


def _linear4bit(
    n,
    k,
    seed = 0,
    dtype = torch.bfloat16,
):
    bnb = pytest.importorskip("bitsandbytes")
    torch.manual_seed(seed)
    proj = bnb.nn.Linear4bit(k, n, bias = False, compute_dtype = dtype, quant_type = "nf4")
    W = torch.randn(n, k, dtype = dtype)
    proj.weight = bnb.nn.Params4bit(W, requires_grad = False, quant_type = "nf4")
    return proj.to(DEVICE)


def _close_to_batch_1(got, one, dtype):
    # Cancellation can magnify fp32 roundings in small outputs, so bound by the row's largest.
    diff = (got.float() - one.float()).abs()
    return (
        diff.max() <= 2 * torch.finfo(dtype).eps * one.float().abs().max()
        and (diff > 0).float().mean() < 0.01
    )


@needs_cuda
@pytest.mark.parametrize("nested", [True, False], ids = ["nested", "flat"])
# 2 to 4 rows share one program per tile; 5, 6, 8 and 10 run groups of 1, 3, 4 and 2 rows.
@pytest.mark.parametrize("bsz", [2, 3, 4, 5, 6, 8, 10])
@pytest.mark.parametrize("shape", [(1024, 4096), (4096, 14336), (1000, 192), (4097, 576)], ids = str)
def test_rows_kernel_matches_the_batch_1_kernel_per_row(shape, bsz, nested, kernel):
    """fp fusion can contract a multi-row binary differently from batch 1."""
    from unsloth.kernels.nf4_gemv import gemv_nf4_rows

    q, s = _quant(*shape, torch.bfloat16, nested = nested)
    a = _args(q, s)
    X = torch.randn(bsz, 1, shape[1], dtype = torch.bfloat16, device = DEVICE)
    wide = torch.zeros(bsz, 1, shape[0] + 64, dtype = torch.bfloat16, device = DEVICE)
    gemv_nf4_rows(X, *a[:-1], wide[:, :, : shape[0]])
    for i in range(bsz):
        one = gemv_nf4(X[i : i + 1].contiguous(), *a)[0]
        assert _close_to_batch_1(wide[i, :, : shape[0]], one, torch.bfloat16), i
    assert not wide[:, :, shape[0] :].any()


@pytest.mark.parametrize("bsz", [2, 3, 4])
def test_small_decode_batches_skip_the_dequantize(bsz, monkeypatch):
    utils = _utils_with_kernels()
    proj = _linear4bit(1024, 4096)
    X = torch.randn(bsz, 1, 4096, dtype = torch.bfloat16, device = DEVICE)
    ref = (
        X.float().view(bsz, -1)
        @ F.dequantize_4bit(proj.weight.data, proj.weight.quant_state).float().t()
    )
    monkeypatch.setattr(utils, "_gemv_rows_cap", lambda device: 4)
    monkeypatch.setattr(utils, "_BNB_GEMM_4BIT", True)
    monkeypatch.setattr(utils, "_bnb_gemm_4bit_device_ok", lambda device: True)
    # T4 rule (fp16, up to 16 rows, no per-shape choice), whatever the test GPU.
    monkeypatch.setattr(utils, "_bnb_gemm_4bit_device_rule", lambda device: (16, False, False))
    monkeypatch.setattr(utils, "fast_dequantize", lambda *a, **k: pytest.fail("dequantized"))
    first = utils.fast_linear_forward(proj, X)
    assert _rel_err(first.view(bsz, -1), ref) < TOL[torch.bfloat16]
    out = torch.empty(bsz, 1, 1024, dtype = torch.bfloat16, device = DEVICE)
    for _ in range(3):
        assert torch.equal(utils.fast_linear_forward(proj, X, out = out), first)
    import copy

    assert getattr(copy.deepcopy(proj.weight.quant_state), "_unsloth_gemv_rows", None) is None


def test_planned_rows_skip_a_strided_out(monkeypatch):
    utils = _utils_with_kernels()
    monkeypatch.setattr(utils, "_gemv_rows_cap", lambda device: 4)
    proj = _linear4bit(1024, 4096)
    X = torch.randn(2, 1, 4096, dtype = torch.bfloat16, device = DEVICE)
    ref = utils.fast_linear_forward(proj, X)
    wide = torch.zeros(2, 1, 2048, dtype = torch.bfloat16, device = DEVICE)
    utils.fast_linear_forward(proj, X, out = wide[:, :, :1024])
    strided = wide[:, :, ::2]
    assert strided.stride(0) == 2048 and strided.stride(-1) == 2
    assert (
        _rel_err(utils.fast_linear_forward(proj, X, out = strided).float(), ref.float())
        < TOL[torch.bfloat16]
    )


@needs_cuda
def test_one_row_into_a_taller_out_writes_only_that_row():
    q, s = _quant(1024, 4096, torch.bfloat16, nested = True)
    X = torch.randn(1, 1, 4096, dtype = torch.bfloat16, device = DEVICE)
    tall = torch.zeros(4, 1, 1024, dtype = torch.bfloat16, device = DEVICE)
    gemv_nf4(X, *_args(q, s), out = tall)
    accel.synchronize()
    assert torch.equal(tall[:1], gemv_nf4(X, *_args(q, s)))
    assert not tall[1:].any()


def test_planned_rows_are_reused_without_an_out(monkeypatch):
    utils = _utils_with_kernels()
    from unsloth.kernels import triton_launch

    if not triton_launch._ENABLED or triton_launch._HIP:
        pytest.skip("plans are kept only with the direct launcher (off on HIP)")
    monkeypatch.setattr(utils, "_gemv_rows_cap", lambda device: 4)
    proj = _linear4bit(1024, 4096)
    W, W_quant = utils.get_lora_parameters_bias(proj)[:2]
    X = torch.randn(3, 1, 4096, dtype = torch.bfloat16, device = DEVICE)
    first = utils._gemv_rows(X, W, W_quant, None)
    monkeypatch.setattr(utils, "_unpack_quant_state", lambda *a: pytest.fail("replanned"))
    again = utils._gemv_rows(X, W, W_quant, None)
    assert again.data_ptr() != first.data_ptr() and torch.equal(again, first)


def test_rows_gemv_rejects_an_out_it_cannot_fill(monkeypatch):
    utils = _utils_with_kernels()
    monkeypatch.setattr(utils, "_gemv_rows_cap", lambda device: 4)
    proj = _linear4bit(1024, 4096)
    W, W_quant = utils.get_lora_parameters_bias(proj)[:2]
    X = torch.randn(2, 1, 4096, dtype = torch.bfloat16, device = DEVICE)
    good = torch.empty(2, 1, 1024, dtype = torch.bfloat16, device = DEVICE)
    assert utils._gemv_rows(X, W, W_quant, good) is good
    for bad in (
        torch.empty(2, 1, 1023, dtype = torch.bfloat16, device = DEVICE),
        torch.empty(1, 1, 1024, dtype = torch.bfloat16, device = DEVICE),
        torch.empty(2, 0, 1024, dtype = torch.bfloat16, device = DEVICE),
        torch.empty(2, 2, 1024, dtype = torch.bfloat16, device = DEVICE),
        torch.empty(2048, dtype = torch.bfloat16, device = DEVICE).as_strided(
            (2, 1, 1024), (512, 512, 1)
        ),
    ):
        assert utils._gemv_rows(X, W, W_quant, bad) is None
    assert utils._gemv_rows(X, W, W_quant, torch.empty(2, 1, 1024, dtype = torch.bfloat16)) is None
    for wrong_k in (4095, 4097):
        assert (
            utils._gemv_rows(
                torch.randn(2, 1, wrong_k, dtype = torch.bfloat16, device = DEVICE), W, W_quant, None
            )
            is None
        )


def test_rows_gemv_needs_the_weight_on_the_activation_device(monkeypatch):
    utils = _utils_with_kernels()
    monkeypatch.setattr(utils, "_gemv_rows_cap", lambda device: 4)
    proj = _linear4bit(1024, 4096)
    W, W_quant = utils.get_lora_parameters_bias(proj)[:2]
    X = torch.randn(2, 1, 4096, dtype = torch.bfloat16, device = DEVICE)
    # Triton rejects a CPU pointer but not another GPU's: the guard must stop the launch.
    for name in ("gemv_nf4_rows", "gemv_nf4_rows_planned"):
        monkeypatch.setattr(utils, name, lambda *a: pytest.fail("launched"))
    assert utils._gemv_rows(X, W.data.cpu(), W_quant, None) is None
    absmax = W_quant.absmax
    monkeypatch.setattr(W_quant, "absmax", absmax.cpu())
    assert utils._gemv_rows(X, W, W_quant, None) is None


def test_empty_decode_batch_keeps_the_matmul_path(monkeypatch):
    utils = _utils_with_kernels()
    monkeypatch.setattr(utils, "_gemv_rows_cap", lambda device: 4)
    proj = _linear4bit(1024, 4096)
    monkeypatch.setattr(utils, "_gemv_rows", lambda *a: pytest.fail("rows GEMV for 0 rows"))
    X = torch.randn(0, 1, 4096, dtype = torch.bfloat16, device = DEVICE)
    assert utils.fast_linear_forward(proj, X).shape == (0, 1, 1024)


def test_larger_decode_batches_still_dequantize(monkeypatch):
    utils = _utils_with_kernels()
    _without_one_launch(utils, monkeypatch)
    proj = _linear4bit(1024, 4096)
    X = torch.randn(utils._GEMV_MAX_ROWS + 1, 1, 4096, dtype = torch.bfloat16, device = DEVICE)
    calls = []
    real = utils.fast_dequantize
    monkeypatch.setattr(utils, "fast_dequantize", lambda *a, **k: calls.append(1) or real(*a, **k))
    ref = (
        X.float().view(X.shape[0], -1)
        @ F.dequantize_4bit(proj.weight.data, proj.weight.quant_state).float().t()
    )
    assert (
        _rel_err(utils.fast_linear_forward(proj, X).view(X.shape[0], -1), ref) < TOL[torch.bfloat16]
    )
    assert calls


@mocks_cuda_capability
@pytest.mark.parametrize(
    "arch, env, wins",
    [
        ((7, 5), None, {2: True, 3: True, 4: True}),
        ((8, 9), None, {2: True, 4: True}),
        ((12, 0), None, {2: True, 4: True}),
        ((8, 0), None, {2: True, 3: False, 4: False}),
        ((9, 0), None, {2: False, 4: False}),
        ((10, 0), None, {2: False, 4: False}),
        ((10, 0), "3", {2: True, 3: True}),
        ((7, 5), "1", {2: False}),
    ],
)
def test_rows_or_dequantize_is_fixed_per_architecture(monkeypatch, arch, env, wins):
    utils = _utils_with_kernels()
    monkeypatch.setattr(utils, "_GEMV_ROWS_CAP", {})
    monkeypatch.setattr(utils, "_GEMV_ROWS_BNB_FROM", {})
    if env is None:
        monkeypatch.delenv("UNSLOTH_GEMV_MAX_ROWS", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_GEMV_MAX_ROWS", env)
        monkeypatch.setattr(utils, "_GEMV_MAX_ROWS", int(env))
    monkeypatch.setattr(torch.version, "hip", None)
    # Also drop the ROCm version tag: is_rocm_torch falls back to it.
    monkeypatch.setattr(
        torch.version, "__version__", str(torch.version.__version__).split("+")[0] + "+cu128"
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: arch)
    proj = _linear4bit(1024, 4096)
    W, W_quant = utils.get_lora_parameters_bias(proj)[:2]
    for _ in range(2):
        for bsz, win in wins.items():
            X = torch.randn(bsz, 1, 4096, dtype = torch.bfloat16, device = DEVICE)
            assert (utils._gemv_rows(X, W, W_quant, None) is not None) is win


def test_rows_above_the_cap_skip_straight_to_dequantize(monkeypatch):
    utils = _utils_with_kernels()
    monkeypatch.setattr(utils, "_gemv_rows_cap", lambda device: 2)
    monkeypatch.setattr(utils, "_unpack_quant_state", lambda *a: pytest.fail("unpacked"))
    proj = _linear4bit(1024, 4096)
    W, W_quant = utils.get_lora_parameters_bias(proj)[:2]
    X = torch.randn(4, 1, 8192, dtype = torch.bfloat16, device = DEVICE)[:, :, :4096]
    assert not X.is_contiguous()
    assert utils._gemv_rows(X, W, W_quant, None) is None


@mocks_cuda_capability
def test_rocm_never_takes_the_rows_gemv_by_default(monkeypatch):
    utils = _utils_with_kernels()
    monkeypatch.setattr(utils, "_GEMV_ROWS_CAP", {})
    monkeypatch.setattr(utils, "_GEMV_ROWS_BNB_FROM", {})
    monkeypatch.delenv("UNSLOTH_GEMV_MAX_ROWS", raising = False)
    monkeypatch.setattr(torch.version, "hip", "6.4")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (12, 0))
    proj = _linear4bit(1024, 4096)
    W, W_quant = utils.get_lora_parameters_bias(proj)[:2]
    X = torch.randn(2, 1, 4096, dtype = torch.bfloat16, device = DEVICE)
    assert utils._gemv_rows(X, W, W_quant, None) is None


def test_small_tiles_keep_the_table_load():
    gather = 2 if nf4_gemv._HAS_TL_GATHER else 0
    assert nf4_gemv._lut_mode(64) == 0
    assert nf4_gemv._lut_mode(256) == 0
    assert nf4_gemv._lut_mode(512) == gather
    assert nf4_gemv._lut_mode(2048) == gather


@needs_cuda
@pytest.mark.parametrize("rows", [1, 2, 4])
@pytest.mark.parametrize("dtype", DTYPES, ids = str)
@pytest.mark.parametrize("shape", [(1000, 192), (2048, 256), (2048, 512), (1536, 8960)], ids = str)
def test_small_and_odd_k_tiles_match_fp32(shape, dtype, rows, kernel):
    from unsloth.kernels.nf4_gemv import gemv_nf4_rows

    if dtype == torch.bfloat16 and not device_module().is_bf16_supported():
        pytest.skip("no bf16")
    n, k = shape
    q, s = _quant(n, k, dtype)
    a = _args(q, s)
    X = torch.randn(rows, 1, k, dtype = dtype, device = DEVICE)
    ref = X.float().view(rows, k) @ F.dequantize_4bit(q, s).float().t()
    if rows == 1:
        out = gemv_nf4(X, *a).view(1, n)
    else:
        out = torch.empty(rows, 1, n, dtype = dtype, device = DEVICE)
        gemv_nf4_rows(X, *a[:-1], out)
    assert _rel_err(out.view(rows, n), ref) < TOL[dtype]


def _without_one_launch(utils, monkeypatch):
    monkeypatch.setattr(utils, "_nf4_lora_linear", None)


def _bnb_gemm_utils():
    from unsloth.kernels import utils
    if not hasattr(torch.ops.bitsandbytes, "gemm_4bit") or torch.version.hip:
        pytest.skip("bitsandbytes has no fused gemm_4bit here")
    return utils


@pytest.mark.skipif(
    not has_real_cuda(), reason = "the bnb gemm_4bit route is keyed on CUDA compute capability"
)
@pytest.mark.parametrize("bsz", [4, 5, 8, 16])
def test_decode_rows_above_the_gemv_cap_use_the_bnb_gemm(bsz, monkeypatch):
    utils = _bnb_gemm_utils()
    _without_one_launch(utils, monkeypatch)
    proj = _linear4bit(1024, 4096, dtype = torch.float16)
    X = torch.randn(bsz, 1, 4096, dtype = torch.float16, device = DEVICE)
    ref = (
        X.float().view(bsz, -1)
        @ F.dequantize_4bit(proj.weight.data, proj.weight.quant_state).float().t()
    )
    monkeypatch.setattr(utils, "_gemv_rows_cap", lambda device: 4)
    monkeypatch.setattr(utils, "_GEMV_ROWS_BNB_FROM", {X.device.index: 4})
    monkeypatch.setattr(utils, "_BNB_GEMM_4BIT", True)
    monkeypatch.setattr(utils, "_bnb_gemm_4bit_device_ok", lambda device: True)
    monkeypatch.setattr(utils, "_bnb_gemm_4bit_device_rule", lambda device: (16, False, False))
    monkeypatch.setattr(utils, "fast_dequantize", lambda *a, **k: pytest.fail("dequantized"))
    calls = []
    real = utils.bnb.matmul_4bit
    monkeypatch.setattr(utils.bnb, "matmul_4bit", lambda *a, **k: calls.append(1) or real(*a, **k))
    with torch.no_grad():
        first = utils.fast_linear_forward(proj, X)
        assert first.shape == (bsz, 1, 1024)
        assert _rel_err(first.view(bsz, -1), ref) < TOL[torch.float16]
        out = torch.empty(bsz, 1, 1024, dtype = torch.float16, device = DEVICE)
        assert utils.fast_linear_forward(proj, X, out = out) is out
        assert torch.equal(out, first)
    assert len(calls) == 2


@pytest.mark.parametrize(
    "case",
    [
        "switch_off",
        "other_arch",
        "too_many_rows",
        "grad",
        "bf16",
        "weight_elsewhere",
        "unaligned_k",
        "misaligned_x",
        "scalar_offset",
        "list_state2",
    ],
)
def test_the_bnb_gemm_is_skipped_where_it_does_not_apply(case, monkeypatch):
    utils = _bnb_gemm_utils()
    _without_one_launch(utils, monkeypatch)
    bsz = utils._BNB_GEMM_4BIT_MAX_ROWS + 1 if case == "too_many_rows" else 8
    dtype = torch.bfloat16 if case == "bf16" else torch.float16
    proj = _linear4bit(1024, 4096, dtype = dtype)
    X = torch.randn(bsz, 1, 4096, dtype = dtype, device = DEVICE)
    monkeypatch.setattr(utils, "_gemv_rows_cap", lambda device: 4)
    monkeypatch.setattr(utils, "_BNB_GEMM_4BIT", case != "switch_off")
    if case == "other_arch":
        monkeypatch.setattr(utils, "_BNB_GEMM_4BIT_ARCHS", set())
        monkeypatch.setattr(utils, "_BNB_GEMM_4BIT_DEVICE", {})
    else:
        monkeypatch.setattr(utils, "_bnb_gemm_4bit_device_ok", lambda device: True)
        monkeypatch.setattr(utils, "_bnb_gemm_4bit_device_rule", lambda device: (16, False, False))
    if case == "unaligned_k":
        proj = _linear4bit(1024, 4128, dtype = dtype)
        X = torch.randn(bsz, 1, 4128, dtype = dtype, device = DEVICE)
    if case == "misaligned_x":
        X = torch.randn(bsz * 4096 + 1, dtype = dtype, device = DEVICE)[1:].view(bsz, 1, 4096)
    if case == "scalar_offset":
        proj.weight.quant_state.offset = proj.weight.quant_state.offset.item()
    if case == "list_state2":
        s2 = proj.weight.quant_state.state2
        proj.weight.quant_state.state2 = [s2.absmax, s2.code, s2.blocksize]
    if case == "weight_elsewhere":
        assert not utils._bnb_gemm_4bit_ok(
            X.view(bsz, -1), proj.weight.data.cpu(), proj.weight.quant_state
        )
        return
    calls = []
    real = utils.fast_dequantize
    monkeypatch.setattr(utils, "fast_dequantize", lambda *a, **k: calls.append(1) or real(*a, **k))
    with torch.set_grad_enabled(case == "grad"):
        utils.fast_linear_forward(proj, X)
    assert calls, case


@mocks_cuda_capability
@pytest.mark.parametrize(
    "case",
    [
        "eligible",
        "switch_off",
        "grad",
        "bf16",
        "compiling",
        "env_override",
        "other_arch",
        "misaligned_x",
        "scalar_offset",
        "list_state2",
    ],
)
def test_a_bnb_handoff_at_4_rows_leaves_the_gemv_only_for_a_bnb_gemm_that_runs(case, monkeypatch):
    utils = _utils_with_kernels()
    _bnb_gemm_utils()
    monkeypatch.setattr(utils, "_GEMV_ROWS_CAP", {})
    monkeypatch.setattr(utils, "_GEMV_ROWS_BNB_FROM", {})
    # Fakes an older T4 handoff so that its routing is still tested.
    monkeypatch.setattr(utils, "_GEMV_ROWS_BNB_FROM_BY_ARCH", {(7, 5): 4})
    monkeypatch.setattr(utils, "_GEMV_MAX_ROWS", 4)
    if case == "env_override":
        monkeypatch.setenv("UNSLOTH_GEMV_MAX_ROWS", "4")
    else:
        monkeypatch.delenv("UNSLOTH_GEMV_MAX_ROWS", raising = False)
    # Only the routing cache sees the faked arch; Triton must still compile for the real GPU.
    with monkeypatch.context() as routing:
        routing.setattr(torch.version, "hip", None)
        routing.setattr(
            torch.version, "__version__", str(torch.version.__version__).split("+")[0] + "+cu128"
        )
        arch = (8, 0) if case == "other_arch" else (7, 5)
        routing.setattr(torch.cuda, "get_device_capability", lambda *a: arch)
        utils._gemv_rows_cap(torch.device("cuda", torch.cuda.current_device()))
    monkeypatch.setattr(utils, "_BNB_GEMM_4BIT", case != "switch_off")
    monkeypatch.setattr(utils, "_bnb_gemm_4bit_device_ok", lambda device: True)
    monkeypatch.setattr(utils, "_bnb_gemm_4bit_device_rule", lambda device: (16, False, False))
    if case == "compiling":
        monkeypatch.setattr(utils, "_is_compiling", lambda: True)
    dtype = torch.bfloat16 if case == "bf16" else torch.float16
    proj = _linear4bit(1024, 4096, dtype = dtype)
    W, W_quant = utils.get_lora_parameters_bias(proj)[:2]
    assert W_quant.nested
    if case == "scalar_offset":
        W_quant.offset = W_quant.offset.item()
    if case == "list_state2":
        s2 = W_quant.state2
        W_quant.state2 = [s2.absmax, s2.code, s2.blocksize]

    def x(bsz):
        if case == "misaligned_x":
            return torch.randn(bsz * 4096 + 1, dtype = dtype, device = DEVICE)[1:].view(bsz, 1, 4096)
        return torch.randn(bsz, 1, 4096, dtype = dtype, device = DEVICE)

    with torch.set_grad_enabled(case == "grad"):
        rows = {bsz: utils._gemv_rows(x(bsz), W, W_quant, None) is not None for bsz in (2, 3, 4)}
    if case == "other_arch":
        assert rows == {2: True, 3: False, 4: False}
    else:
        assert rows == {2: True, 3: True, 4: case != "eligible"}, case


@mocks_cuda_capability
@pytest.mark.parametrize("env", [None, "0", "1"])
def test_the_bnb_gemm_runs_only_on_listed_archs_unless_forced(env, monkeypatch):
    utils = _bnb_gemm_utils()
    monkeypatch.setattr(utils, "_BNB_GEMM_4BIT", None)
    monkeypatch.setattr(utils, "_BNB_GEMM_4BIT_DEVICE", {})
    monkeypatch.setattr(utils, "_BNB_GEMM_4BIT_DTYPES", utils._BNB_GEMM_4BIT_DTYPES)
    if env is None:
        monkeypatch.delenv("UNSLOTH_BNB_GEMM_4BIT", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_BNB_GEMM_4BIT", env)
    monkeypatch.setattr(utils, "_BNB_GEMM_4BIT_RULE", {})
    # Stub bitsandbytes' per-shape choice (sm89): this test is about the arch gate only.
    monkeypatch.setattr(utils, "_bnb_picks_fused", lambda X, q, rows: True)
    proj = _linear4bit(1024, 4096, dtype = torch.float16)
    X = torch.randn(8, 4096, dtype = torch.float16, device = DEVICE)
    monkeypatch.delenv("UNSLOTH_BNB_GEMM_4BIT", raising = False)
    listed = [utils._bnb_gemm_4bit_arch_ok(i) for i in range(accel.device_count())]
    if env is not None:
        monkeypatch.setenv("UNSLOTH_BNB_GEMM_4BIT", env)
    with torch.no_grad():
        ok = utils._bnb_gemm_4bit_ok(X, proj.weight.data, proj.weight.quant_state)
    assert utils._BNB_GEMM_4BIT == (env != "0" and (env == "1" or any(listed)))
    assert ok == (env != "0" and (env == "1" or listed[X.device.index]))
    assert (torch.bfloat16 in utils._BNB_GEMM_4BIT_DTYPES) == (env == "1")


@pytest.mark.parametrize(
    "hip, triton_version, env, eager",
    [
        (None, (3, 2), None, True),
        (None, (3, 6), None, True),
        (None, (3, 7), None, True),
        (None, (3, 6), "0", False),
        (None, (3, 6), "1", True),
        ("7.1", (3, 4), None, False),
        ("7.1", (3, 5), None, False),
        ("7.1", (3, 6), None, True),
        ("7.1", (3, 7), None, True),
        ("7.1", (3, 6), "0", False),
        ("7.1", (3, 5), "1", True),
        ("7.1", (3, 5), "yes", False),
    ],
)
def test_eager_gemv_gate_per_platform(monkeypatch, hip, triton_version, env, eager):
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(nf4_gemv, "_TRITON_VERSION", triton_version)
    if env is None:
        monkeypatch.delenv("UNSLOTH_TRITON_GEMV_EAGER", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_TRITON_GEMV_EAGER", env)
    assert nf4_gemv.triton_gemv_eager() is eager


@pytest.mark.skipif(
    not has_real_cuda(), reason = "compares with _fast_gemv_ctypes, which is CUDA / ROCm only"
)
@pytest.mark.parametrize("env", [None, "0"], ids = ["default", "switch_off"])
def test_rocm_batch_1_decode_takes_the_triton_gemv(monkeypatch, env):
    from unsloth.kernels import triton_launch, utils

    if not utils._USE_NF4_KERNELS:
        pytest.skip("NF4 kernels unavailable or disabled")
    monkeypatch.setattr(torch.version, "hip", "7.1")
    monkeypatch.setattr(nf4_gemv, "_TRITON_VERSION", (3, 6))
    monkeypatch.setattr(triton_launch, "_ENABLED", False)
    if env is None:
        monkeypatch.delenv("UNSLOTH_TRITON_GEMV_EAGER", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_TRITON_GEMV_EAGER", env)
    monkeypatch.delenv("UNSLOTH_GEMV_MAX_ROWS", raising = False)
    monkeypatch.setattr(utils, "_TRITON_GEMV_EAGER", nf4_gemv.triton_gemv_eager())
    monkeypatch.setattr(utils, "_GEMV_ROWS_CAP", {})
    monkeypatch.setattr(utils, "_GEMV_ROWS_BNB_FROM", {})
    calls = []
    for name in ("_fast_gemv_ctypes", "gemv_nf4_planned", "gemv_nf4"):
        real = getattr(utils, name)
        monkeypatch.setattr(
            utils, name, lambda *a, _r = real, _n = name, **k: calls.append(_n) or _r(*a, **k)
        )
    proj = _linear4bit(1024, 4096)
    q, s = proj.weight.data, proj.weight.quant_state
    X = torch.randn(1, 1, 4096, dtype = torch.bfloat16, device = DEVICE)
    triton_out = gemv_nf4(X, *_args(q, s))
    bnb_out = _fast_gemv_ctypes(X, q, s)
    for _ in range(3):
        calls.clear()
        got = utils.fast_linear_forward(proj, X)
        if env is None:
            assert calls == ["gemv_nf4_planned"] and torch.equal(got, triton_out)
        else:
            assert calls == ["_fast_gemv_ctypes"] and torch.equal(got, bnb_out)
    assert getattr(s, "_unsloth_gemv_plan", None) is None  # no direct relaunch on HIP
    X2 = torch.randn(2, 1, 4096, dtype = torch.bfloat16, device = DEVICE)
    assert utils._gemv_rows(X2, q, s, None) is None


@pytest.mark.parametrize("nested", [True, False], ids = ["nested", "flat"])
@pytest.mark.parametrize("dtype", DTYPES, ids = str)
@pytest.mark.parametrize("shape", SHAPES + [(12288, 4096), (256, 256)], ids = str)
def test_eager_decode_route_matches_dequantize_matmul(shape, dtype, nested):
    from unsloth.kernels import utils

    if torch.version.hip and nf4_gemv._TRITON_VERSION >= nf4_gemv._HIP_EAGER_MIN_TRITON:
        assert utils._USE_NF4_KERNELS and utils._TRITON_GEMV_EAGER, "ROCm decode kept bitsandbytes"
    if not nested and not (utils._USE_NF4_KERNELS and utils._TRITON_GEMV_EAGER):
        pytest.skip("the ctypes GEMV only takes double quantized states")
    n, k = shape
    q, s = _quant(n, k, dtype, nested)
    X = torch.randn(1, 1, k, dtype = dtype, device = DEVICE)
    ref = (X.float().view(1, k) @ utils.fast_dequantize(q, s).float().t()).view(1, 1, n)
    got = utils.fast_gemv(X, q, s)
    assert got.shape == (1, 1, n) and got.dtype == dtype
    assert _rel_err(got, ref) < TOL[dtype]
    for _ in range(2):
        assert torch.equal(utils.fast_gemv(X, q, s), got)


@needs_cuda
@pytest.mark.parametrize("switch", [True, False], ids = ["on", "off"])
def test_one_row_tile_is_for_one_row(switch, monkeypatch):
    monkeypatch.setattr(nf4_gemv, "_ONE_ROW_CARDS", {nf4_gemv._card(torch.cuda.current_device())})
    monkeypatch.setattr(nf4_gemv, "_ONE_ROW_TILE", switch)
    monkeypatch.setattr(nf4_gemv, "_TRITON_37", True)
    nf4_gemv._one_row_tile.cache_clear()
    nf4_gemv._gemv_config.cache_clear()
    seen, launch = [], nf4_gemv.launch

    def record(kernel, grid, args, nptrs, constexprs, *rest, **kw):
        seen.append((constexprs["BLOCK_N"], constexprs["BLOCK_K"], constexprs["M_ROWS"]))
        return launch(kernel, grid, args, nptrs, constexprs, *rest, **kw)

    monkeypatch.setattr(nf4_gemv, "launch", record)
    q, s = _quant(9728, 2560, torch.float16)
    for rows in (1, 3):
        X = torch.randn(rows, 1, 2560, dtype = torch.float16, device = "cuda")
        out = torch.empty(rows, 1, 9728, dtype = torch.float16, device = "cuda")
        nf4_gemv.gemv_nf4_rows(X, *_args(q, s)[:-1], out)
        W = F.dequantize_4bit(q, s).float()
        assert _rel_err(out, X.float() @ W.t()) < TOL[torch.float16]
    nf4_gemv._one_row_tile.cache_clear()
    nf4_gemv._gemv_config.cache_clear()
    old = nf4_gemv._gemv_config(9728, 2560, 64, nf4_gemv._capability(X.device.index), True, None)[
        2:4
    ]
    assert seen == [(8, 512, 1) if switch else (*old, 1), (*old, 3)]
