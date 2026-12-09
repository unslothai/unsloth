# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Block FP8 forward on sm_90 through cuBLASLt's 1x128 x 128x128 scaled_mm (CPU checks + an H100 check)."""

import pytest
import torch

from unsloth.kernels import fp8 as F8

FP8 = torch.float8_e4m3fn


def _rep(scale, rows, cols):
    return scale.repeat_interleave(128, 0)[:rows].repeat_interleave(128, 1)[:, :cols]


def _block_weight(
    N,
    K,
    device = "cpu",
):
    g = torch.Generator().manual_seed(N * 7 + K)
    W = (torch.randn(N, K, generator = g) * 0.02).to(device)
    scale = W.new_zeros((N + 127) // 128, K // 128)
    for i in range(scale.shape[0]):
        for j in range(scale.shape[1]):
            scale[i, j] = W[i * 128 : (i + 1) * 128, j * 128 : (j + 1) * 128].abs().amax() / 448.0
    weight = (W / _rep(scale, N, K)).to(FP8)
    return weight, scale


def _activation(
    shape,
    K,
    device = "cpu",
):
    g = torch.Generator().manual_seed(int(torch.tensor(shape).prod()))
    X = torch.randn(*shape, K, generator = g).to(device)
    blocks = X.reshape(*shape, K // 128, 128)
    scale = (blocks.abs().amax(-1) / 448.0).clamp(min = 1e-12)
    q = (blocks / scale[..., None]).reshape(*shape, K).to(FP8)
    return q, scale.float()


def _reference(q, s, weight, ws):
    N, K = weight.shape
    a = q.float() * s.repeat_interleave(128, -1)
    return a @ (weight.float() * _rep(ws.float(), N, K)).T


class _FakeScaledMM:
    """F.scaled_mm with the layout rules torch / cuBLASLt enforce for (BlockWise1x128, BlockWise128x128)."""

    def __init__(self, fail = None):
        self.calls = []
        self.fail = fail

    def __call__(
        self,
        a,
        b,
        scale_a,
        recipe_a,
        scale_b,
        recipe_b,
        output_dtype = torch.bfloat16,
    ):
        if self.fail is not None:
            raise self.fail
        M, K = a.shape
        N = b.shape[1]
        kb, nb = K // 128, (N + 127) // 128
        assert recipe_a == F8._SCALING_TYPE.BlockWise1x128
        assert recipe_b == F8._SCALING_TYPE.BlockWise128x128
        assert a.dtype == b.dtype == FP8 and a.is_contiguous() and b.t().is_contiguous()
        assert M % 4 == 0, "cuBLASLt: CUBLAS_STATUS_NOT_SUPPORTED"
        assert scale_a.dtype == scale_b.dtype == torch.float32
        assert tuple(scale_a.shape) == (M, kb) and scale_a.stride() == (1, M)
        assert kb % 4 == 0 and tuple(scale_b.shape) == (kb, nb) and scale_b.stride() == (1, kb)
        self.calls.append(M)
        out = (a.float() * scale_a.repeat_interleave(128, 1)) @ (
            b.float() * _rep(scale_b.t(), N, K).t()
        )
        return out.to(output_dtype)


@pytest.fixture
def sm90(monkeypatch):
    if not F8._HAS_CUBLAS_BLOCKWISE:
        monkeypatch.setattr(F8, "_HAS_CUBLAS_BLOCKWISE", True)
        monkeypatch.setattr(
            F8,
            "_SCALING_TYPE",
            type("ScalingType", (), {"BlockWise1x128": 4, "BlockWise128x128": 5}),
        )
    fake = _FakeScaledMM()
    monkeypatch.setattr(F8.F, "scaled_mm", fake, raising = False)
    monkeypatch.setattr(F8, "_fp8_cublas_blockwise_device", lambda A: 0)
    monkeypatch.setattr(F8, "_FP8_CUBLAS_BLOCKWISE", True)
    monkeypatch.setattr(F8, "_FP8_CUBLAS_BLOCKWISE_MIN_M", 1024)
    monkeypatch.setattr(F8, "_FP8_CUBLAS_BLOCKWISE_OFF", set())
    monkeypatch.setattr(F8, "_is_rocm_torch", lambda torch: False)
    return fake


@pytest.mark.parametrize(
    "capability, expect", [((9, 0), 0), ((8, 9), None), ((10, 0), None), ((12, 0), None)]
)
def test_device_gate_is_hopper_only(monkeypatch, capability, expect):
    # torch raises NotImplementedError for this recipe on every arch but sm_90.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: capability)
    F8._fp8_cublas_blockwise_arch.cache_clear()
    on_cuda = type("T", (), {"device": torch.device("cuda", 0)})()
    assert F8._fp8_cublas_blockwise_device(on_cuda) == expect
    assert F8._fp8_cublas_blockwise_device(torch.empty(1)) is None
    F8._fp8_cublas_blockwise_arch.cache_clear()


@pytest.mark.parametrize("shape", [(1024,), (1025,), (2, 1027), (1, 2048)])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16])
def test_layouts_and_row_padding(sm90, shape, out_dtype):
    N, K = 384, 1024
    weight, ws = _block_weight(N, K)
    q, s = _activation(shape, K)
    out = F8._fp8_cublas_blockwise_matmul(q, weight, s, ws, [128, 128], out_dtype)
    rows = int(torch.tensor(shape).prod())
    assert sm90.calls == [(rows + 3) // 4 * 4]
    assert out.shape == (*shape, N) and out.dtype == out_dtype
    ref = _reference(q, s, weight, ws)
    torch.testing.assert_close(out.float(), ref.to(out_dtype).float(), rtol = 1e-2, atol = 1e-3)


def test_transposed_and_bf16_weight_scales(sm90):
    N, K = 256, 512
    weight, ws = _block_weight(N, K)
    q, s = _activation((1024,), K)
    ref = _reference(q, s, weight, ws).to(torch.bfloat16)
    for scale in (ws.t().contiguous().t(), ws.to(torch.bfloat16)):
        out = F8._fp8_cublas_blockwise_matmul(q, weight, s, scale, [128, 128], torch.bfloat16)
        want = _reference(q, s, weight, scale).to(torch.bfloat16)
        torch.testing.assert_close(out, want, rtol = 1e-2, atol = 1e-3)
    assert len(sm90.calls) == 2 and ref.shape == out.shape


@pytest.mark.parametrize(
    "case",
    ["few_rows", "fp32_out", "k_not_512", "block_64", "env_off", "fp8_e5m2", "not_hopper"],
)
def test_ineligible_calls_keep_the_triton_kernels(sm90, monkeypatch, case):
    N, K, rows, out_dtype, block = 256, 1024, 1024, torch.bfloat16, [128, 128]
    if case == "few_rows":
        rows = 1023
    elif case == "fp32_out":
        out_dtype = torch.float32
    elif case == "k_not_512":
        K = 768  # K // 128 = 6: the weight scale stride is not 16-byte aligned
    elif case == "block_64":
        block = [64, 64]
    elif case == "env_off":
        monkeypatch.setattr(F8, "_FP8_CUBLAS_BLOCKWISE", False)
    elif case == "not_hopper":
        monkeypatch.setattr(F8, "_fp8_cublas_blockwise_device", lambda A: None)
    weight, ws = _block_weight(N, K)
    q, s = _activation((rows,), K)
    if case == "fp8_e5m2":
        q = q.float().to(torch.float8_e5m2)
    assert F8._fp8_cublas_blockwise_matmul(q, weight, s, ws, block, out_dtype) is None
    assert sm90.calls == []


def test_failure_disables_the_device_and_falls_back(sm90, monkeypatch):
    fake = _FakeScaledMM(fail = RuntimeError("CUBLAS_STATUS_NOT_SUPPORTED"))
    monkeypatch.setattr(F8.F, "scaled_mm", fake, raising = False)
    weight, ws = _block_weight(256, 512)
    q, s = _activation((1024,), 512)
    assert F8._fp8_cublas_blockwise_matmul(q, weight, s, ws, [128, 128], torch.bfloat16) is None
    assert F8._FP8_CUBLAS_BLOCKWISE_OFF == {0}
    assert not F8._fp8_cublas_blockwise_ok(q, weight, s, ws, [128, 128], torch.bfloat16)

    monkeypatch.setattr(F8, "_FP8_CUBLAS_BLOCKWISE_OFF", set())
    oom = _FakeScaledMM(fail = torch.cuda.OutOfMemoryError("out of memory"))
    monkeypatch.setattr(F8.F, "scaled_mm", oom, raising = False)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        F8._fp8_cublas_blockwise_matmul(q, weight, s, ws, [128, 128], torch.bfloat16)


def test_block_matmul_launchers_take_the_cublas_route(sm90):
    # Both selectable block matmuls (Triton, torchao) hand eligible calls to cuBLASLt before their kernels.
    weight, ws = _block_weight(256, 512)
    q, s = _activation((2048,), 512)
    ref = _reference(q, s, weight, ws).to(torch.bfloat16)
    for launcher in (F8.w8a8_block_fp8_matmul_triton, F8.torchao_block_matmul):
        out = launcher(q, weight, s, ws, [128, 128], output_dtype = torch.bfloat16)
        torch.testing.assert_close(out, ref, rtol = 1e-2, atol = 1e-3)
    assert sm90.calls == [2048, 2048]


def _hopper():
    return (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] == 9
        and F8._HAS_CUBLAS_BLOCKWISE
        and not F8._is_rocm_torch(torch)
    )


@pytest.mark.skipif(not _hopper(), reason = "cuBLASLt 1x128 x 128x128 FP8 runs on sm_90 only")
@pytest.mark.parametrize("rows", [1024, 1027, 4096])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16])
def test_hopper_cublas_matches_triton_kernel(monkeypatch, rows, out_dtype):
    N, K = 1536, 4096
    weight, ws = _block_weight(N, K, "cuda")
    q, s = _activation((rows,), K, "cuda")
    monkeypatch.setattr(F8, "_FP8_CUBLAS_BLOCKWISE_OFF", set())
    out = F8._fp8_cublas_blockwise_matmul(q, weight, s, ws, [128, 128], out_dtype)
    assert out is not None, "cuBLASLt route did not engage"
    monkeypatch.setattr(F8, "_FP8_CUBLAS_BLOCKWISE", False)
    triton_out = F8.w8a8_block_fp8_matmul_triton(
        q, weight, s, ws, [128, 128], output_dtype = out_dtype
    )
    ref = _reference(q, s, weight, ws)
    err = (out.float() - ref).norm() / ref.norm()
    triton_err = (triton_out.float() - ref).norm() / ref.norm()
    assert err <= triton_err * 1.05 + 1e-4, (err, triton_err)
