# SPDX-License-Identifier: AGPL-3.0-only
# CPU only: the old-Triton bf16 dequant workaround reads a CUDA capability only for CUDA tensors.
import os

import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def N(monkeypatch):
    os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
    from unsloth.kernels import nvfp4

    monkeypatch.setattr(nvfp4, "_GEMV_OLD_TRITON", True)
    return nvfp4


def test_non_cuda_tensor_never_reads_a_cuda_capability(N, monkeypatch):
    def no_cuda(index):
        raise AssertionError("Torch not compiled with CUDA enabled")

    monkeypatch.setattr(N, "_device_capability", no_cuda)
    packed = torch.zeros((4, 8), dtype = torch.uint8)  # stands in for an XPU tensor: is_cuda False
    assert N._bf16_dequant_via_fp32(packed, torch.bfloat16) is False


@pytest.mark.parametrize("capability, want", [((7, 5), True), ((8, 0), False)])
def test_cuda_bf16_on_old_triton_decodes_via_fp32_below_sm80(N, monkeypatch, capability, want):
    monkeypatch.setattr(N, "_device_capability", lambda index: capability)
    packed = torch.zeros((4, 8), dtype = torch.uint8, device = "meta")
    monkeypatch.setattr(type(packed), "is_cuda", property(lambda self: True))
    monkeypatch.setattr(type(packed), "get_device", lambda self: 0)
    assert N._bf16_dequant_via_fp32(packed, torch.bfloat16) is want
    assert N._bf16_dequant_via_fp32(packed, torch.float16) is False


def test_dequant_launcher_stays_opaque_under_compile(N):
    if getattr(torch._dynamo, "substitute_in_graph", None) is None:
        pytest.skip("torch without substitute_in_graph registers no opaque op")
    schema = torch.ops.unsloth.nvfp4_dequantize_triton.default._schema
    assert [a.name for a in schema.arguments] == ["packed", "scale", "global_scale", "dtype"]


@pytest.mark.parametrize("capability, widened", [((7, 5), True), ((8, 0), False)])
def test_bf16_scales_are_widened_for_old_triton_below_sm80(N, monkeypatch, capability, widened):
    monkeypatch.setattr(N, "_device_capability", lambda index: capability)
    packed = torch.zeros((4, 8), dtype = torch.uint8, device = "meta")
    monkeypatch.setattr(type(packed), "is_cuda", property(lambda self: True))
    monkeypatch.setattr(type(packed), "get_device", lambda self: 0)
    scale = torch.ones((4, 1), dtype = torch.bfloat16)
    global_scale = torch.ones(1, dtype = torch.bfloat16)
    s, g = N._fp32_scales_for_old_triton(packed, scale, global_scale)
    want = torch.float32 if widened else torch.bfloat16
    assert s.dtype == want and g.dtype == want
    e4m3 = torch.ones((4, 1)).to(torch.float8_e4m3fn)
    s, g = N._fp32_scales_for_old_triton(packed, e4m3, torch.ones(1))
    assert s is e4m3 and g.dtype == torch.float32


def test_old_triton_gemv_declines_bf16_scales_below_sm80(N, monkeypatch):
    monkeypatch.setattr(N, "_device_capability", lambda index: (7, 5))
    X = torch.zeros((1, 16), dtype = torch.float16, device = "meta")
    monkeypatch.setattr(type(X), "is_cuda", property(lambda self: True))
    monkeypatch.setattr(type(X), "get_device", lambda self: 0)
    monkeypatch.setattr(N, "_IS_HIP", False)
    monkeypatch.setattr(N, "_fused_env", lambda: (None, None))
    monkeypatch.setattr(N, "_gemv_env", lambda: 8)
    monkeypatch.setattr(N, "_GEMV_BROKEN", set())
    packed = torch.zeros((4, 8), dtype = torch.uint8, device = "meta")
    fp32 = torch.ones((4, 1), device = "meta"), torch.ones(1, device = "meta")
    assert N._gemv_ok(X, packed, *fp32) is True
    for scale, gs in ((fp32[0].bfloat16(), fp32[1]), (fp32[0], fp32[1].bfloat16())):
        assert N._gemv_ok(X, packed, scale, gs) is False


@pytest.mark.parametrize("force", [None, "1"])
def test_old_triton_fused_route_declines_below_sm80(N, monkeypatch, force):
    # Triton < 3.4 cannot assemble the fused kernels for sm75 (bf16 scales on 3.2, any scale on 3.3), also when
    # UNSLOTH_NVFP4_FUSED=1 forces the route; the dense decode runs instead. sm80+ and newer Triton keep it.
    monkeypatch.setattr(N, "_IS_HIP", False)
    monkeypatch.setattr(N, "_fused_env", lambda: (force, 64))
    A = torch.zeros((1, 64), dtype = torch.float16, device = "meta")
    monkeypatch.setattr(type(A), "is_cuda", property(lambda self: True))
    monkeypatch.setattr(type(A), "get_device", lambda self: 0)
    packed = torch.zeros((64, 32), dtype = torch.uint8, device = "meta")
    fp32 = torch.ones((64, 4), device = "meta"), torch.ones(1, device = "meta")
    bf16 = fp32[0].bfloat16(), fp32[1]
    for capability, old, want in (
        ((7, 5), True, False),
        ((7, 5), False, True),
        ((8, 0), True, True),
    ):
        monkeypatch.setattr(N, "_device_capability", lambda index, c = capability: c)
        monkeypatch.setattr(N, "_FUSED_OLD_TRITON", old, raising = False)
        for scale, gs in (fp32, bf16):
            assert N._fused_ok(A, packed, scale, gs, inner = 64) is want, (
                capability,
                old,
                scale.dtype,
            )
            assert N._fused_ok(A, packed, scale, gs, inner = 64, dx = True) is want
