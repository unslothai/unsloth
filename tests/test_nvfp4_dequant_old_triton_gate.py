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
