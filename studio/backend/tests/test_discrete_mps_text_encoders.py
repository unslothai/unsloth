# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Numerical, cache, and fallback tests for discrete AMD MPS text encoders."""

import types

import pytest
import torch

from core.inference import (
    diffusion_device,
    diffusion_precision,
    metal_rdna_te,
)

_HAS_MPS = torch.backends.mps.is_available()
_HAS_KERNELS = _HAS_MPS and diffusion_device.has_mps_shader_compiler(torch)


@pytest.mark.skipif(not _HAS_KERNELS, reason = "Requires live MPS shader compilation")
@pytest.mark.parametrize(
    "M,N,K,with_bias",
    [
        (1, 64, 256, False),
        (17, 130, 512, True),
        (65, 256, 1024, True),
        (130, 512, 1024, False),
    ],
)
def test_metal_rdna_int8_linear_accuracy(monkeypatch, M, N, K, with_bias):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_METAL_RDNA", "1")
    torch.manual_seed(0)
    x = torch.randn((M, K), device = "mps", dtype = torch.float32) * 0.5
    x[:, 0] = 120.0  # outlier channel
    w_i8 = torch.randint(-127, 128, (N, K), device = "mps", dtype = torch.int8)
    w_scale = torch.rand((N,), device = "mps", dtype = torch.float32) * 0.04 + 0.005
    bias = torch.randn((N,), device = "mps", dtype = torch.float32) * 0.2 if with_bias else None

    out = metal_rdna_te.int8_linear_mps(x, w_i8, w_scale, bias = bias)
    assert out is not None
    ref = torch.nn.functional.linear(x, w_i8.float() * w_scale[:, None], bias)
    cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim = 0).item()
    assert torch.isfinite(out).all()
    assert cos >= 0.9999


def test_discrete_mps_resolve_te_quant_defaults(monkeypatch):
    monkeypatch.setattr(diffusion_device, "has_mps_shader_compiler", lambda _: True)
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    monkeypatch.delenv("UNSLOTH_MPS_DISCRETE_TE_BITS", raising = False)
    mps = diffusion_device.diffusion_device_target_from_torch_device("mps", torch.float32)
    cpu = diffusion_device.diffusion_device_target_from_torch_device("cpu", torch.float32)
    assert diffusion_precision.resolve_te_quant_request(None, None, target = cpu) == (None, False)

    # Default on discrete MPS is group-64 ConvRot INT4
    mode_none, auto_none = diffusion_precision.resolve_te_quant_request(None, None, target = mps)
    assert mode_none == "int4" and auto_none is True
    mode_fp8, auto_fp8 = diffusion_precision.resolve_te_quant_request("auto", "fp8", target = mps)
    assert mode_fp8 == "int4" and auto_fp8 is True
    mode_int8_auto, auto_i8 = diffusion_precision.resolve_te_quant_request(
        "auto", "int8", target = mps
    )
    assert mode_int8_auto == "int4" and auto_i8 is True
    # UNSLOTH_MPS_DISCRETE_TE_BITS=8 switches default back to INT8
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE_TE_BITS", "8")
    mode_8, auto_8 = diffusion_precision.resolve_te_quant_request(None, None, target = mps)
    assert mode_8 == "int8" and auto_8 is True
    # Explicit "int8", "int4", "none"/"off" are always honoured
    assert diffusion_precision.resolve_te_quant_request("int8", None) == ("int8", False)
    assert diffusion_precision.resolve_te_quant_request("int4", None) == ("int4", False)
    assert diffusion_precision.resolve_te_quant_request("none", None) == (None, False)
    # Apple Silicon (UNSLOTH_MPS_DISCRETE=0) stays untouched
    monkeypatch.delenv("UNSLOTH_MPS_DISCRETE_TE_BITS", raising = False)
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "0")
    mode_m1, auto_m1 = diffusion_precision.resolve_te_quant_request(None, None, target = mps)
    assert mode_m1 is None and auto_m1 is False


@pytest.mark.skipif(not _HAS_KERNELS, reason = "Requires live MPS shader compilation")
def test_quantize_dense_text_encoder_int8_mps(monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_METAL_RDNA", "1")
    torch.manual_seed(4)

    class ToyEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = torch.nn.LayerNorm(256, dtype = torch.bfloat16)
            self.fc1 = torch.nn.Linear(256, 512, bias = True, dtype = torch.bfloat16)
            self.fc2 = torch.nn.Linear(512, 256, bias = False, dtype = torch.bfloat16)

        def forward(self, x):
            return self.fc2(torch.nn.functional.silu(self.fc1(self.norm(x))))

    enc = ToyEncoder()
    x_cpu = torch.randn((19, 256), dtype = torch.float32)
    ref = enc.float()(x_cpu)

    # Reload fresh bfloat16 copy and quantize in-place with low threshold for unit test
    enc2 = ToyEncoder()
    enc2.load_state_dict({k: v.to(torch.bfloat16) for k, v in enc.state_dict().items()})
    n = metal_rdna_te.quantize_dense_text_encoder_int8_mps(
        enc2, compute_dtype = torch.float32, min_linear_mib = 0
    )
    assert n == 2
    assert enc2.fc1.weight.dtype == torch.int8
    assert enc2.norm.weight.dtype == torch.float32
    assert getattr(enc2, "_unsloth_te_runtime_scheme", None) == "int8"

    enc2.to("mps")
    out = enc2(x_cpu.to("mps")).cpu()
    cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim = 0).item()
    assert torch.isfinite(out).all()
    assert cos >= 0.9995


@pytest.mark.skipif(not _HAS_KERNELS, reason = "Requires live MPS shader compilation")
@pytest.mark.parametrize(
    "M,N,K,with_bias",
    [
        (1, 64, 256, False),
        (17, 130, 512, True),
        (65, 256, 1024, True),
        (130, 512, 1024, False),
    ],
)
def test_metal_rdna_int4_g64_linear_accuracy(monkeypatch, M, N, K, with_bias):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_METAL_RDNA", "1")
    torch.manual_seed(5)
    w_f32 = torch.randn((N, K), dtype = torch.float32) * 0.08
    q_w, w_sc = metal_rdna_te.pack_int4_g64_cpu(w_f32)
    w_ref = metal_rdna_te.unpack_int4_g64_f32(q_w, w_sc).to("mps")

    x = torch.randn((M, K), device = "mps", dtype = torch.float32) * 0.5
    x[:, 0] = 120.0  # outlier channel
    bias = torch.randn((N,), device = "mps", dtype = torch.float32) * 0.2 if with_bias else None

    out = metal_rdna_te.int4_g64_linear_mps(x, q_w.to("mps"), w_sc.to("mps"), bias = bias)
    assert out is not None
    ref = torch.nn.functional.linear(x, w_ref, bias)
    cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim = 0).item()
    assert torch.isfinite(out).all()
    assert cos >= 0.9999


@pytest.mark.skipif(not _HAS_KERNELS, reason = "Requires live MPS shader compilation")
def test_quantize_text_encoder_int4_mps_dense_and_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_METAL_RDNA", "1")
    cache_dir = tmp_path / "te_cache"
    src_dir = tmp_path / "src_model" / "text_encoder"
    src_dir.mkdir(parents = True)
    # Create a real source file stub so the SHA256 cache key engages
    (src_dir / "model.safetensors").write_bytes(b"stub-source-weights-v1")
    monkeypatch.setenv("UNSLOTH_MPS_TE_CACHE_DIR", str(cache_dir))

    torch.manual_seed(6)

    class ToyDenseEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = torch.nn.LayerNorm(512, dtype = torch.bfloat16)
            self.fc1 = torch.nn.Linear(512, 1024, bias = True, dtype = torch.bfloat16)
            self.fc2 = torch.nn.Linear(1024, 512, bias = False, dtype = torch.bfloat16)

        def forward(self, x):
            return self.fc2(torch.nn.functional.silu(self.fc1(self.norm(x))))

    enc_ref = ToyDenseEncoder()
    sd_bf16 = {k: v.clone() for k, v in enc_ref.state_dict().items()}
    x_cpu = torch.randn((19, 512), dtype = torch.float32)
    x_cpu[:, 3] = 25.0  # channel outlier to exercise ConvRot Hadamard rotation
    ref = enc_ref.float()(x_cpu)

    # First call: cache miss -> ConvRot WHT + INT4 pack + atomic safetensors write + mmap re-bind
    enc1 = ToyDenseEncoder()
    enc1.load_state_dict(sd_bf16)
    n1 = metal_rdna_te.quantize_text_encoder_int4_mps(
        enc1, source_root = str(tmp_path / "src_model"), compute_dtype = torch.float32, min_linear_mib = 0
    )
    assert n1 == 2
    assert enc1.fc1.weight.dtype == torch.uint8
    assert enc1.fc1.rot_group == 256
    assert enc1.norm.weight.dtype == torch.float32
    assert getattr(enc1, "_unsloth_te_runtime_scheme", None) == "int4"
    cache_files = list(cache_dir.glob("*.safetensors"))
    assert len(cache_files) == 1

    enc1.to("mps")
    out1 = enc1(x_cpu.to("mps")).cpu()
    cos1 = torch.nn.functional.cosine_similarity(out1.flatten(), ref.flatten(), dim = 0).item()
    assert torch.isfinite(out1).all()
    # Two stacked 4-bit group-64 ConvRot layers: analytical SQNR is ~0.9877 (single layer ~0.9938)
    assert cos1 >= 0.985
    # Verify single-layer ConvRot accuracy explicitly
    x_norm = enc_ref.norm.float()(x_cpu)
    fc1_ref = enc_ref.fc1.float()(x_norm)
    fc1_out = enc1.fc1(x_norm.to("mps")).cpu()
    assert (
        torch.nn.functional.cosine_similarity(fc1_out.flatten(), fc1_ref.flatten(), dim = 0).item()
        >= 0.992
    )

    # Second call: cache HIT -> loads straight from mmap without touching source weights
    enc2 = ToyDenseEncoder()
    enc2.load_state_dict({k: torch.zeros_like(v) for k, v in sd_bf16.items()})
    enc2.norm.load_state_dict(enc_ref.norm.to(torch.bfloat16).state_dict())
    n2 = metal_rdna_te.quantize_text_encoder_int4_mps(
        enc2, source_root = str(tmp_path / "src_model"), compute_dtype = torch.float32, min_linear_mib = 0
    )
    assert n2 == 2
    enc2.to("mps")
    out2 = enc2(x_cpu.to("mps")).cpu()
    assert torch.allclose(out1, out2, atol = 1e-5, rtol = 1e-5)


@pytest.mark.skipif(not _HAS_KERNELS, reason = "Requires live MPS shader compilation")
def test_quantize_text_encoder_int4_mps_from_int8_convrot(monkeypatch, tmp_path):
    from core.inference.diffusion_convrot import build_convrot_hadamard
    from core.inference.video_minimax_h3_te import _int8_convrot_linear_class

    monkeypatch.setenv("UNSLOTH_DIFFUSION_METAL_RDNA", "1")
    cache_dir = tmp_path / "te_cache_i8"
    monkeypatch.setenv("UNSLOTH_MPS_TE_CACHE_DIR", str(cache_dir))
    src_file = tmp_path / "hosted_int8.safetensors"
    src_file.write_bytes(b"stub-hosted-int8")

    torch.manual_seed(7)
    int8_cls = _int8_convrot_linear_class()
    h = build_convrot_hadamard(256, device = torch.device("cpu"), dtype = torch.float32)

    class ToyInt8Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = int8_cls(512, 256, bias = True, group_size = 256)

        def forward(self, x):
            return self.proj(x)

    w_dense = torch.randn((256, 512), dtype = torch.float32) * 0.08
    w_rot = (w_dense.reshape(256, 2, 256) @ h.T).reshape(256, 512)
    scale = w_rot.abs().amax(dim = 1).clamp(min = 1e-8) / 127.0
    q_i8 = torch.round(w_rot / scale.unsqueeze(1)).clamp(-127.0, 127.0).to(torch.int8)
    bias = torch.randn((256,), dtype = torch.float32) * 0.1

    enc = ToyInt8Encoder()
    enc.proj.weight = q_i8.clone()
    enc.proj.weight_scale = scale.unsqueeze(1).clone()
    enc.proj.bias = bias.clone()
    enc._unsloth_weight_files = (str(src_file),)

    x_cpu = torch.randn((17, 512), dtype = torch.float32)
    ref = enc(x_cpu)

    # Repack Int8ConvRotLinear -> DiscreteMpsInt4Linear (MUST NOT double-rotate!)
    n = metal_rdna_te.quantize_text_encoder_int4_mps(
        enc, compute_dtype = torch.float32, min_linear_mib = 0
    )
    assert n == 1
    assert enc.proj.weight.dtype == torch.uint8
    assert enc.proj.rot_group == 256
    assert len(list(cache_dir.glob("*.safetensors"))) == 1

    enc.to("mps")
    out = enc(x_cpu.to("mps")).cpu()
    cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim = 0).item()
    assert torch.isfinite(out).all()
    assert cos >= 0.992


def test_discrete_mps_int4_download_planner_uses_hosted_int8_source(monkeypatch):
    from core.inference import diffusion as dmod
    from core.inference.diffusion_families import detect_family
    from core.inference.diffusion_precision import AutoTeQuant

    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    mps_target = types.SimpleNamespace(backend = "mps", device = "mps", dtype = torch.float32)
    monkeypatch.setattr(dmod, "resolve_diffusion_device_target", lambda **kw: mps_target)

    called = {}

    def fake_hub_files(
        sources,
        api,
        logger = None,
    ):
        called["sources"] = sources
        return {c: [(s.filename, 9_300_000_000)] for c, s in sources.items()}

    import core.inference.diffusion_te_prequant as tpq

    monkeypatch.setattr(tpq, "te_prequant_hub_files", fake_hub_files)

    fam = detect_family("unsloth/Qwen-Image-2.1-Turbo-GGUF", override = "qwen-image-2.1")
    assert fam is not None
    planned = dmod.DiffusionBackend()._te_prequant_plan_files(
        fam,
        AutoTeQuant("int4"),
        hf_token = None,
        gpu_ordinal = None,
        local_files_only = False,
        base_repo = "Qwen/Qwen-Image-2.1-Turbo",
    )
    assert "text_encoder" in planned
    repo_id, files = planned["text_encoder"]
    assert repo_id == "unsloth/Qwen-Image-2.1-FP8"
    assert files[0][0] == "Qwen-Image-2.1-text_encoder-INT8-ConvRot.safetensors"


@pytest.mark.parametrize("mode", ["int4", "int8"])
def test_discrete_mps_keeps_dense_encoder_without_shader_compiler(monkeypatch, mode):
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    monkeypatch.setattr(diffusion_device, "has_mps_shader_compiler", lambda _: False)
    monkeypatch.setattr(diffusion_device, "has_mps_amd_gemm", lambda _: False)
    target = types.SimpleNamespace(device = "mps", backend = "mps", dtype = torch.float32)
    assert diffusion_precision.resolve_te_quant_request(None, "fp8", target = target) == (None, False)
    assert not diffusion_precision.te_quant_supported(target, mode)
    encoder = torch.nn.Sequential(torch.nn.Linear(64, 64, dtype = torch.bfloat16))
    outcome = diffusion_precision.quantize_text_encoders(
        types.SimpleNamespace(text_encoder = encoder), target, mode = mode, family = "z-image"
    )
    assert outcome.mode is None
    assert "unavailable" in outcome.reason
    assert type(encoder[0]) is torch.nn.Linear
    assert encoder[0].weight.dtype is torch.float32
