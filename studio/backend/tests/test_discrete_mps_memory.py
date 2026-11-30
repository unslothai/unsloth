# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Memory and torch fallback tests for discrete AMD MPS."""

import types

import pytest
import torch

from core.inference import (
    diffusion_attention,
    diffusion_device,
    diffusion_memory,
    diffusion_mps_chunking,
    diffusion_precision,
    diffusion_qwenimage21_math,
    diffusion_vae_tiling,
)

_HAS_MPS = torch.backends.mps.is_available()


def test_mps_is_discrete_env_overrides(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    assert diffusion_device.mps_is_discrete() is True
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "0")
    assert diffusion_device.mps_is_discrete() is False


def test_mps_discrete_dtype_defaults_to_fp32(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MPS_DTYPE", raising = False)
    assert diffusion_device.mps_discrete_dtype(torch) == torch.float32
    monkeypatch.setenv("UNSLOTH_MPS_DTYPE", "fp16")
    assert diffusion_device.mps_discrete_dtype(torch) == torch.float16
    monkeypatch.setenv("UNSLOTH_MPS_DTYPE", "bf16")
    assert diffusion_device.mps_discrete_dtype(torch) == torch.bfloat16


@pytest.mark.parametrize("gemm_enabled", [True, False])
def test_discrete_mps_dense_encoder_precision(monkeypatch, gemm_enabled):
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    monkeypatch.setattr(diffusion_device, "has_mps_amd_gemm", lambda _torch: gemm_enabled)
    monkeypatch.delenv("PYTORCH_MPS_AMD_GEMM", raising = False)
    encoder = torch.nn.Sequential(
        torch.nn.Embedding(250_000, 64, dtype = torch.bfloat16),
        torch.nn.Linear(64, 32, dtype = torch.bfloat16),
    )
    target = types.SimpleNamespace(device = "mps", backend = "mps", dtype = torch.float32)
    outcome = diffusion_precision.quantize_text_encoders(
        types.SimpleNamespace(text_encoder = encoder), target, mode = "off", family = "z-image"
    )
    assert outcome.mode is None
    native = getattr(encoder, "_unsloth_mps_native_dense_te", False)
    assert native is gemm_enabled
    assert (
        diffusion_memory._install_discrete_mps_cpu_embedding(
            encoder, compute_dtype = None if native else torch.float32
        )
        == 1
    )
    expected = torch.bfloat16 if gemm_enabled else torch.float32
    assert encoder(torch.tensor([0, 1])).dtype is expected


def test_discrete_mps_plan_streams_both_dit_and_te(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    target = diffusion_device.DiffusionDeviceTarget(
        device = "mps",
        dtype = torch.float32,
        backend = "mps",
        vendor = "amd",
        supports_model_cpu_offload = True,
        supports_default_torch_compile = False,
        supports_pinned_transfer = False,
        supports_float64 = False,
    )
    mem = diffusion_memory.DeviceMemory(
        device = "mps",
        backend = "mps",
        memory_kind = "discrete_vram",
        free_mib = 3500,
        total_mib = 4080,
    )
    plan = diffusion_memory.plan_diffusion_memory(
        target = target,
        device_memory = mem,
        model_dense_mib = 12672,
        companion_dense_mib = 10204,
        text_encoder_dense_mib = 8916,
        runtime_headroom_mib = 6963,
        base_overhead_mib = 2048,
    )
    assert plan.offload_policy == diffusion_memory.OFFLOAD_GROUP
    assert plan.stream_text_encoders is True
    assert plan.stream_transformer is True


def test_discrete_mps_disables_apple_prefill_sdpa(monkeypatch):
    monkeypatch.delenv(diffusion_attention.MPS_PREFILL_ATTENTION_OFF_ENV, raising = False)
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    assert diffusion_attention.mps_prefill_supported() is False
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "0")
    # PyTorch >= 2.13 reports prefill supported on Apple Silicon
    expected = tuple(int(p) for p in torch.__version__.split("+")[0].split(".")[:2]) >= (2, 13)
    assert diffusion_attention.mps_prefill_supported() is expected


def test_discrete_mps_qwen21_score_budget_and_query_rows(monkeypatch):
    monkeypatch.delenv(diffusion_qwenimage21_math.SCORE_BUDGET_ENV, raising = False)
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    budget = diffusion_qwenimage21_math.mps_score_budget()
    assert budget == 64 * 2**20
    q = torch.empty((1, 4096, 32, 128), dtype = torch.float32)
    k = torch.empty((1, 4096, 32, 128), dtype = torch.float32)
    rows = diffusion_qwenimage21_math._query_rows(q, k, budget)
    assert rows == 128  # 64 MiB / (32 * 4096 * 4 bytes = 512 KiB) == 128 rows


def test_discrete_mps_disables_wide_vae_tiles_by_default(monkeypatch):
    monkeypatch.delenv(diffusion_vae_tiling.WIDE_TILES_ENV, raising = False)
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    assert diffusion_vae_tiling.wide_tiles_disabled() is True
    monkeypatch.setenv(diffusion_vae_tiling.WIDE_TILES_ENV, "1")
    assert diffusion_vae_tiling.wide_tiles_disabled() is False
    monkeypatch.delenv(diffusion_vae_tiling.WIDE_TILES_ENV, raising = False)
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "0")
    assert diffusion_vae_tiling.wide_tiles_disabled() is False


@pytest.mark.skipif(not _HAS_MPS, reason = "Requires live MPS GPU")
def test_discrete_mps_vae_phase_offload_fp16(monkeypatch):
    # Explicit fp16 override (mirrors large >=512 MiB VAEs like AutoencoderKLQwenImage21)
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE_VAE_DTYPE", "fp16")

    class ToyVAE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(4, 3, kernel_size = 1)

        def decode(
            self,
            z,
            return_dict = False,
        ):
            assert z.device.type == "mps"
            assert z.dtype == torch.float16
            assert self.conv.weight.device.type == "mps"
            assert self.conv.weight.dtype == torch.float16
            return (self.conv(z),)

    vae = ToyVAE()
    ok = diffusion_memory._install_discrete_mps_vae_phase_offload(vae, torch.device("mps"))
    assert ok is True
    assert vae.conv.weight.device.type == "cpu"
    assert vae.conv.weight.dtype == torch.float16

    z = torch.randn((1, 4, 8, 8), device = "mps", dtype = torch.float32)
    (out,) = vae.decode(z, return_dict = False)
    assert out.dtype == torch.float32
    assert out.device.type == "mps"
    # Back on CPU shadow immediately after decode
    assert vae.conv.weight.device.type == "cpu"
    assert vae.conv.weight.dtype == torch.float16

    # Small VAEs (< 512 MiB fp32, e.g. Z-Image/FLUX AutoencoderKL) stay fp32 by default to avoid fp16 NaN
    # and cap 1024px/128-latent fp32 tiles to 256px/32-latent so 2K decodes stay within 1 MPS heap.
    monkeypatch.delenv("UNSLOTH_MPS_DISCRETE_VAE_DTYPE", raising = False)
    small_vae = ToyVAE()
    small_vae.tile_sample_min_size = 1024
    small_vae.tile_latent_min_size = 128
    ok2 = diffusion_memory._install_discrete_mps_vae_phase_offload(small_vae, torch.device("mps"))
    assert ok2 is True
    assert small_vae.conv.weight.dtype == torch.float32
    assert small_vae.tile_sample_min_size == 256
    assert small_vae.tile_latent_min_size == 32


def test_discrete_mps_skips_vae_channels_last(monkeypatch):
    from core.inference import diffusion_speed

    class ToyConv2dVae(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(16, 32, kernel_size = 3, padding = 1)

    mps_target = types.SimpleNamespace(backend = "mps", device = "mps", dtype = torch.float32)
    cuda_target = types.SimpleNamespace(backend = "cuda", device = "cuda", dtype = torch.bfloat16)

    # Discrete AMD MPS must NOT relayout Conv2d VAE weights to channels_last (NHWC)
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    vae_amd = ToyConv2dVae()
    pipe_amd = types.SimpleNamespace(vae = vae_amd)
    assert diffusion_speed._vae_channels_last(pipe_amd, None, target = mps_target) is False
    assert vae_amd.conv.weight.is_contiguous(memory_format = torch.contiguous_format)

    # CUDA stays unchanged even when UNSLOTH_MPS_DISCRETE=1
    vae_cuda = ToyConv2dVae()
    assert (
        diffusion_speed._vae_channels_last(
            types.SimpleNamespace(vae = vae_cuda), None, target = cuda_target
        )
        is True
    )
    assert vae_cuda.conv.weight.is_contiguous(memory_format = torch.channels_last)

    # Apple Silicon (UNSLOTH_MPS_DISCRETE=0) stays unchanged
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "0")
    vae_apple = ToyConv2dVae()
    assert (
        diffusion_speed._vae_channels_last(
            types.SimpleNamespace(vae = vae_apple), None, target = mps_target
        )
        is True
    )
    assert vae_apple.conv.weight.is_contiguous(memory_format = torch.channels_last)


def test_discrete_mps_sdpa_guard_caps_score_elements(monkeypatch):
    from core import _mps_sdpa_guard as G

    # Z-Image at 768x1152: 30 heads, ~3700 tokens -> 410M scores (> 2^28)
    q = torch.empty(1, 30, 3700, 128)
    k = torch.empty(1, 30, 3700, 128)
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    rows_amd = G.chunk_rows(q, k)
    assert rows_amd is not None
    # 64 MiB fp32 budget (2^24 elements) -> <= 151 query rows per chunk (was 2418!)
    assert rows_amd == G.DISCRETE_MPS_SCORE_ELEMENTS // (30 * 3700)
    assert 1 <= rows_amd <= 200

    # Apple Silicon (UNSLOTH_MPS_DISCRETE=0) keeps the original 2^28 cap
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "0")
    rows_apple = G.chunk_rows(q, k)
    assert rows_apple == G.MPS_SCORE_ELEMENTS // (30 * 3700)


def test_discrete_mps_chunked_mlp_wraps_zimage_and_flux(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    seen_chunks = []

    class ToyFFN(torch.nn.Module):
        def forward(self, x):
            seen_chunks.append(int(x.shape[1]))
            return x * 2.0

    class ToyBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.feed_forward = ToyFFN()
            self.ff = ToyFFN()

    class ToyDiT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([ToyBlock(), ToyBlock()])

    dit = ToyDiT()
    wrapped = diffusion_mps_chunking.install_discrete_mps_chunked_mlp(dit, chunk_tokens = 16)
    assert wrapped == 4  # 2 layers x (feed_forward + ff)
    # Idempotent on second call
    assert diffusion_mps_chunking.install_discrete_mps_chunked_mlp(dit, chunk_tokens = 16) == 0

    if _HAS_MPS:
        x = torch.randn((1, 50, 8), device = "mps", dtype = torch.float32)
        out = dit.layers[0].feed_forward(x)
        assert seen_chunks == [16, 16, 16, 2]
        assert torch.allclose(out, x * 2.0)


def test_reclaim_discrete_mps_offloaded_drops_stranded_groups(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    dropped = {"group": 0, "vae": 0}

    class FakeGroup:
        _unsloth_mps_zero_copy = True

        def _offload_to_memory(self):
            dropped["group"] += 1

    class FakeVAE(torch.nn.Module):
        def _unsloth_mps_phase_drop(self):
            dropped["vae"] += 1

    class FakeTokenizer:
        """Non-nn.Module component (like Qwen2Tokenizer) that raises AttributeError on .modules."""

        def __getattr__(self, key):
            raise AttributeError(f"FakeTokenizer has no attribute {key}")

    dit = torch.nn.Linear(4, 4)
    vae = FakeVAE()
    tokenizer = FakeTokenizer()
    scheduler = object()
    pipe = types.SimpleNamespace(
        components = {
            "transformer": dit,
            "vae": vae,
            "tokenizer": tokenizer,
            "scheduler": scheduler,
        },
        transformer = dit,
        vae = vae,
    )
    aux_pipe = types.SimpleNamespace(components = {"tokenizer": tokenizer}, transformer = dit, vae = vae)

    orig_offload_groups = diffusion_memory._offload_groups

    def _checked_offload_groups(m):
        # Must never be called on non-nn.Module objects like Qwen2Tokenizer
        assert callable(getattr(m, "modules", None))
        return [FakeGroup()] if m is dit else orig_offload_groups(m)

    monkeypatch.setattr(diffusion_memory, "_offload_groups", _checked_offload_groups)
    reclaimed = diffusion_memory.reclaim_discrete_mps_offloaded(pipe, aux_pipe)
    assert reclaimed == 2
    assert dropped == {"group": 1, "vae": 1}

    # Apple Silicon (UNSLOTH_MPS_DISCRETE=0) is a no-op
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "0")
    assert diffusion_memory.reclaim_discrete_mps_offloaded(pipe) == 0


def test_clear_gpu_cache_drains_mps_on_intel_mac(monkeypatch):
    from utils.hardware import hardware as hw

    called = {"mps": 0}
    monkeypatch.setattr(hw, "get_device", lambda: hw.DeviceType.CPU)
    monkeypatch.setattr(hw, "is_apple_silicon", lambda: False)
    monkeypatch.setattr(
        hw, "_clear_mps_cache", lambda: called.__setitem__("mps", called["mps"] + 1)
    )
    hw.clear_gpu_cache()
    assert called["mps"] == 1


def test_align_vae_dtype_skips_phase_offloaded_discrete_mps_vae():
    from core.inference.diffusion import DiffusionBackend

    class TinyVAE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 3, 1)
            self._unsloth_mps_phase_offload = True

        def encode(self, x):
            return x

    vae = TinyVAE().to(dtype = torch.float16)
    dit = torch.nn.Linear(4, 4, dtype = torch.float32)
    pipe = types.SimpleNamespace(vae = vae, transformer = dit)
    orig_encode = vae.encode

    DiffusionBackend._align_vae_dtype(pipe, "transformer")
    DiffusionBackend._make_vae_encode_dtype_safe(pipe)

    assert next(vae.parameters()).dtype == torch.float16
    assert vae.encode == orig_encode
    assert not getattr(vae, "_unsloth_dtype_safe_encode", False)


def test_chunked_zimage_attention_parity_and_idempotent(monkeypatch):
    from diffusers.models.attention_processor import Attention
    from diffusers.models.transformers.transformer_z_image import ZSingleStreamAttnProcessor

    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    monkeypatch.delenv("UNSLOTH_METAL_RDNA_GEMM", raising = False)

    dim, heads, head_dim = 128, 4, 32

    class TinyZImageDiT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attention = Attention(
                query_dim = dim,
                cross_attention_dim = None,
                dim_head = head_dim,
                heads = heads,
                qk_norm = "rms_norm",
                eps = 1e-5,
                bias = False,
                out_bias = False,
                processor = ZSingleStreamAttnProcessor(),
            )

    dit = TinyZImageDiT().eval()
    if _HAS_MPS:
        dit = dit.to("mps")
        x = torch.randn(1, 70, dim, device = "mps", dtype = torch.float32) * 0.2
        ang = torch.randn(1, 70, head_dim // 2, device = "mps")
        freqs = torch.polar(torch.ones_like(ang), ang)
        mask = torch.ones(1, 70, device = "mps", dtype = torch.bool)
        mask[0, -6:] = False
        with torch.inference_mode():
            ref = dit.attention(x, attention_mask = mask, freqs_cis = freqs)

    wrapped = diffusion_mps_chunking.install_discrete_mps_chunked_attention(dit, chunk_tokens = 16)
    assert wrapped == 1
    assert diffusion_mps_chunking.install_discrete_mps_chunked_attention(dit, chunk_tokens = 16) == 0

    if _HAS_MPS:
        with torch.inference_mode():
            got = dit.attention(x, attention_mask = mask, freqs_cis = freqs)
        cos = torch.nn.functional.cosine_similarity(ref.flatten(), got.flatten(), dim = 0).item()
        max_diff = (ref - got).abs().max().item()
        assert cos > 0.999999, f"cos={cos}"
        assert max_diff < 1e-5, f"max_diff={max_diff}"


def test_chunked_qwen_double_attention_parity(monkeypatch):
    from diffusers.models.attention_processor import Attention
    from diffusers.models.transformers.transformer_qwenimage import QwenDoubleStreamAttnProcessor2_0

    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    monkeypatch.delenv("UNSLOTH_METAL_RDNA_GEMM", raising = False)

    dim, heads, head_dim = 128, 4, 32

    class TinyQwenDiT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = Attention(
                query_dim = dim,
                cross_attention_dim = None,
                added_kv_proj_dim = dim,
                dim_head = head_dim,
                heads = heads,
                out_dim = dim,
                context_pre_only = False,
                bias = True,
                processor = QwenDoubleStreamAttnProcessor2_0(),
                qk_norm = "rms_norm",
                eps = 1e-6,
            )

    dit = TinyQwenDiT().eval()
    if _HAS_MPS:
        dit = dit.to("mps")
        img = torch.randn(1, 68, dim, device = "mps", dtype = torch.float32) * 0.2
        txt = torch.randn(1, 12, dim, device = "mps", dtype = torch.float32) * 0.2
        txt_mask = torch.ones(1, 12, device = "mps", dtype = torch.bool)
        txt_mask[0, -2:] = False
        ang_i = torch.randn(68, head_dim // 2, device = "mps")
        ang_t = torch.randn(12, head_dim // 2, device = "mps")
        rot = (
            torch.polar(torch.ones_like(ang_i), ang_i),
            torch.polar(torch.ones_like(ang_t), ang_t),
        )
        with torch.inference_mode():
            ref_img, ref_txt = dit.attn(
                img,
                encoder_hidden_states = txt,
                encoder_hidden_states_mask = txt_mask,
                image_rotary_emb = rot,
            )

    wrapped = diffusion_mps_chunking.install_discrete_mps_chunked_attention(dit, chunk_tokens = 16)
    assert wrapped == 1

    if _HAS_MPS:
        with torch.inference_mode():
            got_img, got_txt = dit.attn(
                img,
                encoder_hidden_states = txt,
                encoder_hidden_states_mask = txt_mask,
                image_rotary_emb = rot,
            )
        assert torch.allclose(ref_img, got_img, atol = 1e-5, rtol = 1e-5)
        assert torch.allclose(ref_txt, got_txt, atol = 1e-5, rtol = 1e-5)


def test_mps_sdpa_guard_preallocated_discrete_parity(monkeypatch):
    from core import _mps_sdpa_guard as guard

    if not _HAS_MPS:
        pytest.skip("MPS not available")
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    with torch.inference_mode():
        q = torch.randn(1, 4, 65, 32, device = "mps", dtype = torch.float32)
        k = torch.randn(1, 4, 65, 32, device = "mps", dtype = torch.float32)
        v = torch.randn(1, 4, 65, 32, device = "mps", dtype = torch.float32)
        raw_sdpa = getattr(
            torch.nn.functional.scaled_dot_product_attention,
            "__wrapped__",
            torch.nn.functional.scaled_dot_product_attention,
        )
        ref = raw_sdpa(q, k, v)
        got = guard._split(raw_sdpa, q, k, v, 16, {})
        assert torch.allclose(ref, got, atol = 1e-5, rtol = 1e-5)

        ref_c = raw_sdpa(q, k, v, is_causal = True)
        got_c = guard._split(raw_sdpa, q, k, v, 16, {"is_causal": True})
        assert torch.allclose(ref_c, got_c, atol = 1e-5, rtol = 1e-5)


def test_zimage_cfg_split_enabled_under_group_offload_on_discrete_mps(monkeypatch):
    from core.inference import diffusion_zimage_cfg_split as zsplit

    class FakeZImage(torch.nn.Module):
        pass

    mod = FakeZImage().eval()
    mod.__dict__[zsplit._POLICY_ATTR] = zsplit._GROUP_POLICY
    mod.__dict__[zsplit._STREAM_STATE_ATTR] = {"streamed": 37}
    mod.__dict__[zsplit._COMPILED_ONLY_ATTR] = True

    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    assert zsplit._declined_now(mod) is None
    assert zsplit._eager_now(None, mod, mod.__dict__) is False

    # Non-discrete MPS / Apple Silicon keeps original decline behavior
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "0")
    assert zsplit._declined_now(mod) == "denoiser blocks stream (group offload)"


def test_vae_attn_chunked_uses_64mb_on_discrete_mps(monkeypatch):
    from core.inference import diffusion_vae_attn_chunked as vac

    seen = {}
    monkeypatch.setattr(
        vac, "patch_attention_modules", lambda vae, mb: seen.setdefault("mb", mb) or 1
    )
    target = types.SimpleNamespace(backend = "mps")
    vae = torch.nn.Module()

    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    vac.install(vae, target)
    assert seen["mb"] == 64

    seen.clear()
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "0")
    vac.install(vae, target)
    assert seen["mb"] == vac.MPS_SCORE_BUDGET_MB


def test_chunked_flux3_attention_and_norm_parity(monkeypatch):
    from diffusers.models.transformers.transformer_flux3 import (
        Flux3PosEmbed,
        Flux3SingleTransformerBlock,
    )

    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    monkeypatch.delenv("UNSLOTH_METAL_RDNA_GEMM", raising = False)

    dim, heads, head_dim = 128, 4, 32

    class TinyFlux3DiT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.block = Flux3SingleTransformerBlock(
                dim = dim, num_attention_heads = heads, attention_head_dim = head_dim, mlp_ratio = 2.0
            )

    dit = TinyFlux3DiT().eval()
    pos_embed = Flux3PosEmbed(theta = 10000, axes_dim = [8, 8, 8, 8])

    if _HAS_MPS:
        dit = dit.to("mps")
        x = torch.randn(1, 70, dim, device = "mps", dtype = torch.float32) * 0.2
        ids = torch.arange(70, device = "mps").unsqueeze(-1).expand(70, 4).float()
        rot = pos_embed(ids)
        with torch.inference_mode():
            ref = dit.block.attn(x, image_rotary_emb = rot)

    wrapped_mlp = diffusion_mps_chunking.install_discrete_mps_chunked_mlp(dit, chunk_tokens = 16)
    wrapped_attn = diffusion_mps_chunking.install_discrete_mps_chunked_attention(
        dit, chunk_tokens = 16
    )
    assert wrapped_mlp == 1
    assert getattr(dit.block.norm, "_unsloth_mps_chunked_mlp", False) is True
    assert wrapped_attn == 1
    assert diffusion_mps_chunking.install_discrete_mps_chunked_attention(dit, chunk_tokens = 16) == 0

    if _HAS_MPS:
        with torch.inference_mode():
            got = dit.block.attn(x, image_rotary_emb = rot)
        cos = torch.nn.functional.cosine_similarity(ref.flatten(), got.flatten(), dim = 0).item()
        max_diff = (ref - got).abs().max().item()
        assert cos > 0.999999, f"cos={cos}"
        assert max_diff < 1e-5, f"max_diff={max_diff}"


def test_flux3_const_mod_dedup_parity(monkeypatch):
    from diffusers.models.transformers.transformer_flux3 import Flux3AdaLayerNorm, Flux3Modulation

    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    monkeypatch.delenv("UNSLOTH_METAL_RDNA_GEMM", raising = False)

    dim = 64

    class TinyFlux3ModHost(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mod = Flux3Modulation(dim = dim, bias = False)
            self.norm_out = Flux3AdaLayerNorm(dim = dim)

    host = TinyFlux3ModHost().eval()
    if _HAS_MPS:
        host = host.to("mps")
        t1 = torch.randn(1, 1, dim, device = "mps", dtype = torch.float32)
        t_exp = t1.expand(1, 64, dim)
        t_mat = torch.nn.functional.silu(t_exp)
        t_var = torch.randn(1, 64, dim, device = "mps", dtype = torch.float32)
        hs = torch.randn(1, 64, dim, device = "mps", dtype = torch.float32)
        with torch.inference_mode():
            ref_exp = host.mod(t_exp)
            ref_mat = host.mod(t_mat)
            ref_var = host.mod(t_var)
            ref_ada = host.norm_out(hs, t_exp)

    wrapped = diffusion_mps_chunking.install_discrete_mps_flux3_const_mod(host)
    assert wrapped == 2
    assert diffusion_mps_chunking.install_discrete_mps_flux3_const_mod(host) == 0

    if _HAS_MPS:
        with torch.inference_mode():
            got_exp = host.mod(t_exp)
            got_mat = host.mod(t_mat)
            got_var = host.mod(t_var)
            got_ada = host.norm_out(hs, t_exp)
        assert got_exp.stride(1) == 0
        assert got_mat.stride(1) == 0
        assert torch.allclose(ref_exp, got_exp, atol = 1e-5, rtol = 1e-5)
        assert torch.allclose(ref_mat, got_mat, atol = 1e-5, rtol = 1e-5)
        assert torch.allclose(ref_var, got_var, atol = 1e-5, rtol = 1e-5)
        assert torch.allclose(ref_ada, got_ada, atol = 1e-5, rtol = 1e-5)


@pytest.mark.parametrize("missing", ["matmul", "compile_shader", None])
def test_discrete_mps_optional_features_reported_once(monkeypatch, missing):
    fake_torch = types.SimpleNamespace(
        backends = types.SimpleNamespace(
            mps = types.SimpleNamespace(matmul = types.SimpleNamespace(allow_fp16_accumulation = False))
        ),
        mps = types.SimpleNamespace(compile_shader = lambda _: None),
    )
    if missing == "matmul":
        del fake_torch.backends.mps.matmul
    elif missing == "compile_shader":
        del fake_torch.mps.compile_shader
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    monkeypatch.setattr(diffusion_device, "_mps_capability_logged", False)
    messages = []
    logger = types.SimpleNamespace(info = messages.append)

    assert diffusion_device.has_mps_amd_gemm(fake_torch) is (missing != "matmul")
    assert diffusion_device.has_mps_fp16_accumulation(fake_torch) is (missing != "matmul")
    assert diffusion_device.has_mps_shader_compiler(fake_torch) is (missing != "compile_shader")
    diffusion_device.log_discrete_mps_capabilities(fake_torch, logger)
    diffusion_device.log_discrete_mps_capabilities(fake_torch, logger)
    assert len(messages) == (1 if missing else 0)
    if messages:
        assert "https://github.com/paperniuk/torch-mps-amd" in messages[0]


@pytest.mark.parametrize(
    ("platform", "arch", "rosetta", "device", "hip", "expected"),
    [
        ("darwin", "x86_64", False, "mps", None, ("mps", "amd", True)),
        ("darwin", "arm64", False, "mps", None, ("mps", "apple", False)),
        ("darwin", "x86_64", True, "mps", None, ("mps", "apple", False)),
        ("linux", "x86_64", False, "cuda", None, ("cuda", "nvidia", True)),
        ("linux", "x86_64", False, "cuda", "7.2", ("rocm", "amd", True)),
        ("linux", "x86_64", False, "cpu", None, ("cpu", None, False)),
    ],
)
def test_diffusion_backend_policy(monkeypatch, platform, arch, rosetta, device, hip, expected):
    from core.inference import rocm_bf16
    from utils.hardware import hardware

    monkeypatch.delenv("UNSLOTH_MPS_DISCRETE", raising = False)
    monkeypatch.setattr(diffusion_device.sys, "platform", platform)
    monkeypatch.setattr(diffusion_device.platform, "machine", lambda: arch)
    monkeypatch.setattr(hardware, "_running_under_rosetta", lambda: rosetta)
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda _: hip is not None)
    monkeypatch.setattr(diffusion_device, "_mps_capability_logged", False)
    monkeypatch.setattr(diffusion_device, "has_mps_shader_compiler", lambda _: False)
    target = diffusion_device.diffusion_device_target_from_torch_device(device, torch.bfloat16)

    assert (target.backend, target.vendor, target.supports_model_cpu_offload) == expected
    assert target.dtype is torch.bfloat16
    messages = []
    if device == "mps":
        diffusion_device.log_discrete_mps_capabilities(
            types.SimpleNamespace(), types.SimpleNamespace(info = messages.append)
        )
    assert len(messages) == int(expected[0:2] == ("mps", "amd"))
    mode, auto = diffusion_precision.resolve_te_quant_request(None, "fp8", target = target)
    assert (mode, auto) == ((None, False) if messages else ("fp8", True))


def test_discrete_mps_explicit_high_watermark_bounds_default_low(monkeypatch):
    monkeypatch.setenv("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.5")
    monkeypatch.delenv("PYTORCH_MPS_LOW_WATERMARK_RATIO", raising = False)
    diffusion_device.set_discrete_mps_watermarks()
    from os import environ

    assert environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] == "0.5"
    assert float(environ["PYTORCH_MPS_LOW_WATERMARK_RATIO"]) <= 0.5
