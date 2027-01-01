# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import pytest

from core.inference import video_families as vf

_FULLATTN = "FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers"


@pytest.mark.parametrize(
    "identifier",
    [
        _FULLATTN,
        "/models/FastWan2.2_TI2V_5B_FullAttn",
        "fastwan2.2-ti2v-5b-fullattn-diffusers",
    ],
)
def test_fullattn_student_loads_as_wan22_5b(identifier):
    assert vf.unsupported_video_checkpoint_reason(identifier) is None
    fam = vf.detect_video_family(identifier)
    assert fam is not None and fam.name == "wan2.2-ti2v-5b"
    assert vf.default_video_generation_params(
        identifier, fallback = (fam.default_steps, fam.default_guidance), family = fam.name
    ) == (3, 1.0)


@pytest.mark.parametrize(
    "identifier, family",
    [
        ("FastVideo/FastWan2.1-T2V-1.3B-Diffusers", "wan2.1-t2v-1.3b"),
        ("/models/FastWan2.1-T2V-1.3B-Diffusers/", "wan2.1-t2v-1.3b"),
    ],
)
def test_dense_13b_student_loads_as_wan21_13b(identifier, family):
    from core.inference import video_dmd

    assert vf.unsupported_video_checkpoint_reason(identifier) is None
    fam = vf.detect_video_family(identifier)
    assert fam is not None and fam.name == family
    assert video_dmd.dmd_timesteps(identifier) == (1000, 757, 522)
    assert vf.default_video_generation_params(
        identifier, fallback = (fam.default_steps, fam.default_guidance), family = fam.name
    ) == (3, 1.0)


@pytest.mark.parametrize(
    "identifier",
    [
        "FastVideo/FastWan2.1-T2V-14B-Diffusers",
        "FastWan2.1-T2V-1.3B-Q8_0.gguf",
        "FastWan2.1-T2V-1.3B_bf16.safetensors",
        "FastWan2.2-TI2V-5B-VSA-Q8_0.gguf",
        "someone/FastWan2.2-TI2V-5B-MLX",
        "FastWan2.2-TI2V-5B-FullAttn.safetensors",
        "karlsencoin/Wan2.2-TI2V-5B-Turbo-FastWan-Q8_0-GGUF",
        "FastVideo/FastWan2.2-TI2V-5B-Diffusers",
        "FastVideo/FastWan-QAD-1.3B",
        "FastVideo/FastWan2.2-TI2V-5B-FullAttention-VSA",
    ],
)
def test_sparse_attention_fastwan_stays_refused(identifier):
    message = vf.unsupported_video_checkpoint_reason(identifier)
    assert message is not None and "FastVideo FastWan checkpoint" in message
    assert vf.detect_video_family(identifier) is None


GREEN_SKY = ("Green-Sky/FastWan2.2-TI2V-5B-FullAttn-GGUF", "FastWan2.2-TI2V-5B-q6_k.gguf")
PATIPIX = ("PatiPix/FastWan2.2-TI2V-5B-GGUF", "FastWan2.2-TI2V-5B-Q6_K.gguf")


@pytest.mark.parametrize(("repo", "filename"), [GREEN_SKY, PATIPIX])
def test_the_gguf_files_of_the_5b_student_load_with_its_recipe(repo, filename):
    from core.inference import video_dmd
    from core.inference.video import VideoBackend

    fam = VideoBackend().validate_load_request(repo, gguf_filename = filename, model_kind = "gguf")
    assert fam.name == "wan2.2-ti2v-5b"
    for name in (repo, filename):
        assert video_dmd.dmd_timesteps(name) == (1000, 757, 522)
        assert vf.default_video_generation_params(name, family = fam.name) == (3, 1.0)


@pytest.mark.parametrize("kind", ["F32", "F16", "BF16"])
def test_the_student_is_known_by_its_weights_under_any_file_name(tmp_path, monkeypatch, kind):
    import hashlib

    gguf = pytest.importorskip("gguf")
    np = pytest.importorskip("numpy")
    from types import SimpleNamespace

    from core.inference import video_dmd
    from core.inference.video import _generation_defaults

    bias = np.linspace(-0.5, 0.5, 192, dtype = np.float32)
    bits = (bias.view(np.uint32) >> 16).astype(np.uint16)
    bias = (bits.astype(np.uint32) << 16).view(np.float32)
    monkeypatch.setattr(
        video_dmd, "_FASTWAN22_5B_HEAD_BIAS", hashlib.sha256(bits.tobytes()).hexdigest()[:16]
    )

    def write(name, values):
        path = tmp_path / name
        dtype = gguf.GGMLQuantizationType[kind]
        writer = gguf.GGUFWriter(str(path), "wan")
        writer.add_tensor("head.head.bias", gguf.quants.quantize(values, dtype), raw_dtype = dtype)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        return path

    student = video_dmd.gguf_student_identifier(write("clips.gguf", bias))
    assert video_dmd.dmd_timesteps(student, "clips.gguf") == (1000, 757, 522)
    assert video_dmd.gguf_student_identifier(write("other.gguf", bias * 1.03)) is None
    assert video_dmd.gguf_student_identifier(tmp_path / "missing.gguf") is None
    fam = vf.detect_video_family("Wan-AI/Wan2.2-TI2V-5B-Diffusers")
    names = dict(gguf_filename = "clips.gguf", display_repo_id = None, repo_id = "/clips", base_repo = None)
    for variant, want in ((student, (3, 1.0)), (None, (20, 5.0))):
        state = SimpleNamespace(family = fam, pipe = None, variant_id = variant, **names)
        assert _generation_defaults(state) == want


def test_base_wan_defaults_unchanged():
    fam = vf.detect_video_family("Wan-AI/Wan2.2-TI2V-5B-Diffusers")
    assert vf.default_video_generation_params(
        "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        fallback = (fam.default_steps, fam.default_guidance),
        family = fam.name,
    ) == (20, 5.0)
    assert vf.default_video_generation_params(
        "/home/fastwan/models/Wan2.2-TI2V-5B-Diffusers",
        fallback = (fam.default_steps, fam.default_guidance),
        family = fam.name,
    ) == (20, 5.0)


def test_student_never_takes_the_base_hosted_denoiser():
    from core.inference.diffusion_families import family_prequant_repo

    fam = vf.detect_video_family(_FULLATTN)
    for scheme in ("int8", "fp8", "nvfp4"):
        assert family_prequant_repo(fam, scheme, base_repo = _FULLATTN) is None
    assert family_prequant_repo(fam, "fp8", base_repo = "Wan-AI/Wan2.2-TI2V-5B-Diffusers")


def test_dmd_recipe_and_sigmas():
    from core.inference import video_dmd

    assert video_dmd.dmd_timesteps("Wan-AI/Wan2.2-TI2V-5B-Diffusers") is None
    assert video_dmd.dmd_timesteps(None, _FULLATTN) == (1000, 757, 522)
    # Training table: s=k/1000, sigma=8s/(1+7s); nearest entries to t/1000 are s=0.28 and 0.12.
    got = video_dmd.dmd_sigmas((1000, 757, 522))
    assert got == pytest.approx([1.0, 28 / 37, 12 / 23], abs = 1e-12)


def _tiny_wan_pipe(expand_timesteps: bool):
    torch = pytest.importorskip("torch")
    diffusers = pytest.importorskip("diffusers")
    from diffusers import (
        AutoencoderKLWan,
        UniPCMultistepScheduler,
        WanPipeline,
        WanTransformer3DModel,
    )

    torch.manual_seed(0)
    transformer = WanTransformer3DModel(
        patch_size = (1, 2, 2),
        num_attention_heads = 2,
        attention_head_dim = 12,
        in_channels = 16,
        out_channels = 16,
        text_dim = 32,
        freq_dim = 256,
        ffn_dim = 32,
        num_layers = 2,
        cross_attn_norm = True,
        qk_norm = "rms_norm_across_heads",
        rope_max_seq_len = 32,
    ).eval()
    vae = AutoencoderKLWan(
        base_dim = 3,
        z_dim = 16,
        dim_mult = [1, 1, 1, 1],
        num_res_blocks = 1,
        temperal_downsample = [False, True, True],
    ).eval()
    scheduler = UniPCMultistepScheduler(
        prediction_type = "flow_prediction", use_flow_sigmas = True, flow_shift = 5.0
    )
    pipe = WanPipeline(
        tokenizer = None,
        text_encoder = None,
        transformer = transformer,
        vae = vae,
        scheduler = scheduler,
        expand_timesteps = expand_timesteps,
    )
    del diffusers
    return pipe


@pytest.mark.parametrize("expand_timesteps", [False, True])
def test_dmd_sampling_through_the_stock_wan_loop_matches_fp64_oracle(expand_timesteps):
    torch = pytest.importorskip("torch")
    from core.inference import video_dmd

    pipe = _tiny_wan_pipe(expand_timesteps)
    original = pipe.scheduler
    prompt_embeds = torch.randn(1, 8, 32, generator = torch.Generator().manual_seed(1))
    latents = torch.randn(1, 16, 2, 8, 8, generator = torch.Generator().manual_seed(2))
    timesteps, seed = (1000, 757, 522), 1234
    video_dmd.engaged_counts(reset = True)
    calls = []
    real_forward = pipe.transformer.forward

    def spy(*args, **kwargs):
        calls.append(kwargs["timestep"].detach().clone())
        return real_forward(*args, **kwargs)

    pipe.transformer.forward = spy
    with torch.no_grad(), video_dmd.dmd_sampling(pipe, timesteps, seed):
        out = pipe(
            prompt_embeds = prompt_embeds,
            negative_prompt_embeds = None,
            guidance_scale = 1.0,
            num_inference_steps = 3,
            height = 64,
            width = 64,
            num_frames = 5,
            latents = latents.clone(),
            output_type = "latent",
        ).frames
    pipe.transformer.forward = real_forward
    assert pipe.scheduler is original
    assert video_dmd.engaged_counts() == {"renders": 1, "steps": 3}
    assert len(calls) == 3
    assert [float(c.flatten()[0]) for c in calls] == [1000.0, 757.0, 522.0]

    # Oracle: fp64 DMD update with hand-derived sigmas and the same CPU noise stream.
    sigmas = [1.0, 28 / 37, 12 / 23]
    gen = torch.Generator().manual_seed(video_dmd.renoise_seed(seed))
    x = latents.clone()
    with torch.no_grad():
        for i, t in enumerate(timesteps):
            ts = torch.full((1,), float(t))
            if expand_timesteps:
                ts = ts.expand(1, (x.shape[2] * x.shape[3] * x.shape[4]) // 4)
            v = real_forward(
                hidden_states = x.to(torch.float32),
                timestep = ts,
                encoder_hidden_states = prompt_embeds,
                return_dict = False,
            )[0]
            x0 = x.double() - sigmas[i] * v.double()
            if i + 1 < len(timesteps):
                eps = torch.randn(tuple(x.shape), generator = gen, dtype = torch.float32).double()
                x = ((1 - sigmas[i + 1]) * x0 + sigmas[i + 1] * eps).float()
            else:
                x = x0.float()
    torch.testing.assert_close(out, x, rtol = 1e-5, atol = 1e-5)


def test_dmd_scheduler_reseeds_per_render():
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    from core.inference import video_dmd

    sched = video_dmd.make_dmd_scheduler((1000, 757, 522), 7)
    sample = torch.zeros(1, 4, 2, 2)
    pred = torch.ones(1, 4, 2, 2)

    def render():
        sched.set_timesteps(3)
        x = sample
        for t in sched.timesteps:
            x = sched.step(pred, t, x, return_dict = False)[0]
        return x

    torch.testing.assert_close(render(), render(), rtol = 0, atol = 0)
    assert sched.sigmas.shape[0] == 4 and float(sched.sigmas[-1]) == 0.0
    sched.set_shift(12.0)  # a request flow shift must not move the trained levels
    assert video_dmd.dmd_sigmas((1000, 757, 522))[1] == pytest.approx(28 / 37)


@pytest.mark.parametrize("seed", [0, 7, 42, 2**31 - 1])
def test_renoise_stream_is_independent_of_the_initial_latent_noise(seed):
    """On CPU/MPS the initial latent uses the request seed; the re-noise draw must not repeat it."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    from core.inference import video_dmd

    shape = (1, 16, 2, 8, 8)
    initial = torch.randn(shape, generator = torch.Generator().manual_seed(seed), dtype = torch.float32)
    sched = video_dmd.make_dmd_scheduler((1000, 757, 522), seed)
    zeros = torch.zeros(shape)
    out = sched.step(zeros, sched.timesteps[0], zeros, return_dict = False)[0]
    noise = out / sched._dmd_sigmas[1]
    assert not torch.allclose(noise, initial)
    assert abs(float(torch.corrcoef(torch.stack([noise.flatten(), initial.flatten()]))[0, 1])) < 0.2
    assert video_dmd.renoise_seed(seed) == video_dmd.renoise_seed(seed) != seed


def test_a_student_opened_from_its_hf_cache_snapshot_gets_the_dmd_recipe():
    from core.inference import video_dmd

    snap = "/hf/hub/models--FastVideo--FastWan2.2-TI2V-5B-FullAttn-Diffusers/snapshots/0123abcd"
    assert video_dmd.dmd_timesteps(snap) == (1000, 757, 522)
    assert vf.default_video_generation_params(
        snap, fallback = (20, 5.0), family = "wan2.2-ti2v-5b"
    ) == (3, 1.0)
    base = "/hf/hub/models--Wan-AI--Wan2.2-TI2V-5B-Diffusers/snapshots/0123abcd"
    assert video_dmd.dmd_timesteps(base) is None


@pytest.mark.parametrize(
    "identifier",
    [
        "DanielMarius/Wan2_2-TI2V-5B-FastWanFullAttn_bf16.safetensors",
        "someone/fastwan-experiments",
        "FastVideo/FastWan2.1-T2V-14B-Diffusers",
    ],
)
def test_only_the_two_students_take_the_3_step_defaults(identifier):
    from core.inference import video_dmd
    assert video_dmd.dmd_timesteps(identifier) is None
    assert vf.default_video_generation_params(
        identifier, fallback = (20, 5.0), family = "wan2.2-ti2v-5b"
    ) != (3, 1.0)


@pytest.mark.parametrize(
    "repo",
    [
        _FULLATTN,
        "someone/FastWan2.2-TI2V-5B-FullAttn-Diffusers",
        "/models/FastWan2.2-TI2V-5B-FullAttn-Diffusers",
        "FastVideo/FastWan2.1-T2V-1.3B-Diffusers",
    ],
)
def test_no_copy_of_a_student_takes_the_base_hosted_denoiser(monkeypatch, repo):
    from core.inference import diffusion_prequant
    from core.inference import video_denoiser_prequant as vdp

    calls = []

    def fake_source(fam, scheme, **kwargs):
        calls.append(kwargs.get("base_repo"))
        return object()

    monkeypatch.setattr(diffusion_prequant, "resolve_prequant_source", fake_source)
    fam = vf.detect_video_family("Wan-AI/Wan2.2-TI2V-5B-Diffusers")
    for scheme in ("int8", "fp8"):
        assert vdp.denoiser_prequant_sources(fam, scheme, repo) is None
    assert calls == []
    assert vdp.denoiser_prequant_sources(fam, "fp8", "Wan-AI/Wan2.2-TI2V-5B-Diffusers") is not None


@pytest.mark.parametrize(
    "repo",
    [
        "FastVideo/FastWan2.1-T2V-1.3B-Diffusers",
        "FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers",
    ],
)
def test_the_dense_students_pass_the_non_gguf_trust_gate(repo):
    # The refusal text sends users to these two Hub repos, so they must be trusted.
    from core.inference import video

    assert video._is_trusted_video_repo(repo)
    assert not video._is_trusted_video_repo("FastVideo/FastWan2.2-TI2V-5B-Diffusers")
    assert not video._is_trusted_video_repo("someone/FastWan2.1-T2V-1.3B-Diffusers")
