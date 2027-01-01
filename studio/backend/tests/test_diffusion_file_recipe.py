# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import types

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")

from core.inference import diffusion_families as families  # noqa: E402

from .test_diffusion_cache_root_change_offline import (  # noqa: E402,F401
    _load_offline,
    _qwen_text_config,
    _snapshot,
    _tiny_krea2,
    _tokenizer,
    _write_model,
    two_roots,
)

TURBO = "krea/Krea-2-Turbo"
RAW = "krea/Krea-2-Raw"
KLEIN = "black-forest-labs/FLUX.2-klein-4B"
KLEIN_BASE = "black-forest-labs/FLUX.2-klein-base-4B"
HIDREAM = "HiDream-ai/HiDream-I1-"
SDXL = "stabilityai/stable-diffusion-xl-base-1.0"


def _tiny_klein():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    return diffusers.Flux2KleinPipeline(
        transformer = diffusers.Flux2Transformer2DModel(
            patch_size = 1,
            in_channels = 16,
            num_layers = 1,
            num_single_layers = 1,
            attention_head_dim = 16,
            num_attention_heads = 2,
            joint_attention_dim = 48,
            timestep_guidance_channels = 32,
            mlp_ratio = 3.0,
            axes_dims_rope = (4, 4, 4, 4),
            guidance_embeds = False,
        ),
        vae = diffusers.AutoencoderKLFlux2(
            in_channels = 3,
            out_channels = 3,
            down_block_types = ("DownEncoderBlock2D",),
            up_block_types = ("UpDecoderBlock2D",),
            block_out_channels = (4,),
            layers_per_block = 1,
            latent_channels = 4,
            norm_num_groups = 1,
            use_quant_conv = False,
            use_post_quant_conv = False,
        ),
        scheduler = diffusers.FlowMatchEulerDiscreteScheduler(use_dynamic_shifting = True),
        text_encoder = Qwen3ForCausalLM(Qwen3Config(**_qwen_text_config(16))).eval(),
        tokenizer = _tokenizer(),
        is_distilled = True,
    )


@pytest.mark.parametrize(
    "filename, companions, distilled",
    [
        ("krea2_raw_fp8_scaled.safetensors", TURBO, False),
        ("Krea-2-Base-Q4_K_M.gguf", TURBO, False),
        ("krea2_turbo_fp8_scaled.safetensors", TURBO, True),
        ("krea2_turbo_fp8_scaled.safetensors", RAW, True),
        ("krea2_raw_fp8_scaled.safetensors", RAW, False),
        ("krea2_my_style.safetensors", RAW, False),
        ("model.safetensors", TURBO, True),
        ("model.safetensors", RAW, False),
        ("model.gguf", TURBO, True),
        ("model.safetensors", KLEIN, True),
        ("model.safetensors", KLEIN_BASE, False),
        ("flux-2-klein-base-4b.safetensors", KLEIN, False),
        ("flux-2-klein-4b.safetensors", KLEIN, True),
    ],
)
def test_a_loaded_file_has_its_own_models_flag(
    two_roots, tmp_path, monkeypatch, filename, companions, distilled
):
    from core.inference import diffusion as d
    from core.inference import diffusion_compat

    klein = "klein" in filename
    monkeypatch.setattr(diffusion_compat, "flux2_inner_dim_for_pick", lambda *a, **k: None)
    source = _tiny_klein() if klein else _tiny_krea2()
    source.register_to_config(is_distilled = companions in (TURBO, KLEIN))
    source.save_pretrained(
        _snapshot(two_roots[1], d.prefer_ungated_mirror(companions, None), "a" * 40)
    )
    repo = _snapshot(two_roots[1], "someone/files", "b" * 40)
    _write_model(source.transformer, repo / filename)
    monkeypatch.setattr(d, "_hf_base_model", lambda *a, **k: companions)
    progress, pipe = _load_offline(
        "someone/files",
        d.resolve_model_kind(filename),
        gguf_filename = filename,
        family_override = "flux.2-klein" if klein else "krea-2",
        text_encoder_quant = "off",
        speed_mode = "off",
    )
    assert progress["phase"] == "ready", progress.get("error")
    assert bool(pipe.config.get("is_distilled")) is distilled


@pytest.mark.parametrize("folder", ["krea2_raw", "krea2_turbo", "model"])
@pytest.mark.parametrize("distilled", [True, False])
def test_a_model_folder_keeps_what_it_says_itself(
    two_roots, tmp_path, monkeypatch, folder, distilled
):
    from core.inference import diffusion as d
    from core.inference import diffusion_file_recipe

    asked = []
    real = diffusion_file_recipe.apply_file_recipe
    monkeypatch.setattr(d, "apply_file_recipe", lambda *a, **k: asked.append(a) or real(*a, **k))
    source = _tiny_krea2()
    source.register_to_config(is_distilled = distilled)
    source.save_pretrained(tmp_path / folder)
    progress, pipe = _load_offline(
        str(tmp_path / folder),
        family_override = "krea-2",
        text_encoder_quant = "off",
        speed_mode = "off",
    )
    assert progress["phase"] == "ready", progress.get("error")
    assert bool(pipe.config.is_distilled) is distilled
    for key, value in source.scheduler.config.items():
        assert key.startswith("_") or pipe.scheduler.config[key] == value, key
    assert not asked


@pytest.mark.parametrize(
    "source, folder, distilled, steps, guidance",
    [
        (_tiny_klein, "FLUX.2-klein-4B-Base", False, 20, 5.0),
        (_tiny_klein, "my-mix", True, 4, 1.0),
        (_tiny_krea2, "my-mix", False, 52, 3.5),
        (_tiny_krea2, "my-mix", True, 8, 0.0),
    ],
)
def test_a_loaded_folder_reports_the_recipe_of_its_model(
    two_roots, tmp_path, source, folder, distilled, steps, guidance
):
    from core.inference import diffusion as d

    source = source()
    source.register_to_config(is_distilled = distilled)
    source.save_pretrained(tmp_path / folder)
    loader = d.DiffusionBackend()
    try:
        loader.load_pipeline(str(tmp_path / folder), local_files_only = True, speed_mode = "off")
        status = loader.status()
    finally:
        loader.unload()
    assert status["generation_defaults"] == {"steps": steps, "guidance": guidance}
    assert status["generation_defaults_from_header"] is True


@pytest.mark.parametrize(
    "filename, guided, steps",
    [
        ("flux-2-klein-base-4b.safetensors", True, 20),
        ("someMix_Flux2Klein_v4_Base_fp8.safetensors", True, 20),
        ("flux-2-klein-4b.safetensors", False, 4),
    ],
)
def test_two_cards_plan_with_the_steps_and_guidance_of_the_file(
    two_roots, monkeypatch, filename, guided, steps
):
    from core.inference import diffusion as d
    from core.inference import diffusion_compat
    from core.inference.diffusion_multigpu import default_request

    monkeypatch.setattr(diffusion_compat, "flux2_inner_dim_for_pick", lambda *a, **k: None)
    source = _tiny_klein()
    source.save_pretrained(_snapshot(two_roots[1], d.prefer_ungated_mirror(KLEIN, None), "a" * 40))
    repo = _snapshot(two_roots[1], "someone/files", "b" * 40)
    _write_model(source.transformer, repo / filename)
    monkeypatch.setattr(d, "_hf_base_model", lambda *a, **k: KLEIN)
    progress, pipe = _load_offline(
        "someone/files",
        "single_file",
        gguf_filename = filename,
        family_override = "flux.2-klein",
        text_encoder_quant = "off",
        speed_mode = "off",
    )
    assert progress["phase"] == "ready", progress.get("error")
    asked = default_request(pipe)
    assert (asked.guided, asked.steps) == (guided, steps)


def _scheduler(name):
    if name == "unipc":
        return diffusers.UniPCMultistepScheduler(
            prediction_type = "flow_prediction", use_flow_sigmas = True, flow_shift = 3.0
        )
    if name.startswith("lcm"):
        return diffusers.FlowMatchLCMScheduler(shift = float(name[3:]))
    betas = {"beta_start": 0.00085, "beta_end": 0.012, "beta_schedule": "scaled_linear"}
    if name == "sdxl":
        return diffusers.EulerDiscreteScheduler(**betas, steps_offset = 1, timestep_spacing = "leading")
    return diffusers.EulerAncestralDiscreteScheduler(
        **betas, steps_offset = 1, timestep_spacing = "trailing"
    )


@pytest.mark.parametrize(
    "family, filename, base, shipped, wanted",
    [
        ("hidream-i1", "hidream_i1_dev_fp8.safetensors", HIDREAM + "Full", "unipc", "lcm6"),
        ("hidream-i1", "hidream-i1-fast-Q4_K_M.gguf", HIDREAM + "Full", "unipc", "lcm3"),
        ("hidream-i1", "hidream_i1_fast_fp8.safetensors", HIDREAM + "Dev", "lcm6", "lcm3"),
        ("hidream-i1", "hidream_i1_full_fp8.safetensors", HIDREAM + "Dev", "lcm6", "unipc"),
        ("hidream-i1", "hidream_i1_full_fp8.safetensors", HIDREAM + "Full", "unipc", None),
        ("sdxl", "sd_xl_turbo_1.0_fp16.safetensors", SDXL, "sdxl", "turbo"),
        ("sdxl", "sd_xl_base_1.0.safetensors", SDXL, "sdxl", None),
        ("sdxl", "dreamshaperXL_v21TurboDPMSDE.safetensors", SDXL, "sdxl", None),
        ("sdxl", "sd_xl_turbo_1.0_fp16.safetensors", "/my/own/folder", "sdxl", None),
        ("sdxl", "model.safetensors", SDXL, "sdxl", None),
        ("hidream-i1", "model.safetensors", HIDREAM + "Full", "unipc", None),
        ("hidream-i1", "model.gguf", HIDREAM + "Dev", "lcm6", None),
    ],
)
def test_a_file_gets_the_published_schedule_of_its_model(family, filename, base, shipped, wanted):
    from core.inference.diffusion_file_recipe import apply_file_recipe

    fam = families.detect_family(family)
    pipe = types.SimpleNamespace(scheduler = _scheduler(shipped))
    before = pipe.scheduler
    assert apply_file_recipe(pipe, fam, base, filename, None, "/files") is (wanted is not None)
    if wanted is None:
        assert pipe.scheduler is before
        return
    expected = _scheduler(wanted)
    assert type(pipe.scheduler) is type(expected)
    for steps in (1, 4, 16):
        pipe.scheduler.set_timesteps(steps)
        expected.set_timesteps(steps)
        assert torch.equal(pipe.scheduler.timesteps, expected.timesteps)
        assert torch.equal(pipe.scheduler.sigmas, expected.sigmas)


@pytest.mark.parametrize(
    "family, filename, base, differs",
    [
        ("krea-2", "Krea-2-Raw-Q4_K_M.gguf", TURBO, True),
        ("krea-2", "Krea-2-Turbo-Q4_K_M.gguf", TURBO, False),
        ("krea-2", "krea2-my-style-Q4_K_M.gguf", TURBO, False),
        ("krea-2", "model.gguf", TURBO, False),
        ("krea-2", "model.gguf", RAW, False),
        ("z-image", "model.gguf", "Tongyi-MAI/Z-Image-Turbo", False),
        ("qwen-image", "model.gguf", "Qwen/Qwen-Image", False),
        ("krea-2", "krea2_raw_turbo_merge-Q4_K_M.gguf", TURBO, False),
        ("hidream-i1", "hidream-i1-dev-Q4_K_M.gguf", HIDREAM + "Full", True),
        ("z-image", "z-image-Q4_K_M.gguf", "Tongyi-MAI/Z-Image-Turbo", True),
        ("z-image", "z_image_turbo-Q4_K_M.gguf", "Tongyi-MAI/Z-Image-Turbo", False),
        ("z-image", "z-image-my-style-Q4_K_M.gguf", "Tongyi-MAI/Z-Image-Turbo", False),
        ("qwen-image", "qwen-image-2512-Q4_K_M.gguf", "Qwen/Qwen-Image", True),
        ("qwen-image", "Qwen_Image-Q4_K_M.gguf", "Qwen/Qwen-Image", False),
        ("flux.2-klein", "flux-2-klein-base-4b-Q4_K_M.gguf", KLEIN, True),
        ("flux.2-klein", "flux-2-klein-base-4b-Q4_K_M.gguf", KLEIN_BASE, False),
    ],
)
def test_a_quantized_gguf_pick_is_not_replaced_by_the_other_model(family, filename, base, differs):
    fam = families.detect_family(family)
    assert families.transformer_variant_differs_from_base(fam, base, filename, "/files") is differs


_FAST_SDXL = [
    ("ByteDance/SDXL-Lightning", "sdxl_lightning_2step.safetensors", 2),
    ("ByteDance/SDXL-Lightning", "sdxl_lightning_4step.safetensors", 4),
    ("ByteDance/SDXL-Lightning", "sdxl_lightning_8step.safetensors", 8),
    ("SG161222/RealVisXL_V5.0_Lightning", "RealVisXL_V5.0_Lightning_fp16.safetensors", 6),
    ("SG161222/RealVisXL_V5.0_Lightning", None, 6),
    ("Lykon/dreamshaper-xl-v2-turbo", "DreamShaperXL_Turbo_v2_1.safetensors", 8),
    ("Lykon/dreamshaper-xl-v2-turbo", None, 8),
    ("/files", "ponyDiffusionV6XL_hyper.safetensors", 8),
    ("/files", "juggernautXL_v9.safetensors", None),
    ("/turbo", "sd_xl_base_1.0.safetensors", None),
    ("/files", "sd_xl_base_1.0_lightning.safetensors", 6),
    ("cagliostrolab/animagine-xl-3.1", None, None),
    (SDXL, "sd_xl_base_1.0.safetensors", None),
    (SDXL, None, None),
]


@pytest.mark.parametrize("repo, filename, steps", _FAST_SDXL)
def test_steps_guidance_and_noise_grid_of_a_fast_sdxl_build_agree(repo, filename, steps):
    from core.inference import diffusion as d
    from core.inference.diffusion_file_recipe import apply_few_step_grid

    fam = families.detect_family("sdxl")
    base = SDXL if filename else repo
    loaded = None if filename else types.SimpleNamespace(repo = SDXL, sure = False)
    offered = d._generation_defaults_for(repo, filename, base, family = fam, loaded = loaded)
    assert offered == {"steps": steps or 25, "guidance": 0.0 if steps else 7.0}
    ids = d._recipe_ids(repo, filename, base, fam)
    fast = families.fast_build_steps(
        *ids, family = d.recipe_family(fam, filename, repo), loaded = loaded
    )
    assert fast == steps
    pipe = types.SimpleNamespace(scheduler = _scheduler("sdxl"))
    before = pipe.scheduler
    assert apply_few_step_grid(pipe, fam, fast, filename) is (steps is not None)
    if steps is None:
        assert pipe.scheduler is before
        return
    pipe.scheduler.set_timesteps(steps)
    assert pipe.scheduler.timesteps[0] == 999
    assert type(pipe.scheduler) is type(before)
    assert pipe.scheduler.config.prediction_type == "epsilon"


def test_the_one_step_lightning_file_predicts_the_picture():
    from core.inference.diffusion_file_recipe import apply_few_step_grid
    from core.inference.diffusion_sampler import build_scheduler, sampler_options

    fam = families.detect_family("sdxl")
    pipe = types.SimpleNamespace(scheduler = _scheduler("sdxl"))
    assert apply_few_step_grid(pipe, fam, 1, "sdxl_lightning_1step_x0.safetensors")
    noisy, picture = torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8)
    offered = [option["id"] for option in sampler_options(pipe.scheduler)]
    assert "euler_a" not in offered and "dpmpp_2m" in offered
    with pytest.raises(ValueError, match = "not available"):
        build_scheduler(pipe.scheduler, "euler_a", None)
    for sampler in offered:
        scheduler = build_scheduler(pipe.scheduler, sampler, None)[0] or pipe.scheduler
        scheduler.set_timesteps(1)
        assert scheduler.timesteps[0] >= 998
        drawn = scheduler.step(picture, scheduler.timesteps[0], noisy).prev_sample
        assert torch.allclose(drawn, picture, atol = 1e-5), sampler


def test_only_sdxl_schedulers_with_the_leading_grid_change():
    from core.inference.diffusion_file_recipe import apply_few_step_grid
    sdxl, krea = families.detect_family("sdxl"), families.detect_family("krea-2")
    for fam, scheduler in (
        (sdxl, _scheduler("turbo")),
        (sdxl, diffusers.LCMScheduler()),
        (krea, _scheduler("sdxl")),
    ):
        pipe = types.SimpleNamespace(scheduler = scheduler)
        assert apply_few_step_grid(pipe, fam, 4) is False
        assert pipe.scheduler is scheduler


_LIGHTNING_LORA = "/loras/sdxl_lightning_4step_lora.safetensors"


@pytest.mark.parametrize(
    "path, weight, steps, guidance, first",
    [
        (_LIGHTNING_LORA, 1.0, 4, 0.0, 999),
        (_LIGHTNING_LORA, 1.0, 4, 2.0, 999),
        ("C:\\loras\\Hyper-SDXL-8steps-lora.safetensors", 1.0, 4, None, 999),
        (
            "/hub/models--latent-consistency--lcm-lora-sdxl/snapshots/abc/pytorch_lora_weights.safetensors",
            1.0,
            4,
            0.0,
            999,
        ),
        (_LIGHTNING_LORA, 0.0, 4, 0.0, 751),
        (_LIGHTNING_LORA, 1.0, 4, 7.0, 751),
        (_LIGHTNING_LORA, 1.0, 20, 0.0, 951),
        ("/lightning/papercut.safetensors", 1.0, 4, 0.0, 751),
    ],
)
def test_a_distilled_sdxl_lora_draws_from_full_noise(path, weight, steps, guidance, first):
    from core.inference.diffusion_file_recipe import few_step_lora_scheduler

    pipe = types.SimpleNamespace(scheduler = _scheduler("sdxl"))
    own = few_step_lora_scheduler(
        pipe, families.detect_family("sdxl"), steps, guidance, (("a", path, weight),)
    )
    assert (own is not None) is (first == 999)
    scheduler = own or pipe.scheduler
    scheduler.set_timesteps(steps)
    assert scheduler.timesteps[0] == first


@pytest.mark.allow_network
@pytest.mark.parametrize(
    "folder, steps, lora, sampler, redraw, first",
    [
        ("some_xl_lightning", 6, None, None, None, 999),
        ("some_xl_lightning", 4, None, None, "img2img", 249),
        ("some_xl_mix", 25, None, None, None, 961),
        ("some_xl_mix", 4, _LIGHTNING_LORA, None, None, 999),
        ("some_xl_mix", 4, _LIGHTNING_LORA, None, "img2img", 249),
        ("some_xl_mix", 4, _LIGHTNING_LORA, None, "inpaint", 249),
        ("some_xl_mix", 4, _LIGHTNING_LORA, None, "upscale", 249),
        ("some_xl_mix", 4, _LIGHTNING_LORA, "euler_a", None, 751),
        ("some_xl_mix", 4, None, None, None, 751),
        ("some_xl_mix", 4, None, None, "img2img", 1),
    ],
)
def test_a_fast_sdxl_folder_is_drawn_from_full_noise(
    tmp_path, monkeypatch, folder, steps, lora, sampler, redraw, first
):
    import base64
    import io
    import shutil

    from PIL import Image

    from huggingface_hub import snapshot_download

    from core.inference import diffusion as d

    try:
        tiny = snapshot_download("hf-internal-testing/tiny-stable-diffusion-xl-pipe")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"tiny pipeline not reachable: {exc}")
    shutil.copytree(tiny, tmp_path / folder)
    _scheduler("sdxl").save_pretrained(tmp_path / folder / "scheduler")
    if lora:

        def applied(self, state, loras, cancel):
            state.pipe._unsloth_loras = (("a", lora, 1.0),)

        monkeypatch.setattr(d.DiffusionBackend, "_apply_loras_with_tp_view", applied)
    loader, seen = d.DiffusionBackend(), []
    try:
        loader.load_pipeline(
            str(tmp_path / folder),
            family_override = "sdxl",
            local_files_only = True,
            speed_mode = "off",
        )
        pipe = loader._state.pipe
        offered = loader.status()["generation_defaults"]
        assert offered == (
            {"steps": 6, "guidance": 0.0}
            if "lightning" in folder
            else {"steps": 25, "guidance": 7.0}
        )
        own = pipe.scheduler
        source = io.BytesIO()
        Image.new("RGB", (128, 128) if redraw == "upscale" else (256, 256), "white").save(
            source, "PNG"
        )
        picture = base64.b64encode(source.getvalue()).decode()
        extra = {"init_image": picture, "strength": 0.35} if redraw else {}
        if redraw == "inpaint":
            extra["mask_image"] = picture
        elif redraw == "upscale":
            extra["upscale"] = 2.0
        pipe.unet.register_forward_pre_hook(lambda _m, args: seen.append(int(args[1])))
        loader.generate(
            prompt = "a fox",
            width = 256,
            height = 256,
            steps = steps,
            guidance = 0.0,
            sampler = sampler,
            seed = 1,
            **extra,
        )
        assert pipe.scheduler is own
    finally:
        loader.unload()
    assert len(seen) == (1 if redraw else steps) and seen[0] == first


def test_an_sdxl_turbo_file_offers_one_step():
    assert families.default_generation_params("sd_xl_turbo_1.0_fp16.safetensors") == (1, 0.0)
    assert families.default_generation_params("sd_xl_base_1.0.safetensors", SDXL) == (25, 7.0)


_RELEASED_GGUFS = r"""
z-image Tongyi-MAI/Z-Image-Turbo unsloth/Z-Image-Turbo-GGUF z-image-turbo-Q8_0.gguf
z-image Tongyi-MAI/Z-Image-Turbo leejet/Z-Image-Turbo-GGUF z_image_turbo-Q2_K.gguf
z-image Tongyi-MAI/Z-Image-Turbo wbruna/Z-Image-Turbo-sdcpp-GGUF z_image_turbo-Q8_0.gguf
z-image Tongyi-MAI/Z-Image babakarto/z-image-base-gguf z_image_base_Q8_0.gguf
z-image Tongyi-MAI/Z-Image jayn7/Z-Image-GGUF z_image-Q4_K_M.gguf
flux.1 black-forest-labs/FLUX.1-dev city96/FLUX.1-dev-gguf flux1-dev-Q4_K_S.gguf
flux.1 black-forest-labs/FLUX.1-dev calcuis/flux1-gguf flux1-dev-Q4_0.gguf
flux.1 black-forest-labs/FLUX.1-schnell leejet/FLUX.1-schnell-gguf flux1-schnell-q2_k.gguf
flux.1-kontext black-forest-labs/FLUX.1-Kontext-dev QuantStack/FLUX.1-Kontext-dev-GGUF flux1-kontext-dev-Q2_K.gguf
flux.2-klein black-forest-labs/FLUX.2-klein-4B leejet/FLUX.2-klein-4B-GGUF flux-2-klein-4b-Q4_0.gguf
flux.2-klein black-forest-labs/FLUX.2-klein-9B unsloth/FLUX.2-klein-9B-GGUF flux-2-klein-9b-Q8_0.gguf
flux.3-klein black-forest-labs/flux-3-image-klein leejet/flux-3-image-klein-GGUF flux3-image-klein-Q2_K.gguf
flux.3-klein black-forest-labs/flux-3-image-klein unsloth/flux-3-image-klein-GGUF flux-3-image-klein-UD-Q5_K_XL.gguf
qwen-image Qwen/Qwen-Image QuantStack/Qwen-Image-GGUF Qwen_Image-Q2_K.gguf
qwen-image Qwen/Qwen-Image-2512 byteshape/Qwen-Image-2512-GGUF Qwen-Image-2512-Q3_K_M-3.46bpw.gguf
qwen-image-edit Qwen/Qwen-Image-Edit-2511 w3ss/Qwen-Image-Edit-2511-GGUF qwen-image-edit-2511-Q8_0.gguf
qwen-image-2.1 Qwen/Qwen-Image-2.1 leejet/Qwen-Image-2.1-GGUF qwen_image_2.1-Q2_K.gguf
qwen-image-2.1-turbo Qwen/Qwen-Image-2.1-Turbo AtomicChat/Qwen-Image-2.1-Turbo-GGUF Qwen-Image-2.1-Turbo-AD-Q4_K.gguf
flux.2-klein black-forest-labs/FLUX.2-klein-9B ChrisColeTech/flux2-klein-GGUF split/flux-2-klein-9b-Q4_K_M.gguf
qwen-image-2.1 Qwen/Qwen-Image-2.1 vantagewithai/Qwen-Image-2.1-ComfyUI-GGUF qwen_image_2.1-Q3_K_M.gguf
qwen-image-2.1 Qwen/Qwen-Image-2.1-Turbo unsloth/Qwen-Image-2.1-Turbo-GGUF qwen-image-2.1-turbo-Q4_K_M.gguf
moss-image OpenMOSS-Team/MOSS-Image-Base PALLER-NOVUS/MOSS-Image-GGUF MOSS-Image-BASE-TQ1_0.gguf
krea-2 krea/Krea-2-Turbo realrebelai/KREA-2_GGUFs TURBO/Krea-2-Turbo-Q8_0.gguf
krea-2 krea/Krea-2-Turbo vantagewithai/Krea-2-Turbo-GGUF krea2_turbo-Q2_K.gguf
chroma lodestones/Chroma1-HD silveroxides/Chroma1-HD-GGUF Chroma1-HD-Q8_0.gguf
hidream-i1 HiDream-ai/HiDream-I1-Full city96/HiDream-I1-Full-gguf hidream-i1-full-Q8_0.gguf
z-image Tongyi-MAI/Z-Image-Turbo /home/me/models z-image-turbo-Q4_K_M.gguf
z-image Tongyi-MAI/Z-Image-Turbo C:\Users\me\Downloads z-image-turbo-Q4_K_M.gguf
z-image Tongyi-MAI/Z-Image-Turbo /home/me/.cache/huggingface/hub/models--leejet--Z-Image-Turbo-GGUF/snapshots/abc z_image_turbo-Q4_K.gguf
"""
# The last rows are released models too, but not the one the base repo holds.
_FINE_TUNED_GGUFS = r"""
z-image Tongyi-MAI/Z-Image RunDiffusion/Juggernaut-Z-Image Juggernaut_Z_V1_by_RunDiffusion_q4_k_m-002.gguf
z-image Tongyi-MAI/Z-Image SeeSee21/Z-Anime gguf/z-anime-base-q4_k_s.gguf
z-image Tongyi-MAI/Z-Image-Turbo wikeeyang/Z-Image-Turbo-Art Z-Image-Turbo-Art-Q8_0.gguf
flux.2-klein black-forest-labs/FLUX.2-klein-9B wikeeyang/Flux2-Klein-9B-True-V2 Flux2-Klein-9B-True-v2-Q4_K.gguf
qwen-image-2.1 Qwen/Qwen-Image-2.1 chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized qwen-image-2.1-step90000-Q8_0.gguf
qwen-image-2.1 Qwen/Qwen-Image-2.1 0xSojalSec/Qwen-Image-2.1-Uncensored-GGUF qwen-image-2.1-Q4_0.gguf
qwen-image-2.1 Qwen/Qwen-Image-2.1 KasugaiSakura/Qwen-Image-2.1-Uncensored-Abenzerps-GGUF qwen-image-2.1-UC-Q8_0.gguf
krea-2 krea/Krea-2-Turbo wikeeyang/Krea2-Turbo-HD-V1 Krea2-Turbo-HD-V1-Q8_0.gguf
krea-2 krea/Krea-2-Turbo realrebelai/Krea-R-Turbo Krea-R-Turbo-Q8_0.gguf
flux.1 black-forest-labs/FLUX.1-dev anlord/Flux-12B-abliterated-V2-GGUF flux-abliterated-v2-Q4_K_M.gguf
z-image Tongyi-MAI/Z-Image-Turbo /home/me/models z-image-my-style-Q4_K_M.gguf
z-image Tongyi-MAI/Z-Image-Turbo /home/me/models m.gguf
qwen-image-2.1 Qwen/Qwen-Image-2.1 /home/me/lm/Qwen-Image-2.1-Uncensored-GGUF qwen-image-2.1-Q4_0.gguf
z-image Tongyi-MAI/Z-Image-Turbo /home/me/.cache/huggingface/hub/models--wikeeyang--Z-Image-Turbo-Art/snapshots/abc z-image-turbo-Q8_0.gguf
qwen-image-2.1 Qwen/Qwen-Image-2.1 D:\ai\Qwen-Image-2.1-Uncensored qwen-image-2.1-Q4_0.gguf
chroma lodestones/Chroma1-HD someone/Chroma1-Base-GGUF Chroma1-Base-Q8_0.gguf
moss-image OpenMOSS-Team/MOSS-Image-SFT realrebelai/MOSS-Image_GGUFs MOSS-Image-Base-Q2_K.gguf
flux.2-klein black-forest-labs/FLUX.2-klein-base-9B unsloth/FLUX.2-klein-9B-GGUF flux-2-klein-9b-Q8_0.gguf
"""


@pytest.mark.parametrize(
    "released, row",
    [
        (released, row)
        for released, table in ((True, _RELEASED_GGUFS), (False, _FINE_TUNED_GGUFS))
        for row in table.split("\n")
        if row
    ],
)
def test_only_a_gguf_of_the_released_model_may_be_replaced_by_its_prebuilt_file(released, row):
    from core.inference.diffusion_file_recipe import gguf_is_released_model

    family, base, repo, filename = row.split()
    fam = families.detect_family(family)
    assert gguf_is_released_model(fam, base, filename, repo) is released


def test_a_home_folder_named_like_us_is_not_our_repo():
    from core.inference.diffusion_file_recipe import gguf_is_released_model

    fam = families.detect_family("z-image")
    args = ("Tongyi-MAI/Z-Image-Turbo", "z-image-turbo-style-Q4_K.gguf", "/home/unsloth/models")
    assert gguf_is_released_model(fam, *args) is False
