# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""One source image, several seeds: every row's pre-denoise inputs must equal that seed's solo render."""

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")

PINNED = diffusers.__version__ in ("0.41.0", "0.42.1")
NAMES = [
    "QwenImageImg2ImgPipeline",
    "QwenImageInpaintPipeline",
    "FluxImg2ImgPipeline",
    "FluxInpaintPipeline",
    "ZImageImg2ImgPipeline",
    "ZImageInpaintPipeline",
]


def _pipe(name):
    from core.inference.diffusion import DiffusionBackend, _no_recast_pipeline_class

    cls = getattr(diffusers, name, None)
    if cls is None:
        pytest.skip(f"{name} unavailable")
    pipe = object.__new__(_no_recast_pipeline_class(cls))
    pipe.scheduler = diffusers.FlowMatchEulerDiscreteScheduler()
    if name.startswith("Qwen"):
        pipe.vae_scale_factor = 8
        pipe.latent_channels = 16
        pipe.vae = diffusers.AutoencoderKLQwenImage(base_dim = 16, num_res_blocks = 1).eval()
    else:
        pipe.vae_scale_factor = 1
        pipe.latent_channels = 16
        pipe.vae = diffusers.AutoencoderKL(
            block_out_channels = (8,),
            norm_num_groups = 4,
            latent_channels = 16,
            scaling_factor = 0.36,
            shift_factor = 0.12,
        ).eval()
    if name.startswith("Flux"):
        # Studio's load wraps vae.encode on the instance; the helper must restore that wrapper.
        DiffusionBackend._make_vae_encode_dtype_safe(pipe)
    return pipe


@torch.no_grad()
def _prepare(pipe, name, seeds, encodes):
    """Pre-denoise tensors of one call plus every generator's final state, in the stock call order."""
    from PIL import Image

    from core.inference.diffusion_step_noise import edit_row_seeds

    size, n = 32, len(seeds)
    gens = [torch.Generator().manual_seed(s) for s in seeds]
    generator = gens if n > 1 else gens[0]
    call = dict(image = Image.new("RGB", (size, size)), generator = generator, num_images_per_prompt = n)
    image = torch.linspace(-1, 1, 3 * size * size).view(1, 3, size, size)
    mask = torch.zeros_like(image[:, :1])
    mask[..., : size // 2] = 1
    pipe.scheduler.set_timesteps(3)
    before = vars(pipe.vae).get("encode")
    encodes.clear()
    with edit_row_seeds(pipe, call):
        t = pipe.scheduler.timesteps[:1].repeat(n)
        out = pipe.prepare_latents(image, t, n, 16, size, size, torch.float32, "cpu", generator)
        if name.startswith("Flux"):
            out = out[:-1]  # spatial ids carry no batch rows
        elif not isinstance(out, tuple):
            out = (out,)
        if "Inpaint" in name:
            masked = image * (1 - mask)
            if name.startswith("ZImage"):
                extra = pipe.prepare_mask_latents(
                    mask, masked, n, size, size, torch.float32, "cpu", generator
                )
            else:
                extra = pipe.prepare_mask_latents(
                    mask, masked, 1, 16, n, size, size, torch.float32, "cpu", generator
                )
            out = (*out, *extra)
    assert vars(pipe.vae).get("encode") is before
    return (*out, torch.stack([g.get_state() for g in gens]))


@pytest.mark.skipif(not PINNED, reason = "Studio's pinned diffusers only")
@pytest.mark.parametrize("name", NAMES)
def test_each_row_replays_its_solo_seed(monkeypatch, name):
    pipe = _pipe(name)
    encodes = []
    pipe.vae.encoder.register_forward_pre_hook(lambda m, a: encodes.append(a[0].shape[0]))
    monkeypatch.delenv("UNSLOTH_EDIT_ROW_SEEDS", raising = False)
    seeds = [41, 42, 43, 42]
    batch = _prepare(pipe, name, seeds, encodes)
    # Still one encode per source; no extra VAE forward for the extra rows.
    assert encodes == ([1, 1] if "Inpaint" in name else [1])
    for row, seed in enumerate(seeds):
        solo = _prepare(pipe, name, [seed], encodes)
        for got, want in zip(batch, solo):
            assert torch.equal(got[row : row + 1], want), (name, row, seed)
    for got in batch:
        assert torch.equal(got[1], got[3])  # duplicate seeds give the same row

    monkeypatch.setenv("UNSLOTH_EDIT_ROW_SEEDS", "0")
    legacy = _prepare(pipe, name, seeds, encodes)
    assert not torch.equal(legacy[0][1], batch[0][1])


@pytest.mark.skipif(not PINNED, reason = "Studio's pinned diffusers only")
def test_bypasses_other_calls(monkeypatch):
    from PIL import Image

    from core.inference.diffusion_step_noise import edit_row_seeds

    monkeypatch.delenv("UNSLOTH_EDIT_ROW_SEEDS", raising = False)
    pipe = _pipe("QwenImageImg2ImgPipeline")
    gens = [torch.Generator().manual_seed(s) for s in (1, 2)]
    image = Image.new("RGB", (32, 32))
    calls = [
        dict(image = image, generator = gens[0], num_images_per_prompt = 1),  # one seed
        dict(image = image, generator = gens, num_images_per_prompt = 1),  # prompt list, not one source
        dict(image = [image, image], generator = gens, num_images_per_prompt = 2),  # several sources
        dict(
            image = torch.zeros(1, 3, 32, 32), generator = gens, num_images_per_prompt = 2
        ),  # latents / tensors
    ]
    for call in calls:
        with edit_row_seeds(pipe, call):
            assert "encode" not in vars(pipe.vae)
    # A pipeline that replaced the stock preparation is left alone.
    custom = type(
        "QwenImageImg2ImgPipeline", (type(pipe),), {"prepare_latents": lambda self, *a, **k: None}
    )
    other = object.__new__(custom)
    other.vae = pipe.vae
    with edit_row_seeds(other, dict(image = image, generator = gens, num_images_per_prompt = 2)):
        assert "encode" not in vars(pipe.vae)
    pipe.prepare_latents = lambda *a, **k: None
    with edit_row_seeds(pipe, dict(image = image, generator = gens, num_images_per_prompt = 2)):
        assert "encode" not in vars(pipe.vae)
