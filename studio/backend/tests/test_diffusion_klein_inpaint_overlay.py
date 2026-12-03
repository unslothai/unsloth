# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""FLUX.2 klein "Only masked" inpaint: the render is scaled into the crop box, not centre cropped. CPU only."""

from __future__ import annotations

import types

import numpy as np
import pytest

from core.inference import diffusion_mask

pytest.importorskip("diffusers")
PIL_Image = pytest.importorskip("PIL.Image")


def _flux2_processor():
    try:
        from diffusers.pipelines.flux2.image_processor import Flux2ImageProcessor
    except Exception:  # noqa: BLE001
        pytest.skip("diffusers has no Flux2ImageProcessor")
    return Flux2ImageProcessor(vae_scale_factor = 16)


def _noise(w, h, seed):
    return PIL_Image.fromarray(
        np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype = np.uint8)
    )


def _box_mask(w, h, box):
    m = np.zeros((h, w), dtype = np.uint8)
    x, y, x2, y2 = box
    m[y:y2, x:x2] = 255
    return PIL_Image.fromarray(m)


@pytest.mark.parametrize(
    "size, box, patch",
    [
        # diffusers #15186's case: 1024 init, box 100..356, a 512 render of the box.
        ((1024, 1024), (100, 100, 356, 356), (512, 512)),
        # Non-square canvas and box, render larger in both axes.
        ((1216, 832), (304, 208, 704, 448), (800, 480)),
    ],
)
def test_only_masked_paste_is_scaled_into_the_crop_box(size, box, patch):
    from diffusers.image_processor import VaeImageProcessor

    proc = _flux2_processor()
    init = _noise(*size, seed = 0)
    render = _noise(*patch, seed = 1)
    mask = _box_mask(*size, box)
    expected = np.asarray(VaeImageProcessor().apply_overlay(mask, init, render, box))

    pipe = types.SimpleNamespace(image_processor = proc)
    diffusion_mask.fix_crop_overlay_scale(pipe)
    out = np.asarray(proc.apply_overlay(mask, init, render, box))

    assert np.array_equal(out, expected)
    # Unmasked pixels are the source, bit for bit.
    keep = np.asarray(mask) == 0
    assert np.array_equal(out[keep], np.asarray(init)[keep])
    # Inside the box: the whole render resized, not a magnified centre of it.
    x, y, x2, y2 = box
    scaled = np.asarray(render.resize((x2 - x, y2 - y), PIL_Image.LANCZOS))
    assert np.array_equal(out[y:y2, x:x2], scaled)


def test_fix_is_idempotent_and_skips_processors_that_do_not_need_it():
    from diffusers.image_processor import VaeImageProcessor

    proc = _flux2_processor()
    pipe = types.SimpleNamespace(image_processor = proc)
    needs_fix = type(proc).apply_overlay is VaeImageProcessor.apply_overlay
    assert diffusion_mask.fix_crop_overlay_scale(pipe) is needs_fix
    assert diffusion_mask.fix_crop_overlay_scale(pipe) is False

    # Stock resize-then-crop processors scale already.
    assert (
        diffusion_mask.fix_crop_overlay_scale(
            types.SimpleNamespace(image_processor = VaeImageProcessor())
        )
        is False
    )
    assert diffusion_mask.fix_crop_overlay_scale(types.SimpleNamespace()) is False

    # A processor with its own apply_overlay (diffusers with #15186) is left alone.
    class _Fixed(type(proc)):
        def apply_overlay(
            self,
            mask,
            init_image,
            image,
            crop_coords = None,
        ):
            return "own"

    fixed = _Fixed(vae_scale_factor = 16)
    assert (
        diffusion_mask.fix_crop_overlay_scale(types.SimpleNamespace(image_processor = fixed)) is False
    )
    assert fixed.apply_overlay(None, None, None) == "own"


def test_tiny_klein_inpaint_pipeline_pastes_scaled_render():
    """End to end through a tiny Flux2KleinInpaintPipeline, as in diffusers #15186's test."""
    import torch
    from unittest import mock

    try:
        from diffusers import (
            AutoencoderKLFlux2,
            FlowMatchEulerDiscreteScheduler,
            Flux2KleinInpaintPipeline,
            Flux2Transformer2DModel,
        )
        from diffusers.image_processor import VaeImageProcessor
    except Exception:  # noqa: BLE001
        pytest.skip("diffusers has no Flux2KleinInpaintPipeline")

    torch.manual_seed(0)
    transformer = Flux2Transformer2DModel(
        patch_size = 1,
        in_channels = 4,
        num_layers = 1,
        num_single_layers = 1,
        attention_head_dim = 16,
        num_attention_heads = 2,
        joint_attention_dim = 16,
        timestep_guidance_channels = 256,
        axes_dims_rope = [4, 4, 4, 4],
        guidance_embeds = False,
    )
    torch.manual_seed(0)
    vae = AutoencoderKLFlux2(
        sample_size = 32,
        in_channels = 3,
        out_channels = 3,
        down_block_types = ("DownEncoderBlock2D",),
        up_block_types = ("UpDecoderBlock2D",),
        block_out_channels = (4,),
        layers_per_block = 1,
        latent_channels = 1,
        norm_num_groups = 1,
        use_quant_conv = False,
        use_post_quant_conv = False,
    )
    pipe = Flux2KleinInpaintPipeline(
        scheduler = FlowMatchEulerDiscreteScheduler(),
        text_encoder = None,
        tokenizer = None,
        transformer = transformer,
        vae = vae,
    )
    pipe.set_progress_bar_config(disable = True)

    # Non-square canvas; the mask box is off centre so a wrong scale also shows as a shift.
    w, h = 48, 32
    image = _noise(w, h, seed = 0)
    mask = np.zeros((h, w), dtype = np.uint8)
    mask[10:18, 28:40] = 255
    mask_image = PIL_Image.fromarray(mask)

    generated = []
    postprocess = pipe.image_processor.postprocess

    def capture(*args, **kwargs):
        images = postprocess(*args, **kwargs)
        generated.extend(images)
        return images

    diffusion_mask.fix_crop_overlay_scale(pipe)
    with mock.patch.object(pipe.image_processor, "postprocess", side_effect = capture):
        out = pipe(
            prompt_embeds = torch.randn(1, 8, 16, generator = torch.Generator().manual_seed(0)),
            image = image,
            mask_image = mask_image,
            padding_mask_crop = 4,
            height = h,
            width = w,
            strength = 0.8,
            num_inference_steps = 2,
            guidance_scale = 1.0,
            generator = torch.Generator().manual_seed(0),
            output_type = "pil",
        ).images[0]

    box = pipe.mask_processor.get_crop_region(mask_image, w, h, pad = 4)
    expected = VaeImageProcessor().apply_overlay(mask_image, image, generated[0], box)
    assert generated[0].size != (box[2] - box[0], box[3] - box[1])
    assert np.array_equal(np.asarray(out), np.asarray(expected))
    keep = mask == 0
    assert np.array_equal(np.asarray(out)[keep], np.asarray(image)[keep])
