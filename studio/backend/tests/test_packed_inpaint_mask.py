# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")


@pytest.mark.skipif(
    diffusers.__version__ not in ("0.41.0", "0.42.1"), reason = "pinned pipelines only"
)
@pytest.mark.parametrize("name", ["QwenImageInpaintPipeline", "FluxInpaintPipeline"])
@pytest.mark.parametrize("rows", [1, 3])
def test_packed_inpaint_mask(monkeypatch, name, rows):
    from core.inference.diffusion import _no_recast_pipeline_class, _packed_inpaint_mask_only

    cls = _no_recast_pipeline_class(getattr(diffusers, name))
    pipe = object.__new__(cls)
    pipe.scheduler = diffusers.FlowMatchEulerDiscreteScheduler()
    pipe.latent_channels = 16
    if name.startswith("Qwen"):
        pipe.vae_scale_factor = 8
        pipe.vae = diffusers.AutoencoderKLQwenImage(base_dim = 16, num_res_blocks = 1).eval()
    else:
        pipe.vae_scale_factor = 1
        pipe.vae = diffusers.AutoencoderKL(
            block_out_channels = (8,),
            norm_num_groups = 4,
            latent_channels = 16,
            scaling_factor = 0.36,
            shift_factor = 0.12,
        ).eval()
    mask = (torch.arange(32 * 48).view(1, 1, 32, 48) % 5).float() / 4
    args = (mask, torch.ones(1, 3, 32, 48), 1, 16, rows, 32, 48, torch.float32, "cpu", None)
    calls = []
    pipe.vae.encoder.register_forward_pre_hook(lambda m, args: calls.append(1))
    flag = "UNSLOTH_PACKED_INPAINT_MASK_ONLY"
    monkeypatch.delenv(flag, raising = False)
    with torch.no_grad():
        expected, _ = pipe.prepare_mask_latents(*args)
        with _packed_inpaint_mask_only(pipe, {}):
            actual, skipped = pipe.prepare_mask_latents(*args)
        assert skipped is None and torch.equal(actual, expected)
        assert len(calls) == 1 and "prepare_mask_latents" not in vars(pipe)
        callback = {"callback_on_step_end_tensor_inputs": ["masked_image_latents"]}
        with _packed_inpaint_mask_only(pipe, callback):
            assert pipe.prepare_mask_latents(*args)[1] is not None
        monkeypatch.setenv(flag, "0")
        with _packed_inpaint_mask_only(pipe, {}):
            assert pipe.prepare_mask_latents(*args)[1] is not None
        monkeypatch.delenv(flag)
        pipe.scheduler.register_to_config(stochastic_sampling = True)
        with _packed_inpaint_mask_only(pipe, {}):
            assert pipe.prepare_mask_latents(*args)[1] is not None
        assert len(calls) == 4
