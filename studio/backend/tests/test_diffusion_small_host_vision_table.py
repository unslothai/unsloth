# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Image prompts through a streamed Qwen3-VL encoder (#16375)."""

from __future__ import annotations

import copy

import pytest
import torch

import core.inference.diffusion_small_host as sh

pytest.importorskip("diffusers.hooks.layerwise_casting")
qwen3_vl = pytest.importorskip("transformers.models.qwen3_vl")

_IMAGE = 5


def _encoder():
    config = qwen3_vl.Qwen3VLConfig(
        text_config = dict(
            vocab_size = 32,
            hidden_size = 32,
            intermediate_size = 64,
            num_hidden_layers = 2,
            num_attention_heads = 2,
            num_key_value_heads = 1,
            head_dim = 16,
            rope_scaling = {"rope_type": "default", "mrope_section": [4, 2, 2]},
        ),
        vision_config = dict(
            depth = 2,
            hidden_size = 32,
            intermediate_size = 64,
            num_heads = 2,
            out_hidden_size = 32,
            num_position_embeddings = 16,
            deepstack_visual_indexes = [0],
        ),
        image_token_id = _IMAGE,
        vision_start_token_id = 6,
        video_token_id = 7,
    )
    torch.manual_seed(0)
    model = qwen3_vl.Qwen3VLForConditionalGeneration(config).eval()
    for param in model.parameters():
        param.data = param.data.to(torch.bfloat16)
    return model


def _inputs():
    ids = torch.tensor([[1, 6, _IMAGE, _IMAGE, _IMAGE, _IMAGE, 2, 3]])
    torch.manual_seed(1)
    return dict(
        input_ids = ids,
        attention_mask = torch.ones_like(ids),
        pixel_values = torch.randn(16, 3 * 2 * 16 * 16),
        image_grid_thw = torch.tensor([[1, 4, 4]]),
        mm_token_type_ids = (ids == _IMAGE).int(),
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("keep_mapping", [True, False])
def test_image_prompt_matches_the_dense_encoder(dtype, keep_mapping):
    streamed = _encoder()
    dense = copy.deepcopy(streamed)
    for param in dense.parameters():
        param.data = param.data.to(dtype)
    sh.prepare_streamed_encoder_(streamed, dtype, keep_mapping = keep_mapping)
    assert any(p.dtype == torch.bfloat16 for p in streamed.parameters())

    with torch.inference_mode():
        got = streamed(**_inputs()).logits
        want = dense(**_inputs()).logits
    assert got.dtype == want.dtype == dtype
    assert torch.equal(got, want)
