# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An encoder left on disk must encode a picture exactly as the converted encoder does (#16375)."""

from __future__ import annotations

import copy

import pytest
import torch

import core.inference.diffusion_small_host as sh

pytest.importorskip("diffusers.hooks.layerwise_casting")
transformers = pytest.importorskip("transformers")

_IMAGE = 5
_IDS = torch.tensor([[1, 6] + [_IMAGE] * 6 + [2, 3]])
_TEXT = dict(
    vocab_size = 32,
    hidden_size = 32,
    intermediate_size = 64,
    num_hidden_layers = 2,
    num_attention_heads = 2,
    num_key_value_heads = 1,
    head_dim = 16,
)
_TOKENS = dict(image_token_id = _IMAGE, video_token_id = 7)


def _pixels(*shape):
    return torch.rand(*shape, generator = torch.Generator().manual_seed(1))


def _qwen3_vl():
    if not hasattr(transformers, "Qwen3VLConfig"):
        pytest.skip("no Qwen3-VL in this transformers")
    config = transformers.Qwen3VLConfig(
        text_config = dict(_TEXT, rope_scaling = {"rope_type": "default", "mrope_section": [4, 2, 2]}),
        vision_config = dict(
            depth = 2,
            hidden_size = 32,
            intermediate_size = 64,
            num_heads = 2,
            out_hidden_size = 32,
            num_position_embeddings = 16,
            deepstack_visual_indexes = [0],
        ),
        vision_start_token_id = 6,
        **_TOKENS,
    )
    # 6 x 4 patches on a 4 x 4 table: the interpolation weights do not fit bf16
    return transformers.Qwen3VLForConditionalGeneration(config), dict(
        pixel_values = _pixels(24, 3 * 2 * 16 * 16),
        image_grid_thw = torch.tensor([[1, 6, 4]]),
    )


def _gemma4():
    if not hasattr(transformers, "Gemma4Config"):
        pytest.skip("no Gemma 4 in this transformers")
    config = transformers.Gemma4Config(
        text_config = dict(
            _TEXT,
            global_head_dim = 16,
            layer_types = ["sliding_attention", "full_attention"],
            vocab_size_per_layer_input = 32,
            hidden_size_per_layer_input = 16,
        ),
        vision_config = dict(
            hidden_size = 32,
            intermediate_size = 64,
            num_hidden_layers = 2,
            num_attention_heads = 2,
            num_key_value_heads = 2,
            head_dim = 16,
            patch_size = 4,
            position_embedding_size = 64,
            pooling_kernel_size = 2,
        ),
        audio_config = None,
        **_TOKENS,
    )
    grid = torch.meshgrid(torch.arange(6), torch.arange(4), indexing = "xy")
    return transformers.Gemma4ForConditionalGeneration(config), dict(
        pixel_values = _pixels(1, 24, 3 * 4 * 4),
        image_position_ids = torch.stack(grid, -1).reshape(1, 24, 2),
    )


@pytest.mark.parametrize("build", [_qwen3_vl, _gemma4])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("keep_mapping", [True, False])
def test_image_prompt_matches_the_dense_encoder(build, dtype, keep_mapping):
    with torch.random.fork_rng(devices = []):
        torch.manual_seed(0)
        streamed, inputs = build()
    streamed.eval()
    for param in streamed.parameters():
        param.data = param.data.to(torch.bfloat16)
    dense = copy.deepcopy(streamed)
    for param in dense.parameters():
        param.data = param.data.to(dtype)
    sh.prepare_streamed_encoder_(streamed, dtype, keep_mapping = keep_mapping)
    assert any(p.dtype == torch.bfloat16 for p in streamed.parameters())

    inputs.update(
        input_ids = _IDS,
        attention_mask = torch.ones_like(_IDS),
        mm_token_type_ids = (_IDS == _IMAGE).int(),
    )
    with torch.inference_mode():
        got = streamed(**inputs).logits
        want = dense(**inputs).logits
    assert got.dtype == want.dtype == dtype
    assert torch.isfinite(want).all()
    assert torch.equal(got, want)


class _Reads(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.first = torch.nn.Linear(16, 16)
        self.table = torch.nn.Embedding(4, 16)
        self.mlp = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.Linear(16, 16))

    def forward(self, x):
        x = self.first(x).to(self.mlp[0].weight.dtype)
        return self.mlp(x) + self.table.weight.dtype.itemsize


class _Child(_Reads):
    pass


@pytest.mark.parametrize("stored", [torch.bfloat16, torch.float32])
def test_only_layers_whose_dtype_the_code_reads_are_converted(stored):
    assert sh._weight_dtype_reads(_Child) == {"mlp.0", "table"}
    model = torch.nn.ModuleDict({"block": _Child()}).to(stored)
    sh.prepare_streamed_encoder_(model, torch.float16, stored_dtype = stored)
    block = model["block"]
    assert block.mlp[0].weight.dtype == block.mlp[0].bias.dtype == torch.float16
    assert block.table.weight.dtype == torch.float16
    assert block.mlp[1].weight.dtype == stored
    assert block(torch.randn(2, 16).half()).dtype == torch.float16
