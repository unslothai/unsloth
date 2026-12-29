# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Muse Glimmer decodes on flex by default, bit for bit as SDPA in float64."""

import pytest
import torch

pytest.importorskip("transformers.models.muse_glimmer.modeling_muse_glimmer")
import unsloth.models._flex_decode as FD
from unsloth.models.vision import _NonFlexGenerate

from tests.test_flex_decode_gemma4 import _generate, _inputs, flex  # noqa: F401  (fixture)


def _muse(window):
    from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

    torch.manual_seed(0)
    text = dict(
        vocab_size = 128,
        hidden_size = 64,
        intermediate_size = 64,
        num_hidden_layers = 8,
        layer_types = (["sliding_attention"] * 3 + ["full_attention"]) * 2,
        layer_rope_theta = [500000.0, 500000.0, 500000.0, 0.0] * 2,
        num_attention_heads = 8,
        num_key_value_heads = 2,
        head_dim = 16,
        sliding_window = window,
        max_position_embeddings = 4096,
        pad_token_id = 0,
        eos_token_id = 1,
        bos_token_id = 2,
    )
    vision = dict(hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1, num_attention_heads = 2)
    media = dict(image_token_id = 120, video_token_id = 121)
    config = MuseGlimmerConfig(text_config = text, vision_config = vision, **media)
    config._attn_implementation = "sdpa"
    return MuseGlimmerForConditionalGeneration(config).eval().double()


@pytest.mark.parametrize("batch", [1, 4])
@pytest.mark.parametrize("zoo_mask", [False, True], ids = ["stand_in_mask", "zoo_mask"])
def test_muse_glimmer_flex_decode_matches_sdpa_past_the_window(flex, monkeypatch, zoo_mask, batch):
    if zoo_mask:
        zoo = pytest.importorskip("unsloth_zoo.flex_attention.decode")
        monkeypatch.setattr(FD, "decode_block_mask", zoo.decode_block_mask)
    model = _muse(32)
    ids, mask = _inputs(40, batch)
    with torch.no_grad():
        ref_seq, ref_logits = _generate(model, ids, mask, 40)
        FD.reset_stats(model)
        with _NonFlexGenerate(model):
            seq, logits = _generate(model, ids, mask, 40)
    stats = FD.stats(model)
    assert len(stats) == 8 and {s["kind"] for s in stats.values()} == {"full", "sliding"}
    assert all(s["flex"] == 39 and not s["fallback"] for s in stats.values()), stats
    assert torch.equal(seq, ref_seq)
    assert (logits - ref_logits).abs().max().item() < 1e-9


def test_muse_glimmer_takes_flex_decode_by_default(flex, monkeypatch):
    model = _muse(32)
    text = model.config.text_config
    card = lambda *c: monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device = None: c
    )
    monkeypatch.setenv(FD.ENV, "auto")
    for timed in ((8, 0), (8, 6), (8, 9), (12, 0)):
        card(*timed)
        assert FD.routable(model, text)
    card(9, 0)
    assert not FD.routable(model, text)
    monkeypatch.setenv(FD.ENV, "1")
    assert FD.routable(model, text)
    monkeypatch.setenv(FD.ENV, "auto")
    card(8, 9)
    monkeypatch.setattr(FD, "MODEL_TYPES", FD.MODEL_TYPES - {"muse_glimmer_text"})
    assert not FD.routable(model, text)
