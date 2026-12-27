# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""DPO on text rows reads a shared prompt once on vision models too."""

import inspect
import random
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_dpo_prefix_share as pairs  # noqa: E402
import test_prefix_grouper_vision_text_models as vision  # noqa: E402

dps, pgk = pairs.dps, pairs.pgk
CUDA = torch.device("cuda")


@pytest.fixture(autouse = True)
def _small_batches_share(monkeypatch):
    for name, value in (("", "1"), ("_TOKR", "1.0"), ("_MIN_SAVED", "0"), ("_VERIFY", "1")):
        monkeypatch.setenv(f"UNSLOTH_DPO_PREFIX_SHARE{name}", value)
    if vision.shared.CUDA:
        yield
        return
    kernel = pgk.flex_shared_prefix_attention
    monkeypatch.setattr(pgk, "_COMPILE_CHECK_ON", False)
    monkeypatch.setattr(
        pgk,
        "flex_shared_prefix_attention",
        lambda *args, **kwargs: kernel(*args, **{**kwargs, "compiled": False}),
    )
    with torch.compiler.set_stance("force_eager"):
        yield


def _logits(model, ids, mask, shared, **pictures):
    backbone = dps._rows_backbone_of(model)
    setattr(backbone, dps._STATE, dps._HookState(model) if shared else None)
    hooks = [
        backbone.register_forward_pre_hook(dps._pre_hook, with_kwargs = True),
        backbone.register_forward_hook(dps._post_hook, with_kwargs = True),
    ]
    try:
        out = model(input_ids = ids, attention_mask = mask, use_cache = False, **pictures)
        return out.logits[mask.bool()]
    finally:
        setattr(backbone, dps._STATE, None)
        for hook in hooks:
            hook.remove()


def _pairs(prompt = 24):
    rng = random.Random(3)
    rows = [
        [pairs._rand_tokens(rng, n) for n in lengths] for lengths in ((prompt, 17), (6, 9), (8, 5))
    ]
    ids, mask, _ = pairs._batch(*rows)
    return ids.to(vision.shared.DEVICE), mask.to(vision.shared.DEVICE)


@pytest.mark.parametrize("family", vision.FAMILIES)
def test_logits_match_rows_read_alone(family):
    model = vision._model(family)
    assert dps._model_eligible(model, CUDA)
    assert dps._layer_params(model) > 0
    ids, mask = _pairs()
    engaged = dps.ENGAGED_COUNT
    with torch.no_grad():
        alone, shared = (_logits(model, ids, mask, on) for on in (False, True))
    assert dps.ENGAGED_COUNT == engaged + 1
    assert (shared - alone).abs().max() < 1e-3


def test_rows_past_the_window_are_read_alone():
    model = vision._model("muse_glimmer", sliding_window = 16)
    assert dps._model_eligible(model, CUDA)
    ids, mask = _pairs()
    engaged = dps.ENGAGED_COUNT
    with torch.no_grad():
        shared = _logits(model, ids, mask, True)
        assert torch.equal(shared, _logits(model, ids, mask, False))
    assert dps.ENGAGED_COUNT == engaged


def test_a_qwen4_pair_past_its_attention_budget_is_read_alone():
    config = pairs.types.SimpleNamespace(indexer_budget = 2048, indexer_compress_ratio = 4)
    assert dps._shared_segment_cap(pairs.types.SimpleNamespace(config = config)) == 2051
    config.sliding_window = 512
    assert dps._shared_segment_cap(pairs.types.SimpleNamespace(config = config)) == 512


def test_a_batch_with_a_picture_is_read_alone_and_the_next_text_batch_is_shared():
    model = vision._model("qwen3_vl")
    image = 120
    model.config.image_token_id = image
    ids, mask = _pairs()
    seen = ids.clone()
    seen[[0, 3], 3:7] = image  # rows 0 and 3 are one pair, the other two pairs are text
    pictures = dict(
        pixel_values = torch.randn(16, 3 * 2 * 16 * 16).repeat(2, 1).to(ids.device),
        image_grid_thw = torch.tensor([[1, 4, 4]] * 2, device = ids.device),
    )
    if "mm_token_type_ids" in inspect.signature(type(model.model).forward).parameters:
        pictures["mm_token_type_ids"] = (seen == image).long()
    with torch.no_grad():
        text = _logits(model, ids, mask, False)
        alone = _logits(model, seen, mask, False, **pictures)
        assert not torch.equal(alone, _logits(model, seen, mask, False))
        engaged = dps.ENGAGED_COUNT
        assert torch.equal(_logits(model, seen, mask, True, **pictures), alone)
        assert dps.ENGAGED_COUNT == engaged
        assert (_logits(model, ids, mask, True) - text).abs().max() < 1e-3
        assert dps.ENGAGED_COUNT == engaged + 1


def test_pictures_are_not_shared():
    assert dps._unknown_kwarg_set({"pixel_values": torch.ones(1), "vision_feature_layer": -1})
    assert not dps._unknown_kwarg_set({"pixel_values": None, "vision_feature_layer": -1})
