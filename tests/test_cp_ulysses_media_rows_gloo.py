# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Ulysses context parallelism on Qwen2-VL / Qwen2.5-VL image batches: 2 gloo ranks vs 1 process, loss and grads."""

import importlib
import inspect
import os

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

import unsloth  # noqa: F401
from unsloth import context_parallel as cp
from unsloth.utils import attention_dispatch as ad

transformers = pytest.importorskip("transformers")
generic = importlib.import_module("tests.test_cp_ulysses_generic_gloo")

IMAGE = 90
VOCAB = 96
GRID = (1, 4, 4)


def _model(kind, lora = False):
    if kind == "qwen2_5_vl":
        try:
            from transformers import Qwen2_5_VLConfig as Config
            from transformers import Qwen2_5_VLForConditionalGeneration as Model
        except ImportError as e:
            pytest.skip(reason = f"this transformers has no Qwen2.5-VL: {e}")
        vision = dict(
            depth = 2,
            hidden_size = 16,
            intermediate_size = 32,
            num_heads = 2,
            in_channels = 3,
            patch_size = 2,
            spatial_merge_size = 2,
            temporal_patch_size = 2,
            out_hidden_size = 32,
            window_size = 4,
            fullatt_block_indexes = [1],
        )
    else:
        try:
            from transformers import Qwen2VLConfig as Config
            from transformers import Qwen2VLForConditionalGeneration as Model
        except ImportError as e:
            pytest.skip(reason = f"this transformers has no Qwen2-VL: {e}")
        vision = dict(
            depth = 1,
            embed_dim = 16,
            hidden_size = 32,
            mlp_ratio = 2,
            num_heads = 2,
            in_channels = 3,
            patch_size = 2,
            spatial_merge_size = 2,
            temporal_patch_size = 2,
        )
    text = dict(
        vocab_size = VOCAB,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        rope_scaling = {"type": "mrope", "mrope_section": [1, 1, 2]},
        use_cache = False,
        pad_token_id = 0,
    )
    config = Config(
        text_config = text,
        vision_config = vision,
        image_token_id = IMAGE,
        video_token_id = IMAGE + 1,
        vision_start_token_id = IMAGE + 2,
        **text,
    )
    torch.manual_seed(0)
    model = Model(config)
    for sub in (model.config, getattr(model.config, "text_config", None)):
        if sub is not None:
            sub._attn_implementation = "sdpa"
    model = model.double().train()
    if lora:
        peft = pytest.importorskip("peft")
        # Random A and B (default init zeroes B), so both adapters get gradients.
        config = peft.LoraConfig(
            r = 4,
            target_modules = r".*(self_attn\.(q|v)_proj|merger\.mlp\.0)",
            init_lora_weights = False,
        )
        torch.manual_seed(2)
        model = peft.get_peft_model(model, config)
    return model


def _batch(
    seq,
    starts,
    pad_row1 = 0,
    video = False,
):
    g = torch.Generator().manual_seed(1)
    token = IMAGE + 1 if video else IMAGE
    grid_thw = (2, 4, 4) if video else GRID
    span = grid_thw[0] * grid_thw[1] * grid_thw[2] // 4
    ids = torch.randint(1, IMAGE, (len(starts), seq), generator = g)
    for row, start in enumerate(starts):
        ids[row, start - 1] = IMAGE + 2
        ids[row, start : start + span] = token
    mask = torch.ones_like(ids)
    if pad_row1:
        mask[1, -pad_row1:] = 0
        ids[1, -pad_row1:] = 0
    labels = ids.clone()
    labels[(labels >= IMAGE) | (mask == 0)] = -100
    labels[labels % 5 == 0] = -100
    t, h, w = grid_thw
    pixels = torch.randn(len(starts) * t * h * w, 3 * 2 * 2 * 2, generator = g).double()
    grid = torch.tensor([grid_thw] * len(starts))
    if video:
        media = dict(pixel_values_videos = pixels, video_grid_thw = grid)
    else:
        media = dict(pixel_values = pixels, image_grid_thw = grid)
    return ids, mask, labels, media


def _loss(logits, shift_labels, count):
    return (
        F.cross_entropy(
            logits.flatten(0, 1), shift_labels.flatten(), ignore_index = -100, reduction = "sum"
        )
        / count
    )


CASES = {
    "seam": (16, (6, 2), 3),
    "odd": (15, (6, 9), 0),
    "video": (16, (4, 2), 2),
}


def _worker(rank, world, out_dir, kind, case):
    ad.HAS_FLASH_ATTENTION = False
    ad.HAS_XFORMERS = False
    assert os.path.realpath(cp.__file__).startswith(
        os.path.realpath(os.path.dirname(os.path.dirname(__file__)))
    ), cp.__file__
    model = _model(kind.removesuffix("_lora"), lora = kind.endswith("_lora"))
    seq, starts, pad_row1 = CASES[case]
    ids, mask, labels, media = _batch(seq, starts, pad_row1, video = case == "video")
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if "mm_token_type_ids" in inspect.signature(type(base).forward).parameters:
        # transformers 5 needs the processor's token types for M-RoPE (1 = image, 2 = video).
        media["mm_token_type_ids"] = ids.eq(IMAGE).int() + 2 * ids.eq(IMAGE + 1).int()
    shift = F.pad(labels, (0, 1), value = -100)[:, 1:]
    count = shift.ne(-100).sum()
    ref_loss = _loss(
        model(input_ids = ids, attention_mask = mask, use_cache = False, **media).logits,
        shift,
        count,
    )
    ref_loss.backward()
    reference = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none = True)

    manager = generic._manager(world, rank)
    manager.attach_attention_hooks(model)
    strided = []

    def _strides(_module, _args, kwargs):
        # Compiled decoders assert contiguous inputs_embeds (assert_size_stride on GPU).
        strided.extend(k for k, v in kwargs.items() if torch.is_tensor(v) and not v.is_contiguous())

    for language_model in cp._media_language_models(base):
        language_model.register_forward_pre_hook(_strides, with_kwargs = True)
    inputs = {
        "input_ids": ids.clone(),
        "attention_mask": mask.clone(),
        "labels": labels.clone(),
        **media,
    }
    before = getattr(cp, "_MEDIA_CP_SHARDS", [0])[0]
    with manager.apply(inputs):
        assert "position_ids" not in inputs
        out = model(
            input_ids = inputs["input_ids"],
            attention_mask = inputs["attention_mask"],
            use_cache = False,
            **{name: inputs[name] for name in media},
        )
        local = out.logits.shape[1]
        loss = _loss(out.logits, inputs["shift_labels"], count)
        loss.backward()
        # The model's own loss, as SFTTrainer calls it; float32 upcast, hence the looser tolerance.
        with torch.no_grad():
            own = model(**inputs, use_cache = False, num_items_in_batch = count).loss
        torch.testing.assert_close(own.double(), loss.detach(), rtol = 1e-6, atol = 1e-6)
    assert cp._MEDIA_CP_SHARDS[0] - before == 2
    assert not strided, strided
    padded = seq + (-seq) % world
    assert local == padded // world, (local, padded)
    total = loss.detach().clone()
    dist.all_reduce(total)
    torch.testing.assert_close(total, ref_loss.detach(), rtol = 1e-10, atol = 1e-12)
    checked = towers = 0
    worst = 0.0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        grad = torch.zeros_like(param) if param.grad is None else param.grad.clone()
        dist.all_reduce(grad)
        want = reference.get(name, torch.zeros_like(param))
        # Qwen2.5-VL vision rotary is float32 even in float64: tower grads carry that rounding.
        torch.testing.assert_close(
            grad,
            want,
            rtol = 1e-6,
            atol = 1e-9 * max(1.0, float(want.abs().max())),
            msg = lambda report, name = name: f"{name}: {report}",
        )
        worst = max(worst, float((grad - want).abs().max()))
        checked += 1
        towers += "visual" in name and bool(want.abs().max() > 0)
    want_checked = 8 if kind.endswith("_lora") else 20
    assert checked >= want_checked and towers >= 2, (checked, towers)
    if rank == 0:
        with open(os.path.join(out_dir, "ok"), "w") as f:
            f.write(
                f"{kind} {case}: loss {float(ref_loss):.10f} cp {float(total):.10f} params {checked} "
                f"tower params with grads {towers} max grad diff {worst:.3e}\n"
            )


@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("kind", ["qwen2_5_vl", "qwen2_vl", "qwen2_5_vl_lora"])
def test_image_rows_match_one_process(tmp_path, kind, case):
    model = _model(kind.removesuffix("_lora"), lora = kind.endswith("_lora"))
    assert cp._generic_hf_attention(model)
    cp._check_cp_model(model, 2, "ulysses")
    generic._spawn(_worker, 2, str(tmp_path), kind, case)
    print((tmp_path / "ok").read_text())


def _refusal(manager, inputs):
    with pytest.raises(ValueError, match = "image / video"):
        manager._prepare_inputs(inputs)


def test_media_rows_refused_without_support(monkeypatch):
    model = _model("qwen2_5_vl")
    ids, mask, labels, media = _batch(16, (6, 2))
    batch = lambda: dict(input_ids = ids.clone(), labels = labels.clone(), **media)
    ring = generic._manager(2, 0)
    ring.backend = "ring"
    _refusal(ring, batch())
    plain = generic._manager(2, 0)
    _refusal(plain, batch())
    manager = generic._manager(2, 0)
    manager.attach_attention_hooks(model)
    _refusal(manager, {**batch(), "input_features": torch.zeros(1, 2)})
    _refusal(manager, {**batch(), "position_ids": torch.zeros(3, 2, 16, dtype = torch.long)})
    _refusal(manager, {**batch(), "packed_seq_lengths": torch.tensor([16])})
    monkeypatch.setenv("UNSLOTH_CP_MEDIA", "0")
    _refusal(manager, batch())
    monkeypatch.delenv("UNSLOTH_CP_MEDIA")
    inputs = batch()
    manager._prepare_inputs(inputs)
    assert "position_ids" not in inputs and inputs["input_ids"].shape[1] == 16
