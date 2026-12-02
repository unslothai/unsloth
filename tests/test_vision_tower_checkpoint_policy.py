# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
# UNSLOTH_VISION_GRADIENT_CHECKPOINTING=0 keeps the vision tower's activations (one tower block forward per step
# instead of forward + recompute) while the decoder stays checkpointed; gradients are unchanged.

import pytest
import torch

import unsloth  # noqa: F401  (must precede transformers)

transformers = pytest.importorskip("transformers")
Qwen2_5_VLConfig = getattr(transformers, "Qwen2_5_VLConfig", None)
Qwen2_5_VLForConditionalGeneration = getattr(
    transformers, "Qwen2_5_VLForConditionalGeneration", None
)
if Qwen2_5_VLConfig is None:
    pytest.skip(reason = "this transformers build has no Qwen2.5-VL classes", allow_module_level = True)


def _tiny_model():
    torch.manual_seed(0)
    config = Qwen2_5_VLConfig(
        text_config = dict(
            vocab_size = 256,
            hidden_size = 32,
            intermediate_size = 64,
            num_hidden_layers = 2,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            rope_scaling = {"type": "mrope", "mrope_section": [1, 1, 2]},
        ),
        vision_config = dict(
            depth = 2,
            hidden_size = 32,
            intermediate_size = 64,
            num_heads = 4,
            out_hidden_size = 32,
            patch_size = 14,
            spatial_merge_size = 2,
            temporal_patch_size = 2,
            window_size = 56,
            fullatt_block_indexes = [1],
        ),
        image_token_id = 250,
        video_token_id = 251,
        vision_start_token_id = 252,
        vision_end_token_id = 253,
        vocab_size = 256,
        hidden_size = 32,
    )
    config._attn_implementation = "eager"
    return Qwen2_5_VLForConditionalGeneration(config).float()


def _batch():
    torch.manual_seed(1)
    grid = torch.tensor([[1, 4, 4]])
    n_tokens = int(grid.prod()) // 4
    ids = torch.cat(
        [torch.tensor([1, 2, 252]), torch.full((n_tokens,), 250), torch.tensor([253, 5, 6, 7])]
    )[None]
    pixel_values = torch.randn(int(grid.prod()), 3 * 2 * 14 * 14)
    return dict(
        input_ids = ids,
        attention_mask = torch.ones_like(ids),
        pixel_values = pixel_values,
        image_grid_thw = grid,
        labels = ids.clone(),
    )


def _tower_blocks(model):
    return [m for n, m in model.named_modules() if n.endswith("visual.blocks.0")]


def _step(model):
    from unsloth.models.vision import FastBaseModel

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
    FastBaseModel.for_training(model)
    # A trainer re-arms checkpointing after for_training (Trainer.train's gradient_checkpointing_enable).
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
    model.train()
    calls = {"tower": 0, "decoder": 0}
    block = _tower_blocks(model)[0]
    layer = [m for n, m in model.named_modules() if n.endswith("language_model.layers.0")][0]
    # Count checkpointed calls: each one is a forward whose activations are dropped and recomputed in backward.
    for key, module in (("tower", block), ("decoder", layer)):

        def counted(
            *args,
            _key = key,
            _func = module._gradient_checkpointing_func,
            **kwargs,
        ):
            calls[_key] += 1
            return _func(*args, **kwargs)

        module._gradient_checkpointing_func = counted
    model.zero_grad(set_to_none = True)
    loss = model(**_batch()).loss
    loss.backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    return calls, loss.detach(), grads


def test_tower_keeps_activations_when_asked(monkeypatch):
    monkeypatch.delenv("UNSLOTH_VISION_GRADIENT_CHECKPOINTING", raising = False)
    default_calls, default_loss, default_grads = _step(_tiny_model())
    assert default_calls == {"tower": 1, "decoder": 1}, default_calls  # both checkpointed

    monkeypatch.setenv("UNSLOTH_VISION_GRADIENT_CHECKPOINTING", "0")
    calls, loss, grads = _step(_tiny_model())
    assert calls == {
        "tower": 0,
        "decoder": 1,
    }, calls  # tower keeps activations, decoder still checkpointed
    assert torch.equal(loss, default_loss)
    assert grads.keys() == default_grads.keys()
    for name in grads:
        torch.testing.assert_close(grads[name], default_grads[name], rtol = 0, atol = 1e-6, msg = name)


def test_policy_survives_rearming_and_counts(monkeypatch):
    monkeypatch.setenv("UNSLOTH_VISION_GRADIENT_CHECKPOINTING", "0")
    from unsloth.models import vision

    model = _tiny_model()
    before = vision.VISION_TOWER_GC_STATS["modules"]
    switched = vision.apply_vision_tower_checkpoint_policy(model)
    assert switched > 0 and vision.VISION_TOWER_GC_STATS["modules"] == before + switched
    assert vision.apply_vision_tower_checkpoint_policy(model) == 0  # idempotent
    model.gradient_checkpointing_enable()
    for name, module in model.named_modules():
        if "visual" in name.split(".") and hasattr(module, "gradient_checkpointing"):
            assert module.gradient_checkpointing is False, name
            assert getattr(type(module), "_unsloth_keeps_activations", False), name
        elif name.endswith("language_model.layers.0"):
            assert module.gradient_checkpointing is True
    block = _tower_blocks(model)[0]
    assert (
        type(block).__name__ == type(block).__mro__[1].__name__
    )  # same class name for logs and name checks


def test_policy_survives_pickle_and_deepcopy(monkeypatch):
    import copy
    import io
    from unsloth.models import vision

    monkeypatch.setenv("UNSLOTH_VISION_GRADIENT_CHECKPOINTING", "0")
    model = _tiny_model()
    vision.apply_vision_tower_checkpoint_policy(model)
    buffer = io.BytesIO()
    torch.save(model, buffer)
    buffer.seek(0)
    for clone in (torch.load(buffer, weights_only = False), copy.deepcopy(model)):
        clone.gradient_checkpointing_enable()
        block = _tower_blocks(clone)[0]
        assert getattr(type(block), "_unsloth_keeps_activations", False)
        assert block.gradient_checkpointing is False
        assert type(block) is type(_tower_blocks(model)[0])
        for (name, a), b in zip(model.state_dict().items(), clone.state_dict().values()):
            assert torch.equal(a, b), name
