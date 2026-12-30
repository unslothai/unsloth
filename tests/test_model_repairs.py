# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Olmo 3 and Granite 4 without Mamba layers on every transformers (no unsloth import, no GPU)."""

import importlib.util
import pathlib

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

FILE = pathlib.Path(__file__).resolve().parents[1] / "unsloth" / "models" / "_model_repairs.py"
SMALL = {
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 64,
    "pad_token_id": 0,
    "bos_token_id": 1,
    "eos_token_id": 2,
}
YARN = {
    "rope_type": "yarn",
    "factor": 8.0,
    "original_max_position_embeddings": 64,
    "beta_fast": 32,
    "beta_slow": 1,
    "attention_factor": 1.3,
}
IDS = torch.arange(3, 43)[None]


def _repairs():
    spec = importlib.util.spec_from_file_location("_model_repairs", FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _logits(model, **kwargs):
    with torch.no_grad():
        return model(input_ids = IDS, attention_mask = torch.ones_like(IDS), **kwargs).logits


def _olmo3(
    kinds,
    scaling,
    state = None,
):
    config = transformers.Olmo3Config(
        **SMALL,
        num_hidden_layers = len(kinds),
        layer_types = kinds,
        sliding_window = 16,
        max_position_embeddings = 512,
        rope_theta = 50000.0,
        rope_scaling = dict(scaling) if scaling else None,
    )
    model = transformers.Olmo3ForCausalLM(config).float().eval()
    if state is not None:
        model.load_state_dict(state)
    return model


@pytest.fixture
def olmo3(monkeypatch):
    if not hasattr(transformers, "Olmo3Config"):
        pytest.skip(reason = "this transformers has no Olmo 3")
    from transformers.models.olmo3 import modeling_olmo3 as olmo3

    base, layer = olmo3.Olmo3PreTrainedModel, olmo3.Olmo3DecoderLayer
    # Put back after the test.
    monkeypatch.setattr(base, "post_init", base.post_init)
    monkeypatch.setattr(base, "_unsloth_repaired", False, raising = False)
    monkeypatch.setattr(layer, "forward", layer.forward)
    _repairs().repair_olmo3_sliding_rope()


def test_only_the_full_attention_layers_of_olmo3_are_scaled(olmo3):
    torch.manual_seed(0)
    for kind in ("sliding_attention", "full_attention"):
        scaled = _olmo3([kind], YARN)
        plain = _olmo3([kind], None, scaled.state_dict())
        same = torch.equal(_logits(scaled), _logits(plain))
        assert same == (kind == "sliding_attention"), kind


def test_olmo3_trains_and_generates_with_both_kinds_of_layers(olmo3):
    torch.manual_seed(0)
    model = _olmo3(["sliding_attention", "full_attention"], YARN)
    made = [
        model.generate(IDS, max_new_tokens = 8, do_sample = False, use_cache = cache)
        for cache in (True, False)
    ]
    assert torch.equal(*made)

    # Gradients through both layers, also with checkpointing.
    grads = []
    for checkpointing in (False, True):
        model.zero_grad()
        model.train()
        if checkpointing:
            model.gradient_checkpointing_enable({"use_reentrant": False})
        model(input_ids = IDS, labels = IDS).loss.backward()
        grads.append([p.grad.clone() for p in model.parameters()])
    for a, b in zip(*grads):
        torch.testing.assert_close(a, b)


def test_granite4_without_mamba_layers_runs_with_a_cache(monkeypatch):
    if not hasattr(transformers, "GraniteMoeHybridConfig"):
        pytest.skip(reason = "this transformers has no Granite 4")
    from transformers.models.granitemoehybrid import modeling_granitemoehybrid as granite

    # Put back after the test.
    model = granite.GraniteMoeHybridModel
    if hasattr(model, "_update_mamba_mask"):
        monkeypatch.setattr(model, "_update_mamba_mask", model._update_mamba_mask)
    monkeypatch.setattr(model, "_unsloth_repaired", False, raising = False)
    _repairs().repair_granite4_without_mamba()

    def build(kinds):
        torch.manual_seed(0)
        config = transformers.GraniteMoeHybridConfig(
            **SMALL,
            num_hidden_layers = len(kinds),
            layer_types = kinds,
            shared_intermediate_size = 64,
            num_local_experts = 0,
            mamba_n_heads = 4,
            mamba_d_head = 16,
            position_embedding_type = "rope",
        )
        return transformers.GraniteMoeHybridForCausalLM(config).float().eval()

    new_names = "linear_attention" in (transformers.GraniteMoeHybridConfig().layer_types or ())
    mamba, attention = (
        ("linear_attention", "full_attention") if new_names else ("mamba", "attention")
    )
    model = build([attention] * 2)
    torch.testing.assert_close(
        _logits(model, use_cache = True), _logits(model, use_cache = False), rtol = 0, atol = 0
    )
    made = [
        model.generate(IDS, max_new_tokens = 8, do_sample = False, use_cache = cache)
        for cache in (True, False)
    ]
    assert torch.equal(*made)
    # With Mamba layers the padding mask still reaches them.
    model = build([mamba, attention])
    padded = torch.cat([torch.zeros_like(IDS[:, :6]), IDS], 1)
    mask = (padded != 0).long()
    with torch.no_grad():
        out = model(input_ids = padded, attention_mask = mask).logits[:, 6:]
        lost = model(input_ids = padded, attention_mask = torch.ones_like(mask)).logits[:, 6:]
    assert not torch.allclose(out, lost)
