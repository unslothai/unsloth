# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""FP8 / NVFP4 checkpoints with a `kv_cache_scheme` (Qwen3.6, Qwen3.8): training rounds no key or value to 8 bits,
inference rounds them as before, and the saved config still names the scheme."""

import json
import os
import sys

import pytest
import torch

import unsloth  # noqa: F401

pytest.importorskip("compressed_tensors")
kvcache = pytest.importorskip("compressed_tensors.modeling.kvcache")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _nvfp4_fixtures import _FP8_ACT, _FP8_W, fp8_channel_tensors  # noqa: E402

LAYERS = 2


@pytest.fixture
def checkpoint(tmp_path):
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, LlamaConfig

    config = LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 32,
        num_hidden_layers = LAYERS,
        num_attention_heads = 2,
        num_key_value_heads = 2,
    )
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(config)
    tensors = {name: value.clone() for name, value in model.state_dict().items()}
    for layer in range(LAYERS):
        prefix = f"model.layers.{layer}.self_attn"
        for leaf in ("q_proj", "k_proj", "v_proj", "o_proj"):
            weight, scale = fp8_channel_tensors(tensors[f"{prefix}.{leaf}.weight"])
            tensors[f"{prefix}.{leaf}.weight"] = weight
            tensors[f"{prefix}.{leaf}.weight_scale"] = scale
        for scale in ("k_scale", "v_scale"):
            tensors[f"{prefix}.{scale}"] = torch.full((1,), 0.02)
    save_file(tensors, tmp_path / "model.safetensors", metadata = {"format": "pt"})
    saved = config.to_dict()
    saved["architectures"] = ["LlamaForCausalLM"]
    saved["quantization_config"] = {
        "config_groups": {
            "group_0": {"targets": [r"re:.*self_attn\.(q|k|v|o)_proj$"], "weights": _FP8_W}
        },
        "format": "float-quantized",
        "ignore": ["lm_head"],
        "kv_cache_scheme": dict(
            _FP8_ACT, dynamic = False, observer = "static_minmax", strategy = "tensor"
        ),
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
    }
    (tmp_path / "config.json").write_text(json.dumps(saved))
    return tmp_path


@pytest.fixture
def roundings(monkeypatch):
    calls, real = [], kvcache.forward_quantize

    def counted(module, value, name, args):
        calls.append(name)
        return real(module, value, name, args)

    monkeypatch.setattr(kvcache, "forward_quantize", counted)
    monkeypatch.delenv("UNSLOTH_COMPRESSED_TENSORS_KV_CACHE_QUANT", raising = False)
    return calls


def _load(folder):
    from transformers import AutoModelForCausalLM

    model, info = AutoModelForCausalLM.from_pretrained(folder, output_loading_info = True)
    assert not info["missing_keys"] and not info["unexpected_keys"], info
    return model


def _step(model, use_cache = False):
    ids = torch.arange(1, 9).view(1, 8)
    model.train()
    model.get_input_embeddings().weight.requires_grad_(True)
    out = model(input_ids = ids, labels = ids, use_cache = use_cache)
    out.loss.backward()
    return out


def test_training_rounds_no_keys_or_values(checkpoint, roundings, monkeypatch):
    model = _load(checkpoint)
    loss = _step(model).loss.item()
    assert not roundings
    monkeypatch.setenv("UNSLOTH_COMPRESSED_TENSORS_KV_CACHE_QUANT", "1")
    assert _step(model).loss.item() != loss
    assert len(roundings) == 2 * LAYERS, "the check above can fail: this is what every step did"


def test_a_cache_asked_for_in_training_is_filled(checkpoint, roundings):
    cache = _step(_load(checkpoint), use_cache = True).past_key_values
    assert cache.get_seq_length() == 8 and not roundings


def test_inference_after_training_is_unchanged(checkpoint, roundings, monkeypatch):
    model, ids = _load(checkpoint), torch.arange(1, 9).view(1, 8)

    def infer():
        roundings.clear()
        model.eval()
        with torch.no_grad():
            tokens = model.generate(ids, max_new_tokens = 4, do_sample = False)
            return tokens, model(ids).logits, len(roundings)

    before = infer()
    _step(model)
    after = infer()
    # The library's own hook, as it ran before this fix.
    for layer in model.model.layers:
        hooks = layer.self_attn._forward_pre_hooks
        for key, hook in hooks.items():
            hooks[key] = getattr(hook, "__wrapped__", hook)
    library = infer()
    for tokens, logits, count in (before, after):
        assert torch.equal(tokens, library[0]) and torch.equal(logits, library[1])
        assert count == library[2] > 0


def test_the_saved_config_keeps_the_scheme(checkpoint, roundings, tmp_path):
    model = _load(checkpoint)
    _step(model)
    scheme = json.loads((checkpoint / "config.json").read_text())["quantization_config"]
    model.config.save_pretrained(tmp_path / "saved")
    saved = json.loads((tmp_path / "saved" / "config.json").read_text())["quantization_config"]
    for key in ("num_bits", "type", "strategy"):
        assert saved["kv_cache_scheme"][key] == scheme["kv_cache_scheme"][key]
