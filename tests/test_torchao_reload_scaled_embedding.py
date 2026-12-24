# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A Gemma model with a torchao-quantized embedding (what an int8-int4 / phone-deployment QAT export holds) must load
with its embedding scale: transformers 5 left the buffer as uninitialized memory, without an error."""

import pytest
import torch

pytest.importorskip("torchao.quantization")

import transformers
import unsloth  # noqa: F401
from torchao.quantization import IntxWeightOnlyConfig, ModuleFqnToConfig
from torchao.quantization.granularity import PerAxis

HIDDEN = 64


def _gemma():
    torch.manual_seed(0)
    config = transformers.Gemma3TextConfig(
        vocab_size = 256, hidden_size = HIDDEN, intermediate_size = 128, num_hidden_layers = 1,
        num_attention_heads = 2, num_key_value_heads = 1, head_dim = 32, tie_word_embeddings = False,
    )  # fmt: skip
    return transformers.Gemma3ForCausalLM(config).eval()


def _quantization():
    int8 = IntxWeightOnlyConfig(weight_dtype = torch.int8, granularity = PerAxis(0))
    return transformers.TorchAoConfig(
        quant_type = ModuleFqnToConfig({"model.embed_tokens": int8}),
        include_input_output_embeddings = True,
        modules_to_not_convert = [],
    )


def _dirty_allocations(monkeypatch):
    """Uninitialized memory is often zero in a fresh process; make it visibly wrong."""
    original = torch.empty_like

    def empty_like(tensor, *args, **kwargs):
        out = original(tensor, *args, **kwargs)
        return out.fill_(-3.0) if out.is_floating_point() and not out.is_meta else out

    monkeypatch.setattr(torch, "empty_like", empty_like)


def _check(model, reference, ids):
    embedding = model.get_input_embeddings()
    assert type(embedding.weight.data).__name__ == "IntxUnpackedToInt8Tensor"
    assert float(embedding.embed_scale) == HIDDEN**0.5
    with torch.no_grad():
        logits = model(input_ids = ids).logits
    assert (logits - reference).abs().max() < 0.05 * reference.abs().max()


def test_quantized_on_load_then_saved_and_reloaded(tmp_path, monkeypatch):
    model = _gemma()
    ids = torch.randint(0, 256, (2, 12))
    with torch.no_grad():
        reference = model(input_ids = ids).logits
    model.save_pretrained(tmp_path / "base")
    _dirty_allocations(monkeypatch)
    load = transformers.AutoModelForCausalLM.from_pretrained
    model = load(tmp_path / "base", quantization_config = _quantization())
    _check(model, reference, ids)
    weight = model.model.layers[0].self_attn.q_proj.weight
    # transformers 4 saves torchao tensors only as pickles; transformers 5 ignores the argument.
    model.save_pretrained(tmp_path / "quantized", safe_serialization = False)
    reloaded = load(tmp_path / "quantized")
    _check(reloaded, reference, ids)
    assert torch.equal(reloaded.model.layers[0].self_attn.q_proj.weight, weight)
