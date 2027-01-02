# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""encode() of an embedding model whose weights are torchao tensors, as save_pretrained_torchao exports it."""

import pytest
import torch

pytest.importorskip("sentence_transformers")
quantization = pytest.importorskip("torchao.quantization")

import transformers  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

import unsloth  # noqa: E402, F401

DEVICES = ["cpu", pytest.param("cuda", marks = pytest.mark.gpu)]


@pytest.fixture
def model(tmp_path):
    vocab = tmp_path / "vocab.txt"
    vocab.write_text(
        "\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "a", "red", "square"])
    )
    torch.manual_seed(0)
    config = transformers.BertConfig(
        vocab_size = 8,
        hidden_size = 16,
        num_hidden_layers = 3,
        num_attention_heads = 2,
        intermediate_size = 32,
    )
    transformers.BertModel(config).save_pretrained(tmp_path / "model")
    transformers.BertTokenizer(str(vocab)).save_pretrained(tmp_path / "model")
    return SentenceTransformer(str(tmp_path / "model"), device = "cpu")


@pytest.mark.parametrize("device", DEVICES)
def test_an_int8_model_encodes(model, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    texts = ["a red square", "red"]
    before = model.encode(texts, convert_to_tensor = True)
    quantization.quantize_(model[0].auto_model, quantization.Int8WeightOnlyConfig())
    query = model[0].auto_model.encoder.layer[0].attention.self.query
    assert type(query.weight).__module__.startswith("torchao.")
    for _ in range(2):  # the second call finds the model where it is
        after = model.encode(texts, convert_to_tensor = True, device = device)
        torch.testing.assert_close(after.cpu(), before, atol = 2e-2, rtol = 2e-2)
    assert query.weight.device.type == device
    assert type(query.weight).__module__.startswith("torchao.")
    assert not query.weight.is_inference()


def test_an_int8_model_moves_in_inference_mode(model):
    # Newer sentence-transformers leave inference mode in encode() themselves, so ask for the move directly.
    quantization.quantize_(model[0].auto_model, quantization.Int8WeightOnlyConfig())
    with torch.inference_mode():
        model.to("cpu")
    query = model[0].auto_model.encoder.layer[0].attention.self.query
    assert type(query.weight).__module__.startswith("torchao.")
    assert not query.weight.is_inference()


def test_only_torchao_models_leave_inference_mode(model, monkeypatch):
    modes = []
    move = torch.nn.Module._apply

    def record(self, *args, **kwargs):
        modes.append(torch.is_inference_mode_enabled())
        return move(self, *args, **kwargs)

    monkeypatch.setattr(torch.nn.Module, "_apply", record)
    weights = list(model.parameters())
    with torch.inference_mode():
        model.to("cpu")
    assert modes and all(modes)
    assert all(new is old for new, old in zip(model.parameters(), weights))
    quantization.quantize_(model[0].auto_model, quantization.Int8WeightOnlyConfig())
    modes.clear()
    with torch.inference_mode():
        model.to("cpu")
    assert modes and not any(modes)
