# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""A LoRA folder saved from FastSentenceTransformer must load again, in Unsloth and in plain sentence-transformers, and must
then train, merge and pass get_peft_model without losing the trained adapter. A base config.json beside the adapter makes
Transformers >= 5.4 look for the base weights in that folder."""

import os

import pytest
import torch

pytest.importorskip("sentence_transformers")
pytest.importorskip("peft")

import transformers  # noqa: E402
from packaging.version import Version  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

from unsloth import FastSentenceTransformer  # noqa: E402

NEW = Version(transformers.__version__) >= Version("5.4.0")
TEXTS = ["a red square", "square a a red", "red"]


@pytest.fixture
def base_dir(tmp_path):
    from transformers import BertConfig, BertModel, BertTokenizerFast

    vocab = tmp_path / "vocab.txt"
    vocab.write_text(
        "\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "a", "red", "square"]),
        encoding = "utf-8",
    )
    torch.manual_seed(0)
    model = BertModel(
        BertConfig(
            vocab_size = 8,
            hidden_size = 16,
            num_hidden_layers = 1,
            num_attention_heads = 2,
            intermediate_size = 32,
            max_position_embeddings = 64,
        )
    )
    path = tmp_path / "base"
    model.save_pretrained(path)
    BertTokenizerFast(vocab_file = str(vocab)).save_pretrained(path)
    st = SentenceTransformer(str(path), device = "cpu")  # writes modules.json and the pooling folder
    st.save_pretrained(str(path))
    return str(path)


def _load(path, **kwargs):
    return FastSentenceTransformer.from_pretrained(
        path, max_seq_length = 32, dtype = torch.float32, load_in_4bit = False, device_map = "cpu", **kwargs
    )


def _add_lora(
    model,
    r = 4,
    target_modules = ("query", "value"),
):
    return FastSentenceTransformer.get_peft_model(
        model,
        r = r,
        target_modules = list(target_modules),
        lora_alpha = 8,
        lora_dropout = 0,
        bias = "none",
        use_gradient_checkpointing = False,
        task_type = "FEATURE_EXTRACTION",
    )


def _fill(model):
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_A" in name:
                param.copy_(torch.linspace(-0.5, 0.5, param.numel()).view_as(param))
            if "lora_B" in name:
                param.fill_(0.3)
    return model


def _trained(base_dir):
    return _fill(_add_lora(_load(base_dir)))


def _encode(model):
    return model.encode(TEXTS, convert_to_tensor = True).float().cpu()


def _saved(base_dir, tmp_path):
    model = _trained(base_dir)
    folder = str(tmp_path / "lora")
    model.save_pretrained(folder)
    want = _encode(model)
    assert (want - _encode(SentenceTransformer(base_dir, device = "cpu"))).abs().max() > 1e-2
    return folder, want


@pytest.mark.parametrize("for_inference", [False, True])
def test_a_saved_lora_folder_loads_again(base_dir, tmp_path, for_inference):
    folder, want = _saved(base_dir, tmp_path)
    torch.testing.assert_close(
        _encode(_load(folder, for_inference = for_inference)), want, atol = 1e-5, rtol = 1e-5
    )


def test_a_saved_lora_folder_loads_in_sentence_transformers(base_dir, tmp_path):
    folder, want = _saved(base_dir, tmp_path)
    # Older Transformers still needs the base config there (its AutoProcessor falls back to AutoConfig).
    assert os.path.isfile(os.path.join(folder, "config.json")) == (not NEW)
    torch.testing.assert_close(
        _encode(SentenceTransformer(folder, device = "cpu")), want, atol = 1e-5, rtol = 1e-5
    )


@pytest.mark.parametrize("for_inference", [False, True])
def test_a_folder_saved_with_the_base_config_loads(base_dir, tmp_path, for_inference):
    folder, want = _saved(base_dir, tmp_path)
    transformers.AutoConfig.from_pretrained(base_dir).save_pretrained(folder)
    original = transformers.AutoModel.from_pretrained
    torch.testing.assert_close(
        _encode(_load(folder, for_inference = for_inference)), want, atol = 1e-5, rtol = 1e-5
    )
    assert transformers.AutoModel.from_pretrained == original


def test_a_merged_folder_keeps_its_config(base_dir, tmp_path):
    model = _trained(base_dir)
    folder = str(tmp_path / "merged")
    model.save_pretrained_merged(folder)
    assert os.path.isfile(os.path.join(folder, "config.json"))
    torch.testing.assert_close(
        _encode(SentenceTransformer(folder, device = "cpu")), _encode(model), atol = 1e-4, rtol = 1e-4
    )


def test_a_reloaded_adapter_trains(base_dir, tmp_path):
    folder, _ = _saved(base_dir, tmp_path)
    model = _load(folder)
    trainable = [name for name, param in model.named_parameters() if param.requires_grad]
    assert len(trainable) == 4 and all("lora_" in name for name in trainable)
    model(model.preprocess(TEXTS) if hasattr(model, "preprocess") else model.tokenize(TEXTS))[
        "sentence_embedding"
    ].sum().backward()
    assert all(param.grad is not None for param in model.parameters() if param.requires_grad)


def test_a_reloaded_adapter_is_merged(base_dir, tmp_path):
    folder, want = _saved(base_dir, tmp_path)
    merged = str(tmp_path / "merged")
    _load(folder).save_pretrained_merged(merged)
    files = os.listdir(merged)
    assert "model.safetensors" in files and "adapter_config.json" not in files
    torch.testing.assert_close(
        _encode(SentenceTransformer(merged, device = "cpu")), want, atol = 1e-4, rtol = 1e-4
    )


def test_get_peft_model_keeps_a_reloaded_adapter(base_dir, tmp_path):
    folder, want = _saved(base_dir, tmp_path)
    model = _add_lora(_load(folder))
    torch.testing.assert_close(_encode(model), want, atol = 1e-5, rtol = 1e-5)
    assert sum(param.requires_grad for param in model.parameters()) == 4
    again = str(tmp_path / "again")
    model.save_pretrained(again)
    torch.testing.assert_close(_encode(_load(again)), want, atol = 1e-5, rtol = 1e-5)


@pytest.mark.parametrize("other", [dict(r = 2), dict(target_modules = ("query", "key"))])
def test_get_peft_model_refuses_other_settings_on_a_reloaded_adapter(base_dir, tmp_path, other):
    folder, _ = _saved(base_dir, tmp_path)
    with pytest.raises(TypeError, match = "already has LoRA adapters"):
        _add_lora(_load(folder), **other)


def test_get_peft_model_keeps_the_adapter_on_the_decoder_route(base_dir, monkeypatch):
    """EmbeddingGemma and Qwen3-Embedding go through FastModel, whose own check misses a feature extraction adapter."""
    import peft
    from unsloth.models import sentence_transformer as module

    def fast_model_lora(model, r, target_modules, lora_alpha, init_lora_weights, **kwargs):
        return peft.get_peft_model(
            model,
            peft.LoraConfig(
                r = r,
                target_modules = target_modules,
                lora_alpha = lora_alpha,
                init_lora_weights = init_lora_weights,
                task_type = "FEATURE_EXTRACTION",
            ),
        )

    monkeypatch.setattr(module.FastModel, "get_peft_model", staticmethod(fast_model_lora))
    model = SentenceTransformer(base_dir, device = "cpu")
    model = _fill(_add_lora(model))
    want = _encode(model)
    model = _add_lora(model)
    torch.testing.assert_close(_encode(model), want, atol = 1e-5, rtol = 1e-5)
    assert sum(param.requires_grad for param in model.parameters()) == 4
    assert model[0].auto_model.peft_config["default"].base_model_name_or_path == base_dir


def test_fast_model_refuses_a_second_lora_on_a_classifier(monkeypatch):
    """The same loss for classifiers, which FastModel wraps itself."""
    import peft
    from transformers import BertConfig, BertForSequenceClassification
    from transformers.trainer import Trainer
    from unsloth import FastModel

    def _fast_inner_training_loop(*args, **kwargs):
        raise AssertionError("nothing trains here")

    # from_pretrained patches the Trainer, and get_peft_model asks for the patch by this name.
    monkeypatch.setattr(Trainer, "_inner_training_loop", _fast_inner_training_loop)
    model = BertForSequenceClassification(
        BertConfig(
            vocab_size = 8,
            hidden_size = 16,
            num_hidden_layers = 1,
            num_attention_heads = 2,
            intermediate_size = 32,
        )
    )
    model.max_seq_length = 32
    options = dict(r = 4, target_modules = ["query", "value"], lora_alpha = 8, task_type = "SEQ_CLS")
    model = _fill(peft.get_peft_model(model, peft.LoraConfig(**options)))
    with pytest.raises(RuntimeError, match = "already added LoRA adapters"):
        FastModel.get_peft_model(model, **options)
    weights = [param for name, param in model.named_parameters() if "lora_B" in name]
    assert weights and all((weight == 0.3).all() for weight in weights)
