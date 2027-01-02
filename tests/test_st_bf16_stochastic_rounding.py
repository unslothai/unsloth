# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import pytest
from real_accelerator import has_real_accelerator

torch = pytest.importorskip("torch")
pytest.importorskip("sentence_transformers")

# FastModel reads device properties even with device_map = "cpu".
needs_accelerator = pytest.mark.skipif(
    not has_real_accelerator(), reason = "the loader needs an accelerator"
)
DECODER = "trl-internal-testing/tiny-Qwen3ForCausalLM"


def _encoder(path):
    from transformers import BertConfig, BertModel, BertTokenizerFast

    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "a", "red", "square"]
    vocab = path / "vocab.txt"
    vocab.write_text("\n".join(words), encoding = "utf-8")
    config = BertConfig(
        vocab_size = len(words),
        hidden_size = 16,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        intermediate_size = 32,
        max_position_embeddings = 64,
    )
    BertModel(config).save_pretrained(path)
    BertTokenizerFast(vocab_file = str(vocab)).save_pretrained(path)
    return str(path)


@pytest.fixture(params = ["encoder", pytest.param("decoder", marks = needs_accelerator)])
def load(request, tmp_path, monkeypatch):
    from transformers import Trainer
    from unsloth import FastSentenceTransformer
    from unsloth.models import sentence_transformer

    monkeypatch.setattr(sentence_transformer, "is_bfloat16_supported", lambda *args: True)
    monkeypatch.delenv("UNSLOTH_BF16_STOCHASTIC_ROUNDING", raising = False)
    # Another load in this process may have patched the Trainer already.
    create_scheduler = Trainer.create_scheduler
    monkeypatch.setattr(
        Trainer, "create_scheduler", getattr(create_scheduler, "__wrapped__", create_scheduler)
    )
    name = _encoder(tmp_path) if request.param == "encoder" else DECODER

    def load(
        full_finetuning = True,
        dtype = torch.bfloat16,
        lora = None,
        **peft_kwargs,
    ):
        model = FastSentenceTransformer.from_pretrained(
            name,
            max_seq_length = 32,
            dtype = dtype,
            device_map = "cpu",
            full_finetuning = full_finetuning,
        )
        assert getattr(model, "_unsloth_fast_encoder", False) == (request.param == "encoder")
        if lora is False or (lora is None and full_finetuning):
            return model
        targets = ["query", "value"] if request.param == "encoder" else ["q_proj", "v_proj"]
        return FastSentenceTransformer.get_peft_model(
            model, r = 4, lora_alpha = 8, target_modules = targets, **peft_kwargs
        )

    return load


def _rounded(model, path):
    """(ids of the weights stepped with stochastic rounding, trained parameters)"""
    from datasets import Dataset
    from sentence_transformers import (
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
    )
    from sentence_transformers.losses import MultipleNegativesRankingLoss

    trainer = SentenceTransformerTrainer(
        model = model,
        args = SentenceTransformerTrainingArguments(
            output_dir = str(path / "out"),
            max_steps = 2,
            per_device_train_batch_size = 2,
            learning_rate = 1e-5,
            optim = "adamw_torch",
            report_to = "none",
            save_strategy = "no",
            use_cpu = True,
        ),
        train_dataset = Dataset.from_dict(
            {"anchor": ["a red", "a square"], "positive": ["red", "square"]}
        ),
        loss = MultipleNegativesRankingLoss(model),
    )
    trainer.train()
    optimizer = trainer.optimizer
    while hasattr(optimizer, "optimizer"):
        optimizer = optimizer.optimizer
    trained = [p for p in model.parameters() if p.requires_grad]
    return set(getattr(optimizer, "_unsloth_sr_index", ())), trained


def test_full_finetuning_rounds_every_bf16_weight(load, tmp_path):
    rounded, trained = _rounded(load(), tmp_path)
    bf16 = {id(p) for p in trained if p.dtype == torch.bfloat16}  # a decoder's norms stay float32
    assert bf16 and rounded == bf16


@pytest.mark.parametrize("load", ["encoder"], indirect = True)  # FastModel freezes a decoder here
def test_full_finetuning_without_the_flag_is_rounded(load, tmp_path):
    rounded, trained = _rounded(load(full_finetuning = False, lora = False), tmp_path)
    bf16 = {id(p) for p in trained if p.dtype == torch.bfloat16}
    assert bf16 and rounded == bf16


def test_lora_rounds_its_bf16_modules_to_save(load, tmp_path, request):
    encoder = request.node.callspec.params["load"] == "encoder"
    saved = ["word_embeddings" if encoder else "embed_tokens"]
    rounded, trained = _rounded(load(full_finetuning = False, modules_to_save = saved), tmp_path)
    bf16 = {id(p) for p in trained if p.dtype == torch.bfloat16}
    assert bf16 and rounded == bf16


def test_float32_full_finetuning_is_not_rounded(load, tmp_path):
    rounded, trained = _rounded(load(dtype = torch.float32), tmp_path)
    assert trained and all(p.dtype == torch.float32 for p in trained)
    assert not rounded


def test_float32_lora_adapters_are_not_rounded(load, tmp_path):
    rounded, trained = _rounded(load(full_finetuning = False), tmp_path)
    assert trained and all(p.dtype == torch.float32 for p in trained)
    assert not rounded


def test_environment_variable_turns_the_rounding_off(load, tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_BF16_STOCHASTIC_ROUNDING", "0")
    rounded, trained = _rounded(load(), tmp_path)
    assert any(p.dtype == torch.bfloat16 for p in trained)
    assert not rounded
