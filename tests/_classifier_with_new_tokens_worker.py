# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "version_compat"))
from test_trl_fake_train_cpu import _cpu_only_torch, _require_stack  # noqa: E402, F401
import _zoo_aggressive_cuda_spoof as _spoof  # noqa: E402

# conftest undoes the harness's spoof after the first file that loads it.
_spoof.apply()

TINY = "trl-internal-testing/tiny-Qwen3ForCausalLM"
TOKEN = "<|quality|>"


def _load(name):
    from unsloth import FastLanguageModel
    return FastLanguageModel.from_pretrained(
        str(name),
        max_seq_length = 64,
        dtype = torch.float32,
        load_in_4bit = False,
        num_labels = 2,
        device_map = {"": "cpu"},
        use_gradient_checkpointing = False,
    )


@pytest.mark.parametrize("tied", [False, True])
def test_a_classifier_trains_its_new_token(tied, tmp_path, monkeypatch):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from unsloth import FastLanguageModel, add_new_tokens
    from unsloth.models import llama

    monkeypatch.setattr(llama, "get_current_device", lambda: "cpu")
    base = tmp_path / "base"
    lm = AutoModelForCausalLM.from_pretrained(TINY, dtype = torch.float32)
    lm.config.tie_word_embeddings = tied
    if not tied:
        lm.lm_head.weight = torch.nn.Parameter(lm.lm_head.weight.detach().clone())
    lm.save_pretrained(str(base))
    AutoTokenizer.from_pretrained(TINY).save_pretrained(str(base))

    model, tokenizer = _load(base)
    model.config.pad_token_id = tokenizer.pad_token_id
    add_new_tokens(model, tokenizer, [TOKEN])
    model = FastLanguageModel.get_peft_model(
        model,
        r = 4,
        lora_alpha = 4,
        target_modules = ["q_proj", "v_proj"],
        use_gradient_checkpointing = False,
    )
    assert "lm_head" not in model.peft_config["default"].modules_to_save

    token = tokenizer.convert_tokens_to_ids(TOKEN)
    before = model.get_input_embeddings().weight[token].detach().clone()
    score = model.get_base_model().score
    score_before = score.weight.detach().clone()
    batch = tokenizer([f"good{TOKEN}", f"very bad{TOKEN}"], return_tensors = "pt", padding = True)
    labels = torch.tensor([1, 0])
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr = 1e-2)
    for _ in range(3):
        model(**batch, labels = labels).loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    assert not torch.equal(before, model.get_input_embeddings().weight[token])
    assert not torch.equal(score_before, score.weight)

    model.save_pretrained(str(tmp_path / "lora"))
    tokenizer.save_pretrained(str(tmp_path / "lora"))
    reloaded, _ = _load(tmp_path / "lora")
    with torch.no_grad():
        want, got = model.eval()(**batch).logits, reloaded.eval()(**batch).logits
    torch.testing.assert_close(got, want)


def _train_a_new_token(repo, kind, tmp_path):
    import transformers
    from unsloth import FastModel, add_new_tokens

    auto = getattr(transformers, kind)
    classify = kind == "AutoModelForSequenceClassification"
    config = transformers.AutoConfig.from_pretrained(repo)
    tokenizer = transformers.AutoTokenizer.from_pretrained(repo)
    config.vocab_size = max(config.vocab_size, len(tokenizer))
    config.num_labels = 2
    base = tmp_path / "base"
    torch.manual_seed(0)
    auto.from_config(config).float().save_pretrained(str(base))
    tokenizer.save_pretrained(str(base))

    def load(name):
        return FastModel.from_pretrained(
            str(name),
            max_seq_length = 64,
            dtype = torch.float32,
            load_in_4bit = False,
            auto_model = auto,
            device_map = {"": "cpu"},
            use_gradient_checkpointing = False,
            **({"num_labels": 2} if classify else {}),
        )

    model, tokenizer = load(base)
    add_new_tokens(model, tokenizer, [TOKEN])
    model = FastModel.get_peft_model(
        model,
        r = 4,
        lora_alpha = 4,
        use_gradient_checkpointing = False,
        **({"task_type": "SEQ_CLS"} if classify else {}),
    )
    token = tokenizer.convert_tokens_to_ids(TOKEN)
    before = model.get_input_embeddings().weight[token].detach().clone()
    batch = tokenizer([f"good{TOKEN}", f"bad{TOKEN}"], return_tensors = "pt", padding = True)
    batch.pop("token_type_ids", None)
    labels = torch.tensor([1, 0]) if classify else batch["input_ids"]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr = 1e-2)
    for _ in range(3):
        model(**batch, labels = labels).loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    assert not torch.equal(before, model.get_input_embeddings().weight[token])

    model.save_pretrained(str(tmp_path / "lora"))
    tokenizer.save_pretrained(str(tmp_path / "lora"))
    reloaded, _ = load(tmp_path / "lora")
    with torch.no_grad():
        want, got = model.eval()(**batch).logits, reloaded.eval()(**batch).logits
    torch.testing.assert_close(got, want)
    return model


@pytest.mark.parametrize(
    "name", ["ModernBertModel", "BertForSequenceClassification", "ElectraModel"]
)
def test_an_encoder_trains_its_new_token(name, tmp_path):
    """They do not call the embedding embed_tokens."""
    repo = f"hf-internal-testing/tiny-random-{name}"
    _train_a_new_token(repo, "AutoModelForSequenceClassification", tmp_path)


@pytest.mark.parametrize("name, tied", [("GPTNeoXForCausalLM", False), ("BloomForCausalLM", True)])
def test_a_language_model_with_other_names_trains_its_new_token(name, tied, tmp_path):
    repo = f"hf-internal-testing/tiny-random-{name}"
    model = _train_a_new_token(repo, "AutoModelForCausalLM", tmp_path)
    head, embedding = model.get_output_embeddings().weight, model.get_input_embeddings().weight
    assert head.requires_grad and torch.equal(head, embedding) == tied


@pytest.mark.parametrize(
    "name, kind, options",
    [
        ("ModernBertModel", "AutoModelForSequenceClassification", {"task_type": "SEQ_CLS"}),
        ("BertForMaskedLM", "AutoModelForMaskedLM", {}),
        ("BertForMaskedLM", "AutoModelForMaskedLM", {"ensure_weight_tying": False}),
    ],
)
def test_a_float16_language_model_with_a_new_token_runs_without_autocast(name, kind, options):
    import transformers
    from unsloth import FastModel, add_new_tokens

    model, tokenizer = FastModel.from_pretrained(
        f"hf-internal-testing/tiny-random-{name}",
        max_seq_length = 64,
        dtype = torch.float16,
        load_in_4bit = False,
        auto_model = getattr(transformers, kind),
        device_map = {"": "cpu"},
        use_gradient_checkpointing = False,
    )
    add_new_tokens(model, tokenizer, [TOKEN])
    model = FastModel.get_peft_model(model, r = 4, use_gradient_checkpointing = False, **options)
    assert model.get_input_embeddings().weight.dtype == torch.float32
    with torch.no_grad():
        logits = model.eval()(**tokenizer([TOKEN], return_tensors = "pt")).logits
    assert logits.isfinite().all()
    head = model.get_output_embeddings()
    if head is not None:
        tied = head.weight is model.get_input_embeddings().weight
        # PEFT 0.18 with Transformers 5 trains a copy of BERT's whole head, and merges it right.
        whole_head = "cls" in (model.peft_config["default"].modules_to_save or [])
        assert head.weight.requires_grad
        assert whole_head or tied == ("ensure_weight_tying" not in options)
