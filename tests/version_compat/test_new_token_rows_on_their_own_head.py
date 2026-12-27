# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_dpo_resume_keeps_base_reference import (  # noqa: E402, F401
    _cpu_only_torch,
    _default_reference,
    _require_stack,
)
from test_trl_fake_train_cpu import _load_plain  # noqa: E402
import _zoo_aggressive_cuda_spoof as _spoof  # noqa: E402

_spoof.apply()

ROWS = [5, 9]


def _untied(bias = False):
    import torch

    model, tok = _load_plain()
    head = torch.nn.Linear(model.config.hidden_size, model.config.vocab_size, bias = bias)
    with torch.no_grad():
        head.weight.copy_(model.lm_head.weight)
    model.config.tie_word_embeddings = False
    model.lm_head = head.to(model.dtype).requires_grad_(False)
    return model, tok


def _token_rows(model):
    import peft
    return peft.get_peft_model(
        model,
        peft.LoraConfig(
            r = 4,
            target_modules = ["q_proj", "v_proj"],
            trainable_token_indices = {"embed_tokens": ROWS, "lm_head": ROWS},
        ),
    )


@pytest.mark.parametrize("trainer_name", ["DPOTrainer", "KTOTrainer"])
def test_dpo_and_kto_train_new_token_rows(trainer_name, tmp_path):
    import trl
    from datasets import Dataset

    model, tok = _untied()
    model = _token_rows(model)
    data = [{"prompt": "Hi sun", "chosen": " hello red", "rejected": " go fish"}] * 8
    if trainer_name == "KTOTrainer":
        data = [
            {"prompt": "Hi sun", "completion": text, "label": label}
            for text, label in ((" hello red", True), (" go fish", False))
        ] * 4
    trainer = getattr(trl, trainer_name)(
        model = model,
        processing_class = tok,
        train_dataset = Dataset.from_list(data),
        args = getattr(trl, trainer_name.replace("Trainer", "Config"))(
            output_dir = str(tmp_path),
            per_device_train_batch_size = 2,
            max_steps = 2,
            learning_rate = 1e-2,
            report_to = "none",
            save_strategy = "no",
            use_cpu = True,
            fp16 = False,
            bf16 = False,
            optim = "adamw_torch",
        ),
    )
    rows = {n: p for n, p in model.named_parameters() if "trainable_tokens_delta.default" in n}
    assert len(rows) == 2
    before = {n: p.detach().clone() for n, p in rows.items()}
    trainer.train()
    assert all(float((rows[n] - before[n]).abs().max()) > 0 for n in rows)


@pytest.mark.parametrize("bias", [False, True])
def test_the_head_shows_its_own_bias(bias):
    model, _ = _untied(bias)
    own = model.lm_head.bias
    keys = set(model.state_dict())
    model = _token_rows(model)
    wrapped = model.get_output_embeddings()
    assert type(wrapped).__name__ == "TrainableTokensWrapper"
    assert wrapped.bias is own
    with model.disable_adapter():
        assert wrapped.bias is own
    assert not hasattr(model.get_input_embeddings(), "bias")
    assert (
        sum(k.endswith("lm_head.token_adapter.base_layer.bias") for k in model.state_dict()) == bias
    )
    assert ("lm_head.bias" in keys) == bias


@pytest.mark.parametrize("bias", [False, True])
def test_the_trained_head_scores_with_its_bias_before_and_after_a_merge(bias):
    import torch

    model, _ = _untied(bias)
    if bias:
        torch.nn.init.normal_(model.lm_head.bias)
    model = _token_rows(model).eval()
    for name, param in model.named_parameters():
        if "trainable_tokens_delta" in name:
            param.data.add_(0.5)
    head = model.get_output_embeddings()
    ids = torch.tensor([[1, 5, 9, 3]])
    with torch.no_grad():
        hidden = torch.randn(3, head.weight.shape[1])
        scores = torch.nn.functional.linear(hidden, head.weight, head.bias)
        torch.testing.assert_close(head(hidden), scores)
        with model.disable_adapter():
            torch.testing.assert_close(head(hidden), head.original_module(hidden))
        logits = model(input_ids = ids).logits
        merged = model.merge_and_unload()
        assert type(merged.lm_head) is torch.nn.Linear
        torch.testing.assert_close(merged(input_ids = ids).logits, logits, atol = 1e-4, rtol = 1e-4)
