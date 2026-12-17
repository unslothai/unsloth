# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import pytest


def _prepared_full_finetuning_model(
    monkeypatch,
    keep,
    full = True,
):
    import torch
    import transformers as t

    import unsloth  # noqa: F401
    from unsloth.models._utils import _mark_full_finetuning
    from unsloth.models.vision import FastBaseModel

    if keep is None:
        monkeypatch.delenv("UNSLOTH_GC_KEEP_LAYERS", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_GC_KEEP_LAYERS", keep)
    torch.manual_seed(0)
    model = t.LlamaForCausalLM(
        t.LlamaConfig(
            vocab_size = 64,
            hidden_size = 32,
            intermediate_size = 64,
            num_hidden_layers = 4,
            num_attention_heads = 4,
            num_key_value_heads = 2,
        )
    )
    model = _mark_full_finetuning(model, full)
    # trust_remote_code skips the check that a trainer import patched the training loop (no trainer here).
    model = FastBaseModel.post_patch_model(
        model, use_gradient_checkpointing = "unsloth", trust_remote_code = True
    )
    kept = [vars(layer).get("_unsloth_skip_checkpoint", False) for layer in model.model.layers]
    # The trainer re-enables checkpointing at train(): a kept layer must still read False, the others True.
    model.gradient_checkpointing_enable()
    assert [not layer.gradient_checkpointing for layer in model.model.layers] == kept, kept
    _prepared_full_finetuning_model.last = model
    return kept


@pytest.mark.parametrize("keep, expected", [("1", 1), ("2", 2), ("max", 4), ("0", 0)])
def test_full_finetuning_honours_gc_keep_layers(monkeypatch, keep, expected):
    kept = _prepared_full_finetuning_model(monkeypatch, keep)
    assert sum(kept) == expected, kept


def test_lora_load_leaves_gc_keep_layers_to_get_peft_model(monkeypatch):
    assert not any(_prepared_full_finetuning_model(monkeypatch, "2", full = False))


def test_full_finetuning_without_the_variable_marks_nothing_at_load(monkeypatch):
    assert not any(_prepared_full_finetuning_model(monkeypatch, None))


@pytest.mark.parametrize(
    "keep, explicit, expected", [("max", 1, 1), ("1", 3, 3), ("2", 0, 2), ("max", "auto", 0)]
)
def test_explicit_keep_count_replaces_the_load_time_selection(
    monkeypatch, keep, explicit, expected
):
    from unsloth.models.vision import FastBaseModel

    _prepared_full_finetuning_model(monkeypatch, keep)
    model = _prepared_full_finetuning_model.last
    model = FastBaseModel.get_peft_model(model, checkpoint_skip_layers = explicit)
    kept = [vars(layer).get("_unsloth_skip_checkpoint", False) for layer in model.model.layers]
    assert sum(kept) == expected, kept
    model.gradient_checkpointing_enable()
    assert [not layer.gradient_checkpointing for layer in model.model.layers] == kept, kept
