# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""UNSLOTH_GC_KEEP_LAYERS = K with full finetuning: from_pretrained(full_finetuning = True) never reaches
get_peft_model, so the keep count has to be applied when the loaded model is prepared for training."""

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
    return kept


@pytest.mark.parametrize("keep, expected", [("1", 1), ("2", 2), ("max", 4), ("0", 0)])
def test_full_finetuning_honours_gc_keep_layers(monkeypatch, keep, expected):
    kept = _prepared_full_finetuning_model(monkeypatch, keep)
    assert sum(kept) == expected, kept


def test_lora_load_leaves_gc_keep_layers_to_get_peft_model(monkeypatch):
    assert not any(_prepared_full_finetuning_model(monkeypatch, "2", full = False))


def test_full_finetuning_without_the_variable_marks_nothing_at_load(monkeypatch):
    assert not any(_prepared_full_finetuning_model(monkeypatch, None))
