# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A repeat FastLanguageModel.get_peft_model on a sequence classification model compares its request
against the stored adapter, with the modules PEFT itself adds to modules_to_save mirrored in.

PEFT 0.22 adds pre_classifier next to classifier and score, so the hard-coded pair made every unchanged
repeat call raise "Your model already has LoRA adapters. Your new parameters are different."
tests/python/test_embed_lm_head_target_modules_redirect.py holds the same line through a real 4-bit
load, but it is slow and needs a GPU; this one runs anywhere."""

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
LLAMA_PATH = REPO_ROOT / "unsloth" / "models" / "llama.py"
NAME = "_peft_classifier_modules"


def _llama_tree():
    return ast.parse(LLAMA_PATH.read_text(encoding = "utf-8"))


def _mirror():
    nodes = [n for n in _llama_tree().body if isinstance(n, ast.FunctionDef) and n.name == NAME]
    assert nodes, f"llama.py lacks {NAME}"
    ns = {}
    exec(compile(ast.Module(nodes, []), str(LLAMA_PATH), "exec"), ns)
    return ns[NAME]


def test_the_mirror_is_what_peft_adds_to_a_sequence_classification_adapter():
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    config = transformers.LlamaConfig(
        vocab_size = 64,
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        num_labels = 2,
    )
    model = peft.get_peft_model(
        transformers.LlamaForSequenceClassification(config),
        peft.LoraConfig(r = 2, target_modules = ["q_proj"], task_type = "SEQ_CLS"),
    )
    assert type(model).__name__ == "PeftModelForSequenceClassification"
    added = model.peft_config["default"].modules_to_save
    assert added and sorted(added) == sorted(_mirror()())


def test_the_repeat_call_check_reads_the_mirror():
    # The repeat-call comparison in FastLlamaModel.get_peft_model: no second, hard-coded copy of the list.
    calls = [
        node
        for node in ast.walk(_llama_tree())
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "isinstance(model, PeftModelForSequenceClassification)"
        and any("new_target_modules" in ast.unparse(child) for child in node.body)
    ]
    assert calls, "the classification branch of the repeat-call check moved"
    for node in calls:
        assert f"{NAME}()" in ast.unparse(node), ast.unparse(node)
