# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A plain transformers + PEFT model (AutoModelForCausalLM + get_peft_model, not FastLanguageModel)
handed to an Unsloth trainer.

GRPO died in _generate_and_score_completions on ``self.model.for_training``, which only Unsloth
loaded models carry. SFT / GRPO with gradient checkpointing on (the Unsloth config default) died
in the first backward: the generated trainers strip TRL's prepare_peft_model, the only place that
made the frozen embedding output require grad for the reentrant checkpoint."""

from __future__ import annotations

import ast
import importlib.util
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def _patched_generate_and_score():
    spec = (
        importlib.util.find_spec("trl.trainer.grpo_trainer")
        if importlib.util.find_spec("trl")
        else None
    )
    if spec is None or spec.origin is None:
        pytest.skip(reason = "trl is not installed: the GRPO replacement patches TRL source")
    from unsloth.models.rl_replacements import grpo_trainer__generate_and_score_completions

    module_source = Path(spec.origin).read_text(encoding = "utf-8")
    node = next(
        n
        for n in ast.walk(ast.parse(module_source))
        if isinstance(n, ast.FunctionDef) and n.name == "_generate_and_score_completions"
    )
    source = "    " + ast.get_source_segment(module_source, node)
    return grpo_trainer__generate_and_score_completions("_generate_and_score_completions", source)


def test_grpo_generation_guards_for_training():
    tree = ast.parse(textwrap.dedent(_patched_generate_and_score()))
    calls = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "for_training"
    ]
    assert calls, "the replacement no longer calls for_training: update this test"
    guarded = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and "for_training" in ast.unparse(node.test):
            for child in node.body:
                guarded.update(id(n) for n in ast.walk(child))
    unguarded = [ast.unparse(c) for c in calls if id(c) not in guarded]
    assert not unguarded, f"for_training called without a hasattr guard: {unguarded}"


def _tiny_peft_model():
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    torch.manual_seed(0)
    config = transformers.Qwen2Config(
        vocab_size = 64,
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        max_position_embeddings = 32,
    )
    model = transformers.Qwen2ForCausalLM(config)
    lora = peft.LoraConfig(
        r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj"], init_lora_weights = False
    )
    model = peft.get_peft_model(model, lora)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": True})
    model.train()
    return model


def _backward(model):
    ids = torch.randint(0, 64, (2, 8))
    model(input_ids = ids, labels = ids).loss.backward()


def test_plain_peft_model_gets_input_grads_for_checkpointing():
    from unsloth.models._plain_model_prep import prepare_plain_model_for_training

    args = SimpleNamespace(gradient_checkpointing = True)

    # Control: without the hook the reentrant checkpoint leaves the loss with no grad_fn on
    # transformers 4.x (5.x enables input grads itself inside gradient_checkpointing_enable).
    control = _tiny_peft_model()
    if getattr(control, "_require_grads_hook", None) is None:
        with pytest.raises(RuntimeError, match = "does not require grad"):
            _backward(control)

    model = _tiny_peft_model()
    hooked_already = getattr(model, "_require_grads_hook", None) is not None
    assert prepare_plain_model_for_training(args, model) is (not hooked_already)
    assert getattr(model, "_require_grads_hook", None) is not None
    # Idempotent: a second trainer on the same model does not stack hooks.
    assert prepare_plain_model_for_training(args, model) is False
    _backward(model)
    lora_grads = [p.grad for n, p in model.named_parameters() if "lora_" in n]
    assert lora_grads and all(g is not None and torch.isfinite(g).all() for g in lora_grads)
    assert any(g.abs().sum() > 0 for g in lora_grads)


def test_prepare_plain_model_leaves_other_models_alone():
    from unsloth.models._plain_model_prep import prepare_plain_model_for_training

    model = _tiny_peft_model()
    assert (
        prepare_plain_model_for_training(SimpleNamespace(gradient_checkpointing = False), model)
        is False
    )

    class Loaded(torch.nn.Module):
        def for_training(self, **kwargs):
            pass

    assert (
        prepare_plain_model_for_training(SimpleNamespace(gradient_checkpointing = True), Loaded())
        is False
    )
    assert (
        prepare_plain_model_for_training(SimpleNamespace(gradient_checkpointing = True), None)
        is False
    )
    non_reentrant = SimpleNamespace(
        gradient_checkpointing = True, gradient_checkpointing_kwargs = {"use_reentrant": False}
    )
    model = _tiny_peft_model()
    hooked_already = getattr(model, "_require_grads_hook", None) is not None
    assert prepare_plain_model_for_training(non_reentrant, model) is False
    assert (getattr(model, "_require_grads_hook", None) is not None) is hooked_already
