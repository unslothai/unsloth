# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""generate() called while the model trains (an eval or sampling callback, an RL rollout) must hand the model back
in its training state: FastBaseModel.for_inference turns gradient checkpointing off and the modules to eval, and a
training step after that runs without checkpointing (out of memory on a 15 GB card where it fit before)."""

import ast, functools, os, types

import pytest
import torch

VISION = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unsloth", "models", "vision.py"
)
SRC = open(VISION, encoding = "utf-8").read()


def _lift(for_training):
    node = next(
        n
        for n in ast.parse(SRC).body
        if isinstance(n, ast.FunctionDef) and n.name == "_generate_restoring_training_mode"
    )
    ns = {"functools": functools, "FastBaseModel": types.SimpleNamespace(for_training = for_training)}
    exec(compile(ast.Module(body = [node], type_ignores = []), VISION, "exec"), ns)
    return ns["_generate_restoring_training_mode"]


class _Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gradient_checkpointing = False
        self.linear = torch.nn.Linear(2, 2)


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([_Layer(), _Layer()])


def _for_inference(model):
    # What FastBaseModel.for_inference does to the state that matters here.
    for m in model.modules():
        m.training = False
        if hasattr(m, "gradient_checkpointing"):
            m.gradient_checkpointing = False


def _for_training(calls):
    def for_training(model, use_gradient_checkpointing = None):
        calls.append(use_gradient_checkpointing)
        for m in model.modules():
            m.training = True
            if hasattr(m, "gradient_checkpointing"):
                m.gradient_checkpointing = use_gradient_checkpointing

    return for_training


def _state(model):
    return (
        [m.training for m in model.modules()],
        [m.gradient_checkpointing for m in model.modules() if hasattr(m, "gradient_checkpointing")],
    )


@pytest.mark.parametrize("mode", ["unsloth", True])
def test_generate_during_training_hands_back_the_training_state(mode):
    calls = []
    wrapped = _lift(_for_training(calls))

    def generate(self, *args, **kwargs):
        _for_inference(self)
        return "tokens"

    model = _Model().train()
    for layer in model.layers:
        layer.gradient_checkpointing = mode
    before = _state(model)
    assert wrapped(generate)(model, input_ids = None) == "tokens"
    assert calls == [mode]  # the real mode, read before for_inference cleared it
    assert _state(model) == before


def test_a_generate_that_raises_still_hands_back_the_training_state():
    calls = []
    wrapped = _lift(_for_training(calls))

    def generate(self, *args, **kwargs):
        _for_inference(self)
        raise RuntimeError("generation failed")

    model = _Model().train()
    for layer in model.layers:
        layer.gradient_checkpointing = True
    before = _state(model)
    with pytest.raises(RuntimeError):
        wrapped(generate)(model)
    assert calls == [True] and _state(model) == before


def test_generate_outside_training_is_left_alone():
    calls = []
    wrapped = _lift(_for_training(calls))
    model = _Model().eval()

    def generate(self, *args, **kwargs):
        _for_inference(self)
        return "tokens"

    assert wrapped(generate)(model) == "tokens"
    assert calls == []  # inference stays inference: no for_training, nothing read
    assert wrapped(generate).__name__ == "generate"  # wraps keeps the name the install check reads


def test_the_installed_generate_is_the_restoring_one():
    tree = ast.parse(SRC)
    installs = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Attribute) and t.attr == "generate" for t in n.targets)
        and "unsloth_base_fast_generate" in ast.unparse(n.value)
    ]
    assert installs and all(
        "_generate_restoring_training_mode" in ast.unparse(n.value) for n in installs
    )


def test_real_for_inference_then_for_training_round_trip():
    """With Unsloth importable: the real FastBaseModel.for_inference inside generate, on a tiny Llama."""
    try:
        from unsloth.models.vision import FastBaseModel, _generate_restoring_training_mode
        from transformers import LlamaConfig, LlamaForCausalLM
    except Exception as e:
        pytest.skip(reason = f"needs an importable unsloth (GPU stack or CPU backend): {e}")
    config = LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 2,
    )
    model = LlamaForCausalLM(config)
    model.gradient_checkpointing_enable()
    model.train()

    def state():
        return (
            all(m.training for m in model.modules()),
            sorted(
                {
                    repr(m.gradient_checkpointing)
                    for m in model.modules()
                    if hasattr(m, "gradient_checkpointing")
                }
            ),
        )

    before = state()
    assert before == (True, ["True"])

    def generate(self, *args, **kwargs):
        FastBaseModel.for_inference(self)
        return "tokens"

    generate(model)
    assert state() == (False, ["False"])  # what training resumed with before the fix
    model.gradient_checkpointing_enable()
    model.train()
    assert _generate_restoring_training_mode(generate)(model) == "tokens"
    assert state() == before
