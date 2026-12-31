# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

import unsloth  # noqa: F401,E402  (must be imported before transformers)

from tests._flag_blind import flag_blind
from unsloth.models import rl

VOCAB, HIDDEN, LAYERS = 96, 32, 3


class FrozenBaseTeacher(torch.nn.Module):
    def __init__(self, peft_student):
        super().__init__()
        object.__setattr__(self, "student", peft_student)

    @property
    def config(self):
        return self.student.config

    def get_output_embeddings(self):
        return self.student.get_output_embeddings()

    def forward(self, *args, **kwargs):
        with self.student.disable_adapter():
            return self.student(*args, **kwargs)


def _model(blind = True):
    from transformers import Qwen2Config
    from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM

    config = Qwen2Config(
        num_hidden_layers = LAYERS,
        hidden_size = HIDDEN,
        intermediate_size = 64,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        vocab_size = VOCAB,
        max_position_embeddings = 32,
        tie_word_embeddings = False,
    )
    model = Qwen2ForCausalLM(config).eval()
    return flag_blind(model) if blind else model


def _student(blind = True):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(0)
    student = get_peft_model(_model(blind), LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"]))
    with torch.no_grad():
        for name, param in student.named_parameters():
            if "lora_B" in name:
                param.normal_(0, 0.1)
    return student


def _trainer(student, attribute, teacher):
    class Trainer:
        def __init__(self):
            self.model = student
            setattr(self, attribute, teacher)

    rl._wrap_grpo_hidden_states_fallback(Trainer, attributes = ("model", attribute))
    return Trainer()


def _count(model):
    seen = []
    model.get_decoder().register_forward_hook(
        lambda module, args, output: seen.append(len(getattr(output, "hidden_states", None) or ()))
    )
    return seen


@pytest.mark.parametrize("attribute", ["teacher_model", "ref_model"])
def test_the_frozen_base_runs_once_and_returns_the_head_input(monkeypatch, attribute):
    student = _student()
    teacher = FrozenBaseTeacher(student)
    ids = torch.randint(0, VOCAB, (2, 7))
    with torch.no_grad():
        want = teacher(ids).logits
        assert not torch.allclose(want, student(ids).logits, atol = 1e-3)
    _trainer(student, attribute, teacher)
    seen = _count(student.get_base_model())
    monkeypatch.setenv("UNSLOTH_RETURN_HIDDEN_STATES", "1")
    with torch.no_grad():
        got = teacher(ids).logits
    assert got.shape == (2, 7, HIDDEN) and len(seen) == 1
    assert torch.allclose(teacher.get_output_embeddings()(got), want, atol = 1e-5)


def test_a_student_that_returns_the_head_input_itself_keeps_no_layer_outputs(monkeypatch):
    student = _student(blind = False)
    base = student.get_base_model()

    def forward(
        self,
        input_ids = None,
        output_hidden_states = None,
        logits_to_keep = 0,
        **kwargs,
    ):
        from transformers.modeling_outputs import CausalLMOutputWithPast
        out = self.model(input_ids, output_hidden_states = output_hidden_states)
        return CausalLMOutputWithPast(logits = out.last_hidden_state, hidden_states = out.hidden_states)

    forward.__UNSLOTH_SUPPORTS_RETURN_HIDDEN_STATES__ = forward
    base.forward = types.MethodType(forward, base)
    teacher = FrozenBaseTeacher(student)
    _trainer(student, "teacher_model", teacher)
    seen = _count(base)
    monkeypatch.setenv("UNSLOTH_RETURN_HIDDEN_STATES", "1")
    with torch.no_grad():
        assert teacher(torch.randint(0, VOCAB, (1, 5))).logits.shape == (1, 5, HIDDEN)
    assert seen == [0]


def test_a_teacher_of_its_own_still_returns_the_head_input(monkeypatch):
    student, teacher = _student(), _model()
    _trainer(student, "teacher_model", teacher)
    seen = _count(teacher)
    monkeypatch.setenv("UNSLOTH_RETURN_HIDDEN_STATES", "1")
    with torch.no_grad():
        assert teacher(torch.randint(0, VOCAB, (1, 5))).logits.shape == (1, 5, HIDDEN)
    assert len(seen) == 1


def test_which_models_count_as_the_trained_one():
    student, other = _student(), _model()
    calls = rl._calls_the_trained_model
    assert calls(FrozenBaseTeacher(student), student)
    assert not calls(FrozenBaseTeacher(_student()), student)
    assert not any(calls(model, student) for model in (None, student, other))
    assert not calls(FrozenBaseTeacher(student), None)
    # Layers of its own hidden from children(), with the student's head.
    other.lm_head = student.get_output_embeddings()
    assert not calls(FrozenBaseTeacher(other), student)
