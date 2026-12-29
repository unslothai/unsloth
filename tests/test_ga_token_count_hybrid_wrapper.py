# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Hybrid packing wraps the model's forward: the trainer must still see that its loss takes num_items_in_batch."""

import copy
import functools
import types
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import CrossEntropyLoss
from transformers import Trainer, TrainerCallback, TrainingArguments
from transformers.loss.loss_utils import ForCausalLMLoss

import unsloth.utils.packing as packing_module
from unsloth.models._utils import apply_accepts_loss_kwargs_fix, patch_gradient_accumulation_fix

VOCAB = 32


def _kernels():
    def causal_conv1d_fn(
        x,
        weight = None,
        bias = None,
        activation = None,
        seq_idx = None,
    ):
        return x

    def chunk_gated_delta_rule(
        q,
        k = None,
        v = None,
        cu_seqlens = None,
        **kw,
    ):
        return q

    return causal_conv1d_fn, chunk_gated_delta_rule


class GatedDeltaNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1d = nn.Conv1d(4, 4, 3, groups = 4)
        self.causal_conv1d_fn, self.chunk_gated_delta_rule = _kernels()

    def forward(self, hidden_states, **kwargs):
        return self.chunk_gated_delta_rule(self.causal_conv1d_fn(hidden_states))


class _Hybrid(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            layer_types = ["linear_attention", "full_attention"], vocab_size = VOCAB
        )
        self.linear_attn = GatedDeltaNet()
        self.embed = nn.Embedding(VOCAB, 4)
        self.lm_head = nn.Linear(4, VOCAB, bias = False)

    def logits(self, input_ids):
        return self.lm_head(self.linear_attn(self.embed(input_ids)))


class HybridForConditionalGeneration(_Hybrid):
    # As Transformers declares it on Qwen3.5 and Qwen4, whose forwards pass **kwargs to the loss.
    accepts_loss_kwargs = False
    loss_function = staticmethod(ForCausalLMLoss)

    def forward(
        self,
        input_ids = None,
        labels = None,
        use_cache = None,
        **kwargs,
    ):
        logits = self.logits(input_ids)
        loss = None
        if labels is not None:
            loss = self.loss_function(logits = logits, labels = labels, vocab_size = VOCAB, **kwargs)
        return {"loss": loss, "logits": logits}


class MeanLossForCausalLM(_Hybrid):
    # Hub code: takes **kwargs, returns its own mean.
    def forward(
        self,
        input_ids = None,
        labels = None,
        use_cache = None,
        **kwargs,
    ):
        logits = self.logits(input_ids)
        loss_fct = CrossEntropyLoss()
        loss = loss_fct(logits[:, :-1].reshape(-1, VOCAB), labels[:, 1:].reshape(-1))
        return {"loss": loss, "logits": logits}


def _wrapped(cls, monkeypatch):
    monkeypatch.setenv("UNSLOTH_EXPERIMENTAL_HYBRID_PACKING", "1")
    torch.manual_seed(0)
    model = cls()
    assert packing_module.patch_hybrid_linear_attention_varlen(model) is True
    assert model._unsloth_varlen_forward_wrapped is True
    return model


def _grpo_fallback(model):
    from unsloth.models.rl import _install_grpo_hidden_states_forward_wrapper
    assert _install_grpo_hidden_states_forward_wrapper(model)


def _offload_hook(model):
    from accelerate.hooks import ModelHook, add_hook_to_module
    add_hook_to_module(model, ModelHook())


def _autocast_over_a_hook(model):
    from unsloth_zoo.training_utils import _wrap_forward_in_bf16_autocast
    _offload_hook(model)
    _wrap_forward_in_bf16_autocast(model, torch.bfloat16)


def _autocast(model):
    from unsloth_zoo.training_utils import _wrap_forward_in_bf16_autocast
    _wrap_forward_in_bf16_autocast(model, torch.bfloat16)


def _packing(model):
    assert packing_module.patch_hybrid_linear_attention_varlen(model) is True


def _class_wraps(model):
    # As TRL's fused head: __wrapped__ is the class forward, whatever the instance had.
    inner = model.forward

    @functools.wraps(type(model).forward)
    def fused(self, *args, **kwargs):
        return inner(*args, **kwargs)

    model.forward = types.MethodType(fused, model)


@pytest.mark.parametrize(
    "cls, takes_count",
    [(HybridForConditionalGeneration, True), (MeanLossForCausalLM, False)],
)
@pytest.mark.parametrize(
    "wrappers",
    [
        (_packing,),
        (_grpo_fallback,),
        (_offload_hook,),
        (_autocast,),
        (_autocast_over_a_hook,),
        (_autocast_over_a_hook, _class_wraps),
        (_autocast_over_a_hook, _packing),
        (_packing, _autocast),
        (_packing, _grpo_fallback),
    ],
    ids = lambda ws: "+".join(w.__name__.strip("_") for w in ws),
)
def test_the_models_own_forward_is_the_one_inspected(monkeypatch, wrappers, cls, takes_count):
    monkeypatch.setenv("UNSLOTH_EXPERIMENTAL_HYBRID_PACKING", "1")
    model = cls()
    for wrap in wrappers:
        wrap(model)
    for _ in range(2):
        apply_accepts_loss_kwargs_fix(model)
        assert model.accepts_loss_kwargs is takes_count


def test_a_copied_model_gets_the_same_answer(monkeypatch):
    model = copy.deepcopy(_wrapped(HybridForConditionalGeneration, monkeypatch))
    apply_accepts_loss_kwargs_fix(model)
    assert model.accepts_loss_kwargs is True


class _Rows(torch.utils.data.Dataset):
    def __init__(self, lengths):
        self.lengths = lengths

    def __len__(self):
        return len(self.lengths)

    def __getitem__(self, i):
        return [(7 * i + 3 * j) % (VOCAB - 1) + 1 for j in range(self.lengths[i])]


def _collate(rows):
    longest = max(map(len, rows))
    ids = torch.tensor([r + [0] * (longest - len(r)) for r in rows])
    return {"input_ids": ids, "labels": ids.masked_fill(ids == 0, -100)}


def _train(
    model,
    steps,
    tmp_path,
    takes_count = True,
    lengths = (30, 3, 24, 2, 4, 28, 3, 26),
):
    patch_gradient_accumulation_fix(Trainer)  # as from_pretrained does
    grads = {}

    class Keep(TrainerCallback):
        def on_pre_optimizer_step(self, *args, **kwargs):
            grads.update(
                {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
            )

    args = TrainingArguments(
        output_dir = str(tmp_path),
        per_device_train_batch_size = 8 // steps,
        gradient_accumulation_steps = steps,
        max_steps = 1,
        learning_rate = 0.0,
        max_grad_norm = 0.0,
        optim = "adamw_torch",
        report_to = "none",
        save_strategy = "no",
        use_cpu = True,
        remove_unused_columns = False,
        disable_tqdm = True,
    )
    trainer = Trainer(
        model = model,
        args = args,
        train_dataset = _Rows(lengths),
        data_collator = _collate,
        callbacks = [Keep()],
    )
    trainer.train()
    assert trainer.model_accepts_loss_kwargs is takes_count
    return trainer.state.log_history[-1]["train_loss"], grads


@pytest.mark.parametrize("steps", [2, 4])
def test_accumulated_steps_weight_every_token_the_same(monkeypatch, tmp_path, steps):
    loss, grads = _train(_wrapped(HybridForConditionalGeneration, monkeypatch), 1, tmp_path)
    cut_loss, cut_grads = _train(
        _wrapped(HybridForConditionalGeneration, monkeypatch), steps, tmp_path
    )
    assert grads and grads.keys() == cut_grads.keys()
    assert cut_loss == pytest.approx(loss, rel = 1e-5)
    for name, grad in grads.items():
        torch.testing.assert_close(cut_grads[name], grad, rtol = 1e-4, atol = 1e-6)


@pytest.mark.parametrize("steps", [2, 4])
def test_a_loss_that_ignores_the_count_is_divided_by_the_steps(monkeypatch, tmp_path, steps):
    rows = dict(takes_count = False, lengths = (9,) * 8)  # equal rows: a mean of means is the mean
    loss, grads = _train(_wrapped(MeanLossForCausalLM, monkeypatch), 1, tmp_path, **rows)
    cut_loss, cut_grads = _train(
        _wrapped(MeanLossForCausalLM, monkeypatch), steps, tmp_path, **rows
    )
    assert cut_loss == pytest.approx(loss, rel = 1e-5)
    for name, grad in grads.items():
        torch.testing.assert_close(cut_grads[name], grad, rtol = 1e-4, atol = 1e-6)
