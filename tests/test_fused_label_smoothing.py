# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import inspect
import os
import pathlib
import re
import types

import pytest
import torch

pytest.importorskip("transformers")
zoo_ce = pytest.importorskip("unsloth_zoo.fused_losses.cross_entropy_loss")
if not hasattr(zoo_ce, "unsloth_label_smoothing_override"):
    pytest.skip("unsloth_zoo without unsloth_label_smoothing_override", allow_module_level = True)

from transformers import Trainer, TrainingArguments
from transformers.trainer_pt_utils import LabelSmoother

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "_unsloth_fused_label_smoothing", ROOT / "unsloth" / "models" / "fused_label_smoothing.py"
)
fls = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fls)

VOCAB, HIDDEN = 37, 8


class _Config:
    model_type = "llama"
    output_router_logits = False


class LlamaForCausalLM(torch.nn.Module):
    """Named like a causal LM so Trainer's LabelSmoother shifts."""

    def __init__(self, fused = True):
        super().__init__()
        torch.manual_seed(0)
        self.config = _Config()
        self.embed = torch.nn.Embedding(VOCAB, HIDDEN, dtype = torch.float64)
        self.lm_head = torch.nn.Linear(HIDDEN, VOCAB, bias = False, dtype = torch.float64)
        self.fused = fused
        self.logits_built = 0

    def forward(
        self,
        input_ids,
        attention_mask = None,
        labels = None,
        **kwargs,
    ):
        hidden = self.embed(input_ids)
        if labels is not None and self.fused:
            loss = zoo_ce.unsloth_fused_ce_loss(
                None,
                hidden,
                self.lm_head.weight,
                None,
                labels,
                n_items = kwargs.get("num_items_in_batch", None),
                torch_compile = False,
            )
            return {"loss": loss, "logits": torch.empty(0)}
        self.logits_built += 1
        logits = self.lm_head(hidden)
        out = {"logits": logits}
        if labels is not None:
            out["loss"] = torch.nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, VOCAB), labels[:, 1:].reshape(-1)
            )
        return out


class _FusedTrainer(Trainer):
    def compute_loss(
        self,
        model,
        inputs,
        return_outputs = False,
        num_items_in_batch = None,
    ):
        parent = super().compute_loss
        return fls.fused_label_smoothing_compute_loss(
            self,
            model,
            inputs,
            return_outputs,
            num_items_in_batch,
            lambda: parent(
                model, inputs, return_outputs = return_outputs, num_items_in_batch = num_items_in_batch
            ),
        )


def _trainer(cls, model, eps, tmp_path, **kw):
    args = TrainingArguments(
        output_dir = str(tmp_path), label_smoothing_factor = eps, report_to = [], use_cpu = True, **kw
    )
    return cls(model = model, args = args)


def _batch():
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, VOCAB, (3, 9), generator = g)
    labels = ids.clone()
    labels[0, :4] = -100
    labels[1, :] = -100
    labels[2, -2:] = -100
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels}


def _loss_and_grads(trainer, model, num_items):
    model.train()
    model.zero_grad()
    loss = trainer.compute_loss(model, dict(_batch()), num_items_in_batch = num_items)
    loss.backward()
    return loss.detach().double(), [p.grad.clone() for p in model.parameters()]


@pytest.mark.parametrize("eps", [0.1, 1.0])
@pytest.mark.parametrize("num_items", [None, 11])
def test_matches_stock_label_smoother(eps, num_items, tmp_path):
    ref_model = LlamaForCausalLM()
    ref_loss, ref_grads = _loss_and_grads(
        _trainer(Trainer, ref_model, eps, tmp_path), ref_model, num_items
    )
    model = LlamaForCausalLM()
    trainer = _trainer(_FusedTrainer, model, eps, tmp_path)
    before = dict(fls.STATS)
    loss, grads = _loss_and_grads(trainer, model, num_items)
    assert fls.STATS["fused"] == before["fused"] + 1
    assert fls.STATS["fallback"] == before["fallback"]
    assert model.logits_built == 0 and ref_model.logits_built == 1
    torch.testing.assert_close(loss, ref_loss, rtol = 1e-6, atol = 1e-6)
    for g, r in zip(grads, ref_grads):
        torch.testing.assert_close(g, r, rtol = 1e-6, atol = 1e-8)
    assert type(trainer.label_smoother).__name__ == "LabelSmoother"


@pytest.mark.parametrize("way", ["fused", "stock_smoother", "plain_trainer", "switched_off"])
def test_the_loss_is_averaged_over_the_whole_step(way, tmp_path, monkeypatch):
    if way == "switched_off":
        monkeypatch.setenv("UNSLOTH_LABEL_SMOOTHING_STEP_COUNT", "0")
    if way == "stock_smoother":
        monkeypatch.setenv("UNSLOTH_FUSED_LABEL_SMOOTHING", "0")
    model = LlamaForCausalLM()
    plain = way in ("plain_trainer", "switched_off")
    trainer = _trainer(Trainer if plain else _FusedTrainer, model, 0.1, tmp_path)
    trainer.model_accepts_loss_kwargs = True
    if plain:
        stock = trainer.compute_loss
        trainer.compute_loss = lambda *args, **kwargs: fls.shift_missed_label_smoothing(
            trainer, args[0], lambda: stock(*args, **kwargs), kwargs["num_items_in_batch"]
        )
    active = int((_batch()["labels"][:, 1:] != -100).sum())
    mean, grads = _loss_and_grads(trainer, model, active)
    step, step_grads = _loss_and_grads(trainer, model, torch.tensor(2 * active))
    old = "num_items_in_batch" not in inspect.signature(LabelSmoother.__call__).parameters
    share = 1.0 if way == "switched_off" and old else 0.5
    torch.testing.assert_close(step, share * mean, rtol = 1e-6, atol = 1e-6)
    for g, half in zip(grads, step_grads):
        torch.testing.assert_close(half, share * g, rtol = 1e-5, atol = 1e-8)
    assert type(trainer.label_smoother) is LabelSmoother


def _repaired(
    trainer,
    model,
    num_items,
    batch = None,
):
    batch = _batch() if batch is None else batch
    call = lambda: Trainer.compute_loss(trainer, model, dict(batch), False, num_items)
    return fls.shift_missed_label_smoothing(trainer, model, call, num_items)


@pytest.mark.parametrize("ignore", [VOCAB - 1, -1])
def test_another_ignore_index_keeps_the_mean_of_each_micro_batch(ignore, tmp_path):
    model = LlamaForCausalLM()
    trainer = _trainer(Trainer, model, 0.1, tmp_path, average_tokens_across_devices = True)
    trainer.model_accepts_loss_kwargs = True
    trainer.label_smoother = LabelSmoother(epsilon = 0.1, ignore_index = ignore)
    batch = _batch()
    labels = batch["labels"].clamp(max = VOCAB - 2)
    batch["labels"] = labels.masked_fill(_batch()["labels"] == -100, ignore)
    shifted = batch["labels"][:, 1:].reshape(-1)
    logits = model(batch["input_ids"], batch["attention_mask"])["logits"][:, :-1]
    mean = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), shifted, ignore_index = ignore, label_smoothing = 0.1
    )
    count = (batch["labels"] != -100).sum()
    torch.testing.assert_close(_repaired(trainer, model, count, batch), mean)
    trainer.args.gradient_accumulation_steps = 4
    torch.testing.assert_close(_repaired(trainer, model, 4 * count, batch), mean / 4)
    with torch.no_grad():
        torch.testing.assert_close(_repaired(trainer, model, count, batch), mean)
    batch["labels"].fill_(ignore)
    assert _repaired(trainer, model, count, batch).item() == 0


@pytest.mark.parametrize("tp_size", [None, 1, 2])
@pytest.mark.parametrize("n_gpu", [1, 2])
def test_another_ignore_index_undoes_the_factor_of_the_trainer(n_gpu, tp_size, tmp_path):
    model = LlamaForCausalLM()
    trainer = _trainer(Trainer, model, 0.1, tmp_path, average_tokens_across_devices = True)
    trainer.model_accepts_loss_kwargs = True
    batch = _batch()
    batch["labels"] = batch["labels"].masked_fill(batch["labels"] == -100, -1)
    trainer.label_smoother = LabelSmoother(epsilon = 0.1, ignore_index = -1)
    mean = _repaired(trainer, model, torch.tensor(27), batch)
    layout = tp_size and types.SimpleNamespace(
        tp_size = tp_size, cp_size = 1, sp_size = 1, sp_backend = None, sp_enabled = False
    )
    trainer.args._n_gpu = n_gpu
    trainer.accelerator = types.SimpleNamespace(
        num_processes = 4, parallelism_config = layout, unwrap_model = lambda model, **kwargs: model
    )
    torch.testing.assert_close(_repaired(trainer, model, torch.tensor(27), batch), mean)
    with torch.no_grad():
        torch.testing.assert_close(_repaired(trainer, model, torch.tensor(27), batch), mean)


def _loss_with_its_own_index(
    outputs,
    labels,
    num_items_in_batch = None,
    ignore_index = 7,
):
    return None


def _loss_without_one(
    outputs,
    labels,
    num_items_in_batch = None,
):
    return None


def test_added_labels_take_the_index_the_loss_skips():
    plain, masked = torch.tensor([[1, 2]]), torch.tensor([[-100, 2]])

    def index(labels = plain, **trainer):
        return fls.ignore_index_in_force(types.SimpleNamespace(**trainer), labels)

    smoother = LabelSmoother(epsilon = 0.1, ignore_index = 60)
    assert index() == index(label_smoother = None, compute_loss_func = None) == -100
    assert index(label_smoother = LabelSmoother(epsilon = 0.1)) == -100
    assert index(label_smoother = smoother) == 60
    assert index(label_smoother = smoother, compute_loss_func = "non-None value") == 60
    # compute_loss_func wins over the smoother in Trainer.
    assert index(label_smoother = smoother, compute_loss_func = _loss_with_its_own_index) == 7
    assert index(compute_loss_func = _loss_without_one) is None
    assert index(masked, compute_loss_func = _loss_without_one) == -100
    collator = types.SimpleNamespace(label_pad_token_id = 5)
    assert index(compute_loss_func = _loss_without_one, data_collator = collator) == 5


def test_a_smoother_subclass_runs_on_every_transformers(tmp_path):
    class Doubled(LabelSmoother):
        def __call__(
            self,
            model_output,
            labels,
            shift_labels = False,
            **kwargs,
        ):
            return 2 * super().__call__(model_output, labels, shift_labels, **kwargs)

    model = LlamaForCausalLM()
    trainer = _trainer(Trainer, model, 0.1, tmp_path)
    trainer.model_accepts_loss_kwargs = True
    count = torch.tensor(30)
    stock = _repaired(trainer, model, count)
    trainer.label_smoother = Doubled(epsilon = 0.1)
    torch.testing.assert_close(_repaired(trainer, model, count), 2 * stock)


def test_a_micro_batch_without_targets_adds_nothing(tmp_path):
    model = LlamaForCausalLM()
    trainer = _trainer(Trainer, model, 0.1, tmp_path)
    trainer.model_accepts_loss_kwargs = True
    batch = _batch()
    batch["labels"] = torch.full_like(batch["labels"], -100)
    loss = _repaired(trainer, model, torch.tensor(5), batch)
    loss.backward()
    assert loss.item() == 0
    assert all(not p.grad.any() for p in model.parameters() if p.grad is not None)


def test_evaluation_averages_over_the_predicted_tokens(tmp_path):
    model = LlamaForCausalLM()
    trainer = _trainer(Trainer, model, 0.1, tmp_path)
    trainer.model_accepts_loss_kwargs = True
    batch = _batch()
    batch["labels"] = batch["input_ids"].clone()
    with torch.no_grad():
        mean = Trainer.compute_loss(trainer, model, dict(batch))
        count = torch.tensor(batch["labels"].numel())
        got = _repaired(trainer, model, count, batch)
    old = "num_items_in_batch" not in inspect.signature(LabelSmoother.__call__).parameters
    torch.testing.assert_close(got, mean if old else mean * 8 / 9)


def test_fallback_when_forward_skips_fused_ce(tmp_path):
    eps = 0.1
    ref_model = LlamaForCausalLM(fused = False)
    ref_loss, ref_grads = _loss_and_grads(
        _trainer(Trainer, ref_model, eps, tmp_path), ref_model, None
    )
    model = LlamaForCausalLM(fused = False)
    trainer = _trainer(_FusedTrainer, model, eps, tmp_path)
    before = dict(fls.STATS)
    loss, grads = _loss_and_grads(trainer, model, None)
    assert fls.STATS["fallback"] == before["fallback"] + 1 and fls.STATS["fused"] == before["fused"]
    torch.testing.assert_close(loss, ref_loss)
    for g, r in zip(grads, ref_grads):
        torch.testing.assert_close(g, r)
    _loss_and_grads(trainer, model, None)
    assert fls.STATS["fallback"] == before["fallback"] + 1 and fls.STATS["fused"] == before["fused"]


def test_not_engaged_outside_training(tmp_path):
    model = LlamaForCausalLM()
    trainer = _trainer(_FusedTrainer, model, 0.1, tmp_path)
    before = dict(fls.STATS)
    model.eval()
    with torch.no_grad():
        trainer.compute_loss(model, dict(_batch()))
    model.train()
    trainer.compute_loss(model, dict(_batch()), return_outputs = True)
    assert fls.STATS["fused"] == before["fused"] and fls.STATS["fallback"] == before["fallback"]
    assert fls.STATS.get("skip_eval", 0) == before.get("skip_eval", 0) + 2
    assert model.logits_built == 2


def test_opt_out_env_set_after_import_is_honored(tmp_path, monkeypatch):
    # llama.py imports this module with unsloth, so the flag must be read at dispatch.
    model = LlamaForCausalLM()
    trainer = _trainer(_FusedTrainer, model, 0.1, tmp_path)
    monkeypatch.setenv("UNSLOTH_FUSED_LABEL_SMOOTHING", "0")
    before = dict(fls.STATS)
    _loss_and_grads(trainer, model, None)
    assert fls.STATS["fused"] == before["fused"]
    assert fls.STATS.get("skip_off", 0) == before.get("skip_off", 0) + 1
    monkeypatch.setenv("UNSLOTH_FUSED_LABEL_SMOOTHING", "1")
    _loss_and_grads(trainer, model, None)
    assert fls.STATS["fused"] == before["fused"] + 1


def test_sft_compute_loss_routes_through_fused_label_smoothing():
    source = (ROOT / "unsloth" / "models" / "rl_replacements.py").read_text(encoding = "utf-8")
    body = source[source.index("def sft_trainer_compute_loss(") :]
    body = body[: body.index('RL_FUNCTIONS["sft_trainer"].append(sft_trainer_compute_loss)')]
    assert "fused_label_smoothing_compute_loss" in body
    assert not re.search(r"outputs = super\(\)\.compute_loss\(", body)


def test_forward_with_own_labels_is_not_smoothed(tmp_path):
    # This parent never hands the label-free forward to LabelSmoother, so the loss stays plain.
    model = LlamaForCausalLM()
    trainer = _trainer(Trainer, model, 0.1, tmp_path)
    batch = _batch()
    before = dict(fls.STATS)

    def parent():
        out = model(**batch)
        with torch.no_grad():
            extra = model(input_ids = batch["input_ids"])
        assert extra["logits"].numel() > 0
        return out["loss"]

    model.train()
    loss = fls.fused_label_smoothing_compute_loss(trainer, model, dict(batch), False, None, parent)
    n = (batch["labels"][:, 1:] != -100).sum()
    ref = (
        torch.nn.functional.cross_entropy(
            model.lm_head(model.embed(batch["input_ids"]))[:, :-1].reshape(-1, VOCAB),
            batch["labels"][:, 1:].reshape(-1),
            reduction = "sum",
        )
        / n
    )
    torch.testing.assert_close(loss.double(), ref)
    assert fls.STATS["fused"] == before["fused"] and fls.STATS["fallback"] == before["fallback"]
    assert type(trainer.label_smoother).__name__ == "LabelSmoother"
