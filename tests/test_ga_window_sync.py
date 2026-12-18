# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A dataloader without a length that runs out mid gradient accumulation window: every window gets its own optimizer
step and no gradient leaks into the next epoch (transformers before 5.27.1 carried the leftover batches over).
CPU only: a one-parameter model whose per-batch gradient is the batch value."""

import importlib.util
import inspect
import pathlib
import tempfile

import pytest
import torch
from torch import nn
from torch.utils.data import IterableDataset

ROOT = pathlib.Path(__file__).resolve().parents[1]
PATH = ROOT / "unsloth" / "models" / "_ga_window_sync.py"


def _load():
    spec = importlib.util.spec_from_file_location("_unsloth_ga_window_sync_test", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# The window loop as transformers 4.57 (_inner_training_loop), 5.26 (_run_epoch) and 5.27.1 (fixed) write it.
LOOP_457 = """
for _ in range(total_updates):
    for i, inputs in enumerate(batch_samples):
        step += 1
        do_sync_step = (step + 1) % args.gradient_accumulation_steps == 0 or (step + 1) == steps_in_epoch
        self.accelerator.gradient_state._set_sync_gradients(do_sync_step)
"""
LOOP_526 = """
for i, inputs in enumerate(batch_samples):
    step += 1
    do_sync_step = (step + 1) % self.args.gradient_accumulation_steps == 0 or (step + 1) == steps_in_epoch
    self.accelerator.gradient_state._set_sync_gradients(do_sync_step)
"""
LOOP_5271 = """
for i, inputs in enumerate(batch_samples):
    step += 1
    do_sync_step = (step + 1) % self.args.gradient_accumulation_steps == 0 or (step + 1) == steps_in_epoch
    if i == len(batch_samples) - 1:
        do_sync_step = True
"""


@pytest.mark.parametrize("source", [LOOP_457, LOOP_526], ids = ["inner_training_loop", "run_epoch"])
def test_source_gets_last_batch_sync(source):
    fixed = _load().sync_short_accumulation_windows(source)
    assert fixed.count("or (step + 1) == steps_in_epoch or i == len(batch_samples) - 1") == 1
    compile(fixed, "<loop>", "exec")


def test_fixed_upstream_and_kill_switch_leave_source(monkeypatch):
    module = _load()
    assert module.sync_short_accumulation_windows(LOOP_5271) is LOOP_5271
    assert module.sync_short_accumulation_windows("no window loop here") == "no window loop here"
    monkeypatch.setenv("UNSLOTH_GA_WINDOW_SYNC", "0")
    assert module.sync_short_accumulation_windows(LOOP_526) is LOOP_526


class _Batches(IterableDataset):
    def __iter__(self):
        for value in range(1, 11):
            yield {"x": torch.tensor([float(value)]), "labels": torch.tensor([0.0])}


class _OneParam(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        x,
        labels = None,
    ):
        return {"loss": (self.a * x).sum()}


def test_iterable_dataset_short_window_does_not_leak():
    transformers = pytest.importorskip("transformers")
    from transformers import Trainer, TrainerCallback, TrainingArguments

    if not hasattr(Trainer, "_run_epoch"):
        pytest.skip(
            "this transformers keeps the window loop in _inner_training_loop (fixed in Unsloth's loop rewrite)"
        )

    class _Trainer(Trainer):
        pass

    module = _load()
    # Importing unsloth (as a test session does) has already patched Trainer: then there is nothing left to patch.
    already = getattr(Trainer._run_epoch, "_unsloth_ga_window_sync", False)
    original = getattr(Trainer._run_epoch, "_unsloth_original", Trainer._run_epoch)
    upstream_fixed = bool(module._ALREADY_SYNCED.search(inspect.getsource(original)))
    assert module.patch_trainer_short_window_sync(_Trainer) is (not upstream_fixed and not already)
    if not upstream_fixed:
        assert getattr(_Trainer._run_epoch, "_unsloth_ga_window_sync", False)

    grads = []

    class _Grads(TrainerCallback):
        def on_pre_optimizer_step(
            self,
            args,
            state,
            control,
            model = None,
            **kwargs,
        ):
            grads.append(round(model.a.grad.item(), 4))

    with tempfile.TemporaryDirectory() as output_dir:
        args = TrainingArguments(
            output_dir = output_dir,
            per_device_train_batch_size = 1,
            gradient_accumulation_steps = 4,
            max_steps = 6,
            learning_rate = 0.0,
            max_grad_norm = 0.0,
            report_to = "none",
            save_strategy = "no",
            use_cpu = True,
            disable_tqdm = True,
            average_tokens_across_devices = False,
        )
        _Trainer(
            model = _OneParam(), args = args, train_dataset = _Batches(), callbacks = [_Grads()]
        ).train()
    # 10 batches per epoch in windows of 4, 4, 2; each micro-batch loss is divided by its window's batch count.
    assert grads == [2.5, 6.5, 9.5] * 2, (transformers.__version__, grads)


def test_patched_run_epoch_keeps_file_and_lines():
    pytest.importorskip("transformers")
    from transformers import Trainer

    if not hasattr(Trainer, "_run_epoch"):
        pytest.skip("no _run_epoch in this transformers")

    class _Trainer(Trainer):
        pass

    _load().patch_trainer_short_window_sync(_Trainer)
    patched = _Trainer._run_epoch
    original = getattr(patched, "_unsloth_original", None)
    if original is None:
        pytest.skip("this transformers already steps on each window's last batch")
    assert (patched.__code__.co_filename, patched.__code__.co_firstlineno) == (
        original.__code__.co_filename,
        original.__code__.co_firstlineno,
    )
    assert patched.__code__.co_name == "_run_epoch"
