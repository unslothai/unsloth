# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""accelerate's mixed-precision prepare wraps `model.forward` in autocast and never takes it off, so after
`trainer.train()` the live model kept computing its float32 modules in 16 bits while a reload of the saved
checkpoint did not: Inkling 2 LoRA logits differed by 6 to 12% from the reloaded adapter with equal weights.
The Trainer now keeps the wrapper for its own train / evaluate / predict and the live model is left as loaded.
Runs on CPU (bf16 autocast) with the real Trainer and Accelerator."""

import ast
import importlib.util
import pathlib

import pytest
import torch

transformers = pytest.importorskip("transformers")
pytest.importorskip("accelerate")

_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _scope():
    path = _ROOT / "unsloth" / "_accelerate_amp_scope.py"
    spec = importlib.util.spec_from_file_location("_unsloth_accelerate_amp_scope", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _MixedPrecisionToy(torch.nn.Module):
    """A bf16 projection feeding a float32 gate that casts its own input, like Inkling 2's loop gates."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.proj = torch.nn.Linear(16, 16).to(torch.bfloat16)
        self.gate = torch.nn.Linear(16, 16)  # float32 on purpose
        self.autocast_seen = []

    def forward(
        self,
        x,
        labels = None,
    ):
        self.autocast_seen.append(torch.is_autocast_enabled("cpu"))
        h = self.proj(x.to(torch.bfloat16))
        logits = self.gate(h.float())
        loss = None if labels is None else ((logits.float() - labels) ** 2).mean()
        return {"loss": loss, "logits": logits}


class _List(torch.utils.data.Dataset):
    def __init__(self, n = 8):
        g = torch.Generator().manual_seed(1)
        self.rows = [
            {"x": torch.randn(16, generator = g), "labels": torch.randn(16, generator = g)}
            for _ in range(n)
        ]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def _trainer(model, tmp_path):
    from transformers import Trainer, TrainingArguments

    kw = dict(
        output_dir = str(tmp_path),
        per_device_train_batch_size = 4,
        per_device_eval_batch_size = 4,
        max_steps = 2,
        learning_rate = 0.0,  # weights stay put, so only the forward wrapper can change the logits
        bf16 = True,
        report_to = "none",
        save_strategy = "no",
        remove_unused_columns = False,
        logging_steps = 1,
    )
    try:
        args = TrainingArguments(use_cpu = True, **kw)
    except TypeError:
        args = TrainingArguments(no_cuda = True, **kw)
    return Trainer(model = model, args = args, train_dataset = _List(), eval_dataset = _List(4))


def _logits(model, x):
    with torch.no_grad():
        return model(x)["logits"].float()


@pytest.fixture
def scoped_trainer_class():
    from transformers import Trainer

    saved = {
        n: Trainer.__dict__[n] for n in ("train", "evaluate", "predict") if n in Trainer.__dict__
    }
    # Without the module (the tree before the fix) the stock Trainer runs, which shows the bug.
    if (_ROOT / "unsloth" / "_accelerate_amp_scope.py").exists():
        _scope().install_accelerate_amp_scope(Trainer)
    yield Trainer
    for n, f in saved.items():
        setattr(Trainer, n, f)


def test_trained_model_computes_like_a_fresh_load(tmp_path, scoped_trainer_class):
    model = _MixedPrecisionToy()
    x = torch.randn(3, 16, generator = torch.Generator().manual_seed(2))
    before = _logits(model, x)
    trainer = _trainer(model, tmp_path)
    trainer.train()
    # The Trainer itself trained under bf16 autocast, as before.
    assert any(model.autocast_seen), "training did not run under autocast"
    model.autocast_seen.clear()
    after = _logits(model, x)
    assert model.autocast_seen == [False]
    assert torch.equal(before, after), (before - after).abs().max().item()


def test_evaluate_and_a_second_train_keep_autocast(tmp_path, scoped_trainer_class):
    model = _MixedPrecisionToy()
    trainer = _trainer(model, tmp_path)
    trainer.train()
    model.autocast_seen.clear()
    trainer.evaluate()
    assert model.autocast_seen and all(model.autocast_seen)
    model.autocast_seen.clear()
    trainer.train()
    assert model.autocast_seen and all(model.autocast_seen)
    model.autocast_seen.clear()
    _logits(model, torch.zeros(1, 16))
    assert model.autocast_seen == [False]


def test_kill_switch_keeps_old_behaviour(tmp_path, scoped_trainer_class, monkeypatch):
    monkeypatch.setenv("UNSLOTH_KEEP_ACCELERATE_AUTOCAST", "1")
    model = _MixedPrecisionToy()
    trainer = _trainer(model, tmp_path)
    trainer.train()
    model.autocast_seen.clear()
    _logits(model, torch.zeros(1, 16))
    assert model.autocast_seen == [True]


def test_a_forward_set_after_training_is_kept(tmp_path, scoped_trainer_class):
    model = _MixedPrecisionToy()
    trainer = _trainer(model, tmp_path)
    trainer.train()
    marker = []

    def custom(*a, **k):
        marker.append(1)
        return type(model).forward(model, *a, **k)

    model.forward = custom
    trainer.evaluate()
    assert model.forward is custom and marker


def test_a_twice_prepared_model_is_fully_unwrapped():
    # accelerate < 1.16 wraps again when a prepared model is prepared a second time (a second train()).
    from accelerate import Accelerator

    scope = _scope()
    model = _MixedPrecisionToy()
    acc = Accelerator(mixed_precision = "bf16", cpu = True)
    acc.prepare_model(model)
    acc._models.clear()
    acc.prepare_model(model)
    assert scope.strip_accelerate_amp_forward(model)
    assert "forward" not in model.__dict__
    _logits(model, torch.zeros(1, 16))
    assert model.autocast_seen == [False]
    assert scope.restore_accelerate_amp_forward(model)
    model.autocast_seen.clear()
    _logits(model, torch.zeros(1, 16))
    assert model.autocast_seen == [True]


def test_installed_at_import():
    src = (_ROOT / "unsloth" / "_gpu_init.py").read_text(encoding = "utf-8")
    calls = [
        n.func.id
        for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    ]
    assert "install_accelerate_amp_scope" in calls
