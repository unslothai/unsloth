# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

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


def _trainer(model, tmp_path, **changes):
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
    kw.update(changes)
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
        n: Trainer.__dict__[n]
        for n in ("train", "evaluate", "predict", "create_accelerator_and_postprocess")
        if n in Trainer.__dict__
    }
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


@pytest.fixture
def fresh_accelerator_state(monkeypatch):
    # Accelerate's states are process-wide singletons: swap the dicts, never .clear() the shared ones.
    from accelerate.state import AcceleratorState, GradientState, PartialState
    for state in (PartialState, AcceleratorState, GradientState):
        monkeypatch.setattr(state, "_shared_state", {})


def test_a_twice_prepared_model_is_fully_unwrapped(fresh_accelerator_state):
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


@pytest.mark.parametrize("later", ["none", "bf16", "no", "config only"])
def test_an_earlier_trainer_clips_unscaled_gradients(
    tmp_path, scoped_trainer_class, monkeypatch, later
):
    """A later trainer or config changes the precision Accelerate keeps for the whole process."""
    from accelerate.state import AcceleratorState

    monkeypatch.setenv("ACCELERATE_MIXED_PRECISION", "no")  # put back after the test

    def norms(later):
        model = torch.nn.Module()
        model.proj = torch.nn.Linear(16, 16, bias = False)
        torch.nn.init.eye_(model.proj.weight)

        def forward(x, labels = None):
            seen.append(torch.get_autocast_dtype("cpu"))
            return {"loss": ((model.proj(x).float() - labels) ** 2).mean()}

        seen = []
        model.forward = forward
        monkeypatch.setenv("ACCELERATE_MIXED_PRECISION", "fp16")
        first = _trainer(model, tmp_path, bf16 = False, fp16 = True, max_grad_norm = 1.0)
        # Accelerate makes no fp16 scaler for a CPU: give it the one of a GPU.
        first.accelerator.native_amp = True
        first.accelerator.scaler = torch.amp.GradScaler("cpu", init_scale = 256.0)
        monkeypatch.setenv("ACCELERATE_MIXED_PRECISION", "no")
        if later in ("bf16", "no"):
            _trainer(_MixedPrecisionToy(), tmp_path, bf16 = later == "bf16")
        elif later == "config only":
            transformers.TrainingArguments(output_dir = str(tmp_path), use_cpu = True)
        before = AcceleratorState._shared_state.get("_mixed_precision")
        assert before == {"none": "fp16", "config only": None}.get(later, later)
        first.train()
        after = AcceleratorState._shared_state.get("_mixed_precision")
        assert after == (before or "fp16") and set(seen) == {torch.float16}
        return [x["grad_norm"] for x in first.state.log_history if "grad_norm" in x]

    alone = norms("none")
    assert alone and 0 < max(alone) < 50
    assert norms(later) == alone
