# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""compute_metrics must block padding-free: UNSLOTH_RETURN_LOGITS is set only after the decision."""

from __future__ import annotations

import ast
import contextlib
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

RL_SOURCE = Path(__file__).resolve().parents[1] / "unsloth" / "models" / "rl.py"


def _prediction_step():
    tree = ast.parse(RL_SOURCE.read_text(encoding = "utf-8"))
    patch_rl = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "PatchRL")
    step = next(
        n
        for n in ast.walk(patch_rl)
        if isinstance(n, ast.FunctionDef) and n.name == "unsloth_prediction_step"
    )
    namespace = {"os": os, "torch": torch, "nested_detach": lambda x: x}
    exec(compile(ast.Module(body = [step], type_ignores = []), str(RL_SOURCE), "exec"), namespace)
    return namespace["unsloth_prediction_step"]


class _Trainer:
    label_names = ["labels"]
    can_return_loss = False
    args = SimpleNamespace(device = "cpu", past_index = -1)

    def __init__(self):
        self.model = SimpleNamespace()
        self.seen = []

    def _prepare_inputs(self, inputs):
        return inputs

    def compute_loss_context_manager(self):
        return contextlib.nullcontext()

    def _get_num_items_in_batch(self, batches, device):
        return None

    def compute_loss(self, model, inputs, **kwargs):
        self.seen.append(dict(inputs))
        return torch.tensor(1.0), (None, torch.zeros(1, 2))


@pytest.mark.parametrize("prediction_loss_only", [True, False])
def test_a_packed_eval_batch_runs_without_a_cache(prediction_loss_only):
    trainer = _Trainer()
    inputs = {"labels": torch.zeros(1, 4), "packed_seq_lengths": torch.tensor([2, 2])}
    _prediction_step()(trainer, trainer.model, inputs, prediction_loss_only, None)
    assert trainer.seen[0]["use_cache"] is False
    assert "use_cache" not in inputs, "the collated batch was mutated"


def test_a_padded_eval_batch_is_left_alone():
    trainer = _Trainer()
    _prediction_step()(trainer, trainer.model, {"labels": torch.zeros(1, 4)}, False, None)
    assert "use_cache" not in trainer.seen[0]


def test_an_explicit_use_cache_wins():
    trainer = _Trainer()
    inputs = {
        "labels": torch.zeros(1, 4),
        "packed_seq_lengths": torch.tensor([4]),
        "use_cache": True,
    }
    _prediction_step()(trainer, trainer.model, inputs, False, None)
    assert trainer.seen[0]["use_cache"] is True


@pytest.fixture
def _patched(monkeypatch):
    import unsloth

    if getattr(unsloth, "DEVICE_TYPE", None) == "mlx":
        pytest.skip("unsloth.trainer is the MLX shim, where padding-free does not apply")
    import unsloth.trainer as trainer_module

    monkeypatch.delenv("UNSLOTH_RETURN_LOGITS", raising = False)
    injected = []
    monkeypatch.setattr(
        trainer_module, "enable_padding_free_metadata", lambda m, t: injected.append(m)
    )
    monkeypatch.setattr(trainer_module, "enable_sample_packing", lambda m, t: None)

    class _StubSFTTrainer:
        def __init__(
            self,
            model = None,
            args = None,
            data_collator = None,
            train_dataset = None,
            eval_dataset = None,
            processing_class = None,
            compute_loss_func = None,
            compute_metrics = None,
            preprocess_logits_for_metrics = None,
            **kwargs,
        ):
            self.model = model
            self.args = args
            if compute_metrics is not None or preprocess_logits_for_metrics is not None:
                os.environ["UNSLOTH_RETURN_LOGITS"] = "1"

    module = SimpleNamespace(SFTTrainer = _StubSFTTrainer)
    trainer_module._patch_sft_trainer_auto_packing(module)
    return module, injected


class _Forward(torch.nn.Module):
    def forward(
        self,
        input_ids = None,
        **kwargs,
    ):
        return None


@pytest.mark.parametrize(
    "passed",
    [
        {"compute_metrics": lambda p: {}},
        {"preprocess_logits_for_metrics": lambda logits, labels: logits},
        "positional",
    ],
)
def test_metrics_block_padding_free(_patched, passed):
    module, injected = _patched
    config = SimpleNamespace(packing = False, padding_free = None, max_length = 512)
    if passed == "positional":
        module.SFTTrainer(_Forward(), config, None, None, None, None, None, lambda p: {})
    else:
        module.SFTTrainer(model = _Forward(), args = config, **passed)
    assert config.padding_free is False
    assert injected == []


def test_loss_only_eval_keeps_padding_free(_patched):
    module, injected = _patched
    config = SimpleNamespace(packing = False, padding_free = None, max_length = 512)
    module.SFTTrainer(model = _Forward(), args = config)
    assert config.padding_free is True
    assert len(injected) == 1


_ROWS = [{"input_ids": [5, 6]}, {"input_ids": [7, 8, 9]}]


@pytest.fixture(params = ["enable_padding_free_metadata", "enable_sample_packing"])
def _text_trainer(request):
    """A trainer whose TRL text collator one of Unsloth's automatic choices made padding-free."""
    import unsloth

    if getattr(unsloth, "DEVICE_TYPE", None) == "mlx":
        pytest.skip("unsloth.trainer is the MLX shim, where padding-free does not apply")
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

    import unsloth.utils.packing as packing

    class _TextTrainer(SimpleNamespace):  # a plain SimpleNamespace takes no weak reference
        def get_eval_dataloader(self, dataset = None):
            return self.data_collator

        get_test_dataloader = get_eval_dataloader

    trainer = _TextTrainer(
        args = SimpleNamespace(prediction_loss_only = False, remove_unused_columns = True),
        compute_metrics = None,
        data_collator = DataCollatorForLanguageModeling(pad_token_id = 0, padding_free = True),
    )
    getattr(packing, request.param)(_Forward(), trainer)
    from unsloth.trainer import _unpacked_for_evaluation

    _unpacked_for_evaluation(trainer)
    return trainer


def test_predict_gets_one_row_per_text(_text_trainer):
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

    trained = _text_trainer.data_collator
    before = trained(_ROWS)
    batch = _text_trainer.get_test_dataloader(_ROWS)(_ROWS)
    plain = DataCollatorForLanguageModeling(pad_token_id = 0)(_ROWS)
    assert batch["input_ids"].tolist() == [[5, 6, 0], [7, 8, 9]]
    assert batch.keys() == plain.keys()
    assert all(torch.equal(batch[name], plain[name]) for name in plain)

    # Training goes on with its own collator, in packed batches.
    assert _text_trainer.data_collator is trained
    after = trained(_ROWS)
    assert after["input_ids"].tolist() == [[5, 6, 7, 8, 9]]
    assert after["packed_seq_lengths"].tolist() == [2, 3]
    assert after.keys() == before.keys()


def test_only_evaluation_that_needs_logits_is_padded(_text_trainer):
    packed = _text_trainer.data_collator
    assert _text_trainer.get_eval_dataloader(_ROWS) is packed
    # Metrics given after the trainer was built, which a notebook does to try one.
    _text_trainer.compute_metrics = lambda prediction: {}
    assert _text_trainer.get_eval_dataloader(_ROWS)(_ROWS)["input_ids"].shape == (2, 3)
    _text_trainer.args.prediction_loss_only = True
    assert _text_trainer.get_eval_dataloader(_ROWS) is packed
    assert _text_trainer.get_test_dataloader(_ROWS) is packed


def test_rows_packed_by_the_dataset_keep_their_documents(_text_trainer):
    rows = [{"input_ids": [5, 6, 7], "labels": [5, 6, 7], "seq_lengths": [2, 1]}]
    batch = _text_trainer.get_test_dataloader(rows)(rows)
    assert batch["packed_seq_lengths"].tolist() == [2, 1]
    assert batch["position_ids"].tolist() == [[0, 1, 0]]


def test_a_collator_set_later_is_used_as_is(_text_trainer):
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling
    mine = DataCollatorForLanguageModeling(pad_token_id = 0, padding_free = True)
    for collator in (mine, SimpleNamespace(padding_free = True), lambda rows: rows):
        _text_trainer.data_collator = collator
        assert _text_trainer.get_test_dataloader(_ROWS) is collator


def test_spawned_workers_get_the_padded_collator(_text_trainer):
    import pickle
    padded = pickle.loads(pickle.dumps(_text_trainer.get_test_dataloader(_ROWS)))
    assert padded(_ROWS)["input_ids"].shape == (2, 3)


@pytest.mark.parametrize(
    "asked, unpacked",
    [
        ({"max_steps": 5}, True),
        ({"max_steps": 5, "padding_free": True}, False),
        ({"max_steps": 5, "packing": True}, False),
    ],
)
def test_only_the_automatic_choice_unpacks_evaluation(_patched, monkeypatch, asked, unpacked):
    import unsloth.trainer as trainer_module

    module, _ = _patched
    wrapped = []
    monkeypatch.setattr(trainer_module, "_unpacked_for_evaluation", wrapped.append)
    monkeypatch.setattr(
        trainer_module, "one_row_per_example", lambda collator: collator or object()
    )
    config = SimpleNamespace(**{"packing": False, "padding_free": None, "max_length": 512, **asked})
    trainer = module.SFTTrainer(model = _Forward(), args = config)
    assert wrapped == ([trainer] if unpacked else [])
