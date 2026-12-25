# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""KTO reads its rows in order and cuts its "mismatched" KL pairs from neighbours, so Unsloth shuffles the rows once
where TRL < 1.20 does not. The TRL code around that place is quoted here: a job has only one TRL installed."""

import ast
import textwrap
from types import SimpleNamespace

import pytest

datasets = pytest.importorskip("datasets")
import unsloth.models.rl_replacements as rl  # noqa: E402

TRL_0_23 = """
    def __init__(self, train_dataset, eval_dataset, args):
        # Get KL datasets if needed
        if self.calculate_KL:
            train_kl_dataset = train_dataset.map(roll, batched=True, batch_size=args.per_device_train_batch_size)
            train_dataset = concatenate_datasets([train_dataset, train_kl_dataset.select_columns(["KL"])], axis=1)
            eval_kl_dataset = eval_dataset.map(roll, batched=True, batch_size=args.per_device_train_batch_size)
            eval_dataset = concatenate_datasets([eval_dataset, eval_kl_dataset.select_columns(["KL"])], axis=1)
        return train_dataset, eval_dataset
"""
TRL_1_9 = """
    def _prepare_dataset(self, dataset, args, dataset_name):
            # Add KL completions if needed. The KL term is estimated from mismatched (prompt, completion) pairs, built
            # by rotating the completions by +1 within each batch of size `per_device_train_batch_size`:
            if self.calculate_KL:
                dataset = dataset.map(roll, batched=True, batch_size=args.per_device_train_batch_size)
            return dataset
"""


def _roll(batch):
    return {"KL": [batch["completion"][-1]] + batch["completion"][:-1]}


def _rewrite(name, source):
    for edit in rl.RL_FUNCTIONS["kto_trainer"]:
        source = edit(name, source)
    return source


def _run(source, train, evaluation, batch_size):
    """TRL's quoted code after Unsloth's rewrite, on real datasets."""
    name = ast.parse(textwrap.dedent(source)).body[0].name
    space = {
        "roll": _roll,
        "Dataset": datasets.Dataset,
        "concatenate_datasets": datasets.concatenate_datasets,
    }
    exec(textwrap.dedent(_rewrite(name, source)), space)
    trainer = SimpleNamespace(calculate_KL = True)
    args = SimpleNamespace(per_device_train_batch_size = batch_size, seed = 3407)
    if name == "__init__":
        return space[name](trainer, train, evaluation, args)
    return tuple(
        space[name](trainer, d, args, k) for d, k in ((train, "train"), (evaluation, "eval"))
    )


def _rows(n, side_by_side):
    good = [{"prompt": i, "completion": i, "label": True} for i in range(n)]
    bad = [{"prompt": i, "completion": -i - 1, "label": False} for i in range(n)]
    rows = [r for pair in zip(good, bad) for r in pair] if side_by_side else good + bad
    return datasets.Dataset.from_list(rows)


@pytest.mark.parametrize("source", [TRL_0_23, TRL_1_9], ids = ["trl-0.23", "trl-1.9"])
@pytest.mark.parametrize("batch_size", [2, 8])
def test_kl_pairs_are_not_the_training_rows(source, batch_size):
    # Studio's rows and trl-lib/kto-mix-14k: both answers of a prompt side by side.
    rows = _rows(256, side_by_side = True)
    train, evaluation = _run(source, rows, rows, batch_size)
    own = 0
    for i in range(0, len(train), batch_size):
        batch = train[i : i + batch_size]
        trained = set(zip(batch["prompt"], batch["completion"]))
        own += sum(pair in trained for pair in zip(batch["prompt"], batch["KL"]))
    assert (
        own <= len(train) // 20
    ), f"{own} of {len(train)} KL pairs are training rows of their own batch"
    key = lambda r: (r["prompt"], r["completion"], r["label"])  # noqa: E731
    assert sorted(map(key, train)) == sorted(map(key, rows))
    assert evaluation["completion"] == rows["completion"]


@pytest.mark.parametrize("source", [TRL_0_23, TRL_1_9], ids = ["trl-0.23", "trl-1.9"])
def test_first_steps_see_good_and_bad_answers(source):
    # How TRL unpairs chosen / rejected rows: every good answer, then every bad one.
    train, _ = _run(source, _rows(240, side_by_side = False), _rows(4, side_by_side = False), 2)
    assert 0.3 < sum(train["label"][:120]) / 120 < 0.7


def test_installed_trl_shuffles_exactly_once():
    trainer = pytest.importorskip("trl.trainer.kto_trainer")
    source = open(trainer.__file__, encoding = "utf-8").read()
    if "class KTOTrainer" in source and "KL_" not in source:
        trainer = pytest.importorskip("trl.experimental.kto.kto_trainer")  # TRL 0.26 - 1.7
        source = open(trainer.__file__, encoding = "utf-8").read()
    kto = next(
        n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "KTOTrainer"
    )
    methods = [n for n in kto.body if isinstance(n, ast.FunctionDef)]
    text = [ast.get_source_segment(source, n, padded = True) for n in methods]
    text = "".join(_rewrite(n.name, t) for n, t in zip(methods, text))
    assert text.count("dataset.shuffle(seed") == 1
