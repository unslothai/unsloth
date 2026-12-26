# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
import ast
import textwrap
from pathlib import Path
from types import SimpleNamespace

import datasets
import pytest

import unsloth.models.rl_replacements as rl
import trl

TRL_0_23 = """
    def __init__(self, train_dataset, eval_dataset, args):
        if self.calculate_KL:
            train_kl_dataset = train_dataset.map(roll, batched=True, batch_size=args.per_device_train_batch_size)
            train_dataset = concatenate_datasets([train_dataset, train_kl_dataset.select_columns(["KL"])], axis=1)
            eval_kl_dataset = eval_dataset.map(roll, batched=True, batch_size=args.per_device_train_batch_size)
            eval_dataset = concatenate_datasets([eval_dataset, eval_kl_dataset.select_columns(["KL"])], axis=1)
        return train_dataset, eval_dataset
"""
TRL_1_9 = """
    def _prepare_dataset(self, dataset, args, dataset_name):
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
    name = ast.parse(textwrap.dedent(source)).body[0].name
    space = {
        "roll": _roll,
        "Dataset": datasets.Dataset,
        "concatenate_datasets": datasets.concatenate_datasets,
    }
    rewritten = _rewrite(name, source)
    assert _rewrite(name, rewritten) == rewritten
    exec(textwrap.dedent(rewritten), space)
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
    assert train.select_columns(rows.column_names)[:] == rows.shuffle(seed = 3407)[:]
    assert evaluation["completion"] == rows["completion"]


@pytest.mark.parametrize("source", [TRL_0_23, TRL_1_9], ids = ["trl-0.23", "trl-1.9"])
def test_first_steps_see_good_and_bad_answers(source):
    # How TRL unpairs chosen / rejected rows: every good answer, then every bad one.
    train, _ = _run(source, _rows(240, side_by_side = False), _rows(4, side_by_side = False), 2)
    assert 0.3 < sum(train["label"][:120]) / 120 < 0.7


def test_installed_trl_shuffles_exactly_once():
    root = Path(trl.__file__).parent
    for path in (root / "trainer/kto_trainer.py", root / "experimental/kto/kto_trainer.py"):
        if path.is_file():
            source = path.read_text(encoding = "utf-8")
            if "class KTOTrainer" in source and "calculate_KL" in source:
                break
    else:
        pytest.fail("Cannot find TRL's KTO implementation")
    kto = next(
        n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "KTOTrainer"
    )
    methods = [n for n in kto.body if isinstance(n, ast.FunctionDef)]
    text = [ast.get_source_segment(source, n, padded = True) for n in methods]
    text = "".join(_rewrite(n.name, t) for n, t in zip(methods, text))
    assert text.count("dataset.shuffle(seed") == 1
