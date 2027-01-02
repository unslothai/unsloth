# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

import importlib  # noqa: E402
import json  # noqa: E402
import types  # noqa: E402
from unittest.mock import MagicMock  # noqa: E402

import pytest  # noqa: E402
from datasets import ClassLabel, Dataset, DatasetDict  # noqa: E402

try:  # noqa: E402
    from ._muon_stand_in import use_muon_stand_in
except ImportError:
    from _muon_stand_in import use_muon_stand_in

_STUBBED: list[str] = []


def _stub_if_missing(name, attrs):
    if name in sys.modules:
        return
    try:
        importlib.import_module(name)
        return
    except Exception:  # noqa: BLE001 - stub unusable imports
        pass
    _STUBBED.append(name)
    mod = types.ModuleType(name)
    mod.__spec__ = None
    for attr in attrs:
        setattr(mod, attr, MagicMock())
    sys.modules[name] = mod
    parent, _, child = name.rpartition(".")
    if parent and parent in sys.modules:
        setattr(sys.modules[parent], child, mod)


_stub_if_missing("unsloth", ("FastLanguageModel", "FastVisionModel", "is_bfloat16_supported"))
_stub_if_missing("unsloth.chat_templates", ("get_chat_template",))
_stub_if_missing("trl", ("SFTTrainer", "SFTConfig"))

from core.training import trainer as _trainer  # noqa: E402,F401
from core.training import worker  # noqa: E402

for _name in reversed(_STUBBED):
    sys.modules.pop(_name, None)


def _module(name, **attrs):
    mod = types.ModuleType(name)
    mod.__spec__ = None
    mod.__dict__.update(attrs)
    return mod


def _pairs(prefix, count):
    return [{"anchor": f"{prefix} q{i}", "positive": f"{prefix} a{i}"} for i in range(count)]


HUB_SPLITS = {"train": _pairs("train", 40), "dev": _pairs("dev", 20)}


@pytest.fixture
def run_embedding(monkeypatch, tmp_path):
    seen = {}
    fast = MagicMock()
    model = fast.from_pretrained.return_value
    model.named_modules.return_value = [("0.auto_model.layers.0.self_attn.q_proj", None)]

    class Trainer:
        def __init__(self, **kwargs):
            seen["trainer"] = kwargs

        def remove_callback(self, callback):
            pass

        def train(self, **kwargs):
            pass

    def training_arguments(**kwargs):
        seen["args"] = kwargs
        return types.SimpleNamespace(**kwargs)

    from utils.datasets import cache_safe

    load_files = cache_safe.load_dataset_cache_safe

    def load_dataset(path, *args, split, **kwargs):
        if path in ("csv", "json"):
            return load_files(path, *args, split = split, **kwargs)
        return Dataset.from_list(HUB_SPLITS[split])

    monkeypatch.setitem(
        sys.modules,
        "unsloth",
        _module(
            "unsloth",
            FastSentenceTransformer = fast,
            is_bfloat16_supported = lambda: False,
        ),
    )
    use_muon_stand_in(monkeypatch)
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        _module(
            "sentence_transformers",
            SentenceTransformerTrainer = Trainer,
            SentenceTransformerTrainingArguments = training_arguments,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers.losses",
        _module(
            "sentence_transformers.losses",
            MultipleNegativesRankingLoss = lambda model: "matches",
            CosineSimilarityLoss = lambda model, loss_fct: types.SimpleNamespace(error = loss_fct),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers.training_args",
        _module(
            "sentence_transformers.training_args",
            BatchSamplers = types.SimpleNamespace(
                BATCH_SAMPLER = "any batch", NO_DUPLICATES = "no duplicates"
            ),
        ),
    )
    monkeypatch.setattr(cache_safe, "load_dataset_cache_safe", load_dataset)
    monkeypatch.setattr(worker, "_model_load_security_error", lambda *a, **k: None)
    monkeypatch.setattr(worker, "_start_worker_stop_poller", lambda *a, **k: None)
    monkeypatch.setattr(worker, "_emit_resource_provenance", lambda *a, **k: True)

    def write_csv(name, rows):
        path = tmp_path / name
        path.write_text(
            "anchor,positive\n" + "".join(f"{r['anchor']},{r['positive']}\n" for r in rows)
        )
        return str(path)

    def run(**config):
        events = []
        worker._run_embedding_training(
            types.SimpleNamespace(put = events.append),
            None,
            {
                "model_name": "unsloth/all-MiniLM-L6-v2",
                "training_type": "Full Finetuning",
                "output_dir": "embedding-eval",
                "max_steps": 10,
                "batch_size": 8,
                **config,
            },
        )
        assert [e for e in events if e["type"] == "error"] == []
        sentence_transformer = sys.modules["unsloth"].FastSentenceTransformer
        run.peft_call = sentence_transformer.get_peft_model.call_args
        return seen["trainer"], seen["args"], events

    run.write_csv = write_csv
    run.model = model
    return run


def _rows(dataset):
    return dataset.to_list() if dataset is not None else None


@pytest.mark.parametrize(
    "asked, given",
    [
        (["all-linear"], "all-linear"),
        (["query", "value"], ["query", "value"]),
        (["all-linear", "query"], ["query"]),
        ([], ["q_proj", "k_proj", "v_proj", "o_proj"]),
        (None, ["q_proj", "k_proj", "v_proj", "o_proj"]),
    ],
)
@pytest.mark.parametrize("resumed", [False, True])
def test_embedding_lora_gets_target_modules_that_peft_knows(run_embedding, asked, given, resumed):
    """The page sends the list ["all-linear"]; PEFT looked for a layer of that name and the run stopped."""
    config = {"resume_from_checkpoint": "embedding-eval/checkpoint-1"} if resumed else {}
    run_embedding(
        hf_dataset = "sentence-transformers/all-nli",
        training_type = "LoRA/QLoRA",
        target_modules = asked,
        **config,
    )
    assert run_embedding.peft_call.kwargs["target_modules"] == given


@pytest.mark.parametrize(
    "asked, given",
    [
        (list(_trainer._STUDIO_DEFAULT_TARGETS), "all-linear"),
        (None, "all-linear"),
        (["query"], ["query"]),
        # A picked name that is not there stays, so PEFT says so.
        (["q_proj"], ["q_proj"]),
    ],
)
def test_embedding_model_without_the_default_layer_names_gets_lora(run_embedding, asked, given):
    """bge-small has no preset of its own, so the page sends q_proj and the like; BERT has query, key, value, dense."""
    run_embedding.model.named_modules.return_value = [
        (f"0.auto_model.encoder.layer.0.attention.self.{leaf}", None) for leaf in ("query", "key")
    ]
    run_embedding(
        hf_dataset = "sentence-transformers/all-nli",
        training_type = "LoRA/QLoRA",
        target_modules = asked,
    )
    assert run_embedding.peft_call.kwargs["target_modules"] == given


@pytest.mark.parametrize(
    "names",
    [
        ("query", "key", "value", "dense"),  # bge, e5, gte
        ("Wqkv", "Wo", "Wi"),  # ModernBERT
        ("q", "k", "v", "o", "dense"),  # all-mpnet-base-v2
        ("q_lin", "k_lin", "v_lin", "out_lin", "lin1", "lin2"),  # DistilBERT
    ],
)
def test_encoders_without_a_preset_get_lora_on_every_linear_layer(names):
    model = types.SimpleNamespace(named_modules = lambda: [(f"0.layer.0.{n}", None) for n in names])
    config = {"target_modules": list(_trainer._STUDIO_DEFAULT_TARGETS)}
    assert worker._embedding_target_modules(config, model) == "all-linear"
    # A list that the user picked stays, whether the model has these layers or not.
    for own in ([names[0]], ["q_proj", "v_proj"]):
        assert worker._embedding_target_modules({"target_modules": own}, model) == own


def test_embedding_model_with_the_default_layer_names_keeps_them(run_embedding):
    defaults = list(_trainer._STUDIO_DEFAULT_TARGETS)
    run_embedding(
        hf_dataset = "sentence-transformers/all-nli",
        training_type = "LoRA/QLoRA",
        target_modules = defaults,
    )
    assert run_embedding.peft_call.kwargs["target_modules"] == defaults


def test_full_finetuning_of_an_embedding_model_adds_no_lora(run_embedding):
    run_embedding(hf_dataset = "sentence-transformers/all-nli", target_modules = ["all-linear"])
    assert run_embedding.peft_call is None


def test_embedding_run_evaluates_on_the_chosen_eval_split(run_embedding):
    trainer, args, _ = run_embedding(
        hf_dataset = "sentence-transformers/all-nli",
        train_split = "train",
        eval_split = "dev",
        eval_steps = 0.1,
        dataset_slice_end = 9,
    )

    assert _rows(trainer["eval_dataset"]) == HUB_SPLITS["dev"]
    assert len(trainer["train_dataset"]) == 10
    assert args["eval_strategy"] == "steps"
    assert args["eval_steps"] == 0.1
    assert args["per_device_eval_batch_size"] == 8


def test_embedding_run_without_eval_steps_does_not_evaluate(run_embedding):
    trainer, args, _ = run_embedding(
        hf_dataset = "sentence-transformers/all-nli",
        eval_split = "dev",
        eval_steps = 0,
    )

    assert trainer.get("eval_dataset") is None
    assert "eval_strategy" not in args
    assert len(trainer["train_dataset"]) == 40


def test_embedding_run_evaluates_on_uploaded_eval_file(run_embedding):
    trainer, args, _ = run_embedding(
        local_datasets = [run_embedding.write_csv("train.csv", _pairs("train", 40))],
        local_eval_datasets = [run_embedding.write_csv("eval.csv", _pairs("eval", 5))],
        eval_steps = 0.25,
    )

    assert _rows(trainer["eval_dataset"]) == _pairs("eval", 5)
    assert len(trainer["train_dataset"]) == 40
    assert args["eval_steps"] == 0.25


def test_embedding_run_evaluates_on_eval_folder_validation_split(run_embedding, tmp_path):
    folder = tmp_path / "eval_folder"
    folder.mkdir()
    run_embedding.write_csv("eval_folder/train.csv", _pairs("leak", 7))
    run_embedding.write_csv("eval_folder/validation.csv", _pairs("eval", 5))
    trainer, _, _ = run_embedding(
        local_datasets = [run_embedding.write_csv("train.csv", _pairs("train", 40))],
        local_eval_datasets = [str(folder)],
        eval_steps = 0.25,
    )

    assert _rows(trainer["eval_dataset"]) == _pairs("eval", 5)


def test_embedding_run_reads_a_saved_dataset_folder(run_embedding, tmp_path):
    saved = tmp_path / "saved"
    DatasetDict(
        train = Dataset.from_list(_pairs("train", 40)), val = Dataset.from_list(_pairs("eval", 5))
    ).save_to_disk(str(saved))
    trainer, _, _ = run_embedding(
        local_datasets = [str(saved)], local_eval_datasets = [str(saved)], eval_steps = 0.25
    )

    assert _rows(trainer["train_dataset"]) == _pairs("train", 40)
    assert _rows(trainer["eval_dataset"]) == _pairs("eval", 5)


def test_embedding_run_holds_out_eval_rows_when_no_eval_source(run_embedding):
    trainer, args, _ = run_embedding(
        local_datasets = [run_embedding.write_csv("train.csv", _pairs("train", 40))],
        eval_steps = 0.1,
    )

    train_rows = _rows(trainer["train_dataset"])
    eval_rows = _rows(trainer["eval_dataset"])
    assert eval_rows and train_rows
    assert sorted(map(str, train_rows + eval_rows)) == sorted(map(str, _pairs("train", 40)))
    assert args["eval_strategy"] == "steps"


def test_embedding_run_too_small_to_hold_out_trains_without_eval(run_embedding):
    trainer, args, events = run_embedding(
        local_datasets = [run_embedding.write_csv("train.csv", _pairs("train", 5))],
        eval_steps = 0.1,
    )

    assert trainer.get("eval_dataset") is None
    assert "eval_strategy" not in args
    assert any(e["type"] == "warning" and "without evaluation" in e["message"] for e in events)


def test_embedding_run_csv_train_with_jsonl_eval_upload(run_embedding, tmp_path):
    eval_path = tmp_path / "eval.jsonl"
    eval_rows = [{"sentence1": f"eval q{i}", "sentence2": f"eval a{i}"} for i in range(5)]
    eval_path.write_text("".join(json.dumps(row) + "\n" for row in eval_rows))
    trainer, _, _ = run_embedding(
        local_datasets = [run_embedding.write_csv("train.csv", _pairs("train", 40))],
        local_eval_datasets = [str(eval_path)],
        eval_steps = 0.25,
    )

    assert _rows(trainer["eval_dataset"]) == eval_rows


@pytest.mark.parametrize(
    "batch_size, accumulation, epochs, expected",
    [
        (4, 4, 1, 3),  # 10 batches: two full windows plus a partial one
        (4, 3, 2, 8),
        (8, 5, 1, 1),
        (4, 5, 1, 2),
    ],
)
def test_embedding_total_steps_counts_the_partial_accumulation_window(
    run_embedding, monkeypatch, batch_size, accumulation, epochs, expected
):
    seen = {}
    create_callback = worker._create_embedding_progress_callback

    def capture(*args, **kwargs):
        seen["total_steps"] = kwargs["total_steps"]
        return create_callback(*args, **kwargs)

    monkeypatch.setattr(worker, "_create_embedding_progress_callback", capture)
    trainer, _, _ = run_embedding(
        hf_dataset = "sentence-transformers/all-nli",
        train_split = "train",
        max_steps = 0,
        num_epochs = epochs,
        batch_size = batch_size,
        gradient_accumulation_steps = accumulation,
    )
    assert len(trainer["train_dataset"]) == 40
    assert seen["total_steps"] == expected


def _training_arguments(run_embedding, **config):
    return run_embedding(hf_dataset = "sentence-transformers/all-nli", eval_steps = 0, **config)[1]


def test_embedding_run_writes_tensorboard_logs_to_the_chosen_folder(run_embedding, monkeypatch):
    from utils.paths import tensorboard_root

    monkeypatch.setenv("TENSORBOARD_LOGGING_DIR", "unset")
    args = _training_arguments(
        run_embedding, enable_tensorboard = True, tensorboard_dir = "embedding-tb"
    )

    assert args["report_to"] == ["tensorboard"]
    assert os.environ["TENSORBOARD_LOGGING_DIR"] == str(tensorboard_root() / "embedding-tb")
    assert _training_arguments(run_embedding)["report_to"] == "none"


@pytest.mark.parametrize(
    "project, opened",
    [("my-project", "my-project"), ("embedding-finetuning", "from-env"), ("", "from-env")],
)
def test_embedding_run_uses_the_wandb_token_and_project(
    run_embedding, monkeypatch, project, opened
):
    from transformers import TrainingArguments  # noqa: F401

    inits = []
    wandb = types.SimpleNamespace(init = lambda **kwargs: inits.append(kwargs))
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    monkeypatch.setenv("WANDB_API_KEY", "host-login")
    monkeypatch.setenv("WANDB_PROJECT", "from-env")
    args = _training_arguments(
        run_embedding, enable_wandb = True, wandb_token = "job-token", wandb_project = project
    )

    assert args["report_to"] == ["wandb"]
    assert inits == []
    assert os.environ["WANDB_PROJECT"] == opened
    assert os.environ["WANDB_API_KEY"] == "job-token"


@pytest.mark.parametrize(
    "settings, warmup",
    [
        ({}, 0.03),
        ({"warmup_ratio": 0.1, "warmup_steps": 7}, 0.1),
        ({"warmup_ratio": 0, "warmup_steps": 7}, 7),
        ({"warmup_ratio": 0, "warmup_steps": 0}, None),
        ({"warmup_ratio": 1.0}, math.nextafter(1.0, 0.0)),
    ],
)
def test_embedding_run_warmup(run_embedding, settings, warmup):
    args = _training_arguments(run_embedding, **settings)
    assert args.get("warmup_ratio", args.get("warmup_steps")) == warmup


def test_embedding_run_takes_the_shared_trainer_settings(run_embedding):
    optimizer = {"max_grad_norm": 0.1, "adam_beta1": 0.85, "adam_beta2": 0.99}
    args = _training_arguments(run_embedding, save_steps = 25, save_total_limit = 4, **optimizer)
    assert {k: args[k] for k in optimizer} == optimizer
    assert (args["save_strategy"], args["save_steps"], args["save_total_limit"]) == ("steps", 25, 4)
    assert args["max_steps"] == 10 and "num_train_epochs" not in args
    assert args["disable_tqdm"] is True

    args = _training_arguments(run_embedding, max_steps = 0, num_epochs = 0)
    assert not set(optimizer) & set(args)
    assert args["save_strategy"] == "no" and "save_steps" not in args
    assert args["num_train_epochs"] == 2 and "max_steps" not in args


def _save(
    tmp_path,
    name,
    features = None,
    **columns,
):
    size = len(next(iter(columns.values())))
    texts = {"a": [f"{name} a{i}" for i in range(size)], "b": [f"{name} b{i}" for i in range(size)]}
    dataset = Dataset.from_dict({**texts, **columns})
    for column, feature in (features or {}).items():
        dataset = dataset.cast_column(column, feature)
    dataset.save_to_disk(str(tmp_path / name))
    return str(tmp_path / name)


@pytest.mark.parametrize(
    "columns, features, loss, warned",
    [
        ({"score": [0.1, 0.9, 0.5]}, None, "scores", False),
        ({"score": [0, 5, 3]}, None, "scores", False),
        ({"label": [0, 1, 1]}, None, "scores", False),
        ({"label": [True, False, True]}, None, "scores", False),
        ({"labels": [0.0, 2.5, 5.0]}, None, "scores", False),
        ({"label": [0, 1, 0]}, {"label": ClassLabel(names = ["different", "same"])}, "scores", False),
        # Every pair is a match, as in a dataset without the column.
        ({"label": [1, 1, 1]}, None, "matches", False),
        # No row says "match", and none is told from another.
        ({"score": [0.0, 0.0, 0.0]}, None, "matches", True),
        ({}, None, "matches", False),
        # Class numbers: 2 is not "more similar" than 0.
        ({"label": [0, 1, 2]}, None, "matches", True),
        (
            {"label": [0, 1, 0]},
            {"label": ClassLabel(names = ["entailment", "not_entailment"])},
            "matches",
            True,
        ),
        (
            {"label": [0, 1, 0]},
            {"label": ClassLabel(names = ["same", "different"])},
            "matches",
            True,
        ),
        (
            {"label": [0, 1, 0]},
            {"label": ClassLabel(names = ["positive", "negative"])},
            "matches",
            True,
        ),
        (
            {"label": [0, 1, 0]},
            {"label": ClassLabel(names = ["negative", "positive"])},
            "scores",
            False,
        ),
        # Triplets already name their non-match.
        ({"negative": ["x", "y", "z"], "score": [0.1, 0.9, 0.5]}, None, "matches", False),
    ],
)
def test_embedding_pairs_with_a_score_are_not_all_matches(
    run_embedding, tmp_path, columns, features, loss, warned
):
    columns = columns or {"b": ["p", "q", "r"]}
    trainer, args, events = run_embedding(
        local_datasets = [_save(tmp_path, "train", features, **columns)]
    )

    assert (trainer["loss"] == "matches") is (loss == "matches")
    assert args["batch_sampler"] == ("any batch" if loss == "scores" else "no duplicates")
    assert any(e["type"] == "warning" for e in events) is warned


@pytest.mark.parametrize("train_scored", [True, False])
@pytest.mark.parametrize("eval_scored", [True, False])
def test_evaluation_needs_scores_exactly_when_the_training_has_them(
    run_embedding, tmp_path, train_scored, eval_scored
):
    scores = {True: {"score": [0.1, 0.9, 0.5]}, False: {"b": ["p", "q", "r"]}}
    trainer, args, events = run_embedding(
        local_datasets = [_save(tmp_path, "train", **scores[train_scored])],
        local_eval_datasets = [_save(tmp_path, "eval", **scores[eval_scored])],
        eval_steps = 0.5,
    )

    evaluated = train_scored is eval_scored
    assert (trainer["loss"] != "matches") is train_scored
    assert (trainer["eval_dataset"] is not None) is evaluated
    assert ("eval_strategy" in args) is evaluated
    only = f"Only the {'training' if train_scored else 'evaluation'} data has scores"
    assert any(only in e.get("message", "") for e in events) is not evaluated


@pytest.mark.parametrize(
    "train, evaluation, evaluated",
    [
        ({"label": [0.0, 2.5, 5.0]}, {"score": [1.0, 4.8, 0.0]}, True),
        ({"score": [0.1, 0.9, 0.5]}, {"label": [0.2, 0.7, 1.0]}, True),
        ({"scores": [0.1, 0.9, 0.5]}, {"labels": [0, 1, 1]}, True),
        ({"label": [0.0, 2.5, 5.0]}, {"score": [0.2, 0.96, 0.0]}, False),
        ({"score": [0.1, 0.9, 0.5]}, {"label": [0.0, 2.5, 5.0]}, False),
        ({"label": [0.0, 2.5, 5.0]}, {"score": [0.0, 48.0, 100.0]}, False),
        ({"label": [0.0, 48.5, 100.0]}, {"score": [0.0, 2.5, 5.0]}, False),
        ({"label": [-1.0, 0.3, 1.0]}, {"score": [0.0, 2.5, 5.0]}, False),
        ({"label": [-1.0, 0.3, 1.0]}, {"score": [0.2, 0.7, 0.9]}, True),
        ({"label": [0.1, 1.0000001192092896, 0.5]}, {"score": [0.2, 0.7, 0.9]}, True),
        ({"score": [0.1, 0.9, 0.5]}, {"label": [0, 1, 2]}, False),
        ({"score": [0.1, 0.9, 0.5]}, {"label": [1.0, 1.0]}, True),
        ({"label": [0.1, 0.9, 0.5]}, {"scores": [0.0]}, True),
        ({"score": [0.1, 0.9, 0.5]}, {"label": [4, 4]}, False),
    ],
)
def test_the_evaluation_file_can_name_its_scores_differently(
    run_embedding, tmp_path, train, evaluation, evaluated
):
    trainer, args, events = run_embedding(
        local_datasets = [_save(tmp_path, "train", **train)],
        local_eval_datasets = [_save(tmp_path, "eval", **evaluation)],
        eval_steps = 0.5,
    )
    warnings = [e["message"] for e in events if e["type"] == "warning"]
    assert ("eval_strategy" in args) is evaluated
    assert len(warnings) == (not evaluated)
    if evaluated:
        ((name, scores),) = evaluation.items()
        assert list(trainer["eval_dataset"][name]) == scores
    else:
        assert trainer["eval_dataset"] is None
        assert "without evaluation" in warnings[0]


def test_class_numbers_of_a_small_evaluation_set_are_no_scores():
    from core.training.worker import _embedding_scores

    def rows(**more):
        return Dataset.from_dict({"sentence1": ["a", "b"], "sentence2": ["c", "d"], **more})

    train, small = rows(score = [0.1, 0.9]), rows(label = [1, 1])
    assert _embedding_scores(train, small)[1] is not None
    classes = small.cast_column("label", ClassLabel(names = ["same", "different"]))
    _, evaluation, _, warnings = _embedding_scores(train, classes)
    assert evaluation is None and "without evaluation" in warnings[0]


def test_other_columns_of_a_scored_file_are_not_read_as_texts(run_embedding, tmp_path):
    rows = [
        {"split": "x", "sid": i, "score": i / 40, "sentence1": f"q{i}", "sentence2": f"a{i}"}
        for i in range(40)
    ]
    path = tmp_path / "sts.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows))
    trainer, _, events = run_embedding(local_datasets = [str(path)], eval_steps = 0.5)

    assert trainer["loss"] != "matches"
    for dataset in (trainer["train_dataset"], trainer["eval_dataset"]):
        assert sorted(dataset.column_names) == ["score", "sentence1", "sentence2"]
    assert any("Not used: split, sid" in e.get("message", "") for e in events)


def test_other_columns_of_the_evaluation_file_are_not_read_as_texts(run_embedding, tmp_path):
    rows = [{"sentence1": f"q{i}", "sentence2": f"a{i}", "score": i / 9} for i in range(10)]
    paths = [tmp_path / "train.jsonl", tmp_path / "eval.jsonl"]
    paths[0].write_text("\n".join(json.dumps(row) for row in rows))
    paths[1].write_text("\n".join(json.dumps({"sid": 1, **row}) for row in rows))
    trainer, _, _ = run_embedding(
        local_datasets = [str(paths[0])], local_eval_datasets = [str(paths[1])], eval_steps = 0.5
    )

    assert sorted(trainer["eval_dataset"].column_names) == ["score", "sentence1", "sentence2"]


@pytest.mark.parametrize("third", ["sentence3", "negative", "hard_negative"])
def test_a_third_text_beside_a_label_is_still_trained(run_embedding, tmp_path, third):
    rows = [
        {"sentence1": f"q{i}", "sentence2": f"a{i}", third: f"n{i}", "label": i % 2}
        for i in range(4)
    ]
    path = tmp_path / "triplets.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows))
    trainer, args, events = run_embedding(local_datasets = [str(path)])

    assert trainer["loss"] == "matches" and args["batch_sampler"] == "no duplicates"
    assert list(trainer["train_dataset"].column_names) == list(rows[0])
    assert not any(e["type"] == "warning" for e in events)


def test_class_numbers_keep_the_evaluation_when_its_rows_lack_a_class(run_embedding, tmp_path):
    trainer, args, events = run_embedding(
        local_datasets = [_save(tmp_path, "train", label = [0, 1, 2])],
        local_eval_datasets = [_save(tmp_path, "eval", label = [0, 1, 0])],
        eval_steps = 0.5,
    )

    assert trainer["loss"] == "matches"
    assert trainer["eval_dataset"] is not None and "eval_strategy" in args
    assert not any("without evaluation" in e.get("message", "") for e in events)


@pytest.mark.parametrize(
    "scores", [[0.1, None, 0.5], [0.1, math.nan, 0.5], [0.1, math.inf, 0.5], ["low", "high", "low"]]
)
def test_a_score_that_is_no_number_stops_the_run_with_the_reason(run_embedding, tmp_path, scores):
    with pytest.raises(AssertionError, match = "must hold a number in every row"):
        run_embedding(local_datasets = [_save(tmp_path, "train", score = scores)])


def test_a_text_label_is_told_the_two_numbers_to_use(run_embedding, tmp_path):
    with pytest.raises(AssertionError, match = "Use 1 for a match and 0 for a different pair"):
        run_embedding(local_datasets = [_save(tmp_path, "train", label = ["same", "different"])])


@pytest.mark.parametrize("scored", [True, False])
def test_the_run_says_that_it_trained_on_scores(run_embedding, tmp_path, scored):
    columns = {"score": [0.1, 0.9, 0.5]} if scored else {"b": ["p", "q", "r"]}
    _, _, events = run_embedding(local_datasets = [_save(tmp_path, "train", **columns)])

    note = " (on the scores in the 'score' column)" if scored else ""
    assert f"Starting embedding training{note}..." in [e.get("message") for e in events]
    assert events[-1]["status_message"] == f"Embedding training completed{note}"


@pytest.mark.parametrize(
    "scores, given, wanted",
    [
        ([0.0, 0.4, 1.0], 0.4, 0.4),
        ([-1, 1], -1, -1.0),
        ([0, 3, 5], 3, 0.6),
        ([0, 50, 100], 50, 0.5),
        ([0.0, 0.2], 0.2, 0.2),
    ],
)
def test_score_is_the_cosine_similarity_to_learn(run_embedding, tmp_path, scores, given, wanted):
    torch = pytest.importorskip("torch")
    trainer, _, _ = run_embedding(local_datasets = [_save(tmp_path, "train", score = scores)])

    error = trainer["loss"].error
    assert error(torch.tensor([wanted]), torch.tensor([float(given)])).item() == pytest.approx(0)
    assert error(torch.tensor([wanted + 0.5]), torch.tensor([float(given)])).item() > 0.2


def test_empty_csv_metadata_does_not_remove_scored_pairs(run_embedding, tmp_path):
    # STS Benchmark has optional source fields after the two sentences.
    train, valid = tmp_path / "train.csv", tmp_path / "valid.csv"
    train.write_text(
        "score,sentence1,sentence2,source1,source2\n"
        "1,A,B,,\n"
        "5,C,D,news,news\n"
        "3,E,,news,news\n"
    )
    valid.write_text("sentence1,sentence2,score,genre\nF,G,2,\n,H,0,news\n")
    trainer, _, events = run_embedding(
        local_datasets = [str(train)], local_eval_datasets = [str(valid)], eval_steps = 0.5
    )
    assert trainer["train_dataset"].to_list() == [
        {"sentence1": "A", "sentence2": "B", "score": 1.0},
        {"sentence1": "C", "sentence2": "D", "score": 5.0},
    ]
    assert trainer["eval_dataset"].to_list() == [{"sentence1": "F", "sentence2": "G", "score": 2.0}]
    assert trainer["loss"] != "matches"
    assert any("Dropped 1 of 3 rows" in e.get("message", "") for e in events)


def test_empty_csv_negative_still_removes_the_triplet(run_embedding, tmp_path):
    train = tmp_path / "train.csv"
    train.write_text("sentence1,sentence2,negative,score\nA,B,,1\nC,D,E,5\n")
    trainer, _, _ = run_embedding(local_datasets = [str(train)])
    assert trainer["train_dataset"].to_list() == [
        {"sentence1": "C", "sentence2": "D", "negative": "E", "score": 5.0}
    ]
    assert trainer["loss"] == "matches"


def test_an_evaluation_csv_with_other_names_still_drops_its_empty_texts(run_embedding, tmp_path):
    train, valid = tmp_path / "train.csv", tmp_path / "valid.csv"
    train.write_text("sentence1,sentence2,score,genre\nA,B,1,\nC,D,5,news\n")
    valid.write_text("text1,text2,score\nF,G,2\n,H,0\nI,J,1\n")
    trainer, _, _ = run_embedding(
        local_datasets = [str(train)], local_eval_datasets = [str(valid)], eval_steps = 0.5
    )
    assert trainer["train_dataset"].num_rows == 2
    assert trainer["eval_dataset"]["text1"][:] == ["F", "I"]


@pytest.mark.parametrize(
    "header",
    [
        "question1,question2,label,idx",
        ",text1,text2,score",
        "pairID,premise,hypothesis,label",
        "id,qid1,qid2,question1,question2,label",
        "doc_id,query,answer,label,length",
        "sentence_1,sentence_2,label,source",
    ],
)
@pytest.mark.parametrize("kind", ["csv", "jsonl"])
def test_a_row_id_is_no_text_and_leaves_the_labels_in_use(run_embedding, tmp_path, header, kind):
    names = header.split(",")
    texts = [n for n in names if n[-1:] in ("1", "2") and n[:3] != "qid"]
    texts = texts or [n for n in names if n in ("premise", "hypothesis", "query", "answer")]
    score = "score" if "score" in names else "label"

    def write(name, count):
        rows = [
            {n: f"{n} {i}" if n in texts else i % 2 if n == score else i for n in names}
            for i in range(count)
        ]
        rows[1].update({n: None for n in names if n not in (*texts, score)})
        path = tmp_path / f"{name}.{kind}"
        if kind == "csv":
            cells = [["" if v is None else str(v) for v in row.values()] for row in rows]
            path.write_text("\n".join(map(",".join, [names, *cells])) + "\n")
        else:
            path.write_text("\n".join(json.dumps(row) for row in rows))
        return [str(path)]

    trainer, args, events = run_embedding(
        local_datasets = write("train", 8), local_eval_datasets = write("eval", 4), eval_steps = 0.5
    )
    assert trainer["loss"] != "matches" and args["batch_sampler"] == "any batch"
    for dataset, count in ((trainer["train_dataset"], 8), (trainer["eval_dataset"], 4)):
        assert sorted(dataset.column_names) == sorted([*texts, score])
        assert [n for n in dataset.column_names if n != score] == texts
        assert dataset[score][:] == [i % 2 for i in range(count)]
    assert any("Not used: " in e.get("message", "") for e in events)


def test_a_row_id_beside_matching_pairs_is_no_hard_negative(run_embedding, tmp_path):
    path = tmp_path / "pairs.csv"
    path.write_text("anchor,positive,id\nA,B,1\nC,D,2\n")
    trainer, _, _ = run_embedding(local_datasets = [str(path)])
    assert trainer["loss"] == "matches"
    assert trainer["train_dataset"].column_names == ["anchor", "positive"]


@pytest.mark.parametrize(
    "text, asked",
    [
        ("premise,hypothesis,label,genre\nA,B,0,x\nC,D,1,y\n", "sentence1 and sentence2"),
        ("text1,text2,source1,source2,label\nA,B,x,y,0\nC,D,x,y,1\n", "sentence1 and sentence2"),
        (
            "question1,question2,is_duplicate\nA,B,0\nC,D,1\n",
            "'is_duplicate' column holds no texts",
        ),
    ],
)
def test_columns_that_are_not_clear_stop_the_run(run_embedding, tmp_path, text, asked):
    path = tmp_path / "pairs.csv"
    path.write_text(text)
    with pytest.raises(AssertionError, match = asked):
        run_embedding(local_datasets = [str(path)])


@pytest.mark.parametrize(
    "text",
    [
        "anchor,positive,negative\nA,ten,5\nB,two,7\n",
        "anchor,positive,hard_negative,score\nA,B,x,0\nC,D,y,1\n",
        "question,answer\nA,5\nB,7\n",
        "question,answer,Unnamed: 2\nA,B,C\nD,E,F\n",
        "text1,text2,text3,label\nA,B,x,0\nC,D,y,1\n",
        "question,answer,hard_negative\nA,4,x\nB,7,y\n",
        "en,id,hard_negative\ncat,kucing,anjing\ndog,anjing,kucing\n",
        "en,id,hard_negative\ngood day,selamat siang,x\nthanks,terima kasih,y\n",
        "covid,valid,paid\nA,B,x\nC,D,y\n",
    ],
)
def test_numbers_and_further_texts_stay_when_they_are_texts(run_embedding, tmp_path, text):
    path = tmp_path / "texts.csv"
    path.write_text(text)
    trainer, _, _ = run_embedding(local_datasets = [str(path)])
    assert trainer["loss"] == "matches"
    assert trainer["train_dataset"].column_names == text.split("\n")[0].split(",")


@pytest.mark.parametrize("extra", ["is_negated", "is_negative", "negation", "num_negatives"])
@pytest.mark.parametrize("value", ["1", "x"])
def test_a_note_about_negation_is_no_negative_text(run_embedding, tmp_path, extra, value):
    path = tmp_path / "pairs.csv"
    path.write_text(f"sentence1,sentence2,score,{extra}\nA,B,0.1,{value}\nC,D,0.9,{value}\n")
    trainer, _, _ = run_embedding(local_datasets = [str(path)])
    assert trainer["loss"] != "matches"
    assert trainer["train_dataset"].column_names == ["sentence1", "sentence2", "score"]


@pytest.mark.parametrize("name", ["__index_level_0__", "Unnamed: 0.1", "docid", "uuid"])
def test_an_exported_index_is_left_out(run_embedding, tmp_path, name):
    path = tmp_path / "pairs.jsonl"
    path.write_text(
        "\n".join(json.dumps({name: i, "question": "A", "answer": "B"}) for i in range(3))
    )
    trainer, _, _ = run_embedding(local_datasets = [str(path)])
    assert trainer["train_dataset"].column_names == ["question", "answer"]


def test_the_evaluation_file_uses_the_columns_that_train(run_embedding, tmp_path):
    train, evaluation = tmp_path / "train.csv", tmp_path / "eval.csv"
    train.write_text("premise,hypothesis,label\nA,B,0\nC,D,1\n")
    evaluation.write_text("premise,hypothesis,label,genre\nE,F,0,x\nG,H,1,y\n")
    settings = dict(
        local_datasets = [str(train)], local_eval_datasets = [str(evaluation)], eval_steps = 0.5
    )
    trainer, _, _ = run_embedding(**settings)
    assert trainer["eval_dataset"].column_names == ["premise", "hypothesis", "label"]
    evaluation.write_text("text1,text2,is_duplicate\nE,F,0\nG,H,1\n")
    with pytest.raises(AssertionError, match = "In the evaluation data: The 'is_duplicate' column"):
        run_embedding(**settings)


def test_hard_negatives_of_the_evaluation_file_stay(run_embedding, tmp_path):
    train, evaluation = tmp_path / "train.csv", tmp_path / "eval.csv"
    train.write_text("anchor,positive\nA,B\nC,D\n")
    evaluation.write_text("id,anchor,positive,negative\n1,E,F,x\n2,G,H,y\n")
    trainer, _, _ = run_embedding(
        local_datasets = [str(train)], local_eval_datasets = [str(evaluation)], eval_steps = 0.5
    )
    assert trainer["eval_dataset"].column_names == ["anchor", "positive", "negative"]


def _retrieval(
    path,
    count,
    names = "id,source,query,positive,negative",
    **values,
):
    rows = [
        {
            n: values[n](i) if n in values else i if n == "id" else f"{n} {i}"
            for n in names.split(",")
        }
        for i in range(count)
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows))
    return [str(path)]


@pytest.mark.parametrize(
    "names, left_out, values",
    [
        ("id,query,positive,negative,source", "source", lambda i: "wiki"),
        ("dataset_name,anchor,positive", "dataset_name", lambda i: "MS MARCO"),
        ("anchor,positive,language", "language", lambda i: ("en", "de", "tr")[i // 40]),
        ("anchor,positive,split", "split", lambda i: None),
    ],
)
def test_a_column_that_repeats_is_no_text(run_embedding, tmp_path, names, left_out, values):
    trainer, args, events = run_embedding(
        local_datasets = _retrieval(tmp_path / "train.jsonl", 120, names, **{left_out: values}),
        local_eval_datasets = _retrieval(tmp_path / "eval.jsonl", 4, names, **{left_out: str}),
        eval_steps = 0.5,
    )
    texts = [n for n in names.split(",") if n not in ("id", left_out)]
    assert trainer["loss"] == "matches" and args["batch_sampler"] == "no duplicates"
    assert trainer["train_dataset"].column_names == texts
    assert trainer["eval_dataset"].column_names == texts
    assert any("Not used: " in e.get("message", "") and left_out in e["message"] for e in events)


@pytest.mark.parametrize(
    "names, values",
    [
        ("source,target", {"source": lambda i: "one"}),
        ("source,target,negative", {"source": lambda i: "one"}),
        ("anchor,positive,negative", {"negative": lambda i: "the same wrong answer"}),
        ("question,answer,other_answer", {"question": lambda i: f"what is {i // 250}?"}),
        ("text1,text2,text3", {"text1": lambda i: "a", "text2": lambda i: "b"}),
        ("sentence1,sentence2,sentence3", {"sentence1": lambda i: "a"}),
        ("query,positive,other", {"query": lambda i: ("cats", "dogs")[i % 2]}),
        ("question,answer,other_answer", {"answer": lambda i: ("yes", "no")[i % 2]}),
        ("question,correct_answer,wrong", {"correct_answer": lambda i: ("yes", "no")[i % 2]}),
        ("prompt,chosen,rejected", {"prompt": lambda i: "a"}),
        ("prompt,chosen,rejected", {"rejected": lambda i: "I do not know."}),
        ("topic,response_chosen,response_rejected", {"response_rejected": lambda i: "no"}),
        ("topic,answer,wrong_answer", {"wrong_answer": lambda i: "no"}),
        ("topic,answer,other_answer", {"topic": lambda i: f"什么是机器学习{i % 5}？"}),
        ("topic,answer,other_answer", {"topic": lambda i: f"what is {i % 10}?"}),
    ],
)
def test_texts_that_repeat_still_train(run_embedding, tmp_path, names, values):
    trainer, _, _ = run_embedding(
        local_datasets = _retrieval(tmp_path / "train.jsonl", 1000, names, **values)
    )
    assert trainer["train_dataset"].column_names == names.split(",")


def test_one_question_in_a_short_evaluation_file_stays(run_embedding, tmp_path):
    names = "question,answer,other_answer"
    trainer, _, _ = run_embedding(
        local_datasets = _retrieval(tmp_path / "train.jsonl", 40, names),
        local_eval_datasets = _retrieval(
            tmp_path / "eval.jsonl", 4, names, question = lambda i: "the same question"
        ),
        eval_steps = 0.5,
    )
    assert trainer["eval_dataset"].column_names == names.split(",")
