# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ast
import inspect
import os
import re
import types

import pytest


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RL_PATH = os.path.join(REPO_ROOT, "unsloth", "models", "rl_replacements.py")
# TRL up to 0.23, and 0.24 to 0.28.
TRL_GATES = tuple(
    f"self.is_vision_model = model.config.model_type in {names}.keys()"
    for names in (
        "MODEL_FOR_VISION_2_SEQ_MAPPING_NAMES",
        "MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES",
    )
)


def _lift():
    src = open(RL_PATH, encoding = "utf-8").read()
    ns = {"re": re}
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and node.name in (
            "_unsloth_dpo_is_vision_model",
            "dpo_trainer_vision_model_detection",
            "dpo_trainer_fix_columns",
            "dpo_trainer_fix_data_collator",
        ):
            exec(ast.get_source_segment(src, node), ns)
    return ns


def _patched_init():
    dpo_trainer = pytest.importorskip("trl.trainer.dpo_trainer")
    source = inspect.getsource(dpo_trainer.DPOTrainer.__init__)
    transform = _lift().get("dpo_trainer_vision_model_detection", lambda name, function: function)
    return source, transform("__init__", source), dpo_trainer


def _is_vision(patched, dpo_trainer, model_type, processing_class):
    line = next(l.strip() for l in patched.splitlines() if "self.is_vision_model =" in l)
    expression = line.split("=", 1)[1]
    ns = dict(vars(dpo_trainer))
    ns.update(_lift())
    ns["model"] = types.SimpleNamespace(config = types.SimpleNamespace(model_type = model_type))
    ns["processing_class"] = processing_class
    ns["train_dataset"] = None
    return eval(expression, ns)


class _Tokenizer:
    pass


class _Processor:
    def __init__(self):
        self.tokenizer = _Tokenizer()
        self.image_processor = object()


def test_image_text_to_text_models_take_the_vision_path():
    source, patched, dpo_trainer = _patched_init()
    if not any(g in source for g in TRL_GATES):
        # This TRL has no model-type table gate: nothing to widen.
        assert not any(g in patched for g in TRL_GATES)
        return
    from transformers.models.auto import modeling_auto

    assert "gemma3" in modeling_auto.MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES
    assert _is_vision(patched, dpo_trainer, "gemma3", _Processor()) is True
    assert _is_vision(patched, dpo_trainer, "qwen2_5_vl", _Processor()) is True
    # The helper must be emitted into the generated trainer module.
    src = open(RL_PATH, encoding = "utf-8").read()
    assert (
        'RL_PRE_ITEMS["dpo_trainer"].append(inspect.getsource(_unsloth_dpo_is_vision_model))' in src
    )


def test_text_only_use_keeps_the_text_path():
    source, patched, dpo_trainer = _patched_init()
    if not any(g in source for g in TRL_GATES):
        assert not any(g in patched for g in TRL_GATES)
        return
    assert not _is_vision(patched, dpo_trainer, "gemma3", _Tokenizer())
    assert not _is_vision(patched, dpo_trainer, "llama", _Processor())


@pytest.mark.parametrize("gate", TRL_GATES)
def test_a_plain_tokenizer_on_a_vision_model_keeps_the_text_path(monkeypatch, gate):
    from transformers.models.auto import modeling_auto

    monkeypatch.setattr(
        modeling_auto,
        "MODEL_FOR_VISION_2_SEQ_MAPPING_NAMES",
        {"qwen2_5_vl": "Qwen2_5_VLForConditionalGeneration"},
        raising = False,
    )
    ns = _lift()
    patched = ns["dpo_trainer_vision_model_detection"]("__init__", f"        {gate}\n")
    assert (
        patched.count("_unsloth_dpo_is_vision_model(model, processing_class, train_dataset)") == 1
    )
    for model_type in ("qwen2_5_vl", "gemma3"):
        for processing_class, want in ((_Processor(), True), (_Tokenizer(), False)):
            model = types.SimpleNamespace(config = types.SimpleNamespace(model_type = model_type))
            assert ns["_unsloth_dpo_is_vision_model"](model, processing_class) is want


@pytest.mark.parametrize("column", ["image", "images"])
@pytest.mark.parametrize("streamed", [False, True])
def test_pictures_with_a_plain_tokenizer_are_refused_not_dropped(column, streamed):
    is_vision_model = _lift()["_unsloth_dpo_is_vision_model"]
    rows = [{"prompt": "a", "chosen": "b", "rejected": "c", column: "picture"}]

    class _Rows:
        column_names = None if streamed else list(rows[0])

        def __iter__(self):
            return iter(rows)

    def model(model_type):
        return types.SimpleNamespace(config = types.SimpleNamespace(model_type = model_type))

    with pytest.raises(ValueError, match = "plain tokenizer"):
        is_vision_model(model("gemma3"), _Tokenizer(), _Rows())
    assert is_vision_model(model("gemma3"), _Processor(), _Rows()) is True
    assert is_vision_model(model("llama"), _Tokenizer(), _Rows()) is False
    del rows[0][column]
    _Rows.column_names = None if streamed else list(rows[0])
    assert is_vision_model(model("gemma3"), _Tokenizer(), _Rows()) is False


class _LMCollator:
    pass


def _run_hook(
    hook,
    train_dataset,
    data_collator = None,
):
    code = _lift()[hook]("model, train_dataset, data_collator, processing_class", "")
    assert code
    scope = {
        "train_dataset": train_dataset,
        "data_collator": data_collator,
        "TransformersDataCollatorForLanguageModeling": _LMCollator,
        "_unsloth_dataset_column_names": lambda d: (
            list(next(iter(d))) if d.column_names is None else d.column_names
        ),
    }
    exec(code, scope)
    return scope["train_dataset"], scope["data_collator"]


@pytest.mark.parametrize("hook", ["dpo_trainer_fix_columns", "dpo_trainer_fix_data_collator"])
def test_dpo_init_allows_a_stream_without_declared_columns(hook):
    class Stream:
        column_names = None

        def __iter__(self):
            raise AssertionError("Column checks must not read the stream")

    stream = Stream()
    train_dataset, data_collator = _run_hook(hook, stream)
    assert train_dataset is stream
    assert data_collator is None


@pytest.mark.parametrize("declared", [False, True])
@pytest.mark.parametrize("preference", [False, True])
def test_a_language_modeling_collator_is_dropped_for_preference_rows(declared, preference):
    row = {"prompt": "a", "chosen": "b", "rejected": "c"} if preference else {"text": "a"}

    class Rows:
        column_names = list(row) if declared else None

        def __iter__(self):
            return iter([row])

    collator = _LMCollator()
    kept = _run_hook("dpo_trainer_fix_data_collator", Rows(), collator)[1]
    assert kept is (None if preference else collator)


def test_declared_columns_still_drop_the_text_of_tokenized_rows():
    text = ["chosen", "rejected", "prompt"]
    tokens = [f"{n}_{k}" for n in text for k in ("input_ids", "attention_mask", "labels")]

    class Rows:
        def __init__(self, names):
            self.column_names = names

        def remove_columns(self, names):
            return Rows([n for n in self.column_names if n not in names])

    assert _run_hook("dpo_trainer_fix_columns", Rows(text + tokens))[0].column_names == tokens
    assert _run_hook("dpo_trainer_fix_columns", Rows(text))[0].column_names == text
