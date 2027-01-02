# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import ast
import asyncio
import dataclasses
import importlib.util
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
from pydantic import ValidationError

_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from core.training.training import (  # noqa: E402
    _optimizer_overrides,
    _tensorboard_overrides,
    apply_save_strategy,
)
from models.training import TrainingStartRequest  # noqa: E402

_TRAINER = _BACKEND / "core" / "training" / "trainer.py"
_WORKER = _BACKEND / "core" / "training" / "worker.py"


def _request(**kw):
    kw.setdefault("training_type", "DPO")
    kw.setdefault("format_type", "auto")
    kw.setdefault("batch_size", 2)
    kw.setdefault("gradient_accumulation_steps", 4)
    kw.setdefault("eval_steps", 0)
    return TrainingStartRequest(model_name = "unsloth/test", **kw)


def _pref():
    from core.training import preference
    return preference


# ---------------------------------------------------------------- request model


@pytest.mark.parametrize(
    "training_type, method", [("DPO", "dpo"), ("ORPO", "orpo"), ("KTO", "kto")]
)
def test_preference_training_types_are_lora_runs_with_a_preference_objective(training_type, method):
    request = _request(training_type = training_type)
    assert request.training_type == "LoRA/QLoRA"
    assert request.rl_method == method
    assert request.preference is not None and request.preference.beta is None
    assert request.grpo is None
    assert request.packing is False and request.train_on_completions is False
    assert request.learning_rate == "5e-6"


def test_rl_method_with_lora_type_and_explicit_learning_rate():
    request = _request(training_type = "LoRA/QLoRA", rl_method = "orpo", learning_rate = "8e-6")
    assert request.rl_method == "orpo" and float(request.learning_rate) == 8e-6


def test_supervised_requests_are_unchanged():
    request = _request(training_type = "LoRA/QLoRA")
    assert request.rl_method is None and request.preference is None
    assert request.learning_rate == "2e-4"


@pytest.mark.parametrize(
    "kw, message",
    [
        ({"training_type": "LoRA/QLoRA", "preference": {"beta": 0.1}}, "need rl_method"),
        ({"training_type": "DPO", "rl_method": "kto"}, "conflicts"),
        ({"training_type": "Full Finetuning", "rl_method": "dpo"}, "LoRA adapter"),
        ({"training_type": "Continued Pretraining", "rl_method": "kto"}, "LoRA adapter"),
        ({"training_type": "DPO", "preference": {"loss_type": "kto"}}, "not a DPO loss"),
        ({"training_type": "KTO", "preference": {"loss_type": "ipo"}}, "not a KTO loss"),
        ({"training_type": "ORPO", "preference": {"loss_type": "sigmoid"}}, "single loss"),
        ({"training_type": "DPO", "preference": {"desirable_weight": 2}}, "only to KTO"),
        ({"training_type": "ORPO", "preference": {"label_column": "label"}}, "only to KTO"),
        ({"training_type": "DPO", "preference": {"beta": 0}}, "greater than 0"),
        ({"training_type": "DPO", "preference": {"beta": True}}, "boolean"),
        ({"training_type": "DPO", "preference": {"unknown": 1}}, "Extra inputs"),
        (
            {
                "training_type": "GRPO",
                "preference": {"beta": 0.1},
                "grpo": {"rewards": [{"type": "xml_format"}]},
            },
            "need rl_method",
        ),
    ],
)
def test_invalid_preference_requests_are_rejected(kw, message):
    with pytest.raises(ValidationError) as info:
        _request(**kw)
    assert message in str(info.value)


def test_blank_columns_are_unset():
    request = _request(preference = {"chosen_column": "  ", "prompt_column": " question "})
    assert request.preference.chosen_column is None
    assert request.preference.prompt_column == "question"


# ---------------------------------------------------------------- dataset mapping


def _dataset(rows):
    datasets = pytest.importorskip("datasets")
    return datasets.Dataset.from_list(rows)


def test_prompt_chosen_rejected_text_columns_become_chat_pairs():
    pref = _pref()
    ds = _dataset([{"question": "2+2?", "chosen": "4", "rejected": "5", "id": 1}])
    mapped, cols = pref.build_preference_dataset(ds, "dpo", {"system_prompt": "Be brief."})
    assert cols == {"prompt": "question", "chosen": "chosen", "rejected": "rejected"}
    assert sorted(mapped.column_names) == ["chosen", "prompt", "rejected"]
    row = mapped[0]
    assert row["prompt"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "2+2?"},
    ]
    assert row["chosen"] == [{"role": "assistant", "content": "4"}]
    assert row["rejected"] == [{"role": "assistant", "content": "5"}]


@pytest.mark.parametrize("method", ["dpo", "orpo", "kto"])
def test_preference_reads_the_better_reply_from_accepted(method):
    rows = _dataset(
        [
            {"instruction": "Translate.", "input": "Hello", "accepted": "Salut", "rejected": "Bye"},
            {"instruction": "", "input": "2 + 2?", "accepted": "4", "rejected": "5"},
        ]
    )
    build = _pref().build_preference_dataset
    mapped, columns = build(rows, method)
    assert columns["chosen"] == "accepted" and columns["rejected"] == "rejected"
    assert list(mapped) == list(build(rows.rename_column("accepted", "chosen"), method)[0])
    assert mapped[0]["prompt"] == [{"role": "user", "content": "Translate.\n\nHello"}]
    ready, _, errors = _prepare_for_training(rows, {"method": method})
    assert errors == [None] and list(ready[0]["dataset"]) == list(mapped)


@pytest.mark.parametrize("method", ["dpo", "orpo", "kto"])
@pytest.mark.parametrize("value", [True, 3, 0.5, "label", datetime(2026, 1, 1), [True, False]])
def test_preference_accepted_without_replies_is_not_the_better_reply(value, method):
    from datasets import ClassLabel

    pref = _pref()
    build = pref.build_preference_dataset
    rows = _dataset([{"prompt": "q", "completion": "a", "accepted": value, "rejected": "no"}])
    if value == "label":
        rows = rows.cast_column("accepted", ClassLabel(names = ["other", "label"]))
    wanted = "label_column" if method == "kto" else "chosen_column"
    with pytest.raises(pref.PreferenceConfigError, match = wanted):
        build(rows, method)
    for name in ("chosen", "chosen_response", "response_chosen"):
        assert build(rows.add_column(name, ["yes"]), method)[1]["chosen"] == name
    best = build(rows.add_column("best", ["yes"]), method, {"chosen_column": "best"})
    assert best[1]["chosen"] == "best"


def test_preference_names_before_accepted_still_win():
    rows = _dataset([{"prompt": "q", "accepted": "a", "rejected": "no"}])
    build = _pref().build_preference_dataset
    for name in ("chosen", "chosen_response", "response_chosen"):
        mapped, columns = build(rows.add_column(name, ["yes"]), "dpo")
        assert columns["chosen"] == name and mapped[0]["chosen"][0]["content"] == "yes"


def test_preference_accepted_as_chat_messages():
    turns = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "yes"}]
    rows = _dataset([{"accepted": turns, "rejected": [turns[0], {**turns[1], "content": "no"}]}])
    row = _pref().build_preference_dataset(rows, "dpo")[0][0]
    assert row["prompt"] == turns[:1] and row["chosen"] == turns[1:]


@pytest.mark.parametrize("known", [{"features": None}, {}])
def test_preference_accepted_of_a_dataset_without_features(known):
    rows = _dataset([{"prompt": "q", "accepted": "yes", "rejected": "no"}])

    class Bare(SimpleNamespace):
        def __len__(self):
            return len(rows)

    bare = Bare(column_names = rows.column_names, map = rows.map, **known)
    mapped, columns = _pref().build_preference_dataset(bare, "dpo")
    assert columns["chosen"] == "accepted" and mapped[0]["chosen"][0]["content"] == "yes"


def test_kto_reads_accepted_as_the_label_only_when_picked():
    pref = _pref()
    rows = _dataset([{"prompt": "q", "completion": "a", "accepted": True}])
    with pytest.raises(pref.PreferenceConfigError, match = "label_column"):
        pref.build_preference_dataset(rows, "kto")
    mapped, _ = pref.build_preference_dataset(rows, "kto", {"label_column": "accepted"})
    assert mapped[0]["label"] is True


def test_preference_prompt_keeps_the_alpaca_input():
    build = _pref().build_preference_dataset
    pairs = _dataset(
        [
            {"instruction": "Translate.", "input": "Good day", "chosen": "Salut", "rejected": "No"},
            {"instruction": "Say hi.", "input": "", "chosen": "Hi", "rejected": "No"},
            {"instruction": "Say bye.", "input": None, "chosen": "Bye", "rejected": "No"},
        ]
    )
    labelled = _dataset(
        [{"instruction": "Translate.", "input": "Good day", "output": "Salut", "label": True}]
    )
    joined = [{"role": "user", "content": "Translate.\n\nGood day"}]
    for method in ("dpo", "orpo", "kto"):
        mapped, cols = build(pairs, method)
        prompts = list(mapped["prompt"])[:: 2 if method == "kto" else 1]
        assert prompts[0] == joined
        assert [p[0]["content"] for p in prompts[1:]] == ["Say hi.", "Say bye."]
        assert cols["context"] == "input"  # named in the run's "Dataset ready" message
    assert build(labelled, "kto")[0]["prompt"][0] == joined
    # A prompt column the user names is used as it is.
    chosen = build(pairs, "dpo", {"prompt_column": "instruction"})[0]
    assert chosen["prompt"][0] == [{"role": "user", "content": "Translate."}]


@pytest.mark.parametrize(
    "row",
    [
        {"instruction": "Hi.", "input": 7},
        {"instruction": "Hi.", "input": ["a", "b"]},
        {"instruction": "Hi.", "input": {"id": 3}},
        {"instruction": [{"role": "user", "content": "Hi."}], "input": "note"},
        {"prompt": "Hi.", "instruction": "Other", "input": "note"},
    ],
)
def test_input_that_is_not_alpaca_context_is_left_out(row):
    pairs = _dataset([{**row, "chosen": "a", "rejected": "b"}])
    for method in ("dpo", "orpo", "kto"):
        mapped, cols = _pref().build_preference_dataset(pairs, method)
        assert mapped[0]["prompt"] == [{"role": "user", "content": "Hi."}]
        assert "context" not in cols


def test_a_named_prompt_column_ignores_the_alpaca_input():
    pairs = _dataset(
        [{"instruction": "A", "input": "B", "mine": "C", "chosen": "a", "rejected": "b"}]
    )
    for column, text in (("instruction", "A"), ("input", "B"), ("mine", "C")):
        for method in ("dpo", "orpo", "kto"):
            mapped, cols = _pref().build_preference_dataset(
                pairs, method, {"prompt_column": column}
            )
            assert mapped[0]["prompt"] == [{"role": "user", "content": text}]
            assert "context" not in cols


def test_alpaca_input_keeps_multi_turn_responses_that_repeat_the_instruction():
    build = _pref().build_preference_dataset

    def talk(first):
        return [
            {"role": "user", "content": "Translate."},
            {"role": "assistant", "content": first},
            {"role": "user", "content": "Why?"},
            {"role": "assistant", "content": "It is French."},
        ]

    # Stray newlines around the cells must not hide the repeated prompt.
    row = {"instruction": "Translate.\n", "input": "\nGood day\n"}
    for prompt in ("Translate.", "Translate.\n\nGood day"):
        good, bad = talk("Salut"), talk("No")
        good[0]["content"] = bad[0]["content"] = prompt
        pairs = _dataset([{**row, "chosen": good, "rejected": bad}])
        for method in ("dpo", "orpo", "kto"):
            mapped = build(pairs, method)[0]
            if method == "kto":
                assert [r["completion"] for r in mapped] == [good[1:], bad[1:]]
            else:
                assert (mapped[0]["chosen"], mapped[0]["rejected"]) == (good[1:], bad[1:])
        labelled = _dataset([{**row, "output": good, "label": True}])
        assert build(labelled, "kto")[0][0]["completion"] == good[1:]


def _user_prompts(
    rows,
    method,
    settings = None,
):
    build = _pref().build_preference_dataset
    if method == "kto labels":
        rows = [{**{k: v for k, v in r.items() if k != "rejected"}, "label": True} for r in rows]
        rows = [{("completion" if k == "chosen" else k): v for k, v in r.items()} for r in rows]
    mapped, cols = build(_dataset(rows), method.split()[0], settings)
    step = 2 if method == "kto" else 1
    return [p[-1]["content"] for p in list(mapped["prompt"])[::step]], cols


_METHODS = ("dpo", "orpo", "kto", "kto labels")


@pytest.mark.parametrize("method", _METHODS)
@pytest.mark.parametrize("asked", ["question", "query", "instruction"])
@pytest.mark.parametrize(
    "name", ["context", "passage", "article", "paragraph", "document", "Context"]
)
def test_a_question_keeps_the_text_it_is_about(method, name, asked):
    pair = {"chosen": "A", "rejected": "B"}
    rows = [
        {**pair, "question": " Who won?", name: "A beat B.\n"},
        {**pair, "question": "A beat B.\nWho won?", name: "A beat B."},
        {**pair, "question": "Who won?", name: None},
        {**pair, "question": "Who won?", name: " "},
        {**pair, "question": "", name: "A beat B."},
    ]
    rows = [{asked if k == "question" else k: v for k, v in row.items()} for row in rows]
    prompts, cols = _user_prompts(rows, method)
    assert prompts == ["A beat B.\n\nWho won?", "A beat B.\nWho won?", "Who won?", "Who won?"]
    assert cols["context"] == name
    prompts, cols = _user_prompts(rows[:1], method, {"prompt_column": asked})
    assert prompts == ["Who won?"] and "context" not in cols


@pytest.mark.parametrize(
    "row",
    [
        {"context": "Original text.", "passage": "Read this."},
        {"passage": "Read this.", "article": "Other text."},
        {"passage": "Read this.", "paragraph": "Other text."},
        {"paragraph": "Read this.", "article": "Other text."},
        {"paragraph": "Read this.", "goal": "Other text."},
        {"context": "\u5317\u4eac\u662f\u9996\u90fd\u3002"},
        {"context": ["Read", "this."]},
        {"context": None},
        {"document": "Read this."},
        {"document": "Read this.", "paragraph": "Other text."},
        {"document": "Read this.", "passage": "Other text."},
        {"passage": "Read this.", "context": ["a"]},
    ],
)
def test_preference_and_grpo_show_a_question_the_same_text(row):
    from core.training import grpo
    for asked in ("question", "query", "instruction"):
        row = {asked: "Who won?", **row}
        rows = _dataset([{**row, "answer": "A"}])
        expected = grpo.build_prompt_dataset(rows)[0][0]["prompt"][-1]["content"]
        for method in _METHODS:
            pairs = [{**row, "chosen": "A", "rejected": "B"}]
            assert _user_prompts(pairs, method)[0] == [expected]
        row = {k: v for k, v in row.items() if k != asked}


@pytest.mark.parametrize("method", _METHODS)
def test_a_short_text_that_changes_the_reply_stays_in_the_question(method):
    def pairs(reply):
        return [
            {
                "question": "Who won?",
                "context": f"{w} won",
                "chosen": reply(w),
                "rejected": "nobody",
            }
            for w in ("Alice", "Betty") * 3
        ]

    prompts, cols = _user_prompts(pairs(str), method)
    assert prompts[:2] == ["Alice won\n\nWho won?", "Betty won\n\nWho won?"]
    assert "context" not in _user_prompts(pairs(lambda w: "Alice"), method)[1]


@pytest.mark.parametrize("method", ["dpo", "orpo", "kto"])
@pytest.mark.parametrize("name", ["context", "article"])
def test_a_rejected_reply_is_never_shown_in_the_question(method, name):
    rows = [
        {"question": "Who won?", "chosen": "Alice won.", name: f"Nobody won, {i}."}
        for i in range(4)
    ]
    prompts, cols = _user_prompts(rows, method, {"rejected_column": name})
    assert "context" not in cols and set(prompts) == {"Who won?"}


@pytest.mark.parametrize(
    "row",
    [
        {"question": "Hi.", "context": "biology"},
        {"instruction": "Hi.", "context": "public health"},
        {"query": "Hi.", "document": "doc_12"},
        {"question": "Hi.", "context": "https://example.com/a"},
        {"question": "Hi.", "context": 7},
        {"question": "Hi.", "context": {"id": "a b"}},
        {"question": [{"role": "user", "content": "Hi."}], "context": "Some text."},
        {"prompt": "Hi.", "question": "Other", "context": "Some text."},
    ],
)
@pytest.mark.parametrize("method", _METHODS)
def test_a_context_column_that_is_no_reading_text_is_left_out(row, method):
    prompts, cols = _user_prompts([{**row, "chosen": "a", "rejected": "b"}] * 3, method)
    assert prompts == ["Hi."] * 3 and "context" not in cols


def test_a_passage_the_system_message_holds_is_not_shown_twice():
    build = _pref().build_preference_dataset
    passage, question = "A beat B.", {"role": "user", "content": "Who won?"}
    system = {"role": "system", "content": f"Answer from this text: {passage}"}

    def talk(reply):
        return [system, question, {"role": "assistant", "content": reply}]

    row = {"question": "Who won?", "context": passage}
    inside = {**row, "chosen": talk("A"), "rejected": talk("B")}
    column = {**row, "system": system["content"], "chosen": "A", "rejected": "B"}
    for pairs in (inside, column):
        for method in ("dpo", "orpo", "kto"):
            mapped = build(_dataset([pairs]), method)[0][0]
            assert mapped["prompt"] == [system, question]
    labelled = _dataset([{**row, "completion": talk("A"), "label": True}])
    mapped = build(labelled, "kto")[0][0]
    assert mapped["prompt"] == [system, question]
    assert mapped["completion"] == [{"role": "assistant", "content": "A"}]


def test_a_context_column_used_as_the_response_stays_out_of_the_question():
    rows = _dataset([{"question": "Who won?", "context": "It was A.", "label": True}])
    mapped, _ = _pref().build_preference_dataset(rows, "kto", {"completion_column": "context"})
    assert mapped[0]["prompt"] == [{"role": "user", "content": "Who won?"}]


def test_preference_uses_the_row_system_message():
    build = _pref().build_preference_dataset
    rows = [
        {"system": "Reply in French", "question": "Hello", "chosen": "Bonjour", "rejected": "Hola"},
        {
            "system": "Reply in Spanish",
            "question": "Hello",
            "chosen": "Hola",
            "rejected": "Bonjour",
        },
        {"system": None, "question": "Hello", "chosen": "Hi", "rejected": "Bye"},
    ]
    for method in ("dpo", "orpo", "kto"):
        ds = _dataset(rows)
        result, _ = build(ds, method)
        prompts = list(result["prompt"])
        if method == "kto":
            assert prompts[::2] == prompts[1::2]
            prompts = prompts[::2]
        assert prompts[0][0] == {"role": "system", "content": "Reply in French"}
        assert prompts[1][0] == {"role": "system", "content": "Reply in Spanish"}
        assert prompts[2] == [{"role": "user", "content": "Hello"}]
        fixed, _ = build(ds, method, {"system_prompt": "Be polite"})
        assert all(row["prompt"][0]["content"] == "Be polite" for row in fixed)
    kto = _dataset([{"system_prompt": "Brief", "prompt": "Hi", "completion": "Hi!", "label": True}])
    assert build(kto, "kto")[0][0]["prompt"][0] == {"role": "system", "content": "Brief"}
    inline = [{"role": "system", "content": "Keep"}, {"role": "user", "content": "Hi"}]
    ds = _dataset([dict(rows[0], prompt = inline)])
    assert build(ds, "dpo")[0][0]["prompt"] == inline
    ds = _dataset([dict(rows[0], system = "Question")])
    assert build(ds, "dpo", {"prompt_column": "system"})[0][0]["prompt"] == [
        {"role": "user", "content": "Question"}
    ]


def test_conversation_pairs_with_an_implicit_prompt():
    pref = _pref()
    convo = [{"role": "user", "content": "hi"}]
    ds = _dataset(
        [
            {
                "chosen": convo + [{"role": "assistant", "content": "hello!"}],
                "rejected": convo + [{"role": "assistant", "content": "go away"}],
                "score_chosen": 8.0,
            }
        ]
    )
    mapped, cols = pref.build_preference_dataset(ds, "orpo")
    assert cols["prompt"] is None
    row = mapped[0]
    assert row["prompt"] == convo
    assert row["chosen"][0]["content"] == "hello!"
    assert row["rejected"][0]["content"] == "go away"


def test_implicit_prompt_is_the_shared_prefix_of_diverging_conversations():
    pref = _pref()
    user = {"role": "user", "content": "2+2?"}
    double = {"role": "user", "content": "double it"}
    ds = _dataset(
        [
            {
                "chosen": [
                    user,
                    {"role": "assistant", "content": "4"},
                    double,
                    {"role": "assistant", "content": "8"},
                ],
                "rejected": [
                    user,
                    {"role": "assistant", "content": "5"},
                    double,
                    {"role": "assistant", "content": "10"},
                ],
            }
        ]
    )
    row = pref.build_preference_dataset(ds, "dpo")[0][0]
    assert row["prompt"] == [user]
    assert [m["content"] for m in row["chosen"]] == ["4", "double it", "8"]
    assert [m["content"] for m in row["rejected"]] == ["5", "double it", "10"]


def test_conversations_without_a_shared_opening_need_a_prompt_column():
    pref = _pref()
    ds = _dataset(
        [
            {
                "chosen": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "x"}],
                "rejected": [
                    {"role": "user", "content": "b"},
                    {"role": "assistant", "content": "y"},
                ],
            }
        ]
    )
    with pytest.raises(pref.PreferenceConfigError, match = "share no opening turns"):
        pref.build_preference_dataset(ds, "dpo")


def test_explicit_prompt_keeps_multi_turn_completions():
    pref = _pref()
    user = {"role": "user", "content": "2+2?"}
    more = [{"role": "assistant", "content": "4"}, {"role": "user", "content": "double it"}]
    ds = _dataset(
        [
            {
                "prompt": [user],
                "chosen": [user, *more, {"role": "assistant", "content": "8"}],
                "rejected": more + [{"role": "assistant", "content": "10"}],
            }
        ]
    )
    row = pref.build_preference_dataset(ds, "dpo")[0][0]
    assert row["prompt"] == [user]
    assert [m["content"] for m in row["chosen"]] == ["4", "double it", "8"]
    assert [m["content"] for m in row["rejected"]] == ["4", "double it", "10"]
    kto = _dataset(
        [
            {
                "prompt": "2+2?",
                "completion": [user, *more, {"role": "assistant", "content": "8"}],
                "label": True,
            }
        ]
    )
    krow = pref.build_preference_dataset(kto, "kto")[0][0]
    assert [m["content"] for m in krow["completion"]] == ["4", "double it", "8"]


_SYSTEM = {"role": "system", "content": "Be brief."}
_QUESTION = {"role": "user", "content": "2+2?"}
_GREETING = {"role": "assistant", "content": "Hi"}


@pytest.mark.parametrize(
    "prompt, opening",
    [
        ("2+2?", [_SYSTEM, _QUESTION]),
        ([_SYSTEM, _QUESTION], [_QUESTION]),
        ([_SYSTEM, _QUESTION], [dict(_SYSTEM, content = "Explain."), _QUESTION]),
        ("2+2?", [dict(_QUESTION, content = "2+2?\n")]),
        ([dict(_QUESTION, content = "2+2? ")], [_QUESTION]),
        ("2+2?", [_SYSTEM, dict(_QUESTION, content = "2+2?\n")]),
        ([_SYSTEM, _QUESTION], [_SYSTEM, dict(_QUESTION, content = "2+2?\n")]),
        ("2+2?", [_SYSTEM]),
        ([_SYSTEM, _GREETING, _QUESTION], [_GREETING, _QUESTION]),
    ],
)
def test_system_turn_or_whitespace_keeps_multi_turn_completions(prompt, opening):
    build = _pref().build_preference_dataset
    more = [{"role": "assistant", "content": "4"}, {"role": "user", "content": " double it\n"}]
    good = more + [{"role": "assistant", "content": "8"}]
    bad = more + [{"role": "assistant", "content": "10"}]
    pair = _dataset([{"prompt": prompt, "chosen": opening + good, "rejected": opening + bad}])
    held = [_SYSTEM] * (opening[0] == _SYSTEM)
    prompt_turns = [*held, _QUESTION] if isinstance(prompt, str) else prompt
    for method in ("dpo", "orpo"):
        assert build(pair, method)[0][0] == {
            "prompt": prompt_turns,
            "chosen": good,
            "rejected": bad,
        }
    assert list(build(pair, "kto")[0]["completion"]) == [good, bad]
    labelled = _dataset([{"prompt": prompt, "completion": opening + good, "label": True}])
    row = build(labelled, "kto")[0][0]
    assert (row["prompt"], row["completion"]) == (prompt_turns, good)


_FOUR, _FIVE = ({"role": "assistant", "content": text} for text in ("4", "5"))


def _orca_rows(count = 1):
    return [
        {
            "prompt": f"{i}+2?",
            "chosen": [_SYSTEM, dict(_QUESTION, content = f"{i}+2?"), _FOUR],
            "rejected": [_SYSTEM, dict(_QUESTION, content = f"{i}+2?"), _FIVE],
        }
        for i in range(2, 2 + count)
    ]


@pytest.mark.parametrize("method", ["dpo", "orpo", "kto"])
def test_system_turn_that_only_the_responses_hold_is_trained_on(method):
    build = _pref().build_preference_dataset
    (row,) = _orca_rows()

    def prompts(**changed):
        settings = {"system_prompt": changed.pop("configured", None)}
        rows, _ = build(_dataset([{**row, **changed}]), method, settings)
        assert all(turns == [_FOUR] or turns == [_FIVE] for r in rows for turns in _replies(r))
        return [r["prompt"] for r in rows]

    count = 2 if method == "kto" else 1
    other = [dict(_SYSTEM, content = "Explain."), _QUESTION, _FIVE]
    assert prompts() == [[_SYSTEM, _QUESTION]] * count
    assert prompts(prompt = [_QUESTION]) == [[_SYSTEM, _QUESTION]] * count
    assert prompts(rejected = "5") == [[_SYSTEM, _QUESTION]] * count
    earlier = dict(_QUESTION, content = "Hello")
    for opening in ([_GREETING, _QUESTION], [earlier, _GREETING, _QUESTION], []):
        held = {
            k: [_SYSTEM, *opening, turn] for k, turn in (("chosen", _FOUR), ("rejected", _FIVE))
        }
        assert prompts(**held) == [[_SYSTEM, _QUESTION]] * count
    assert prompts(rejected = [_FIVE]) == [[_SYSTEM, _QUESTION]] * count
    assert prompts(rejected = [other[0], _FIVE]) == [[_QUESTION]] * count
    assert prompts(rejected = other) == [[_QUESTION]] * count
    assert prompts(rejected = other[1:]) == [[_QUESTION]] * count
    named = [[dict(_SYSTEM, content = "Be polite."), _QUESTION]] * count
    assert prompts(configured = "Be polite.") == named
    assert prompts(system = "Be polite.") == named
    assert prompts(prompt = named[0]) == named


def _replies(row):
    return [row[key] for key in ("chosen", "rejected", "completion") if key in row]


@pytest.mark.parametrize("system", [[_SYSTEM], []])
def test_reply_that_starts_like_the_prompt_keeps_its_first_turn(system):
    reply = [
        dict(_GREETING, content = "Hi "),
        {"role": "user", "content": "Book a flight"},
        {"role": "assistant", "content": "Where to?"},
    ]
    ds = _dataset([{"prompt": system + [_GREETING, _QUESTION], "chosen": reply, "rejected": "5"}])
    assert _pref().build_preference_dataset(ds, "dpo")[0][0]["chosen"] == reply


def test_greeting_before_the_question_is_not_part_of_the_reply():
    answer = {"role": "assistant", "content": "4"}
    more = [answer, {"role": "user", "content": "double it"}, {"role": "assistant", "content": "8"}]
    opening = [_SYSTEM, _GREETING, _QUESTION]
    ds = _dataset([{"prompt": "2+2?", "chosen": opening + more, "rejected": opening + [answer]}])
    pair = _pref().build_preference_dataset(ds, "dpo")[0][0]
    assert (pair["chosen"], pair["rejected"]) == (more, [answer])


@pytest.mark.parametrize("asked", ["Translate.", "Translate.\n\nGood day"])
def test_system_turn_before_an_alpaca_instruction_keeps_multi_turn_completions(asked):
    build = _pref().build_preference_dataset
    answer = {"role": "assistant", "content": "Salut"}
    more = [
        answer,
        {"role": "user", "content": "Why?"},
        {"role": "assistant", "content": "French."},
    ]
    row = {"instruction": "Translate.", "input": "Good day"}
    chosen = [_SYSTEM, {"role": "user", "content": asked + "\n"}, *more]
    rejected = [_SYSTEM, _GREETING, {"role": "user", "content": asked}, answer]
    pair = build(_dataset([{**row, "chosen": chosen, "rejected": rejected}]), "dpo")[0][0]
    assert pair["prompt"] == [_SYSTEM, {"role": "user", "content": "Translate.\n\nGood day"}]
    assert (pair["chosen"], pair["rejected"]) == (more, [answer])
    labelled = _dataset([{**row, "output": chosen, "label": True}])
    assert build(labelled, "kto")[0][0]["completion"] == more


def test_whole_prompt_after_a_greeting_is_not_part_of_the_reply():
    build = _pref().build_preference_dataset
    four, eight = ({"role": "assistant", "content": text} for text in ("4", "8"))
    double = {"role": "user", "content": "double it"}
    for prompt, reply in (
        ([_QUESTION, four, _QUESTION], [eight]),
        ([_QUESTION, four, _QUESTION], [eight, double, four]),
        ([_QUESTION, four], [double, eight]),
    ):
        chosen = [_SYSTEM, _GREETING, *prompt, *reply]
        ds = _dataset([{"prompt": prompt, "chosen": chosen, "rejected": "5"}])
        assert build(ds, "dpo")[0][0]["chosen"] == reply


def test_alpaca_input_in_its_own_turn_is_not_part_of_the_reply():
    answer = {"role": "assistant", "content": "Salut"}
    asked = [{"role": "user", "content": text} for text in ("Translate.", "Good day")]
    row = {"instruction": "Translate.", "input": "Good day", "rejected": "No"}
    for opening in ([_SYSTEM], [_SYSTEM, _GREETING]):
        ds = _dataset([{**row, "chosen": [*opening, *asked, answer]}])
        assert _pref().build_preference_dataset(ds, "dpo")[0][0]["chosen"] == [answer]


def test_unrelated_conversation_with_a_system_turn_keeps_its_last_reply():
    turns = [_SYSTEM, _QUESTION, {"role": "assistant", "content": "4"}, _QUESTION]
    reply = {"role": "assistant", "content": "8"}
    row = {"prompt": "Other", "chosen": turns + [reply], "rejected": "5"}
    build = _pref().build_preference_dataset
    assert build(_dataset([row]), "dpo")[0][0]["chosen"] == [reply]
    # An equal system turn is a shared opening, so everything after it stays.
    row["prompt"] = [_SYSTEM, {"role": "user", "content": "Other"}]
    assert build(_dataset([row]), "dpo")[0][0]["chosen"] == turns[1:] + [reply]


def test_preference_retains_assistant_reasoning():
    build = _pref().build_preference_dataset
    user = {"role": "user", "content": "2+2?"}
    good = {"role": "assistant", "content": "4", "reasoning_content": "Two pairs make four"}
    good["thinking"] = good["reasoning_content"]
    bad = dict(good, reasoning_content = "A guess", thinking = "A guess")
    paired = {"chosen": [user, good], "rejected": [user, bad]}
    for example in (paired, dict(paired, prompt = [user])):
        ds = _dataset([example])
        for method in ("dpo", "orpo"):
            pair = build(ds, method)[0][0]
            assert pair["chosen"] == [good] and pair["rejected"] == [bad]
        kto = build(ds, "kto")[0]
        assert kto[0]["completion"] == [good] and kto[1]["completion"] == [bad]
    mixed = _dataset([{"chosen": [user, good], "rejected": "5"}])
    assert build(mixed, "dpo")[0][0]["chosen"] == [good]
    kto = _dataset([{"completion": [user, good], "label": True}])
    assert build(kto, "kto")[0][0]["completion"] == [good]
    question = {"role": "user", "content": "Why?"}
    final = {"role": "assistant", "content": "Because."}
    turns = _dataset(
        [{"chosen": [user, good, question, final], "rejected": [user, bad, question, final]}]
    )
    row = build(turns, "dpo")[0][0]
    assert len(row["prompt"]) == 1
    assert row["chosen"][0] == good and row["rejected"][0] == bad
    # A paired KTO map's first batch can hold only ordinary replies, even under a mixed input schema.
    plain = {"chosen": [user, final], "rejected": [user, dict(final, content = "No")]}
    rows = build(_dataset([plain] * 1000 + [paired]), "kto")[0]
    assert rows[-2]["completion"] == [good] and rows[-1]["completion"] == [bad]


def _call(name, arguments):
    return {"id": "c1", "type": "function", "function": {"name": name, "arguments": arguments}}


def _schema(name, about = ""):
    parameters = {"type": "object", "properties": {name: {"type": "string"}}}
    function = {"name": name, "description": about, "parameters": parameters}
    return [{"type": "function", "function": function}]


@pytest.mark.parametrize("method", ["dpo", "orpo", "kto"])
@pytest.mark.parametrize("as_json", [False, True])
def test_every_pair_keeps_its_own_tools(method, as_json):
    schemas = [None, [], _schema("city"), _schema("country")]
    rows = [
        {
            "prompt": "Look it up",
            "chosen": "yes",
            "rejected": "no",
            "tools": json.dumps(schema) if as_json else schema,
        }
        for schema in schemas
    ]
    data, columns = _pref().build_preference_dataset(_dataset(rows), method)
    expected = [None, None, *schemas[2:]]
    if method == "kto":
        expected = [schema for schema in expected for _ in range(2)]
    assert [json.loads(v) if v else None for v in data["tools"]] == expected
    assert columns["tools"] == "tools"
    without = _dataset([{k: v for k, v in row.items() if k != "tools"} for row in rows])
    data, columns = _pref().build_preference_dataset(without, method)
    assert "tools" not in data.column_names and "tools" not in columns


def test_unpaired_kto_and_grpo_rows_keep_their_tools():
    from core.training.grpo import build_prompt_dataset

    row = {"prompt": "Find it", "completion": "yes", "label": True, "tools": _schema("lookup")}
    data, _ = _pref().build_preference_dataset(_dataset([row]), "kto")
    assert json.loads(data[0]["tools"]) == _schema("lookup")
    rows = [{"prompt": "Find it", "answer": "x", "tools": t} for t in (_schema("lookup"), None)]
    data = build_prompt_dataset(_dataset(rows))[0]
    assert [json.loads(v) if v else None for v in data["tools"]] == [_schema("lookup"), None]
    rows = [{"prompt": "Find it", "answer": "x"}]
    assert build_prompt_dataset(_dataset(rows))[0].column_names == ["prompt", "answer"]


class _WordTokenizer:
    def apply_chat_template(
        self,
        conversation,
        tools = None,
        tokenize = False,
        add_generation_prompt = False,
        **kwargs,
    ):
        text = "".join(f"{json.dumps(tool)} " for tool in tools or ())
        text += "".join(f"{turn['role']} {turn['content']} \n " for turn in conversation)
        return text + ("assistant " if add_generation_prompt else "")

    def __call__(
        self,
        text,
        add_special_tokens = True,
        **kwargs,
    ):
        return {"input_ids": text.split()}


def test_rows_whose_tools_do_not_fit_are_left_out_and_counted():
    pref = _pref()
    about = {"short": "a b", "long": "w " * 60, "too long": "w " * 200}
    sizes = ["short", "long", "too long", None]
    rows = [
        {
            "prompt": "q",
            "chosen": "yes",
            "rejected": "no",
            "tools": size and _schema("f", about[size]),
        }
        for size in sizes
    ]
    data, _ = pref.build_preference_dataset(_dataset(rows), "dpo")
    config = {"max_length": 128, "max_prompt_length": 64, "max_completion_length": 64}
    kept, dropped = pref.fit_rows_with_tools(data, _WordTokenizer(), config)
    assert dropped == 1 and [bool(t) for t in kept["tools"]] == [True, True, False]
    assert 64 < config["max_prompt_length"] <= 128 and config["max_completion_length"] == 64
    config = {"max_length": 128, "max_prompt_length": 40}
    assert pref.fit_rows_with_tools(data, _WordTokenizer(), config, 40)[1] == 2
    assert config["max_prompt_length"] == 40
    with pytest.raises(pref.PreferenceConfigError, match = "longer than the context length"):
        pref.fit_rows_with_tools(data.select([2]), _WordTokenizer(), {"max_length": 128})


def test_grpo_counts_the_tools_of_a_prompt():
    from core.training.grpo import build_prompt_dataset, drop_overlong_prompts

    rows = [{"prompt": "q", "tools": tools} for tools in (_schema("f", "w " * 60), None)]
    data = build_prompt_dataset(_dataset(rows))[0]
    kept, dropped = drop_overlong_prompts(data, _WordTokenizer(), 32)
    assert dropped == 1 and kept[0]["tools"] is None


@pytest.mark.parametrize("prompt_column", [True, False])
def test_preference_pairs_keep_their_tool_calls(prompt_column):
    build = _pref().build_preference_dataset
    user = {"role": "user", "content": "Refund order 71"}

    def pair(good, bad, text):
        sides = {
            key: [{"role": "assistant", "content": text, "tool_calls": [call]}]
            for key, call in (("chosen", good), ("rejected", bad))
        }
        if prompt_column:
            return {"prompt": [user], **sides}
        return {key: [user, *turns] for key, turns in sides.items()}

    refund, cancel = _call("refund", {"order": "71"}), _call("cancel", {"now": True})
    as_text = [_call("refund", '{"order": "71"}'), _call("cancel", '{"now": true}')]
    ds = _dataset([pair(refund, cancel, "On it."), pair(cancel, refund, None)])
    for method in ("dpo", "orpo"):
        rows = build(ds, method)[0]
        assert [row["chosen"][-1]["tool_calls"] for row in rows] == [[as_text[0]], [as_text[1]]]
        assert [row["rejected"][-1]["tool_calls"] for row in rows] == [[as_text[1]], [as_text[0]]]
        assert [row["chosen"][-1]["content"] for row in rows] == ["On it.", ""]
    kto = build(ds, "kto")[0]
    calls = [row["completion"][-1]["tool_calls"] for row in kto]
    assert calls == [[as_text[i]] for i in (0, 1, 1, 0)]


def test_a_tool_history_after_the_first_map_batch_keeps_its_fields():
    plain = {
        "prompt": [{"role": "user", "content": "Hi"}],
        "chosen": [{"role": "assistant", "content": "Hello"}],
        "rejected": [{"role": "assistant", "content": "No"}],
    }
    history = [
        {"role": "user", "content": "Weather?"},
        {"role": "assistant", "content": "", "tool_calls": [_call("weather", {"city": "Paris"})]},
        {"role": "tool", "content": "18C", "tool_call_id": "c1", "name": "weather"},
    ]
    ds = _dataset([plain] * 1000 + [dict(plain, prompt = history)])
    for method in ("dpo", "kto"):
        turns = _pref().build_preference_dataset(ds, method)[0][-1]["prompt"]
        assert turns[1]["tool_calls"] == [_call("weather", '{"city": "Paris"}')]
        assert (turns[2]["tool_call_id"], turns[2]["name"]) == ("c1", "weather")


def test_a_shared_tool_turn_matches_across_column_types():
    def look(n):
        return {"role": "assistant", "content": "Look.", "tool_calls": [_call("w", {"n": n})]}

    history = [{"role": "user", "content": "q"}, look(5), {"role": "tool", "content": "18C"}]
    row = {
        "prompt": history,
        "chosen": [*history, look(5.5)],
        "rejected": [*history, {"role": "assistant", "content": "bad"}],
    }
    mapped = _pref().build_preference_dataset(_dataset([row]), "dpo")[0][0]
    assert [turn["role"] for turn in mapped["prompt"]] == ["user", "assistant", "tool"]
    assert len(mapped["chosen"]) == len(mapped["rejected"]) == 1


def test_a_json_string_of_calls_keeps_its_null_arguments():
    calls = [_call("search", {"q": "x", "limit": None})]

    def argument_text(cell):
        chosen = [{"role": "assistant", "content": "ok", "tool_calls": cell}]
        ds = _dataset([{"prompt": "q", "chosen": chosen, "rejected": "no"}])
        turn = _pref().build_preference_dataset(ds, "dpo")[0][0]["chosen"][0]
        return turn["tool_calls"][0]["function"]["arguments"]

    assert argument_text(json.dumps(calls)) == '{"q": "x", "limit": null}'
    assert argument_text(calls) == '{"q": "x"}'


def test_tool_arguments_from_a_json_file_keep_their_dates(tmp_path):
    datasets = pytest.importorskip("datasets")
    sides = {
        key: [{"role": "assistant", "content": "ok", "tool_calls": [_call("book", {"on": day})]}]
        for key, day in (("chosen", "2024-05-01"), ("rejected", "2024-05-02"))
    }
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps({"question": "q", **sides}), encoding = "utf-8")
    ds = datasets.load_dataset(
        "json", data_files = str(path), split = "train", cache_dir = str(tmp_path / "cache")
    )
    row = _pref().build_preference_dataset(ds, "dpo")[0][0]
    assert row["chosen"][0]["tool_calls"] == [_call("book", '{"on": "2024-05-01"}')]


def _template_with_string_arguments(call):
    return call["function"]["name"] + call["function"]["arguments"]


def _template_with_object_arguments(call):
    function = call["function"]
    return function["name"] + "".join(f"{k}={v}" for k, v in function["arguments"].items())


class _MapTokenizer:
    def apply_chat_template(self, turns, **kwargs):
        calls = [call["function"] for turn in turns for call in turn.get("tool_calls") or []]
        return "".join(f"{call['name']}{call['arguments']}" for call in calls)


def _render_chosen(row, tokenizer):
    return {"text": tokenizer.apply_chat_template(row["chosen"])}


@pytest.mark.parametrize(
    "show, limit, expected",
    [
        (_template_with_object_arguments, 9, "fx=1gx=2"),
        (_template_with_string_arguments, 9, 'f{"x": 1}g{"x": 2}'),
        (_template_with_object_arguments, 1, "fx=1|gx=2"),
        (None, 9, ""),
    ],
)
def test_tool_calls_reach_the_chat_template_in_the_form_it_takes(show, limit, expected):
    pref = _pref()

    class Tokenizer:
        def apply_chat_template(self, turns, **kwargs):
            out = []
            for turn in turns:
                calls = (turn.get("tool_calls") or []) if show else []
                assert len(calls) <= limit
                out.append((turn["content"] or "") + "".join(show(call) for call in calls))
            return "|".join(out)

    calls = [_call("f", {"x": 1}), _call("g", {"x": 2})]
    reply = {"role": "assistant", "content": "Hm ", "tool_calls": calls}
    user = {"role": "user", "content": "q"}
    row = {"prompt": [user], "chosen": [reply], "rejected": [dict(reply, content = "No ")]}
    mapped, _ = pref.build_preference_dataset(_dataset([row]), "dpo")
    tokenizer = Tokenizer()
    with pref.tool_call_rendering(tokenizer, mapped):
        assert tokenizer.apply_chat_template(mapped[0]["chosen"]) == "Hm " + expected
        if show is None:
            for empty in ("", [{"type": "text", "text": ""}]):
                call_only = [dict(mapped[0]["chosen"][0], content = empty)]
                with pytest.raises(pref.PreferenceConfigError, match = "only a tool call"):
                    tokenizer.apply_chat_template(call_only)
    assert vars(tokenizer) == {}


@pytest.mark.parametrize(
    "use_calls, call_only, same_calls, same_text",
    [
        (lambda turn: bool(turn.get("tool_calls")), "f", "refused", "f"),
        (lambda turn: turn["content"] is None, "f", "a", "refused"),
    ],
)
@pytest.mark.parametrize("method", ["dpo", "kto"])
def test_templates_that_render_either_the_call_or_its_text(
    method, use_calls, call_only, same_calls, same_text
):
    pref = _pref()
    tokenizer = SimpleNamespace(
        apply_chat_template = lambda turns, **kwargs: "".join(
            "".join(
                call["function"]["name"] + json.dumps(call["function"]["arguments"])
                for call in turn["tool_calls"]
            )
            if use_calls(turn)
            else turn["content"] or ""
            for turn in turns
        )
    )

    def rendered(chosen, rejected):
        chosen, rejected = (
            [{"role": "assistant", "content": text, "tool_calls": [_call(name, {})]}]
            for text, name in (chosen, rejected)
        )
        row = {"prompt": "q", "chosen": chosen, "rejected": rejected}
        mapped = pref.build_preference_dataset(_dataset([row]), method)[0]
        try:
            with pref.tool_call_rendering(tokenizer, mapped):
                reply = mapped[0]["completion" if method == "kto" else "chosen"]
                return tokenizer.apply_chat_template(reply).removesuffix("{}")
        except pref.PreferenceConfigError as exc:
            assert "differ only" in str(exc)
            return "refused"

    assert rendered((None, "f"), (None, "g")) == call_only
    assert rendered(("a", "f"), ("b", "f")) == same_calls
    assert rendered(("a", "f"), ("a", "g")) == same_text


def test_text_a_template_drops_once_a_final_answer_follows_is_refused():
    pref = _pref()

    def render(turns, **kwargs):
        return "|".join(
            ("" if turn.get("tool_calls") and i < len(turns) - 1 else turn["content"])
            + "".join(call["function"]["name"] for call in turn.get("tool_calls") or [])
            + str(turn.get("tool_calls") or "")
            for i, turn in enumerate(turns)
        )

    def reply(text, answer):
        call = {"role": "assistant", "content": text, "tool_calls": [_call("f", {"x": 1})]}
        result = {"role": "tool", "content": "1", "tool_call_id": "c1"}
        return [call, result, {"role": "assistant", "content": answer}]

    def run(chosen, rejected):
        row = {"prompt": "q", "chosen": chosen, "rejected": rejected}
        mapped = pref.build_preference_dataset(_dataset([row]), "dpo")[0]
        with pref.tool_call_rendering(SimpleNamespace(apply_chat_template = render), mapped):
            pass

    with pytest.raises(pref.PreferenceConfigError, match = "text next to them"):
        run(reply("a", "same"), reply("b", "same"))
    run(reply("a", "good"), reply("b", "bad"))


@pytest.mark.parametrize("names", [("reasoning_content",), ("reasoning_content", "thinking")])
@pytest.mark.parametrize("fills_thinking", [False, True])
def test_gpt_oss_call_turns_keep_text_and_reasoning(names, fills_thinking):
    jinja2 = pytest.importorskip("jinja2")
    pref = _pref()
    source = (Path(__file__).resolve().parents[3] / "unsloth" / "chat_templates.py").read_text(
        encoding = "utf-8"
    )
    template = next(
        ast.literal_eval(node.value)
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign)
        and getattr(node.targets[0], "id", None) == "gptoss_template"
    )

    def refuse(message):
        raise ValueError(message)

    env = jinja2.Environment(
        trim_blocks = True, lstrip_blocks = True, extensions = ["jinja2.ext.loopcontrols"]
    )
    env.globals.update(raise_exception = refuse, strftime_now = lambda fmt: "2026-01-01")
    compiled = env.from_string(template)

    def render(turns, **kwargs):
        if fills_thinking:
            turns = [
                {"thinking": turn["reasoning_content"], **turn}
                if turn.get("reasoning_content")
                else turn
                for turn in turns
            ]
        return compiled.render(messages = turns, add_generation_prompt = False)

    def reply(why, calls = 1):
        return {
            "role": "assistant",
            "content": "TEXT",
            "reasoning_content": why,
            "tool_calls": [_call(name, {"x": 1}) for name in ("f", "g")[:calls]],
        }

    row = {"prompt": "q", "chosen": [reply("WHY", 2)], "rejected": [reply("OTHER")]}
    mapped = pref.build_preference_dataset(_dataset([row]), "dpo")[0]
    tokenizer = SimpleNamespace(apply_chat_template = render)
    with pref.tool_call_rendering(tokenizer, mapped):
        turns = [
            {**turn, **{name: turn["reasoning_content"] for name in names}}
            for turn in mapped[0]["chosen"]
        ]
        text = tokenizer.apply_chat_template(mapped[0]["prompt"] + turns)
    assert text.count("<|channel|>analysis<|message|>WHY\n\nTEXT<|end|>") == 1
    assert text.count("WHY") == text.count("TEXT") == 1
    assert "to=functions.f" in text and "to=functions.g" in text


def test_a_prompt_that_ends_on_a_call_is_not_continued():
    pref = _pref()
    seen = []

    class Tokenizer:
        def apply_chat_template(self, turns, **kwargs):
            seen.append(kwargs.get("continue_final_message"))
            return json.dumps(turns)

    ask = {"role": "assistant", "content": "", "tool_calls": [_call("f", {"x": 1})]}
    history = [{"role": "user", "content": "q"}, ask]
    row = {
        key: [
            *history,
            {"role": "tool", "content": key, "tool_call_id": "c1"},
            {"role": "assistant", "content": key},
        ]
        for key in ("chosen", "rejected")
    }
    mapped = pref.build_preference_dataset(_dataset([row]), "dpo")[0]
    tokenizer = Tokenizer()
    with pref.tool_call_rendering(tokenizer, mapped):
        seen.clear()
        tokenizer.apply_chat_template(mapped[0]["prompt"], continue_final_message = True)
        text = [{"role": "assistant", "content": "Hi"}]
        tokenizer.apply_chat_template(text, continue_final_message = True)
    assert seen == [False, True]


def test_call_ids_a_mistral_template_refuses_are_rewritten():
    pref = _pref()

    class Tokenizer:
        def apply_chat_template(self, turns, **kwargs):
            out = []
            for turn in turns:
                ids = [call.get("id") for call in turn.get("tool_calls") or []]
                if turn["role"] == "tool":
                    ids = [turn.get("tool_call_id")]
                assert all(value and len(value) == 9 and value.isalnum() for value in ids)
                names = [
                    call["function"]["name"] + str(call["function"]["arguments"])
                    for call in turn.get("tool_calls") or []
                ]
                out.append(f"{turn['role']}:{turn['content']}{names}{ids}")
            return "|".join(out)

    def call(name, call_id):
        return {**_call(name, {"x": 1}), "id": call_id}

    prompt = [
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [call("f", "call00001"), call("g", None)],
        },
        {"role": "tool", "content": "one", "tool_call_id": "call00001"},
        {"role": "tool", "content": "two", "tool_call_id": None},
        {"role": "user", "content": "more"},
    ]
    row = {
        "prompt": prompt,
        "chosen": [
            {"role": "assistant", "content": "a", "tool_calls": [call("f", "call_abc123XYZ")]}
        ],
        "rejected": [{"role": "assistant", "content": "b", "tool_calls": [call("g", "abcdef123")]}],
    }
    mapped = pref.build_preference_dataset(_dataset([row]), "dpo")[0]
    tokenizer = Tokenizer()
    with pref.tool_call_rendering(tokenizer, mapped):
        alone = tokenizer.apply_chat_template(mapped[0]["prompt"])
        full = tokenizer.apply_chat_template(mapped[0]["prompt"] + mapped[0]["rejected"])
        tokenizer.apply_chat_template(mapped[0]["prompt"] + mapped[0]["chosen"])
    assert full.startswith(alone + "|") and full.endswith("['abcdef123']")
    first, second = alone.split("|")[1].rsplit("[", 1)[1].strip("]").split(", ")
    assert first != second
    assert f"one[][{first}]" in alone and f"two[][{second}]" in alone


def test_tool_calls_survive_map_workers_and_a_failing_trainer(tmp_path):
    datasets = pytest.importorskip("datasets")
    from datasets.fingerprint import Hasher

    pref = _pref()
    reply = {"role": "assistant", "content": "ok"}
    path = tmp_path / "rows.jsonl"
    path.write_text(
        "".join(
            json.dumps(
                {
                    "prompt": f"q{i}",
                    "chosen": [{**reply, "tool_calls": [_call("f", {"x": i})]}],
                    "rejected": [{**reply, "tool_calls": [_call("g", {"x": i})]}],
                }
            )
            + "\n"
            for i in range(4)
        ),
        encoding = "utf-8",
    )
    ds = datasets.load_dataset(
        "json", data_files = str(path), split = "train", cache_dir = str(tmp_path / "cache")
    )
    mapped = pref.build_preference_dataset(ds, "dpo")[0]
    tokenizer = _MapTokenizer()
    plain = Hasher.hash(tokenizer)

    def render(num_proc = None):
        return mapped.map(
            _render_chosen,
            fn_kwargs = {"tokenizer": tokenizer},
            num_proc = num_proc,
            load_from_cache_file = False,
            # In a cache file the second run would overwrite the first one's: one shard instead of
            # two, and an error on Windows, where the first result still has the file open.
            keep_in_memory = True,
        )

    with pytest.raises(RuntimeError, match = "constructor"):
        with pref.tool_call_rendering(tokenizer, mapped):
            wrapped = Hasher.hash(tokenizer)
            one, two = render(), render(num_proc = 2)
            raise RuntimeError("constructor")
    assert two.data.column("text").num_chunks == 2, "one piece from each worker"
    assert one["text"][:] == two["text"][:] == [f"f{{'x': {i}}}" for i in range(4)]
    assert one._fingerprint == two._fingerprint
    # A cache written without the calls is never reused, and the next run hashes the same.
    assert wrapped != plain == Hasher.hash(tokenizer)
    with pref.tool_call_rendering(tokenizer, mapped):
        assert Hasher.hash(tokenizer) == wrapped


@pytest.mark.parametrize("method", ["dpo", "orpo", "kto"])
def test_pairs_that_differ_only_in_calls_the_template_drops_are_refused(method):
    pref = _pref()
    tokenizer = SimpleNamespace(
        apply_chat_template = lambda turns, **kwargs: "|".join(turn["content"] for turn in turns)
    )
    own = tokenizer.apply_chat_template

    def build(rejected_text):
        rows = [
            {
                "prompt": [{"role": "user", "content": "find it"}],
                "chosen": [_reply("Checking.", 1)],
                "rejected": [_reply(rejected_text, 2)],
            }
        ]
        return pref.build_preference_dataset(_dataset(rows), method)[0]

    def _reply(text, x):
        return {"role": "assistant", "content": text, "tool_calls": [_call("lookup", {"x": x})]}

    with pytest.raises(pref.PreferenceConfigError, match = "differ only in their tool calls"):
        with pref.tool_call_rendering(tokenizer, build("Checking.")):
            pass
    chosen = [_reply("Checking.", 1)]
    row = {"prompt": "q", "chosen": chosen, "rejected": [{**chosen[0], "tool_calls": None}]}
    one_sided = pref.build_preference_dataset(_dataset([row]), method)[0]
    with pytest.raises(pref.PreferenceConfigError, match = "differ only in their tool calls"):
        with pref.tool_call_rendering(tokenizer, one_sided):
            pass
    with pref.tool_call_rendering(tokenizer, build("No.")):
        pass
    assert tokenizer.apply_chat_template is own


def test_preference_reads_late_reasoning_from_json(tmp_path):
    datasets = pytest.importorskip("datasets")
    user = {"role": "user", "content": "2+2?"}
    good = {"role": "assistant", "content": "4", "reasoning_content": "Two pairs make four"}
    good["thinking"] = good["reasoning_content"]
    plain = {"role": "assistant", "content": "4"}
    bad = {"role": "assistant", "content": "5"}
    rows = [{"chosen": [user, plain], "rejected": [user, bad]}] * 1000
    rows.append({"chosen": [user, good], "rejected": [user, bad]})
    path = tmp_path / "pairs.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding = "utf-8")
    dataset = datasets.load_dataset(
        "json", data_files = str(path), split = "train", cache_dir = str(tmp_path / "cache")
    )

    def filled(turn):
        return {key: value for key, value in turn.items() if value is not None}

    kto = _pref().build_preference_dataset(dataset, "kto")[0]
    assert [filled(turn) for turn in kto[-2]["completion"]] == [good]
    dpo = _pref().build_preference_dataset(dataset, "dpo")[0]
    assert [filled(turn) for turn in dpo[-1]["chosen"]] == [good]
    assert "Json" not in str(kto.features) and "Json" not in str(dpo.features)


@pytest.mark.parametrize("key", ["reasoning_content", "thinking", "reasoning"])
@pytest.mark.parametrize("side", ["chosen", "rejected"])
def test_preference_shared_history_may_have_reasoning_on_one_side(key, side):
    user = {"role": "user", "content": "2+2?"}
    reply = {"role": "assistant", "content": "4"}
    again = {"role": "user", "content": "Sure?"}
    pair = {
        name: [user, reply, again, {"role": "assistant", "content": text}]
        for name, text in (("chosen", "Yes"), ("rejected", "No"))
    }
    pair[side][1] = dict(reply, **{key: "Two pairs make four"})
    row = _pref().build_preference_dataset(_dataset([pair]), "dpo")[0][0]
    assert [m["content"] for m in row["prompt"]] == ["2+2?", "4", "Sure?"]
    assert row["prompt"][1]["reasoning_content"] == "Two pairs make four"
    assert [m["content"] for m in row["chosen"]] == ["Yes"]
    assert [m["content"] for m in row["rejected"]] == ["No"]
    # Two different reasonings stay a difference, and so does one with the same final reply.
    other = {name: list(turns) for name, turns in pair.items()}
    other["rejected" if side == "chosen" else "chosen"][1] = dict(reply, **{key: "A guess"})
    pair["rejected"][-1] = pair["chosen"][-1]
    for row in _pref().build_preference_dataset(_dataset([other, pair]), "dpo")[0]:
        assert len(row["prompt"]) == 1 and row["chosen"] != row["rejected"]


@pytest.mark.parametrize("both_call", [True, False])
def test_preference_shared_call_may_have_reasoning_on_one_side(both_call):
    user = {"role": "user", "content": "Refund order 71"}
    call = {"role": "assistant", "content": "", "tool_calls": [_call("refund", {"order": 71})]}
    turn = call if both_call else {"role": "assistant", "content": ""}
    result = {"role": "tool", "content": "ok"}
    done, no = ({"role": "assistant", "content": text} for text in ("Done", "No"))
    pair = {
        "chosen": [user, dict(call, reasoning = "It is late"), result, done],
        "rejected": [user, turn, result, no],
    }
    row = _pref().build_preference_dataset(_dataset([pair]), "dpo")[0][0]
    assert len(row["prompt"]) == (3 if both_call else 1)
    asked = (row["prompt"] + row["chosen"])[1]
    assert asked["reasoning_content"] == "It is late"
    assert asked["tool_calls"][0]["function"]["name"] == "refund"


def _reasoning_tokenizer(name):
    from ._chat_template_fixtures import byte_level_tokenizer

    source = (_BACKEND.parent.parent / "unsloth" / "chat_templates.py").read_text(encoding = "utf-8")
    namespace = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in (
            "gemma4_template",
            name,
        ):
            exec(compile(ast.Module([node], []), "chat_templates.py", "exec"), namespace)
    template = namespace[name]
    return byte_level_tokenizer(template, [], eos_token = "</s>")


@pytest.mark.parametrize(
    "template", ["gptoss_template", "qwen3_template", "gemma4_thinking_template"]
)
@pytest.mark.parametrize("field", ["reasoning_content", "thinking", "reasoning"])
def test_reasoning_fields_reach_the_chat_template(field, template):
    pytest.importorskip("transformers")
    tokenizer = _reasoning_tokenizer(template)
    build = _pref().build_preference_dataset
    user = {"role": "user", "content": "2+2?"}
    good = {"role": "assistant", "content": "4", field: "Two pairs make four"}
    bad = {**good, field: "A guess"}
    plain = {"role": "assistant", "content": "4"}

    def render(row, side):
        return tokenizer.apply_chat_template(row["prompt"] + row[side], tokenize = False)

    # Reasoning first appears after the first 1,000 row map batch; Arrow fills the rest with None.
    pairs = [{"prompt": [user], "chosen": [plain], "rejected": [plain]}] * 1000
    pairs.append({"prompt": [user], "chosen": [good], "rejected": [bad]})
    for method in ("dpo", "orpo"):
        rows = build(_dataset(pairs), method)[0]
        assert render(rows[-1], "chosen").count("Two pairs make four") == 1
        assert render(rows[-1], "rejected").count("A guess") == 1
        assert render(rows[0], "chosen") == tokenizer.apply_chat_template(
            [user, plain], tokenize = False
        )
    labelled = [{"completion": [user, plain], "label": True}] * 1000
    labelled.append({"completion": [user, good], "label": True})
    labelled.append({"completion": [user, bad], "label": False})
    for source in (pairs, labelled):
        rows = build(_dataset(source), "kto")[0]
        assert render(rows[-2], "completion").count("Two pairs make four") == 1
        assert render(rows[-1], "completion").count("A guess") == 1


@pytest.mark.parametrize("field", ["reasoning_content", "thinking", "reasoning"])
def test_openai_gpt_oss_template_accepts_turns_without_reasoning(field):
    pytest.importorskip("transformers")
    from utils.datasets.chat_templates import allow_null_thinking

    # OpenAI's published template checks for the key, which breaks on null `thinking`.
    tokenizer = _reasoning_tokenizer("gptoss_template")
    tokenizer.chat_template = tokenizer.chat_template.replace(
        "message.thinking is string", '"thinking" in message'
    )
    user = {"role": "user", "content": "2+2?"}
    plain = {"role": "assistant", "content": "4"}
    expected = tokenizer.apply_chat_template([user, plain], tokenize = False)
    good = {**plain, field: "Two pairs make four"}
    rows = [
        {"prompt": [user], "chosen": [plain], "rejected": [plain]},
        {"prompt": [user], "chosen": [good], "rejected": [plain]},
    ]
    rows = _pref().build_preference_dataset(_dataset(rows), "dpo")[0]
    allow_null_thinking(tokenizer)

    def render(row):
        return tokenizer.apply_chat_template(row["prompt"] + row["chosen"], tokenize = False)

    assert render(rows[0]) == expected
    assert render(rows[1]).count("Two pairs make four") == 1


@pytest.mark.parametrize("field", ["reasoning_content", "thinking", "reasoning"])
def test_prompt_column_without_reasoning_still_matches_the_conversation(field):
    user = {"role": "user", "content": "2+2?"}
    asked = {"role": "assistant", "content": "Which base?"}
    base = {"role": "user", "content": "Ten."}
    history = [user, {**asked, field: "Ask first."}, base]
    good = {"role": "assistant", "content": "4", field: "Two pairs make four"}
    bad = {"role": "assistant", "content": "5", field: "A guess"}
    row = {"prompt": [user, asked, base], "chosen": history + [good], "rejected": history + [bad]}
    built = _pref().build_preference_dataset(_dataset([row]), "dpo")[0][0]
    assert [turn["content"] for turn in built["prompt"]] == ["2+2?", "Which base?", "Ten."]
    assert [turn["content"] for turn in built["chosen"]] == ["4"]
    assert [turn["content"] for turn in built["rejected"]] == ["5"]
    assert built["chosen"][0]["thinking"] == "Two pairs make four"


@pytest.mark.parametrize("field", ["reasoning_content", "thinking", "reasoning"])
@pytest.mark.parametrize("opening", [[_SYSTEM], [_SYSTEM, _GREETING], []])
def test_kept_turns_hold_their_tool_calls_and_reasoning(opening, field):
    def call(n, **extra):
        return {"role": "assistant", "content": "", "tool_calls": [_call("add", {"n": n})], **extra}

    result = {"role": "tool", "content": "4", "tool_call_id": "c1", "name": "add"}
    # The prompt column leaves out the reasoning, and Arrow may store its 2 as 2.0.
    prompt = [_QUESTION, call(2), result]
    asked = [dict(_QUESTION, content = "2+2?\n"), call(2, **{field: "Add them."}), result]
    answer = {"role": "assistant", "content": "8", field: "Twice four."}
    more = [call(2.5, **{field: "Add again."}), result, answer]
    row = {"prompt": prompt, "chosen": opening + asked + more, "rejected": "5"}
    build = _pref().build_preference_dataset
    pair = build(_dataset([row]), "dpo")[0][0]
    kto = build(_dataset([row]), "kto")[0][0]
    for first, tool, last in (pair["chosen"], kto["completion"]):
        assert first["tool_calls"] == [_call("add", '{"n": 2.5}')]
        assert first["reasoning_content"] == first["thinking"] == "Add again."
        assert (tool["content"], tool["tool_call_id"], tool["name"]) == ("4", "c1", "add")
        assert last["content"] == "8"
        assert last["reasoning_content"] == last["thinking"] == "Twice four."


@pytest.mark.parametrize("template", ["gptoss_template", "qwen3_template"])
@pytest.mark.parametrize("field", ["reasoning_content", "thinking", "reasoning"])
def test_reasoning_next_to_a_tool_call_is_rendered(field, template):
    pytest.importorskip("transformers")
    pref = _pref()
    tokenizer = _reasoning_tokenizer(template)
    user = {"role": "user", "content": "Refund order 71"}
    call = {"role": "assistant", "content": "", "tool_calls": [_call("refund", {"order": "71"})]}
    row = {
        "prompt": [user],
        "chosen": [{**call, field: "The order is late"}],
        "rejected": [{**call, field: "A guess"}],
    }
    mapped = pref.build_preference_dataset(_dataset([row]), "dpo")[0]
    with pref.tool_call_rendering(tokenizer, mapped):
        chosen, rejected = (
            tokenizer.apply_chat_template(mapped[0]["prompt"] + mapped[0][side], tokenize = False)
            for side in ("chosen", "rejected")
        )
    assert chosen.count("The order is late") == 1 and "refund" in chosen
    assert rejected.count("A guess") == 1 and "refund" in rejected


def test_reasoning_is_read_once_and_only_from_text():
    messages = _pref()._messages
    inline = {"role": "assistant", "content": "<think>\nAdd them\n</think>\n\n4"}
    assert messages([{**inline, "thinking": "Add them"}]) == [inline]
    assert messages([{**inline, "reasoning_content": "Add them"}]) == [inline]
    plain = {"role": "assistant", "content": "4"}
    for value in (None, "", " ", 7, ["Add them"], {"text": "Add them"}):
        assert messages([{**plain, "thinking": value, "reasoning": value}]) == [plain]
    kept = {**plain, "reasoning_content": "Add them", "thinking": "Add them"}
    assert messages([{**plain, "reasoning_content": " ", "reasoning": "Add them"}]) == [kept]
    user = {"role": "user", "content": "2+2?"}
    assert messages([{**user, "thinking": "Add them"}]) == [user]


def test_preference_reads_late_tool_calls_from_json(tmp_path):
    datasets = pytest.importorskip("datasets")
    user = {"role": "user", "content": "Refund order 71"}
    plain, bad = ({"role": "assistant", "content": text} for text in ("Done", "No"))
    call = {"role": "assistant", "content": "", "tool_calls": [_call("refund", {"order": "71"})]}
    result = {"role": "tool", "content": "ok", "tool_call_id": "c1", "name": "refund"}
    rows = [{"chosen": [user, plain], "rejected": [user, bad]}] * 1000
    rows.append({"chosen": [user, call, result, plain], "rejected": [user, call, result, bad]})
    rows.append({"chosen": [user, call], "rejected": [user, bad]})
    path = tmp_path / "pairs.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding = "utf-8")
    dataset = datasets.load_dataset(
        "json", data_files = str(path), split = "train", cache_dir = str(tmp_path / "cache")
    )
    as_text = _call("refund", '{"order": "71"}')
    dpo = _pref().build_preference_dataset(dataset, "dpo")[0]
    assert dpo[-1]["chosen"][0]["tool_calls"] == [as_text]
    assert dpo[-2]["prompt"][1]["tool_calls"] == [as_text]
    assert dpo[-2]["prompt"][2]["tool_call_id"] == "c1"
    kto = _pref().build_preference_dataset(dataset, "kto")[0]
    assert kto[-2]["completion"][0]["tool_calls"] == [as_text]
    assert "Json" not in str(dpo.features) and "Json" not in str(kto.features)


def test_the_template_never_sees_a_null_name():
    pref = _pref()
    named = {"role": "user", "content": "q", "name": "ann"}
    row = {
        "prompt": [named],
        "chosen": [{"role": "assistant", "content": "a"}],
        "rejected": [{"role": "assistant", "content": "b"}],
    }
    mapped = pref.build_preference_dataset(_dataset([row]), "dpo")[0]
    tokenizer = SimpleNamespace(apply_chat_template = lambda turns, **kwargs: turns)
    with pref.tool_call_rendering(tokenizer, mapped):
        seen = tokenizer.apply_chat_template(mapped[0]["prompt"] + mapped[0]["chosen"])
    assert seen == [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]


def test_sharegpt_turns_are_normalised():
    pref = _pref()
    ds = _dataset(
        [
            {
                "prompt": [{"from": "human", "value": "q"}],
                "chosen": "a",
                "rejected": "b",
            }
        ]
    )
    mapped, _ = pref.build_preference_dataset(ds, "dpo")
    assert mapped[0]["prompt"] == [{"role": "user", "content": "q"}]


def test_mixed_role_and_sharegpt_turns_keep_their_text():
    pref = _pref()
    ds = _dataset(
        [
            {"prompt": [{"role": "user", "content": "A"}], "chosen": "1", "rejected": "2"},
            {"prompt": [{"from": "human", "value": "B"}], "chosen": "3", "rejected": "4"},
        ]
    )
    mapped, _ = pref.build_preference_dataset(ds, "dpo")
    assert [m["content"] for m in mapped[0]["prompt"]] == ["A"]
    assert [m["content"] for m in mapped[1]["prompt"]] == ["B"]


def test_capitalized_roles_are_read_like_lowercase_ones():
    pref = _pref()
    convo = [{"role": "User", "content": "hi"}]
    ds = _dataset(
        [
            {
                "chosen": convo + [{"role": "Assistant", "content": "hello!"}],
                "rejected": convo + [{"role": "Assistant", "content": "go away"}],
            }
        ]
    )
    mapped, _ = pref.build_preference_dataset(ds, "dpo", {"system_prompt": "Be brief."})
    assert mapped[0]["prompt"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "hi"},
    ]
    assert mapped[0]["chosen"] == [{"role": "assistant", "content": "hello!"}]
    assert mapped[0]["rejected"] == [{"role": "assistant", "content": "go away"}]


def test_kto_completion_and_label_columns():
    pref = _pref()
    ds = _dataset(
        [
            {"prompt": "q1", "completion": "good answer", "label": "good"},
            {"prompt": "q2", "completion": "bad answer", "label": "false"},
            {"prompt": "q3", "completion": "ok", "label": "1"},
        ]
    )
    mapped, cols = pref.build_preference_dataset(ds, "kto")
    assert cols == {"prompt": "prompt", "completion": "completion", "label": "label"}
    assert mapped["label"] == [True, False, True]
    assert mapped[1]["completion"] == [{"role": "assistant", "content": "bad answer"}]


@pytest.mark.parametrize(
    "settings, expected",
    [
        (
            {"chosen_column": "chosen", "rejected_column": "rejected"},
            [("win", True), ("lose", False)],
        ),
        ({"rejected_column": "rejected"}, [("win", True), ("lose", False)]),
        ({"completion_column": "answer", "label_column": "label"}, [("metadata", True)]),
        ({}, [("metadata", True)]),
    ],
)
def test_kto_column_selection_with_both_formats(settings, expected):
    row = dict(prompt = "q", chosen = "win", rejected = "lose", answer = "metadata", label = True)
    mapped, _ = _pref().build_preference_dataset(_dataset([row]), "kto", settings)
    assert [(r["completion"][0]["content"], r["label"]) for r in mapped] == expected


def _graded_attempts(**more):
    wrong = {"answer": "12", "generated": "8", "label": False, "chosen": "12", "rejected": "8"}
    right = {"answer": "12", "generated": "Twelve", "label": True, "chosen": "12", "rejected": "9"}
    return [{"question": "How many edges has a cube?", **row, **more} for row in (wrong, right)]


def _graded_replies(rows, settings = None):
    mapped, cols = _pref().build_preference_dataset(_dataset(rows), "kto", settings)
    return [(r["completion"][0]["content"], r["label"]) for r in mapped], cols


@pytest.mark.parametrize("name", ["generated", "student_solution"])
@pytest.mark.parametrize("wrong, right", [(False, True), (0, 1), ("false", "true")])
def test_kto_reads_the_reply_that_the_label_grades(name, wrong, right):
    rows = [
        {(name if k == "generated" else k): v for k, v in row.items()} for row in _graded_attempts()
    ]
    rows = [{**row, "label": right if row["label"] else wrong} for row in rows]
    assert _graded_replies(rows)[0] == [("8", False), ("Twelve", True)]
    by_hand = _graded_replies(rows, {"completion_column": "answer"})[0]
    assert by_hand == [("12", False), ("12", True)]


@pytest.mark.parametrize(
    "rows",
    [
        _graded_attempts(answer = "8"),
        [{k: v for k, v in row.items() if k != "rejected"} for row in _graded_attempts()],
        _graded_attempts(rejected = "7"),
        _graded_attempts(rejected = None),
        _graded_attempts(label = True),
        _graded_attempts(generated = "8", draft = "8", rejected = "8"),
        [
            {**row, "generated": "x", "rejected_response": row["rejected"]}
            for row in _graded_attempts()
        ],
        [
            {**row, "rejected": [{"role": "assistant", "content": row["rejected"]}]}
            for row in _graded_attempts()
        ],
    ],
    ids = [
        "graded answer",
        "no pair",
        "other reply",
        "empty",
        "no wrong row",
        "two copies",
        "copy of rejected",
        "messages",
    ],
)
def test_kto_keeps_the_answer_without_proof_that_another_reply_is_graded(rows):
    assert _graded_replies(rows)[1]["completion"] == "answer"


def test_kto_label_values():
    pref = _pref()
    assert [pref.label_value(v) for v in (True, False, 1, 0, 1.0, "Yes", " bad ")] == [
        True,
        False,
        True,
        False,
        True,
        True,
        False,
    ]
    for bad in (2, None, "maybe"):
        with pytest.raises(pref.PreferenceConfigError):
            pref.label_value(bad)


def test_kto_splits_paired_rows_into_desirable_and_undesirable():
    pref = _pref()
    ds = _dataset(
        [
            {"prompt": "q1", "chosen": "c1", "rejected": "r1"},
            {"prompt": "q2", "chosen": "c2", "rejected": "r2"},
        ]
    )
    mapped, cols = pref.build_preference_dataset(ds, "kto")
    assert cols == {"prompt": "prompt", "chosen": "chosen", "rejected": "rejected"}
    assert len(mapped) == 4
    assert mapped["label"] == [True, False, True, False]
    assert [r[0]["content"] for r in mapped["completion"]] == ["c1", "r1", "c2", "r2"]


@pytest.mark.parametrize(
    "method, rows, settings, message",
    [
        ("dpo", [{"prompt": "q", "answer": "a"}], {}, "needs a chosen and a rejected column"),
        (
            "dpo",
            [{"prompt": "q", "chosen": "a", "rejected": "b"}],
            {"chosen_column": "nope"},
            "'nope' is not in",
        ),
        ("dpo", [{"chosen": "a", "rejected": "b"}], {}, "set preference.prompt_column"),
        ("dpo", [{"prompt": "q", "chosen": "", "rejected": "b"}], {}, "is empty"),
        (
            "kto",
            [{"prompt": "q", "chosen": "win", "answer": "a", "label": True}],
            {"rejected_column": "chosen"},
            "must differ",
        ),
        (
            "kto",
            [{"prompt": "q", "chosen": "win", "answer": "a", "label": True}],
            {"chosen_column": "chosen"},
            "rejected_column",
        ),
        (
            "kto",
            [{"prompt": "q", "chosen": "win", "rejected": "lose", "label": True}],
            {"label_column": "label"},
            "completion_column",
        ),
        (
            "kto",
            [{"prompt": "q", "chosen": "win", "rejected": "lose", "label": True}],
            {"chosen_column": "chosen", "label_column": "label"},
            "Clear either chosen_column",
        ),
        ("kto", [{"prompt": "q", "completion": "a"}], {}, "KTO needs a completion column"),
        ("kto", [{"prompt": "q", "completion": "a", "label": "maybe"}], {}, "must be true / false"),
        (
            "dpo",
            [{"prompt": "q", "chosen": "a", "rejected": "b"}],
            {"chosen_column": "chosen", "rejected_column": "chosen"},
            "must differ",
        ),
    ],
)
def test_bad_datasets_fail_clearly(method, rows, settings, message):
    pref = _pref()
    with pytest.raises(pref.PreferenceConfigError) as info:
        pref.build_preference_dataset(_dataset(rows), method, settings)
    assert message in str(info.value)


@pytest.mark.parametrize("empty_first", [False, True])
@pytest.mark.parametrize("method", ["dpo", "orpo", "kto"])
def test_rows_with_an_empty_reply_or_prompt_are_left_out(method, empty_first):
    pref = _pref()
    good = [{"prompt": f"q{i}", "chosen": f"good {i}", "rejected": f"bad {i}"} for i in range(3)]
    empty = [
        {"prompt": "q", "chosen": "a", "rejected": " "},
        {"prompt": "q", "chosen": None, "rejected": "b"},
        {"prompt": "", "chosen": "a", "rejected": "b"},
    ]
    if empty_first:
        rows = empty * 400 + good  # a whole map batch without a usable row
    else:
        rows = good + empty
    mapped, columns = pref.build_preference_dataset(_dataset(rows), method)
    assert [r[-1]["content"] for r in mapped["prompt"]][:: 2 if method == "kto" else 1] == [
        "q0",
        "q1",
        "q2",
    ]
    assert pref.skipped_rows(_dataset(rows), mapped, method, columns) == len(rows) - 3


def test_empty_replies_in_conversations_and_kto_completions_are_left_out():
    pref = _pref()

    def chat(reply):
        return [{"role": "user", "content": "q"}, {"role": "assistant", "content": reply}]

    pairs = [
        {"chosen": chat("a"), "rejected": chat("")},
        {"chosen": chat("a"), "rejected": chat("b")},
    ]
    mapped, _ = pref.build_preference_dataset(_dataset(pairs), "dpo")
    assert len(mapped) == 1 and mapped[0]["rejected"][0]["content"] == "b"

    rows = [
        {"prompt": "q", "completion": "", "label": True},
        {"prompt": "q", "completion": "a", "label": False},
    ]
    mapped, columns = pref.build_preference_dataset(_dataset(rows), "kto")
    assert mapped["label"] == [False]
    assert pref.skipped_rows(_dataset(rows), mapped, "kto", columns) == 1


def test_what_counts_as_an_empty_reply():
    pref = _pref()

    def chat(*replies, **last):
        turns = [{"role": "user", "content": "q"}]
        for reply in replies:
            turns += [{"role": "assistant", "content": reply}, {"role": "user", "content": "go on"}]
        return turns + [{"role": "assistant", "content": None, **last}]

    call = [{"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}]
    rows = [
        {"chosen": chat(content = "a"), "rejected": chat(content = "b")},
        {"chosen": chat(content = "a"), "rejected": chat(tool_calls = call)},  # a call is a reply
        {"chosen": chat(content = "a"), "rejected": chat("earlier")},  # only the last turn counts
        {"chosen": chat(content = "a"), "rejected": chat(content = " \n")},
        {"chosen": [], "rejected": []},
    ]
    mapped, columns = pref.build_preference_dataset(_dataset(rows), "dpo")
    assert len(mapped) == 2 and mapped[1]["rejected"][-1]["tool_calls"]
    assert pref.skipped_rows(_dataset(rows), mapped, "dpo", columns) == 3


def test_empty_rows_are_left_out_of_a_local_file_with_chosen_columns(tmp_path):
    pref, datasets = _pref(), pytest.importorskip("datasets")
    rows = [
        {"q": "q", "a": "yes", "ok": 1},
        {"q": "q", "a": None, "ok": 0},
        {"q": "q", "a": "no", "ok": 0},
    ]
    (tmp_path / "rows.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    local = datasets.load_dataset("json", data_files = str(tmp_path / "rows.jsonl"), split = "train")
    names = {"prompt_column": "q", "completion_column": "a", "label_column": "ok"}
    mapped, _ = pref.build_preference_dataset(local, "kto", names)
    assert [(r["completion"][0]["content"], r["label"]) for r in mapped] == [
        ("yes", True),
        ("no", False),
    ]


def _prepare_for_training(dataset, settings):
    """The step of the training worker: (what it hands to the trainer, warnings, errors)."""
    pref = _pref()
    method = _function(_tree(_TRAINER), "_prepare_preference_dataset")
    namespace = {
        **vars(pref),
        "logger": SimpleNamespace(info = lambda *a: None),
        "_raise_if_empty_train_split": lambda dataset, label: None,
        "detect_streaming_dataset": lambda dataset: False,
    }
    exec(compile(ast.Module([method], []), str(_TRAINER), "exec"), namespace)
    warnings, errors = [], []
    host = SimpleNamespace(
        should_stop = False,
        _record_warning = warnings.append,
        _update_progress = lambda error = None, **kw: errors.append(error),
    )
    ready = namespace["_prepare_preference_dataset"](host, dataset, settings)
    return ready, warnings, errors


@pytest.mark.parametrize("usable", [0, 2])
def test_the_run_says_how_many_rows_it_left_out(usable):
    rows = [{"prompt": "q", "chosen": "a", "rejected": "b"}] * usable
    rows += [{"prompt": "q", "chosen": "a", "rejected": ""}] * 3
    ready, warnings, errors = _prepare_for_training(_dataset(rows), {"method": "kto"})
    if usable:
        assert len(ready[0]["dataset"]) == 4 and errors == [None]
        assert warnings == ["Skipped 3 of 5 rows: the prompt or a response is empty."]
    else:
        assert ready is None and "empty in every row" in errors[0]


@pytest.mark.parametrize("method", ["dpo", "orpo", "kto"])
def test_the_run_trains_on_the_system_turn_of_every_orca_pair(method):
    ready, warnings, errors = _prepare_for_training(_dataset(_orca_rows(5)), {"method": method})
    rows = ready[0]["dataset"]
    assert len(rows) == (10 if method == "kto" else 5) and warnings == [] and errors == [None]
    assert all(row["prompt"][0] == _SYSTEM and len(row["prompt"]) == 2 for row in rows)


def test_hh_transcripts_become_chat_pairs():
    pref = _pref()
    start = "\n\nHuman: Hi\n\nAssistant: Hello\n\nHuman: Name a color\n\nAssistant:"
    row = {"chosen": f"{start} Blue.\n\nOr green.", "rejected": f"{start} No"}
    mapped, _ = pref.build_preference_dataset(_dataset([row]), "dpo")
    assert mapped[0] == {
        "prompt": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": "Name a color"},
        ],
        "chosen": [{"role": "assistant", "content": "Blue.\n\nOr green."}],
        "rejected": [{"role": "assistant", "content": "No"}],
    }
    # Next to a prompt column the text stays a plain reply.
    mapped, _ = pref.build_preference_dataset(_dataset([{"prompt": "q", **row}]), "dpo")
    assert mapped[0]["rejected"][0]["content"] == row["rejected"]


def test_rows_without_any_reply_or_prompt_text_are_left_out():
    pref = _pref()

    def chat(question, reply):
        return [{"role": "user", "content": question}, {"role": "assistant", "content": reply}]

    pair = {"chosen": chat("q", "a"), "rejected": chat("q", "b")}
    blank_prompt = {"chosen": chat("", "a"), "rejected": chat("", "b")}
    turn = "\n\nHuman: q\n\nAssistant: "
    cut = {"chosen": f"{turn}a", "rejected": f"{turn}b\n\nHuman: more"}
    for rows, method in (
        ([{"chosen": None, "rejected": None}, blank_prompt, pair], "dpo"),
        (
            [{"chosen": "", "rejected": ""}, cut, {"chosen": f"{turn}a", "rejected": f"{turn}b"}],
            "dpo",
        ),
        (
            [{"completion": None, "label": True}, {"completion": chat("q", "a"), "label": True}],
            "kto",
        ),
    ):
        mapped, _ = pref.build_preference_dataset(_dataset(rows), method)
        assert mapped["prompt"][:] == [[{"role": "user", "content": "q"}]]


@pytest.mark.parametrize("method", ["dpo", "kto"])
def test_unused_image_columns_are_not_decoded(method):
    datasets = pytest.importorskip("datasets")
    pytest.importorskip("PIL")
    row = {"prompt": "q", "chosen": "a", "rejected": "b", "image": {"bytes": b"x", "path": None}}
    data = _dataset([row]).cast_column("image", datasets.Image())
    mapped, _ = _pref().build_preference_dataset(data, method)
    assert len(mapped) == (2 if method == "kto" else 1)


def test_config_kwargs_follow_the_installed_trl_fields():
    pref = _pref()
    # TRL 0.23: DPOConfig has max_prompt_length; TRL 1.x dropped it.
    old = {
        "max_length",
        "max_prompt_length",
        "max_completion_length",
        "beta",
        "loss_type",
        "remove_unused_columns",
    }
    new = {"max_length", "beta", "loss_type", "remove_unused_columns"}
    settings = {"beta": 0.2, "loss_type": "ipo"}
    assert pref.preference_config_kwargs("dpo", settings, 1024, old) == {
        "max_length": 1024,
        "max_prompt_length": 512,
        "max_completion_length": 512,
        "remove_unused_columns": False,
        "beta": 0.2,
        "loss_type": "ipo",
    }
    assert pref.preference_config_kwargs("dpo", settings, 1024, new) == {
        "max_length": 1024,
        "remove_unused_columns": False,
        "beta": 0.2,
        "loss_type": "ipo",
    }
    # Unset optionals keep TRL's defaults; ORPO never gets a loss type, KTO gets its weights.
    assert "beta" not in pref.preference_config_kwargs(
        "orpo", {"loss_type": "ipo"}, 512, old | {"loss_type"}
    )
    assert "loss_type" not in pref.preference_config_kwargs("orpo", {"loss_type": "ipo"}, 512, old)
    kto = pref.preference_config_kwargs(
        "kto",
        {"desirable_weight": 1.5, "undesirable_weight": 0.5, "max_prompt_length": 100},
        512,
        old | {"desirable_weight", "undesirable_weight"},
    )
    assert kto["desirable_weight"] == 1.5 and kto["undesirable_weight"] == 0.5
    assert kto["max_prompt_length"] == 100 and kto["max_completion_length"] == 412


def test_total_steps():
    pref = _pref()
    assert pref.total_preference_steps(10, 2, 4, 1, 0) == 2
    assert pref.total_preference_steps(10, 2, 4, 3, 0) == 6
    assert pref.total_preference_steps(10, 2, 4, 1, 7) == 7


def test_preference_metrics_from_logs():
    pref = _pref()
    dpo = {
        "loss": 0.69,
        "rewards/chosen": 0.02,
        "rewards/rejected": -0.01,
        "rewards/accuracies": 0.75,
        "rewards/margins": 0.03,
        "logps/chosen": -12.0,
        "logps/rejected": -14.0,
        "learning_rate": 1e-5,
    }
    assert pref.is_preference_log(dpo)
    assert pref.preference_metrics_from_logs(dpo) == {
        "chosen_reward": 0.02,
        "rejected_reward": -0.01,
        "reward_accuracy": 0.75,
        "reward_margin": 0.03,
        "chosen_logp": -12.0,
        "rejected_logp": -14.0,
    }
    # KTO logs no margin on old TRL: derived. ORPO's odds-ratio terms ride along.
    kto = pref.preference_metrics_from_logs(
        {"rewards/chosen": 1.0, "rewards/rejected": 0.25, "kl": 0.1}
    )
    assert kto["reward_margin"] == 0.75 and kto["kl"] == 0.1
    orpo = pref.preference_metrics_from_logs(
        {"rewards/chosen": -1.0, "rewards/rejected": -2.0, "log_odds_ratio": -0.5, "nll_loss": 2.0}
    )
    assert orpo["log_odds_ratio"] == -0.5 and orpo["nll_loss"] == 2.0
    # GRPO logs (per-reward means under rewards/<name>/mean) and summaries are not preference logs.
    assert not pref.is_preference_log({"reward": 1.0, "rewards/numeric_match/mean": 1.0})
    assert pref.preference_metrics_from_logs({"train_runtime": 3.0}) is None
    assert pref.preference_metrics_from_logs({"rewards/chosen": float("nan")}) is None


# ---------------------------------------------------------------- route


def _load_route():
    spec = importlib.util.spec_from_file_location(
        "training_route_module_preference", _BACKEND / "routes" / "training.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


async def _inline_to_thread(func, /, *args, **kwargs):
    return func(*args, **kwargs)


def _start(
    request,
    *,
    device = "cuda",
    mlx = False,
):
    route = _load_route()
    captured: dict = {}

    class DummyBackend:
        current_job_id = None

        def is_training_active(self):
            return False

        def start_training(self, **kwargs):
            captured.update(kwargs)
            return True

    from utils.hardware import hardware as hw

    with (
        patch.object(route, "get_training_backend", return_value = DummyBackend()),
        patch.object(route.asyncio, "to_thread", new = _inline_to_thread),
        patch.object(route, "_remote_untrainable_model_format", return_value = None),
        patch.object(route, "load_model_defaults", return_value = {}),
        patch.object(route, "_validate_training_platform", return_value = None),
        patch.object(hw, "DEVICE", SimpleNamespace(value = device)),
        patch("core.training.training.should_use_mlx_training_backend", return_value = mlx),
        patch(
            "core.inference.get_inference_backend",
            return_value = SimpleNamespace(active_model_name = None),
        ),
        patch(
            "core.export.get_export_backend",
            return_value = SimpleNamespace(current_checkpoint = None),
        ),
    ):
        asyncio.run(route.start_training(request, current_subject = "test-user"))
    return captured


def _refusal(request, **kw):
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as info:
        _start(request, **kw)
    assert info.value.status_code == 400
    return str(info.value.detail)


def test_route_forwards_preference_to_the_worker_config():
    from core.training.training import _build_training_worker_config

    captured = _start(
        _request(
            load_in_4bit = False,
            preference = {"beta": 0.2, "loss_type": "ipo", "chosen_column": "good"},
        )
    )
    assert captured["rl_method"] == "dpo"
    assert captured["training_type"] == "LoRA/QLoRA"
    assert captured["grpo"] is None
    assert captured["preference"]["beta"] == 0.2
    assert captured["preference"]["chosen_column"] == "good"
    config = _build_training_worker_config({**captured, "model_name": "unsloth/test"})
    assert config["rl_method"] == "dpo"
    assert config["preference"] == captured["preference"]
    assert config["packing"] is False


def test_supervised_and_grpo_runs_carry_no_preference_settings():
    from core.training.training import _build_training_worker_config

    captured = _start(_request(training_type = "LoRA/QLoRA"))
    assert captured["rl_method"] is None and captured["preference"] is None
    config = _build_training_worker_config({**captured, "model_name": "unsloth/test"})
    assert config["preference"] is None
    grpo = _start(_request(training_type = "GRPO", grpo = {"rewards": [{"type": "xml_format"}]}))
    assert grpo["rl_method"] == "grpo" and grpo["preference"] is None


@pytest.mark.parametrize(
    "kwargs, start_kw, expected",
    [
        ({}, {"mlx": True}, "Apple Silicon"),
        ({}, {"device": "cpu"}, "needs a GPU"),
        ({"is_embedding": True}, {}, "embedding and decision"),
        ({"is_dataset_image": True}, {}, "text pairs only"),
        ({"is_dataset_audio": True}, {}, "text pairs only"),
        ({"dataset_streaming": True}, {}, "dataset_streaming"),
        ({"eval_steps": 0.1}, {}, "do not evaluate yet"),
        ({"eval_split": "test"}, {}, "do not evaluate yet"),
        ({"early_stopping_patience": 2}, {}, "Early stopping"),
        ({"parallel_mode": "ddp"}, {}, "one training process"),
        (
            {"training_type": "KTO", "batch_size": 1, "gradient_accumulation_steps": 8},
            {},
            "at least 2",
        ),
        ({"preference": {"max_prompt_length": 4096}}, {}, "leaves no room"),
        ({"load_in_4bit": False, "use_pissa": True}, {}, "PiSSA / LoftQ"),
        ({"training_type": "KTO", "use_loftq": True}, {}, "PiSSA / LoftQ"),
    ],
)
def test_route_refuses_unsupported_preference_runs_with_a_400(kwargs, start_kw, expected):
    detail = _refusal(_request(**kwargs), **start_kw)
    assert expected in detail
    label = kwargs.get("training_type", "DPO")
    if expected not in ("Apple Silicon",):
        assert label in detail or "KTO" in detail or "preference" in detail


@pytest.mark.parametrize("training_type", ["DPO", "ORPO", "KTO"])
@pytest.mark.parametrize("layers", ["auto", 2])
def test_offloaded_layers_reach_a_preference_run(training_type, layers):
    from core.training.training import _build_training_worker_config

    captured = _start(_request(training_type = training_type, offload_layers = layers))
    config = _build_training_worker_config({**captured, "model_name": "unsloth/test"})
    assert config["offload_layers"] == layers


def test_the_worker_turns_offload_off_for_grpo_only():
    source = ast.unparse(_function(_tree(_WORKER), "run_training_process"))
    grpo = source.index("if is_grpo:\n")
    assert "config['offload_layers'] = 0" not in source[source.index("is_preference =") : grpo]
    assert "config['offload_layers'] = 0" in source[grpo : grpo + 200]


def test_kto_with_apo_zero_unpaired_takes_batch_size_one():
    captured = _start(
        _request(
            training_type = "KTO",
            batch_size = 1,
            gradient_accumulation_steps = 8,
            preference = {"loss_type": "apo_zero_unpaired"},
        )
    )
    assert captured["rl_method"] == "kto"


def test_orpo_keeps_pissa_since_it_has_no_reference():
    captured = _start(_request(training_type = "ORPO", load_in_4bit = False, use_pissa = True))
    assert captured["rl_method"] == "orpo"


def test_loraplus_reaches_a_preference_run():
    captured = _start(_request(training_type = "ORPO", load_in_4bit = False, loraplus_lr_ratio = 16))
    assert captured["rl_method"] == "orpo"
    assert captured["loraplus_lr_ratio"] == 16


def test_preference_resumes_with_its_stored_settings():
    route = _load_route()
    assert "rl_method" in route._RESUME_CHECKPOINT_STRUCTURE_FIELDS
    assert "preference" in route._RESUME_CHECKPOINT_STRUCTURE_FIELDS
    source = ast.unparse(
        _function(_tree(_BACKEND / "routes" / "training.py"), "_prepare_resume_resource_provenance")
    )
    assert "request.preference = None" in source


def test_openai_batcher_never_batches_preference_runs():
    from routes import openai_fine_tuning
    request = _request(local_datasets = ["/tmp/x.jsonl"], lora_dropout = 0)
    with patch("core.training.training.should_use_mlx_training_backend", return_value = False):
        assert openai_fine_tuning._batchable(request) is False


# ---------------------------------------------------------------- worker / trainer wiring


def _tree(path):
    return ast.parse(path.read_text(encoding = "utf-8"))


def _function(tree, name):
    return next(
        n
        for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name
    )


def test_worker_sends_preference_runs_to_the_preference_trainer():
    fn = _function(_tree(_WORKER), "run_training_process")
    source = ast.unparse(fn).replace(" ", "")
    assert "is_preference=config.get('rl_method')in('dpo','orpo','kto')" in source
    assert "'method':config.get('rl_method')" in source
    calls = [
        node
        for node in ast.walk(fn)
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "_train_worker"
    ]
    assert len(calls) == 1
    kw = next(k for k in calls[0].keywords if k.arg == "preference")
    assert ast.unparse(kw.value) == "preference_settings"
    assert (
        source.count("preference=preference_settings") == 2
    )  # the dataset loader gets the mapping too
    assert "_grpo_model_error(trainer,str(config.get('rl_method')).upper())" in source


def _trainer_methods(*names):
    tree = _tree(_TRAINER)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "UnslothTrainer")
    return [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]


def test_train_worker_hands_preference_runs_to_train_preference():
    module = ast.Module(body = _trainer_methods("_train_worker"), type_ignores = [])
    namespace = {"Dataset": object}
    exec(compile(ast.fix_missing_locations(module), str(_TRAINER), "exec"), namespace)
    calls = []
    host = SimpleNamespace(
        _train_preference = lambda dataset, **kw: calls.append((dataset, kw)) or "pref",
        _train_grpo = lambda dataset, **kw: "grpo",
    )
    out = namespace["_train_worker"](host, "ds", preference = {"method": "dpo"}, max_steps = 2)
    assert out == "pref"
    assert calls == [("ds", {"preference": {"method": "dpo"}, "max_steps": 2})]


def test_grpo_model_error_names_the_preference_method():
    namespace = {"Optional": object}
    body = [
        n
        for n in _tree(_WORKER).body
        if isinstance(n, ast.FunctionDef) and n.name == "_grpo_model_error"
    ]
    exec(compile(ast.Module(body = body, type_ignores = []), str(_WORKER), "exec"), namespace)
    check = namespace["_grpo_model_error"]
    assert check(SimpleNamespace(is_vlm = False, is_audio_vlm = False, _audio_type = None), "DPO") is None
    assert check(SimpleNamespace(is_vlm = True), "DPO").startswith("DPO in Studio")
    assert check(SimpleNamespace(is_vlm = True)).startswith("GRPO in Studio")


def test_progress_callback_reports_preference_metrics():
    source = "\n".join(ast.unparse(n) for n in _trainer_methods("_create_progress_callback"))
    # GRPO's rl_metrics first (eval keys merged once GRPO evaluates), preference logs override it.
    assert source.index("rl_metrics = ") < source.index("if is_preference_log(logs):")
    assert "rl_metrics = preference_metrics_from_logs(logs)" in source


def test_dataset_loader_routes_preference_before_sft_formatting():
    source = ast.unparse(_function(_tree(_TRAINER), "load_and_format_dataset"))
    grpo_at = source.index("return self._prepare_grpo_dataset(")
    pref_at = source.index("return self._prepare_preference_dataset(dataset, preference)")
    assert grpo_at < pref_at < source.index("if raw_text_mode:")


def _preference_trainer_harness(
    monkeypatch,
    *,
    trl_fields = None,
    experimental_orpo = False,
    dropped_rows = 0,
):
    """Runs UnslothTrainer._train_preference with TRL and Unsloth replaced by recorders."""
    from utils.datasets.chat_templates import allow_null_thinking

    pref = _pref()
    recorded: dict = {}
    fields = trl_fields or {
        "max_length",
        "max_prompt_length",
        "max_completion_length",
        "beta",
        "loss_type",
        "remove_unused_columns",
        "desirable_weight",
        "undesirable_weight",
    }

    def make_config(name):
        cls = dataclasses.make_dataclass(
            name, [(f, object, dataclasses.field(default = None)) for f in sorted(fields)]
        )

        class Config(cls):
            def __init__(self, **kwargs):
                recorded["config_cls"] = name
                recorded["config"] = kwargs

        Config.__name__ = name
        return dataclasses.dataclass(Config, init = False)

    class FakeTrainer:
        def __init__(self, **kwargs):
            recorded["trainer"] = kwargs
            self.train_dataset = kwargs["train_dataset"][dropped_rows:]
            recorded["rendered"] = kwargs["processing_class"].apply_chat_template(
                [{"role": "assistant", "tool_calls": [_call("f", '{"x": 1}')], "name": None}]
            )
            self.callbacks = []

        def add_callback(self, callback):
            self.callbacks.append(callback)

        def train(self, resume_from_checkpoint = None):
            recorded["resume"] = resume_from_checkpoint

    trl = ModuleType("trl")
    for method in ("DPO", "ORPO", "KTO"):
        if method == "ORPO" and experimental_orpo:
            continue
        setattr(trl, f"{method}Config", make_config(f"{method}Config"))
        setattr(trl, f"{method}Trainer", type(f"{method}Trainer", (FakeTrainer,), {}))
    monkeypatch.setitem(sys.modules, "trl", trl)
    if experimental_orpo:
        orpo = ModuleType("trl.experimental.orpo")
        orpo.ORPOConfig = make_config("ExperimentalORPOConfig")
        orpo.ORPOTrainer = type("ExperimentalORPOTrainer", (FakeTrainer,), {})
        monkeypatch.setitem(sys.modules, "trl.experimental", ModuleType("trl.experimental"))
        monkeypatch.setitem(sys.modules, "trl.experimental.orpo", orpo)
    muon = ModuleType("unsloth.optimizers.muon")
    muon.build_training_args = lambda cls, **kw: cls(**kw)
    monkeypatch.setitem(sys.modules, "unsloth.optimizers.muon", muon)

    finalized = []

    class Tokenizer:
        chat_template = "{{ messages }}"
        pad_token = None
        eos_token = "</s>"

        def apply_chat_template(self, conversation, **kwargs):
            return json.dumps(conversation)

    class Host:
        model_name = "unsloth/test"
        model = object()
        should_stop = False

        def __init__(self):
            self.tokenizer = Tokenizer()
            self.progress = []

        def _update_progress(self, **kw):
            self.progress.append(kw)

        def _record_warning(self, message):
            self.progress.append({"warning": message})

        def _create_progress_callback(self):
            return "progress-callback"

        def _apply_muon_ddp_optim_args(self, config_args):
            pass

        def _finalize_training(
            self,
            output_dir,
            label = "",
        ):
            finalized.append((output_dir, label))

    namespace = {
        "Dataset": object,
        "time": time,
        "logger": SimpleNamespace(info = lambda *a, **k: None, error = lambda *a, **k: None),
        "get_training_chat_template": lambda tok, name, fmt: tok,
        "allow_null_thinking": allow_null_thinking,
        "method_label": pref.method_label,
        "preference_config_kwargs": pref.preference_config_kwargs,
        "text_tokenizer": pref.text_tokenizer,
        "tool_call_rendering": pref.tool_call_rendering,
        "total_preference_steps": pref.total_preference_steps,
        "long_prompt_warning": pref.long_prompt_warning,
        "is_bfloat16_supported": lambda: True,
        "_build_report_targets": lambda args: "none",
        "_hf_stdout_progress_disabled": lambda: True,
        "apply_save_strategy": apply_save_strategy,
        "math": math,
        "_optimizer_overrides": _optimizer_overrides,
        "_tensorboard_overrides": _tensorboard_overrides,
        "checked_resume_checkpoint": lambda path: path,
        "_drop_hf_stdout_callbacks": lambda trainer: None,
        "_parallel_launch": SimpleNamespace(is_main_rank = lambda: True),
        "os": __import__("os"),
    }
    helpers = [
        n
        for n in _tree(_TRAINER).body
        if isinstance(n, ast.FunctionDef)
        and n.name
        in ("_preference_trainer_classes", "_set_wandb_env", "_warmup_args", "_base_training_args")
    ]
    methods = _trainer_methods(
        "_train_preference",
        "_begin_run",
        "_use_training_template",
        "_rl_training_args",
        "_run_trainer",
        "_fail_run",
    )
    module = ast.Module(
        body = helpers
        + [ast.ClassDef(name = "Base", bases = [], keywords = [], body = methods, decorator_list = [])],
        type_ignores = [],
    )
    exec(compile(ast.fix_missing_locations(module), str(_TRAINER), "exec"), namespace)
    host_cls = type("PrefHost", (Host, namespace["Base"]), {})

    class Rows(list):
        features = {"chosen": [{"tool_calls": []}]}

    return host_cls(), Rows([{"chosen": [], "rejected": []}] * 10), recorded, finalized


@pytest.mark.parametrize("dropped_rows, total_steps", [(0, 3), (2, 2)])
def test_total_steps_count_the_rows_the_trainer_kept(
    monkeypatch, tmp_path, dropped_rows, total_steps
):
    host, dataset, _, _ = _preference_trainer_harness(monkeypatch, dropped_rows = dropped_rows)
    host._train_preference(
        dataset,
        preference = {"method": "dpo"},
        output_dir = str(tmp_path),
        batch_size = 2,
        gradient_accumulation_steps = 2,
        num_epochs = 1,
    )
    assert {p["total_steps"] for p in host.progress if p.get("total_steps")} == {total_steps}
    warnings = [p["warning"] for p in host.progress if "warning" in p]
    assert len(warnings) == (dropped_rows > 0)
    assert all(text.startswith("Left out 2 of ") for text in warnings)


def test_a_run_names_the_prompts_trl_cut():
    warn = _pref().long_prompt_warning
    rows = _dataset([{"prompt_input_ids": [1] * length} for length in (7, 8, 9, 12)])
    config = {"max_length": 16, "max_prompt_length": 8}
    assert warn(4, rows, config).startswith("The start of 2 of 4 prompts is cut off")
    assert warn(1, rows.select([0]), config) is None
    assert warn(4, rows.rename_column("prompt_input_ids", "prompt_ids"), {"max_length": 16}) is None
    assert warn(4, rows.rename_column("prompt_input_ids", "prompt_ids"), config) is None
    assert warn(4, rows.to_iterable_dataset(), config) is None


def test_train_preference_builds_dpo_with_an_adapter_disabled_reference(monkeypatch, tmp_path):
    host, dataset, recorded, finalized = _preference_trainer_harness(monkeypatch)
    host._train_preference(
        {"dataset": dataset},
        preference = {"method": "dpo", "beta": 0.2, "loss_type": "ipo"},
        output_dir = str(tmp_path),
        batch_size = 2,
        gradient_accumulation_steps = 2,
        max_seq_length = 1024,
        learning_rate = 5e-6,
        num_epochs = 1,
        loraplus_lr_ratio = 16,
        resume_from_checkpoint = None,
    )
    assert recorded["config_cls"] == "DPOConfig"
    config = recorded["config"]
    assert config["beta"] == 0.2 and config["loss_type"] == "ipo"
    assert config["max_length"] == 1024 and config["max_prompt_length"] == 512
    assert config["loraplus_lr_ratio"] == 16.0
    assert config["learning_rate"] == 5e-6
    assert json.loads(recorded["rendered"]) == [
        {"role": "assistant", "tool_calls": [_call("f", {"x": 1})]}
    ]
    trainer = recorded["trainer"]
    assert "ref_model" in trainer and trainer["ref_model"] is None
    assert trainer["train_dataset"] == dataset
    assert host.tokenizer.pad_token == "</s>"
    assert finalized == [(str(tmp_path), "DPO")]
    assert any(p.get("total_steps") == 3 for p in host.progress)
    assert not any(p.get("error") for p in host.progress)


def test_train_preference_hands_the_wandb_project_to_the_callback_without_a_token(
    monkeypatch, tmp_path
):
    host, dataset, recorded, _ = _preference_trainer_harness(monkeypatch)
    inits = []
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init = lambda **kw: inits.append(kw)))
    monkeypatch.setenv("WANDB_PROJECT", "from-env")
    host._train_preference(
        dataset,
        preference = {"method": "dpo"},
        output_dir = str(tmp_path),
        enable_wandb = True,
        wandb_project = "dpo-proj",
    )
    assert inits == []
    assert os.environ["WANDB_PROJECT"] == "dpo-proj"
    assert "config" in recorded


def test_train_preference_orpo_has_no_reference_and_finds_the_experimental_trainer(
    monkeypatch, tmp_path
):
    host, dataset, recorded, finalized = _preference_trainer_harness(
        monkeypatch,
        experimental_orpo = True,
        trl_fields = {"max_length", "max_completion_length", "beta", "remove_unused_columns"},
    )
    host._train_preference(
        dataset,
        preference = {"method": "orpo"},
        output_dir = str(tmp_path),
        max_seq_length = 512,
        max_steps = 4,
    )
    assert recorded["config_cls"] == "ExperimentalORPOConfig"
    assert "ref_model" not in recorded["trainer"]
    config = recorded["config"]
    assert "max_prompt_length" not in config and "beta" not in config
    assert config["max_steps"] == 4 and "num_train_epochs" not in config
    assert finalized == [(str(tmp_path), "ORPO")]


def test_train_preference_kto_weights(monkeypatch, tmp_path):
    host, dataset, recorded, finalized = _preference_trainer_harness(monkeypatch)
    host.tokenizer.chat_template = '{% if "thinking" in message %}'
    host._train_preference(
        dataset,
        preference = {"method": "kto", "desirable_weight": 1.33, "undesirable_weight": 1.0},
        output_dir = str(tmp_path),
    )
    assert host.tokenizer.chat_template == "{% if message.thinking is string %}"
    assert recorded["config_cls"] == "KTOConfig"
    assert recorded["config"]["desirable_weight"] == 1.33
    assert recorded["trainer"]["ref_model"] is None
    assert finalized == [(str(tmp_path), "KTO")]


@pytest.mark.parametrize("method", ["kto", "dpo", "orpo"])
def test_train_preference_hands_kto_the_tokenizer_inside_a_processor(monkeypatch, tmp_path, method):
    host, dataset, recorded, finalized = _preference_trainer_harness(monkeypatch)
    inner = host.tokenizer

    class Text(type(inner)):
        chat_template = None

        def __call__(self, text):
            return {"input_ids": text.split()}

    class Processor(type(inner)):
        chat_template = "{{ messages }} of the processor"
        tokenizer = Text()

        def __call__(
            self,
            images = None,
            text = None,
        ):
            return {"input_ids": text.split()}

    host.tokenizer = processor = Processor()
    host._train_preference(
        dataset, preference = {"method": method}, output_dir = str(tmp_path), batch_size = 2, max_steps = 1
    )
    assert finalized, host.progress[-1]
    used = recorded["trainer"]["processing_class"]
    # DPO and ORPO take the processor apart themselves; the saved files still come from the processor.
    assert used is (processor.tokenizer if method == "kto" else processor)
    assert used.chat_template == processor.chat_template and host.tokenizer is processor
    if method == "kto":
        assert host.trainer.processing_class is processor  # what each checkpoint saves


def test_train_preference_reports_a_missing_chat_template(monkeypatch, tmp_path):
    host, dataset, recorded, finalized = _preference_trainer_harness(monkeypatch)
    host.tokenizer.chat_template = None
    host._train_preference(dataset, preference = {"method": "dpo"}, output_dir = str(tmp_path))
    assert "chat template" in host.progress[-1]["error"]
    assert not finalized and "trainer" not in recorded
