# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""DPO / ORPO / KTO in Studio: the request model, the paired dataset mapping, the route's refusals,
the worker / trainer wiring and the preference metrics in the progress stream."""

from __future__ import annotations

import ast
import asyncio
import dataclasses
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
from pydantic import ValidationError

_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from core.training.training import _optimizer_overrides, _tensorboard_overrides  # noqa: E402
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
    # A paired KTO map creates a new completion column. Its first batch can
    # contain only ordinary replies, even under a mixed input schema.
    plain = {"chosen": [user, final], "rejected": [user, dict(final, content = "No")]}
    rows = build(_dataset([plain] * 1000 + [paired]), "kto")[0]
    assert rows[-2]["completion"] == [good] and rows[-1]["completion"] == [bad]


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
    kto = _pref().build_preference_dataset(dataset, "kto")[0]
    assert kto[-2]["completion"] == [good]
    dpo = _pref().build_preference_dataset(dataset, "dpo")[0]
    assert dpo[-1]["chosen"] == [good]
    assert "Json" not in str(kto.features) and "Json" not in str(dpo.features)


def _reasoning_tokenizer(name):
    from ._chat_template_fixtures import byte_level_tokenizer

    source = (_BACKEND.parent.parent / "unsloth" / "chat_templates.py").read_text(encoding = "utf-8")
    template = next(
        ast.literal_eval(node.value)
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == name
    )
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

    # Swap the published `is string` check for the key check, which breaks on null `thinking`.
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


def test_reasoning_is_read_once_and_only_from_text():
    messages = _pref()._messages
    inline = {"role": "assistant", "content": "<think>\nAdd them\n</think>\n\n4"}
    assert messages([{**inline, "thinking": "Add them"}]) == [inline]
    assert messages([{**inline, "reasoning_content": "Add them"}]) == [inline]
    plain = {"role": "assistant", "content": "4"}
    for value in (None, "", 7, ["Add them"], {"text": "Add them"}):
        assert messages([{**plain, "thinking": value, "reasoning": value}]) == [plain]
    user = {"role": "user", "content": "2+2?"}
    assert messages([{**user, "thinking": "Add them"}]) == [user]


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
        ({"offload_layers": 2}, {}, "offloading"),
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

    class Host:
        model_name = "unsloth/test"
        model = object()
        should_stop = False

        def __init__(self):
            self.tokenizer = Tokenizer()
            self.progress = []

        def _update_progress(self, **kw):
            self.progress.append(kw)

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
        "total_preference_steps": pref.total_preference_steps,
        "is_bfloat16_supported": lambda: True,
        "_build_report_targets": lambda args: "none",
        "_hf_stdout_progress_disabled": lambda: True,
        "apply_save_strategy": lambda args, steps, limit: args.update(save_strategy = "no"),
        "_optimizer_overrides": _optimizer_overrides,
        "_tensorboard_overrides": _tensorboard_overrides,
        "checked_resume_checkpoint": lambda path: path,
        "_drop_hf_stdout_callbacks": lambda trainer: None,
        "_parallel_launch": SimpleNamespace(is_main_rank = lambda: True),
        "os": __import__("os"),
    }
    helper = [
        n
        for n in _tree(_TRAINER).body
        if isinstance(n, ast.FunctionDef) and n.name == "_preference_trainer_classes"
    ]
    methods = _trainer_methods("_train_preference")
    module = ast.Module(
        body = helper
        + [ast.ClassDef(name = "Base", bases = [], keywords = [], body = methods, decorator_list = [])],
        type_ignores = [],
    )
    exec(compile(ast.fix_missing_locations(module), str(_TRAINER), "exec"), namespace)
    host_cls = type("PrefHost", (Host, namespace["Base"]), {})
    dataset = list(range(10))
    return host_cls(), dataset, recorded, finalized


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
    trainer = recorded["trainer"]
    assert "ref_model" in trainer and trainer["ref_model"] is None
    assert trainer["train_dataset"] == dataset
    assert host.tokenizer.pad_token == "</s>"
    assert finalized == [(str(tmp_path), "DPO")]
    assert any(p.get("total_steps") == 3 for p in host.progress)
    assert not any(p.get("error") for p in host.progress)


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


def test_train_preference_reports_a_missing_chat_template(monkeypatch, tmp_path):
    host, dataset, recorded, finalized = _preference_trainer_harness(monkeypatch)
    host.tokenizer.chat_template = None
    host._train_preference(dataset, preference = {"method": "dpo"}, output_dir = str(tmp_path))
    assert "chat template" in host.progress[-1]["error"]
    assert not finalized and "trainer" not in recorded
