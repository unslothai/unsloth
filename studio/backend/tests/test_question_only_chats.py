# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A chat column without an answer is the question of a row, not a chat to train on."""

import sys
from pathlib import Path

import pytest
from datasets import Dataset

_BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))

from hub.utils.dataset_format import check_dataset_format  # noqa: E402
from utils.datasets import detect_dataset_format, format_dataset  # noqa: E402

_ASK = [{"role": "user", "content": "2 + 2?"}]
_ASK_SHAREGPT = [{"from": "system", "value": "Be short."}, {"from": "human", "value": "2 + 2?"}]
_CHAT = [*_ASK, {"role": "assistant", "content": "4"}]


def _turns(rows, mapping = None):
    result = format_dataset(
        Dataset.from_list(rows), format_type = "auto", custom_format_mapping = mapping
    )
    dataset = result["dataset"]
    column = "conversations" if "conversations" in dataset.column_names else result["chat_column"]
    return [[(turn["role"], turn["content"]) for turn in chat] for chat in dataset[column]]


@pytest.mark.parametrize(
    "row, mapping",
    [
        # The columns of open-r1/DAPO-Math-17k-Processed.
        (
            {
                "prompt": "2 + 2?",
                "solution": "4",
                "data_source": "math",
                "source_prompt": _ASK,
                "ability": "MATH",
                "reward_model": {"ground_truth": "4", "style": "rule"},
                "extra_info": {"index": "1"},
            },
            {"prompt": "user", "solution": "assistant"},
        ),
        (
            {"question": "2 + 2?", "answer": "4", "messages": _ASK},
            {"question": "user", "answer": "assistant"},
        ),
        ({"messages": _ASK, "answer": "4"}, {"messages": "user", "answer": "assistant"}),
    ],
    ids = ["dapo", "text_pair", "question_is_the_chat"],
)
def test_the_columns_with_an_answer_are_trained(row, mapping):
    rows = [row, row]
    checked = check_dataset_format(Dataset.from_list(rows))

    assert checked["requires_manual_mapping"] is False
    assert checked["suggested_mapping"] == mapping
    assert _turns(rows) == [[("user", "2 + 2?"), ("assistant", "4")]] * 2


def test_the_turns_of_a_question_chat_stay_apart():
    rows = [{"conversations": _ASK_SHAREGPT, "answer": "4"}]
    assert _turns(rows) == [[("system", "Be short."), ("user", "2 + 2?"), ("assistant", "4")]]


@pytest.mark.parametrize(
    "rows, column",
    [
        ([{"prompt": "2 + 2?", "solution": "4", "source_prompt": _CHAT}], "source_prompt"),
        ([{"messages": _ASK, "answer": "4"}, {"messages": _CHAT, "answer": "4"}], "messages"),
        ([{"source_prompt": _ASK, "dialog": _CHAT}], "dialog"),
        ([{"messages": _ASK, "dialog": _CHAT}], "dialog"),
        # No answer anywhere: still a chat, and the run says that nothing is left to train on.
        ([{"messages": _ASK, "id": "1"}], "messages"),
    ],
    ids = ["answered", "one_row_answers", "other_chat", "other_chat_over_messages", "no_answer"],
)
def test_a_chat_with_an_answer_stays_the_chat(rows, column):
    detected = detect_dataset_format(Dataset.from_list(rows))
    assert (detected["format"], detected["chat_column"]) == ("chatml", column)
    assert "columns_first" not in detected


@pytest.mark.parametrize("question", ["prompt", "question", "messages"])
@pytest.mark.parametrize("context", [None, "Be short."])
@pytest.mark.parametrize("answer", ["4", _CHAT[1:]], ids = ["text", "chat"])
def test_a_question_chat_is_joined_with_its_answer_and_context(question, context, answer):
    row = {question: _ASK, "response": answer, **({"context": context} if context else {})}
    system = [("system", context)] if context else []
    assert _turns([row]) == [[*system, ("user", "2 + 2?"), ("assistant", "4")]]


@pytest.mark.parametrize("history", [{}, {"history": _ASK}], ids = ["alone", "history"])
def test_system_messages_stay_the_system_turn(history):
    row = {
        "system": [{"role": "system", "content": "Be short."}],
        **history,
        "question": "2 + 2?",
        "answer": "4",
    }
    assert _turns([row]) == [[("system", "Be short."), ("user", "2 + 2?"), ("assistant", "4")]]


def test_a_prompt_completion_chat_keeps_its_context():
    row = {"prompt": _ASK, "completion": _CHAT[1:]}
    rows = [{**row, "context": "Be short."}, {**row, "context": ""}]
    turns = [("user", "2 + 2?"), ("assistant", "4")]
    assert _turns(rows) == [[("system", "Be short."), *turns], turns]
    prompts = format_dataset(Dataset.from_list(rows), format_type = "auto")["dataset"]["prompt"]
    assert [[turn["role"] for turn in prompt] for prompt in prompts] == [
        ["system", "user"],
        ["user"],
    ]


def test_a_question_chat_beside_replies_to_compare_reads_as_before():
    row = {"messages": _ASK, "chosen": _CHAT[1:], "rejected": _CHAT[1:]}
    assert detect_dataset_format(Dataset.from_list([row]))["chat_column"] == "messages"


def test_an_empty_first_chat_does_not_hide_the_question():
    row = {"messages": _ASK, "answer": "4", "note": "easy"}
    assert _turns([{**row, "messages": None}, row])[1] == [("user", "2 + 2?"), ("assistant", "4")]


@pytest.mark.parametrize("context", ["", "  ", None])
@pytest.mark.parametrize(
    "mapping",
    [
        None,
        {"question": "user", "context": "system", "answer": "assistant"},
        {"question": "user", "context": "system", "answer": "assistant", "__system_prompt": ""},
    ],
)
def test_an_empty_context_opens_no_system_turn(context, mapping):
    rows = [{"question": "2 + 2?", "context": context, "answer": "4"}] + [
        {"question": "3 + 3?", "context": "Be short.", "answer": "6"}
    ]
    assert _turns(rows, mapping) == [
        [("user", "2 + 2?"), ("assistant", "4")],
        [("system", "Be short."), ("user", "3 + 3?"), ("assistant", "6")],
    ]
