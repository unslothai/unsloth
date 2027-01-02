# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest
from datasets import Dataset, IterableDataset

from hub.utils.dataset_format import check_dataset_format
from utils.datasets import format_dataset

_SYSTEM = {"role": "system", "content": "Answer in one word."}


def _user(text):
    return {"role": "user", "content": text}


def _assistant(text):
    return {"role": "assistant", "content": text}


_CASES = [
    pytest.param(
        {"prompt": [_user("What color is the sky?")], "completion": [_assistant("Blue")]},
        [_user("What color is the sky?"), _assistant("Blue")],
        id = "trl",
    ),
    pytest.param(
        {"prompt": [_SYSTEM, _user("Sky?")], "completion": [_assistant("Blue")]},
        [_SYSTEM, _user("Sky?"), _assistant("Blue")],
        id = "system-in-prompt",
    ),
    pytest.param(
        {
            "prompt": [_user("Hi"), _assistant("Hello"), _user("Sky?")],
            "completion": [_assistant("Blue")],
        },
        [_user("Hi"), _assistant("Hello"), _user("Sky?"), _assistant("Blue")],
        id = "multi-turn-prompt",
    ),
    pytest.param(
        {
            "prompt": [_user("Sky?")],
            "completion": [_assistant("Blue"), _user("Grass?"), _assistant("Green")],
        },
        [_user("Sky?"), _assistant("Blue"), _user("Grass?"), _assistant("Green")],
        id = "multi-message-completion",
    ),
    pytest.param(
        {"prompt": "Sky?", "completion": [_assistant("Blue")]},
        [_user("Sky?"), _assistant("Blue")],
        id = "text-prompt",
    ),
    pytest.param(
        {"prompt": [_SYSTEM, _user("Sky?")], "completion": "Blue"},
        [_SYSTEM, _user("Sky?"), _assistant("Blue")],
        id = "text-completion",
    ),
]

_MAPPING = {"prompt": "user", "completion": "assistant"}


@pytest.mark.parametrize("mapping", [None, _MAPPING], ids = ["auto_mapping", "user_mapping"])
@pytest.mark.parametrize("row, conversation", _CASES)
def test_prompt_completion_messages_train_as_one_conversation(row, conversation, mapping):
    result = format_dataset(Dataset.from_list([row]), custom_format_mapping = mapping)

    assert result["chat_column"] == "conversations"
    assert result["dataset"][0]["conversations"] == conversation


@pytest.mark.parametrize("row, conversation", _CASES)
def test_check_suggests_prompt_and_completion_together(row, conversation):
    result = check_dataset_format(Dataset.from_list([row]))

    assert result["detected_format"] == "custom_heuristic"
    assert result["suggested_mapping"] == _MAPPING


@pytest.mark.parametrize("prompt", [[_user("Sky?")], "Sky?"], ids = ["messages", "text"])
def test_prompt_completion_pair_wins_over_another_chat_column(prompt):
    row = {
        "prompt": prompt,
        "completion": [_assistant("Blue")],
        "history": [_user("Hi"), _assistant("Hello")],
    }
    dataset = Dataset.from_list([row])

    assert check_dataset_format(dataset)["suggested_mapping"] == _MAPPING
    result = format_dataset(dataset)
    assert result["dataset"][0]["conversations"] == [_user("Sky?"), _assistant("Blue")]


@pytest.mark.parametrize("chat_column", ["messages", "conversations", "texts"])
def test_prompt_completion_pair_wins_over_an_exact_chat_column(chat_column):
    row = {
        "prompt": [_user("Sky?")],
        "completion": [_assistant("Blue")],
        chat_column: [_user("Unrelated?"), _assistant("Unrelated")],
    }
    dataset = Dataset.from_list([row])

    assert check_dataset_format(dataset)["suggested_mapping"] == _MAPPING
    result = format_dataset(dataset)
    assert result["dataset"][0]["conversations"] == [_user("Sky?"), _assistant("Blue")]


def test_plain_prompt_completion_keeps_existing_column_priority():
    question = "This longer question column keeps its prior user-role priority over prompt text."
    dataset = Dataset.from_list([{"prompt": "p", "completion": "c", "question": question}])

    assert check_dataset_format(dataset)["suggested_mapping"] == {
        "completion": "assistant",
        "question": "user",
    }
    result = format_dataset(dataset)
    assert result["dataset"][0]["conversations"] == [_user(question), _assistant("c")]


@pytest.mark.parametrize("mapping", [None, {"question": "user", "answer": "assistant"}])
def test_empty_generic_list_remains_training_text(mapping):
    rows = [
        {"question": "Return an empty JSON array", "answer": []},
        {"question": "Return one labelled item", "answer": [{"label": "x"}]},
    ]

    result = format_dataset(Dataset.from_list(rows), custom_format_mapping = mapping)

    assert result["dataset"][0]["conversations"] == [
        _user("Return an empty JSON array"),
        _assistant("[]"),
    ]


_CALL = {"id": "c1", "type": "function", "function": {"name": "weather", "arguments": "{}"}}


@pytest.mark.parametrize("mapping", [None, _MAPPING], ids = ["auto_mapping", "user_mapping"])
def test_tool_calls_and_empty_message_lists(mapping):
    rows = [
        {
            "prompt": [_user("Weather?")],
            "completion": [
                {"role": "assistant", "content": None, "tool_calls": [_CALL]},
                {"role": "tool", "content": "Sunny", "tool_call_id": "c1"},
                _assistant("Sunny"),
            ],
        },
        {"prompt": [_user("Sky?")], "completion": []},
    ]
    result = format_dataset(Dataset.from_list(rows), custom_format_mapping = mapping)

    conversations = [
        [{key: value for key, value in turn.items() if value is not None} for turn in row]
        for row in result["dataset"]["conversations"]
    ]
    assert conversations == [
        [
            _user("Weather?"),
            {"role": "assistant", "tool_calls": [_CALL]},
            {"role": "tool", "content": "Sunny", "tool_call_id": "c1"},
            _assistant("Sunny"),
        ],
        [_user("Sky?")],
    ]


@pytest.mark.parametrize("mapping", [None, _MAPPING], ids = ["auto_mapping", "user_mapping"])
def test_tool_call_message_may_omit_content(mapping):
    row = {
        "prompt": [_user("Weather?")],
        "completion": [{"role": "assistant", "tool_calls": [_CALL]}],
    }

    result = format_dataset(Dataset.from_list([row]), custom_format_mapping = mapping)
    conversation = [
        {key: value for key, value in turn.items() if value is not None}
        for turn in result["dataset"][0]["conversations"]
    ]

    assert conversation == [_user("Weather?"), {"role": "assistant", "tool_calls": [_CALL]}]


@pytest.mark.parametrize("mapping", [None, _MAPPING], ids = ["auto_mapping", "user_mapping"])
def test_sharegpt_message_lists_train_as_one_conversation(mapping):
    row = {
        "prompt": [{"from": "system", "value": "Be brief."}, {"from": "human", "value": "Sky?"}],
        "completion": [{"from": "gpt", "value": "Blue"}],
    }
    result = format_dataset(Dataset.from_list([row]), custom_format_mapping = mapping)

    assert result["dataset"][0]["conversations"] == [
        {"role": "system", "content": "Be brief."},
        _user("Sky?"),
        _assistant("Blue"),
    ]


def _parts(text):
    return [{"type": "text", "text": text}]


@pytest.mark.parametrize("mapping", [None, _MAPPING], ids = ["auto_mapping", "user_mapping"])
@pytest.mark.parametrize("row, conversation", _CASES)
def test_text_part_messages_train_as_their_text(row, conversation, mapping):
    parts_row = {
        column: [{**message, "content": _parts(message["content"])} for message in value]
        if isinstance(value, list)
        else value
        for column, value in row.items()
    }

    result = format_dataset(Dataset.from_list([parts_row]), custom_format_mapping = mapping)

    assert result["dataset"][0]["conversations"] == conversation


def test_auto_pair_supplies_two_message_lists_to_trl():
    for row in (
        {"prompt": [_user("Sky?")], "completion": "Blue"},
        {"prompt": "Sky?", "completion": [_assistant("Blue")]},
        {
            "prompt": [{"from": "human", "value": "Sky?"}],
            "completion": [{"from": "gpt", "value": "Blue"}],
        },
    ):
        result = format_dataset(Dataset.from_list([row]))["dataset"][0]
        assert result["prompt"] == [_user("Sky?")]
        assert result["completion"] == [_assistant("Blue")]
        assert result["prompt"] + result["completion"] == result["conversations"]

    history = [_user("Hi"), _assistant(""), _user("Sky?")]
    chat = {"prompt": history, "completion": [_assistant("Blue")]}
    result = format_dataset(Dataset.from_list([chat]))["dataset"][0]
    assert result["prompt"] == history
    assert result["completion"] == chat["completion"]

    flat = {"prompt": "Sky?", "completion": "Blue"}
    result = format_dataset(Dataset.from_list([flat]))["dataset"][0]
    assert all(result[key] == value for key, value in flat.items())


@pytest.mark.parametrize("completion", ["Blue", [_assistant("Blue")]], ids = ["text", "messages"])
def test_auto_pair_prompt_starts_with_the_system_column(completion):
    row = {"system": _SYSTEM["content"], "prompt": [_user("Sky?")], "completion": completion}
    result = format_dataset(Dataset.from_list([row]))["dataset"][0]

    assert result["prompt"] == [_SYSTEM, _user("Sky?")]
    assert result["completion"] == [_assistant("Blue")]


def _untyped_stream(*rows):
    """No schema, like a JSONL dataset streamed by the pinned `datasets`; `to_iterable_dataset()` has one."""
    stream = IterableDataset.from_generator(lambda: iter(rows))
    assert stream.features is None
    return stream


@pytest.mark.parametrize(
    "source, options",
    [
        ("memory", {}),
        ("memory", {"format_type": "chatml"}),
        ("typed_stream", {}),
        ("untyped_stream", {}),
        ("untyped_stream", {"custom_format_mapping": _MAPPING}),
        ("untyped_stream", {"custom_format_mapping": _MAPPING, "format_type": "alpaca"}),
    ],
)
@pytest.mark.parametrize(
    "roles, expected",
    [
        (["system", "human", "gpt", "human", "gpt"], ["system", *["user", "assistant"] * 2]),
        (["System", "User", " GPT "], ["system", "user", "assistant"]),
        (["Narrator", "user", "tool", "assistant"], ["Narrator", "user", "tool", "assistant"]),
        (["system", "input", "output"], ["system", "user", "assistant"]),
        # A tool's: the answer is in the other column.
        (["user", "output", "assistant"], ["user", "output", "assistant"]),
        (["human", "output", "gpt"], ["user", "output", "assistant"]),
        (["user", "assistant", "output"], ["user", "assistant", "output"]),
    ],
)
def test_pair_columns_use_the_role_names_of_the_conversation(roles, expected, source, options):
    turns = [{"role": role, "content": str(i), "name": "n"} for i, role in enumerate(roles)]
    named = [{**turn, "role": role} for turn, role in zip(turns, expected)]
    row = {"prompt": turns[:-1], "completion": turns[-1:]}
    dataset = _untyped_stream(row) if source == "untyped_stream" else Dataset.from_list([row])
    if source == "typed_stream":
        dataset = dataset.to_iterable_dataset()
    (result,) = format_dataset(dataset, **options)["dataset"]

    assert result["prompt"] == named[:-1]
    assert result["completion"] == named[-1:]
    assert result.get("conversations", named) == named


@pytest.mark.parametrize("mapping", [None, _MAPPING], ids = ["auto_mapping", "user_mapping"])
def test_untyped_stream_keeps_the_system_column_out_of_the_prompt(mapping):
    row = {"system": "Be kind.", "prompt": [_user("Sky?")], "completion": [_assistant("Blue")]}
    (result,) = format_dataset(_untyped_stream(row), custom_format_mapping = mapping)["dataset"]

    assert {column: result[column] for column in row} == row


@pytest.mark.parametrize("mapping", [None, _MAPPING], ids = ["auto_mapping", "user_mapping"])
def test_untyped_stream_keeps_rows_of_a_file_without_the_pair(mapping):
    pair = {
        "prompt": [{"role": "human", "content": "Sky?"}],
        "completion": [{"role": "gpt", "content": "Blue"}],
    }
    chat = {"messages": [_user("Sea?"), _assistant("Green")]}
    first, second = format_dataset(
        _untyped_stream(pair, chat), custom_format_mapping = mapping, batch_size = 1
    )["dataset"]

    assert (first["prompt"], first["completion"]) == ([_user("Sky?")], [_assistant("Blue")])
    assert second["messages"] == chat["messages"]
    assert not {"prompt", "completion"} & second.keys()


@pytest.mark.parametrize("streaming", [False, True])
def test_system_prompt_preserves_multi_turn_prompt_and_completion(streaming):
    prompt = [_user("Capital of France?"), _assistant("Paris"), _user("And Italy?")]
    data = Dataset.from_list([{"prompt": prompt, "completion": [_assistant("Rome")]}])
    if streaming:
        data = data.to_iterable_dataset()
    mapping = {**_MAPPING, "__system_prompt": _SYSTEM["content"]}
    result = format_dataset(data, custom_format_mapping = mapping)
    assert next(iter(result["dataset"]))["conversations"] == [_SYSTEM, *prompt, _assistant("Rome")]


def test_label_mapping_preserves_messages_next_to_a_scalar_label():
    data = Dataset.from_list([{"prompt": [{"from": "human", "value": "Great!"}], "label": 1}])
    mapping = {"prompt": "user", "label": "assistant", "__label_mapping": {"label": {"1": "pos"}}}
    result = format_dataset(data, custom_format_mapping = mapping)
    assert result["dataset"][0]["conversations"] == [_user("Great!"), _assistant("pos")]


def test_system_prompt_keeps_existing_system_and_tool_calls():
    call = {"role": "assistant", "content": None, "tool_calls": [_CALL]}
    data = Dataset.from_list([{"prompt": [_SYSTEM, _user("Weather?")], "completion": [call]}])
    result = format_dataset(
        data, custom_format_mapping = {**_MAPPING, "__system_prompt": "Be helpful."}
    )
    system, question, assistant = result["dataset"][0]["conversations"]
    assert system["content"] == "Be helpful.\n\nAnswer in one word."
    assert system["role"] == "system"
    assert question["content"] == "Weather?"
    assert assistant["role"] == "assistant"
    assert assistant["content"] is None
    assert assistant["tool_calls"] == [_CALL]


def test_metadata_mapping_keeps_wrapped_history_between_scalar_columns():
    data = Dataset.from_list(
        [
            {
                "topic": "Math",
                "task": "Practice",
                "history": {"turns": [_user("1+1?"), _assistant("2")]},
                "question": "2+2?",
                "answer": "4",
            }
        ]
    )
    mapping = {
        "topic": "user",
        "task": "user",
        "history": "user",
        "question": "user",
        "answer": "assistant",
        "__system_prompt": _SYSTEM["content"],
    }
    result = format_dataset(data, custom_format_mapping = mapping)
    assert result["dataset"][0]["conversations"] == [
        _SYSTEM,
        _user("Math\nPractice"),
        _user("1+1?"),
        _assistant("2"),
        _user("2+2?"),
        _assistant("4"),
    ]
