# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pickle

import pytest
from datasets import Dataset, Features, Sequence, Value
from datasets import Image as ImageFeature
from PIL import Image

from core.training.eval_dataset import split_dataset_for_evaluation
from utils.datasets import format_and_template_dataset
from utils.datasets.format_conversion import normalize_chatml_roles

_IMAGE = Image.new("RGB", (8, 8), "red")
_CHAT = ["user", "assistant"]
_KEPT = [
    ["system", "user", "assistant"],
    ["user", "assistant", "tool", "assistant"],
    # Beside a real answer or question these are a tool's output or input.
    ["user", "assistant", "output", "assistant"],
    ["user", " Input", "assistant"],
]
_INPUT_OUTPUT = [
    (["input", "output"], _CHAT),
    ([" Input", "OUTPUT"], _CHAT),
    (["human", "output"], _CHAT),
    (["system", "user", "output"], ["system", *_CHAT]),
    (["Narrator", "input", "output"], ["Narrator", *_CHAT]),
    *((roles, roles) for roles in _KEPT),
]


_PATH = None


@pytest.fixture(scope = "module", autouse = True)
def picture_file(tmp_path_factory):
    global _PATH
    _PATH = str(tmp_path_factory.mktemp("images") / "a.png")
    _IMAGE.save(_PATH)


class _Tokenizer:
    chat_template = "chatml"
    eos_token = "</s>"

    def apply_chat_template(
        self,
        messages,
        tokenize = False,
        add_generation_prompt = False,
    ):
        return "".join(f"<{m['role']}>{m['content']}" for m in messages)


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("column", ["messages", "conversations"])
@pytest.mark.parametrize("roles, expected", _INPUT_OUTPUT)
def test_text_chats(roles, expected, column, streaming):
    turns = [{"role": role, "content": str(i)} for i, role in enumerate(roles)]
    dataset = Dataset.from_dict({column: [turns]})
    result = format_and_template_dataset(
        dataset.to_iterable_dataset() if streaming else dataset,
        model_name = "Qwen3ForCausalLM",
        tokenizer = _Tokenizer(),
        batch_size = 1,
        num_proc = None if streaming else 1,
    )
    assert result["success"], result["errors"]
    (row,) = result["dataset"]
    assert row["text"] == "".join(f"<{role}>{i}" for i, role in enumerate(expected))


def _vision_rows(roles, shape):
    if shape.startswith("placeholder"):
        name, text = ("from", "value") if shape == "placeholder from" else ("role", "content")
        turns = [{name: role, text: f"turn {i}"} for i, role in enumerate(roles)]
        turns[0][text] = "<image> turn 0"
        return Dataset.from_dict({"conversations": [turns], "image": [_IMAGE]})

    turns = [
        {"role": role, "content": [{"type": "text", "text": f"turn {i}"}]}
        for i, role in enumerate(roles)
    ]
    if shape.startswith("image in part"):
        turns[0]["content"].insert(0, {"type": "image", "image": _IMAGE})
        turns[-1]["content"] = turns[-1]["content"][0]["text"]
        return [{"messages": turns}]
    if shape.startswith("image path in part"):
        turns[0]["content"].insert(0, {"type": "image", "image": _PATH})
        for turn in turns:
            turn["content"] = [{"image": None, "text": None, **part} for part in turn["content"]]
        column = "conversations" if shape.endswith("conversations") else "messages"
        dataset = Dataset.from_dict({column: [turns], "id": [7]})
        return dataset.to_iterable_dataset() if shape.endswith("streaming") else dataset

    turns[0]["content"].insert(0, {"type": "image", "text": None})
    part = {"type": Value("string"), "text": Value("string")}
    dataset = Dataset.from_dict(
        {"messages": [turns], "images": [[_IMAGE]]},
        features = Features(
            {
                "messages": [{"role": Value("string"), "content": [part]}],
                "images": Sequence(ImageFeature()),
            }
        ),
    )
    return dataset.to_iterable_dataset() if shape == "images column, streaming" else dataset


@pytest.mark.parametrize(
    "shape",
    [
        "images column",
        "images column, streaming",
        "image in part",
        "image path in part",
        "image path in part, streaming",
        "image path in part, conversations",
        "placeholder from",
        "placeholder role",
    ],
)
@pytest.mark.parametrize(
    "roles, expected", [(["human", "gpt"], _CHAT), (["Human", "GPT "], _CHAT), *_INPUT_OUTPUT]
)
def test_vision_chats(roles, expected, shape):
    result = format_and_template_dataset(
        _vision_rows(roles, shape), model_name = "vlm", tokenizer = None, is_vlm = True
    )
    assert result["success"], result["errors"]
    (row,) = result["dataset"]
    turns = row.get("messages") or row["conversations"]
    if shape.startswith("placeholder"):
        # This conversion lowercases the names it does not know.
        expected = [role.lower() for role in expected]
    assert [turn["role"] for turn in turns] == expected
    contents = [turn["content"] for turn in turns]
    texts = [c if isinstance(c, str) else c[-1]["text"] for c in contents]
    assert texts == [f"turn {i}" for i in range(len(roles))]
    assert [part["type"] for part in contents[0]] == ["image", "text"]


def test_vision_rows_with_known_names_are_not_copied():
    dataset = _vision_rows(["system", "user", "assistant"], "image path in part")
    result = format_and_template_dataset(dataset, model_name = "vlm", tokenizer = None, is_vlm = True)
    assert result["dataset"] is dataset


@pytest.mark.parametrize("first", ["image", "text"])
def test_embedded_images_stay_on_disk(first):
    part = {"type": Value("string"), "image": ImageFeature(), "text": Value("string")}
    turns = [
        {"role": "human", "content": [{"type": first, "image": None, "text": "hi"}]},
        {"role": "gpt", "content": [{"type": "text", "image": None, "text": "ok"}]},
    ]
    if first == "image":
        turns[0]["content"][0]["image"] = _IMAGE
    dataset = Dataset.from_dict(
        {"conversations": [turns] * 40, "id": list(range(40))},
        features = Features(
            {
                "conversations": [{"role": Value("string"), "content": [part]}],
                "id": Value("int64"),
            }
        ),
    )
    result = format_and_template_dataset(dataset, model_name = "vlm", tokenizer = None, is_vlm = True)
    renamed = pickle.loads(pickle.dumps(result["dataset"]))
    assert isinstance(renamed, Dataset) and renamed.data.nbytes == dataset.data.nbytes
    train, evaluation = split_dataset_for_evaluation(renamed)
    rows = [*train, *evaluation, *renamed.__getitems__([0, 1])]
    assert all([turn["role"] for turn in row["conversations"]] == _CHAT for row in rows)
    assert sorted(row["id"] for row in rows[:40]) == list(range(40))
    assert (rows[0]["conversations"][0]["content"][0]["image"] is None) == (first == "text")


def test_columns_a_saved_dataset_hides_stay_hidden():
    dataset = _vision_rows(["human", "gpt"], "image path in part, conversations")
    dataset = dataset.add_column("messages", [[{"role": "human", "content": "draft"}]])
    result = format_and_template_dataset(
        dataset.with_format(columns = ["conversations"]),
        model_name = "vlm",
        tokenizer = None,
        is_vlm = True,
    )
    (row,) = result["dataset"]
    assert list(row) == ["conversations"]
    assert [turn["role"] for turn in row["conversations"]] == _CHAT


def test_each_conversation_is_read_on_its_own():
    chats = [["input", "output"], ["user", "assistant", "output"], ["Narrator", "input"], []]
    dataset = Dataset.from_dict(
        {
            "messages": [[{"role": r, "content": "x", "name": "n"} for r in c] for c in chats],
            "id": [1, 2, 3, 4],
        }
    )
    result = normalize_chatml_roles(dataset, "messages")
    assert [[m["role"] for m in chat] for chat in result["messages"]] == [
        ["user", "assistant"],
        ["user", "assistant", "output"],
        ["Narrator", "user"],
        [],
    ]
    assert result.features == dataset.features
    assert list(result["id"]) == [1, 2, 3, 4]
    assert all(m["name"] == "n" for chat in result["messages"] for m in chat)


@pytest.mark.parametrize("roles", _KEPT[:2])
def test_chats_without_input_or_output_skip_the_pass(roles):
    dataset = Dataset.from_dict({"messages": [[{"role": r, "content": "x"} for r in roles]]})
    assert normalize_chatml_roles(dataset, "messages") is dataset
