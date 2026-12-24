# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import io

import pytest
from datasets import Dataset, Features, Value
from datasets import Image as ImageFeature
from PIL import Image

from hub.utils.dataset_format import check_dataset_format
from utils.datasets import format_and_template_dataset, format_conversion, llm_assist

RED, BLUE = (255, 0, 0), (0, 0, 255)


@pytest.fixture(autouse = True)
def _no_helper_model(monkeypatch):
    monkeypatch.setattr(llm_assist, "llm_generate_vlm_instruction", lambda **kwargs: None)
    monkeypatch.setattr(llm_assist, "llm_generate_dataset_warning", lambda *a, **kwargs: None)


def _image(color = RED):
    return Image.new("RGB", (8, 8), color)


def _messages(
    question = "What is wrong?",
    answer = "Rust.",
    system = None,
):
    turns = [("user", question), ("assistant", answer)]
    if system:
        turns.insert(0, ("system", system))
    return [{"role": role, "content": text} for role, text in turns]


def _conversations(question = "What is wrong?", answer = "Rust."):
    return [{"from": "human", "value": question}, {"from": "gpt", "value": answer}]


def _run(
    rows,
    mapping = None,
    tokenizer = None,
):
    return format_and_template_dataset(
        rows,
        model_name = "vlm",
        tokenizer = tokenizer,
        is_vlm = True,
        custom_format_mapping = mapping,
    )


def _format(
    rows,
    mapping = None,
    tokenizer = None,
):
    result = _run(rows, mapping, tokenizer)
    assert result["success"], result["errors"]
    return [
        [
            (
                turn["role"],
                *(
                    part["image"].convert("RGB").getpixel((0, 0))
                    if part["type"] == "image"
                    else part["text"]
                    for part in turn["content"]
                ),
            )
            for turn in row["messages"]
        ]
        for row in result["dataset"]
    ]


CHAT = [("user", RED, "What is wrong?"), ("assistant", "Rust.")]


@pytest.mark.parametrize("mapped", [False, True], ids = ["detected", "mapped"])
@pytest.mark.parametrize("cell", [lambda: _image(), lambda: [_image()]], ids = ["single", "list"])
@pytest.mark.parametrize("image_column", ["image", "images", "photo"])
@pytest.mark.parametrize(
    "column, chat", [("messages", _messages), ("conversations", _conversations)]
)
def test_chat_beside_an_image_column_keeps_its_turns(column, chat, image_column, cell, mapped):
    rows = Dataset.from_list([{image_column: cell(), column: chat(), "label": "sick"}] * 2)
    mapping = {image_column: "image", column: "text"} if mapped else None

    assert check_dataset_format(rows, is_vlm = True)["requires_manual_mapping"] is False
    assert _format(rows, mapping) == [CHAT, CHAT]


@pytest.mark.parametrize("mapped", [False, True], ids = ["detected", "mapped"])
@pytest.mark.parametrize("extra", [{}, {"source": Value("string")}], ids = ["pairs", "source"])
def test_question_and_answer_pairs_are_turns(extra, mapped):
    pairs = [{"user": "Which?", "assistant": "B"}, {"user": "Why?", "assistant": "Heat."}]
    pair = {"user": Value("string"), "assistant": Value("string"), **extra}
    rows = Dataset.from_dict(
        {
            "images": [[_image(), _image(BLUE)]],
            "texts": [[{**p, **dict.fromkeys(extra, "AI2D")} for p in pairs]],
        },
        features = Features({"images": [ImageFeature()], "texts": [pair]}),
    )
    mapping = {"images": "image", "texts": "text"} if mapped else None

    assert check_dataset_format(rows, is_vlm = True)["requires_manual_mapping"] is False
    assert _format(rows, mapping) == [
        [
            ("user", RED, BLUE, "Which?"),
            ("assistant", "B"),
            ("user", "Why?"),
            ("assistant", "Heat."),
        ]
    ]


@pytest.mark.parametrize("marker_first", [True, False])
@pytest.mark.parametrize("as_list", [True, False], ids = ["list", "single"])
def test_only_rows_without_a_marker_get_their_image_first(as_list, marker_first):
    cells = [[_image()], [_image(BLUE)]] if as_list else [_image(), _image(BLUE)]
    marked = {"image": cells[0], "messages": _messages("Look: <image> What is wrong?")}
    plain = {"image": cells[1], "messages": _messages("Is it healthy?", "Yes.")}
    expected = [
        [("user", "Look:", RED, "What is wrong?"), ("assistant", "Rust.")],
        [("user", BLUE, "Is it healthy?"), ("assistant", "Yes.")],
    ]
    step = 1 if marker_first else -1

    assert _format(Dataset.from_list([marked, plain][::step])) == expected[::step]


@pytest.mark.parametrize("marker", ["<image>", ""], ids = ["marker", "no marker"])
@pytest.mark.parametrize(
    "column, chat", [("messages", _messages), ("conversations", _conversations)]
)
def test_turns_keep_their_text_beside_question_and_answer_pairs(column, chat, marker):
    pair = [{"user": "Which?", "assistant": "B"}]
    rows = Dataset.from_list(
        [
            {"image": _image(), column: chat(f"{marker}What is wrong?")},
            {"image": _image(), column: pair},
            {"image": _image(), column: chat(f"{marker}What is wrong?") + pair},
        ]
    )
    asked = [("user", "Which?"), ("assistant", "B")]

    assert _format(rows) == [CHAT, [("user", RED, "Which?"), asked[1]], CHAT + asked]


def test_tool_calls_and_their_schemas_are_kept():
    def _call(**arguments):
        return [{"type": "function", "function": {"name": "zoom", "arguments": arguments}}]

    def _row(**arguments):
        turns = [
            {"role": "user", "content": "Look."},
            {"role": "assistant", "content": None, "tool_calls": _call(**arguments)},
            {"role": "tool", "content": "Rust.", "tool_call_id": "c1", "name": "zoom"},
            {"role": "assistant", "content": "Rust.", "reasoning_content": "Brown."},
        ]
        return {"image": _image(), "messages": turns, "tools": [{"name": "zoom"}]}

    first, second = _run(Dataset.from_list([_row(x = 1), _row(y = 2)]))["dataset"]

    assert [{k: v for k, v in turn.items() if k != "content"} for turn in first["messages"]] == [
        {"role": "user"},
        {"role": "assistant", "tool_calls": _call(x = 1)},
        {"role": "tool", "tool_call_id": "c1", "name": "zoom"},
        {"role": "assistant", "reasoning_content": "Brown."},
    ]
    assert second["messages"][1]["tool_calls"] == _call(y = 2)
    assert first["tools"] == [{"type": "function", "function": {"name": "zoom"}}]


@pytest.mark.parametrize("as_list", [False, True], ids = ["single", "list"])
@pytest.mark.parametrize("image_column", ["image", "photo"])
def test_parquet_image_bytes_are_decoded(image_column, as_list, tmp_path):
    buffer = io.BytesIO()
    _image().save(buffer, "PNG")
    data = buffer.getvalue()
    path = str(tmp_path / "rows.parquet")
    row = {image_column: [data] if as_list else data, "messages": _messages()}
    Dataset.from_list([row]).to_parquet(path)
    rows = Dataset.from_parquet(path, cache_dir = str(tmp_path / "cache"))

    assert check_dataset_format(rows, is_vlm = True)["requires_manual_mapping"] is False
    assert _format(rows) == [CHAT]


def test_rows_without_a_picture_are_left_out():
    rows = [
        {"image": None, "messages": _messages("Hi", "Hello")},
        {"image": _image(), "messages": _messages()},
    ]

    assert _format(Dataset.from_list(rows)) == [CHAT]


def test_text_chat_with_an_empty_image_column_is_not_an_image_chat():
    rows = Dataset.from_list([{"images": [], "messages": _messages()}])

    assert check_dataset_format(rows, is_vlm = True)["detected_format"] == "unknown"


@pytest.mark.parametrize("image_column", ["image", "images"])
@pytest.mark.parametrize("slot", [[], [{"type": "image", "text": None}]], ids = ["text", "slot"])
def test_mapped_chat_with_content_parts_and_any_column_name(slot, image_column):
    turns = [
        {"role": "user", "content": [*slot, {"type": "text", "text": "What is wrong?"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "Rust."}]},
    ]
    rows = Dataset.from_list([{image_column: [_image()], "dialog": turns}])

    assert _format(rows, {image_column: "image", "dialog": "text"}) == [CHAT]


@pytest.mark.parametrize("mapping", [None, {"image": "image", "messages": "text"}])
def test_missing_picture_stops_the_run_and_is_named(mapping):
    result = _run(Dataset.from_list([{"image": "leaf.png", "messages": _messages()}]), mapping)

    assert result["success"] is False
    assert "leaf.png" in result["errors"][0]


def test_list_of_records_is_never_an_answer():
    rows = Dataset.from_list([{"image": _image(), "qa": [{"q": "Which?", "a": "B"}]}])
    result = _run(rows, {"image": "image", "qa": "text"})

    assert result["success"] is False
    assert "'qa' holds lists of records" in result["errors"][0]


def test_flat_rows_take_several_images():
    rows = Dataset.from_list(
        [
            {"images": [_image(), _image(BLUE)], "problem": "Compare them.", "answer": "Bluer."},
            {"images": [_image(), _image(BLUE)], "problem": "<image>to<image>?", "answer": "Yes."},
            {"images": [], "problem": "Compare them.", "answer": "No."},
        ]
    )

    assert _format(rows, {"images": "image", "answer": "text"}) == [
        [("user", "Compare them.", RED, BLUE), ("assistant", "Bluer.")],
        [("user", RED, "to", BLUE, "?"), ("assistant", "Yes.")],
    ]


def test_flat_rows_fetch_each_listed_url_once(monkeypatch):
    fetched = []
    monkeypatch.setattr(
        format_conversion, "_fetch_row_image", lambda url: fetched.append(url) or _image()
    )
    lists = [
        [f"https://example.com/{i}/{k}" for k in range(2)] if i % 2 else [] for i in range(440)
    ]
    rows = Dataset.from_dict({"images": lists, "question": ["Q"] * 440, "answer": ["A"] * 440})

    turns = _format(rows, {"images": "image", "answer": "text"})

    assert turns == [[("user", "Q", RED, RED), ("assistant", "A")]] * 220
    assert sorted(fetched) == sorted(url for urls in lists for url in urls)


def test_flat_rows_resolve_lists_of_repo_files(monkeypatch, tmp_path):
    names = {"img/red.png": RED, "img/blue.png": BLUE}
    for name, color in names.items():
        _image(color).save(tmp_path / name.rpartition("/")[2])
    monkeypatch.setattr("huggingface_hub.HfApi.list_repo_files", lambda *a, **k: list(names))
    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download",
        lambda repo, name, **k: str(tmp_path / name.rpartition("/")[2]),
    )
    rows = Dataset.from_list([{"images": ["red.png", "img/blue.png"], "text": "A"}])

    (row,) = format_conversion.convert_to_vlm_format(
        rows, instruction = "Q", image_column = "images", dataset_name = "org/ds"
    )

    parts = row["messages"][0]["content"]
    assert [part["image"].getpixel((0, 0)) for part in parts[1:]] == [RED, BLUE]


def _llava(system = None):
    turns = [
        {
            "role": "user",
            "content": [{"type": "image", "text": None}, {"type": "text", "text": "Q"}],
        },
        {"role": "assistant", "content": [{"type": "text", "text": "A"}]},
    ]
    if system:
        turns.insert(0, {"role": "system", "content": [{"type": "text", "text": system}]})
    return {"images": [_image()], "messages": turns}


def _parts(system = None):
    row = _llava(system)
    row["messages"][-2]["content"][0]["image"] = row.pop("images")[0]
    return row


SYSTEM_ROWS = {
    "marker": lambda: {"image": _image(), "messages": _messages("<image>Q", "A")},
    "no marker": lambda: {"image": _image(), "messages": _messages("Q", "A")},
    "flat": lambda: {"image": _image(), "question": "Q", "answer": "A"},
    "llava": _llava,
    "image in part": _parts,
}


@pytest.mark.parametrize("name", ["system", "system_prompt", "system_instruction"])
@pytest.mark.parametrize("shape", SYSTEM_ROWS)
def test_system_column_is_the_system_turn(shape, name):
    row = SYSTEM_ROWS[shape]()
    rows = [{name: text, **row} for text in ("Reply in one line.", " ", None)]
    dataset = rows if shape == "image in part" else Dataset.from_list(rows)

    first, *blank = _format(dataset)

    assert first[0] == ("system", "Reply in one line.")
    assert sorted(first[1][1:], key = str) == [RED, "Q"]
    assert blank == [first[1:]] * 2


@pytest.mark.parametrize(
    "row",
    [
        lambda: {"image": _image(), "messages": _messages(system = "inline")},
        lambda: _llava("inline"),
        lambda: _parts("inline"),
    ],
    ids = ["no marker", "llava", "image in part"],
)
def test_system_column_does_not_override_the_chats_own(row):
    (turns,) = _format([{"system": "column", **row()}])

    assert [turn for turn in turns if turn[0] == "system"] == [("system", "inline")]


def test_system_column_of_a_video_dataset(tmp_path):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\0" * 32)
    rows = Dataset.from_list([{"video": str(clip), "caption": "A dog.", "system": "Be brief."}])

    (row,) = _run(rows)["dataset"]

    assert row["messages"][0] == {
        "role": "system",
        "content": [{"type": "text", "text": "Be brief."}],
    }


class _Llama32Vision:
    chat_template = "template"

    def apply_chat_template(self, messages, **_kwargs):
        if messages[0]["role"] == "system":
            raise ValueError("Prompting with images is incompatible with system messages.")
        return "".join(part.get("text", "") for turn in messages for part in turn["content"])


def test_system_column_is_left_out_when_the_template_refuses_it_beside_an_image():
    row = {"system": "Be brief.", "image": _image(), "messages": _messages()}

    assert _format([row], tokenizer = _Llama32Vision()) == [CHAT]
