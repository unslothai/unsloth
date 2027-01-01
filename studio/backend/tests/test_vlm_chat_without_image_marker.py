# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import ast
import io
from pathlib import Path
from types import SimpleNamespace

import pytest
from datasets import Dataset, Features, Value, load_dataset
from datasets import Image as ImageFeature
from PIL import Image

from hub.utils.dataset_format import check_dataset_format
from utils.datasets import format_and_template_dataset, format_conversion, llm_assist
from utils.datasets.format_detection import detect_vlm_dataset_structure

from ._chat_template_fixtures import byte_level_tokenizer, family_tokenizer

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


def _tool_row(
    *calls,
    tools = None,
    marker = "<image>",
):
    turns = [
        {"role": "user", "content": f"{marker}Look."},
        *([{"role": "assistant", "content": "", "tool_calls": list(calls)}] if calls else []),
        *({"role": "tool", "content": "Rust.", "tool_call_id": call["id"]} for call in calls),
        {"role": "assistant", "content": "Rust."},
    ]
    return {"image": _image(), "messages": turns, **({"tools": tools} if tools else {})}


def _zoom(call_id, arguments = '{"x": 1}'):
    function = {"name": "zoom", "arguments": arguments}
    return {"id": call_id, "type": "function", "function": function}


def _llama_3_2_vision():
    template = Path(__file__).parent / "fixtures" / "llama_3_2_vision_chat_template.jinja"
    return byte_level_tokenizer(
        template.read_text(encoding = "utf-8"), ["<|image|>"], "<bos>", "<eos>"
    )


@pytest.mark.parametrize("marker", ["<image>", ""], ids = ["marker", "no marker"])
@pytest.mark.parametrize("calls", [0, 1, 2])
def test_llama_3_2_vision_keeps_its_picture_beside_tools_and_calls(calls, marker):
    tokenizer = _llama_3_2_vision()
    schemas = [{"type": "function", "function": {"name": "zoom", "parameters": {}}}]
    row = _tool_row(*(_zoom(f"call0000{i}") for i in range(calls)), tools = schemas, marker = marker)

    (converted,) = _run([row], tokenizer = tokenizer)["dataset"]

    assert set(converted) == {"messages"}
    text = tokenizer.apply_chat_template(converted["messages"], tokenize = False)
    assert text.count("<|image|>") == 1 and "'type'" not in text
    assert text.count('"name": "zoom"') == calls
    assert text.count('"Rust."') == calls and '"type": "text"' not in text


def test_llama_3_2_vision_reads_a_tool_turn_without_a_call_as_text():
    tokenizer = _llama_3_2_vision()
    row = {"image": _image(), "messages": [*_messages(), {"role": "tool", "content": "Rust."}]}

    (converted,) = _run([row], tokenizer = tokenizer)["dataset"]

    text = tokenizer.apply_chat_template(converted["messages"], tokenize = False)
    assert '"Rust."' in text and '"type": "text"' not in text


@pytest.mark.parametrize("first", ["<image>What is wrong?", "What is wrong?"])
@pytest.mark.parametrize("as_list", [True, False], ids = ["list", "single"])
def test_rows_that_place_the_picture_with_the_models_own_token(as_list, first):
    cell = (lambda color = RED: [_image(color)]) if as_list else _image
    token = "<|vision_start|><|image_pad|><|vision_end|>"
    rows = [
        {"image": cell(), "messages": _messages(first)},
        {"image": cell(BLUE), "messages": _messages(f"{token}Why?")},
        {"image": cell(), "messages": _messages(f"{token}{token}Which?")},
    ]
    tokenizer = SimpleNamespace(chat_template = "x", image_token = "<|image_pad|>")

    plain, own = _run(rows, tokenizer = tokenizer)["dataset"]

    assert "images" not in plain and plain["messages"][0]["content"][0]["type"] == "image"
    assert own["messages"][0]["content"] == [{"type": "text", "text": f"{token}Why?"}]
    assert [image.getpixel((0, 0)) for image in own["images"]] == [BLUE]


@pytest.mark.parametrize("mapped", [False, True], ids = ["detected", "mapped"])
@pytest.mark.parametrize("cell", [lambda: _image(), lambda: [_image()]], ids = ["single", "list"])
@pytest.mark.parametrize(
    "image_column, column", [("image", "messages"), ("images", "texts"), ("images", "dialog")]
)
def test_the_models_own_token_gets_its_picture_from_any_column(image_column, column, cell, mapped):
    if column == "dialog" and not mapped:
        pytest.skip("only a mapping names this column")
    text = "<|vision_start|><|image_pad|><|vision_end|>Why?"
    rows = Dataset.from_list([{image_column: cell(), column: _messages(text)}] * 2)
    tokenizer = SimpleNamespace(chat_template = "x", image_token = "<|image_pad|>")

    result = _run(rows, {image_column: "image", column: "text"} if mapped else None, tokenizer)

    assert result["success"], result["errors"]
    for row in result["dataset"]:
        assert row["messages"][0]["content"] == [{"type": "text", "text": text}]
        assert [image.getpixel((0, 0)) for image in row["images"]] == [RED]


def test_mlx_training_gets_the_tool_calls():
    import core.training.worker as worker

    from .test_mlx_dataset_format_failure import _format_block

    schemas = [{"type": "function", "function": {"name": "zoom", "parameters": {}}}]
    row = _tool_row(_zoom("call00001"), tools = schemas, marker = "")
    body = ast.Module(body = _format_block("is_vlm").body, type_ignores = [])
    scope = dict(
        vars(worker), config = {}, hf_dataset = None, model_name = "vlm", model = None, tokenizer = None
    )
    scope.update(custom_format_mapping = None, mlx_max_train_rows_seed = 1, vision_image_size = None)
    scope.update(dataset = [row], eval_dataset = [row], _fmt_progress = None, _send = lambda *a, **k: None)
    scope.update(format_and_template_dataset = format_and_template_dataset)
    exec(compile(body, "<mlx>", "exec"), scope)

    for rows in (scope["dataset"], scope["eval_dataset"]):
        assert rows[0]["tools"] == schemas
        assert rows[0]["messages"][1]["tool_calls"] == [_zoom("call00001")]
        assert rows[0]["messages"][2]["tool_call_id"] == "call00001"
        assert rows[0]["images"].getpixel((0, 0)) == RED


def _rendered(turns, family):
    tokenizer = family_tokenizer(family)
    (converted,) = _run([{"image": _image(), "messages": turns}], tokenizer = tokenizer)["dataset"]
    return tokenizer.apply_chat_template(converted["messages"], tokenize = False)


@pytest.mark.parametrize("roles", [("input", "output", "tool"), (" Human ", "GPT ", " Tool ")])
def test_calls_are_kept_whatever_the_roles_are_called(roles):
    call = _zoom("call00001")
    turns = [
        {"role": roles[0], "content": "Look."},
        {"role": roles[1], "content": "", "tool_calls": [call]},
        {"role": roles[2], "content": "Rust.", "tool_call_id": "call00001"},
        {"role": roles[1], "content": "It rusts."},
    ]

    text = _rendered(turns, "unsloth/Ministral-3-3B-Instruct-2512")

    assert text.count("zoom") == 1 and "Rust." in text and text.count("[IMG]") == 1


@pytest.mark.parametrize(
    "family", ["unsloth/Ministral-3-3B-Instruct-2512", "unsloth/gemma-4-E2B-it"]
)
def test_sharegpt_function_call_turns_are_calls(family):
    turns = [
        {"role": "user", "content": "Look."},
        {"role": "Function_Call", "content": '{"name": "zoom", "arguments": {"x": 1}}'},
        {"role": "observation", "content": "Rust."},
        {"role": "assistant", "content": "It rusts."},
    ]

    text = _rendered(turns, family)

    assert "zoom" in text and "Rust." in text and "It rusts." in text and "'type'" not in text
    assert "function_call" not in text and "observation" not in text


@pytest.mark.parametrize("role", ["", None, " User "])
def test_a_blank_or_padded_role_is_the_user(role):
    row = {"image": _image(), "messages": _messages()}
    row["messages"][0]["role"] = role

    assert _format([row]) == [CHAT]


def test_reasoning_and_tool_responses_reach_gemma_4():
    responses = [{"name": "zoom", "response": "Rust."}]
    turns = [
        *_messages("Look.", "It rusts."),
        {"role": "user", "content": "Again."},
        {
            "role": "assistant",
            "content": "",
            "reasoning": "Brown spots.",
            "tool_calls": [_zoom("c1")],
        },
    ]
    turns[-1]["tool_responses"] = responses

    text = _rendered(turns, "unsloth/gemma-4-E2B-it")

    assert "Brown spots." in text and "Rust." in text


def test_a_chat_that_quotes_an_image_part_keeps_its_calls():
    turns = [
        {"role": "user", "content": "Is {'type': 'image'} right?"},
        {"role": "assistant", "content": "", "tool_calls": [_zoom("call00001")]},
        {"role": "tool", "content": "Yes.", "tool_call_id": "call00001"},
        {"role": "assistant", "content": "It is."},
    ]

    assert "zoom" in _rendered(turns, "unsloth/Ministral-3-3B-Instruct-2512")


def test_ministral_3_gets_tool_results_as_text():
    tokenizer = family_tokenizer("unsloth/Ministral-3-3B-Instruct-2512")

    (converted,) = _run([_tool_row(_zoom("call00001"))], tokenizer = tokenizer)["dataset"]

    text = tokenizer.apply_chat_template(converted["messages"], tokenize = False)
    assert text.count("[IMG]") == 1 and "zoom" in text and "'type'" not in text


def test_calls_the_template_refuses_leave_the_turns_as_text():
    def _refuses_calls(
        messages,
        tools = None,
        **_kwargs,
    ):
        if tools or any("tool_calls" in turn for turn in messages):
            raise ValueError("no tools")
        return "text"

    tokenizer = SimpleNamespace(chat_template = "x", apply_chat_template = _refuses_calls)
    rows = [
        _tool_row(_zoom("call00001"), tools = [{"name": "zoom"}]),
        {"image": _image(), "messages": _messages()},
    ]

    refused, plain = _run(rows, tokenizer = tokenizer)["dataset"]

    assert set(refused) == {"messages"}
    assert [set(turn) for turn in refused["messages"]] == [{"role", "content"}] * 4
    assert plain["messages"][0]["content"][1] == {"type": "text", "text": "What is wrong?"}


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


@pytest.mark.parametrize("marker", ["", "<image>\n"])
@pytest.mark.parametrize("address", ["https://example.invalid/a.png", "images/001.png"])
@pytest.mark.parametrize("column", ["images", "image_url"])
def test_the_picture_itself_is_used_before_its_address(column, address, marker):
    row = {
        column: [address] if column == "images" else address,
        "image": _image(),
        "messages": _messages(f"{marker}What is wrong?"),
    }

    assert _format(Dataset.from_list([row] * 2)) == [CHAT] * 2


def test_two_addresses_are_not_replaced_by_one_picture():
    urls = ["https://example.invalid/a.png", "https://example.invalid/b.png"]
    rows = [{"images": urls, "image": _image(), "messages": _messages("<image> or <image>?")}]

    assert detect_vlm_dataset_structure(rows)["image_column"] == "images"


@pytest.mark.parametrize("marker", ["", "<image>\n"])
def test_an_address_is_not_replaced_by_a_record_without_the_picture(marker):
    url = "https://example.invalid/a.png"
    record = {"bytes": None, "path": url}
    rows = [{"images": [url], "image": record, "messages": _messages(f"{marker}What is wrong?")}]

    assert detect_vlm_dataset_structure(rows)["image_column"] == "images"


@pytest.mark.parametrize("marker", ["", "<image>\n"])
@pytest.mark.parametrize("address", ["https://example.invalid/a.png", "images/001.png"])
@pytest.mark.parametrize("mask", ["image_mask", "mask image", "depth"])
def test_an_address_is_not_replaced_by_the_mask_beside_it(mask, address, marker):
    rows = [{"image": address, mask: _image(), "messages": _messages(f"{marker}What is wrong?")}]

    assert detect_vlm_dataset_structure(rows)["image_column"] == "image"


def test_text_chat_with_an_empty_image_column_is_not_an_image_chat():
    rows = Dataset.from_list([{"images": [], "messages": _messages()}])

    assert check_dataset_format(rows, is_vlm = True)["detected_format"] == "unknown"


@pytest.mark.parametrize("cell", [None, "", []], ids = ["null", "blank", "empty list"])
def test_mapped_text_chat_without_a_single_picture_trains_as_text(cell):
    rows = Dataset.from_list([{"image": cell, "messages": _messages()}] * 2)

    assert (
        _format(rows, {"image": "image", "messages": "text"})
        == [[("user", "What is wrong?"), ("assistant", "Rust.")]] * 2
    )


@pytest.mark.parametrize("mapping", [None, {"images": "image", "messages": "text"}])
@pytest.mark.parametrize(
    "token",
    ["<|vision_start|><|image_pad|><|vision_end|>", "<|image|>", "<start_of_image>", "[IMG]"],
)
def test_text_with_the_models_own_image_token_gets_no_second_one(token, mapping):
    rows = Dataset.from_list([{"images": [_image()], "messages": _messages(f"{token}Wrong?")}])
    result = _run(rows, mapping)

    assert result["success"], result["errors"]
    (row,) = result["dataset"]
    assert row["messages"] == rows[0]["messages"]
    assert [image.getpixel((0, 0)) for image in row["images"]] == [RED]


def test_an_unreadable_base64_image_is_not_printed_whole():
    data = "data:image/png;base64," + "A" * 5000
    rows = Dataset.from_list([{"image": data, "messages": _messages()}])
    result = _run(rows, {"image": "image", "messages": "text"})

    assert result["success"] is False
    assert "data:image/png" in result["errors"][0] and len(result["errors"][0]) < 600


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


def test_flat_row_whose_markers_do_not_match_its_images_is_left_out():
    rows = [
        {"images": [_image(), _image(BLUE)], "problem": "<image>Compare.", "answer": "Bluer."},
        {"images": [_image(), _image(BLUE)], "problem": "Compare.", "answer": "Bluer."},
    ]

    assert _format(Dataset.from_list(rows), {"images": "image", "answer": "text"}) == [
        [("user", "Compare.", RED, BLUE), ("assistant", "Bluer.")]
    ]

    result = _run(Dataset.from_list(rows[:1]), {"images": "image", "answer": "text"})
    assert "2 images but the question has 1 <image>" in result["errors"][0]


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


def test_system_column_of_a_streamed_chat_of_plain_text(tmp_path):
    row = {"images": [_image()], "system": "Be brief.", "messages": _messages("<|image_pad|>What?")}
    path = str(tmp_path / "rows.parquet")
    Dataset.from_list([row] * 2).to_parquet(path)
    rows = load_dataset(
        "parquet", data_files = path, split = "train", streaming = True, cache_dir = str(tmp_path)
    )

    (first, _) = _run(rows)["dataset"].select_columns(["messages"])

    assert first["messages"][0] == {"role": "system", "content": "Be brief."}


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


def test_system_column_is_left_out_when_the_template_prints_its_parts():
    def _glm_4_1v(messages, **_kwargs):
        user = messages[-2]["content"]
        text = "".join(part.get("text", "") for part in user) if isinstance(user, list) else user
        return "".join(
            [*(str(turn["content"]) for turn in messages[:-2]), text, str(messages[-1]["content"])]
        )

    row = {"system": "Be brief.", "image": _image(), "messages": _messages()}
    tokenizer = SimpleNamespace(chat_template = "x", apply_chat_template = _glm_4_1v)

    assert _format([row], tokenizer = tokenizer) == [CHAT]
