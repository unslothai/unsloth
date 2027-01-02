# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json

import pytest
from datasets import Dataset, IterableDataset, load_dataset

from utils.datasets import (
    convert_alpaca_to_chatml,
    format_and_template_dataset,
    format_dataset,
)
from utils.datasets.cells import cell_text

from utils.datasets.chat_templates import STUDIO_ALPACA_CHAT_TEMPLATE


class _Tokenizer:
    chat_template = STUDIO_ALPACA_CHAT_TEMPLATE
    eos_token = "</s>"


def _format_result(
    dataset,
    tokenizer = None,
    **format_options,
):
    result = format_and_template_dataset(
        dataset,
        model_name = "Qwen2ForCausalLM",
        tokenizer = tokenizer or _Tokenizer(),
        batch_size = 2,
        num_proc = 1,
        **format_options,
    )
    assert result["success"] is True
    assert result["final_format"] == "alpaca"
    return result


def _format(dataset, tokenizer = None):
    return list(_format_result(dataset, tokenizer)["dataset"]["text"])


def test_missing_alpaca_values_are_formatted_as_empty_text():
    dataset = Dataset.from_dict(
        {
            "instruction": ["Say hi", None],
            "input": [None, "context"],
            "output": ["hi", None],
        }
    )

    texts = _format(dataset)

    assert texts[0].endswith("### Instruction:\nSay hi\n\n### Input:\n\n\n### Response:\nhi</s>")
    assert texts[1].endswith("### Instruction:\n\n\n### Input:\ncontext\n\n### Response:\n</s>")
    assert all("None" not in text for text in texts)


def test_blank_csv_cells_are_not_trained_as_none(tmp_path):
    csv_path = tmp_path / "train.csv"
    csv_path.write_text('instruction,input,output\nSay hi,,hi\nSay bye,"",\n')
    dataset = load_dataset("csv", data_files = str(csv_path), split = "train")

    texts = _format(dataset)

    assert texts[0].endswith("### Input:\n\n\n### Response:\nhi</s>")
    assert texts[1].endswith("### Input:\n\n\n### Response:\n</s>")
    assert all("None" not in text for text in texts)


def test_alpaca_rows_do_not_get_a_second_eos():
    dataset = Dataset.from_dict({"instruction": ["Echo"], "input": [""], "output": ["done</s>"]})

    assert _format(dataset)[0].endswith("### Response:\ndone</s>")


def test_alpaca_rows_take_eos_from_a_processors_tokenizer():
    class _Processor:
        chat_template = STUDIO_ALPACA_CHAT_TEMPLATE
        tokenizer = _Tokenizer()

    dataset = Dataset.from_dict({"instruction": ["Add 2+2"], "input": [""], "output": ["4"]})

    assert _format(dataset, _Processor())[0].endswith("### Response:\n4</s>")


def test_alpaca_warns_when_tokenizer_has_no_eos():
    class _NoEosTokenizer:
        chat_template = STUDIO_ALPACA_CHAT_TEMPLATE

    dataset = Dataset.from_dict({"instruction": ["Add 2+2"], "input": [""], "output": ["4"]})
    result = _format_result(dataset, _NoEosTokenizer())

    assert result["dataset"][0]["text"].endswith("### Response:\n4")
    assert any("no eos_token" in warning for warning in result["warnings"])


def test_blank_csv_cells_are_not_converted_to_none_for_chatml(tmp_path):
    csv_path = tmp_path / "train.csv"
    csv_path.write_text("instruction,input,output\nSay bye,,\n,context,answer\n")
    dataset = load_dataset("csv", data_files = str(csv_path), split = "train")

    conversations = convert_alpaca_to_chatml(dataset, batch_size = 2, num_proc = 1)["conversations"]

    assert conversations[0] == [
        {"role": "user", "content": "Say bye"},
        {"role": "assistant", "content": ""},
    ]
    assert conversations[1] == [
        {"role": "user", "content": "context"},
        {"role": "assistant", "content": "answer"},
    ]


def test_a_blank_cell_in_a_numeric_column_still_converts_to_chatml(tmp_path):
    csv_path = tmp_path / "train.csv"
    csv_path.write_text("instruction,input,output\nA,1,x\nB,,y\nC,3,\n")
    dataset = load_dataset("csv", data_files = str(csv_path), split = "train")

    conversations = convert_alpaca_to_chatml(dataset, batch_size = 3, num_proc = 1)["conversations"]

    assert conversations[0] == [
        {"role": "user", "content": "A\n\n1.0"},
        {"role": "assistant", "content": "x"},
    ]
    assert conversations[1] == [
        {"role": "user", "content": "B"},
        {"role": "assistant", "content": "y"},
    ]
    assert conversations[2] == [
        {"role": "user", "content": "C\n\n3.0"},
        {"role": "assistant", "content": ""},
    ]
    assert all(
        isinstance(message["content"], str)
        for conversation in conversations
        for message in conversation
    )


def test_every_cell_reaches_a_chat_template_as_text():
    dataset = Dataset.from_dict({"instruction": ["a"], "input": [True], "output": [7]})

    conversations = convert_alpaca_to_chatml(dataset, batch_size = 1, num_proc = 1)["conversations"]

    assert conversations[0] == [
        {"role": "user", "content": "a\n\nTrue"},
        {"role": "assistant", "content": "7"},
    ]


def test_cell_text_maps_every_empty_spelling_to_empty_text():
    assert cell_text(None) == ""
    assert cell_text(float("nan")) == ""
    assert cell_text("") == ""

    assert cell_text("None") == "None"
    assert cell_text(0) == "0"
    assert cell_text(False) == "False"
    assert cell_text("0") == "0"
    assert cell_text(" ") == " "


def test_alpaca_without_input_column_formats_empty_input_on_every_row():
    dataset = Dataset.from_dict(
        {
            "instruction": ["a", "b", "c", "d", "e"],
            "output": ["1", None, "3", "4", "5"],
        }
    )

    texts = _format(dataset)

    assert len(texts) == 5
    for instruction, output, text in zip("abcde", ["1", "", "3", "4", "5"], texts):
        assert text.endswith(
            f"### Instruction:\n{instruction}\n\n### Input:\n\n\n### Response:\n{output}</s>"
        )


def test_alpaca_input_column_is_read_per_row_across_batches():
    dataset = Dataset.from_dict(
        {
            "instruction": [f"i{n}" for n in range(5)],
            "input": [f"x{n}" if n % 2 else None for n in range(5)],
            "output": [f"o{n}" for n in range(5)],
        }
    )

    texts = _format(dataset)

    for n, text in enumerate(texts):
        expected_input = f"x{n}" if n % 2 else ""
        assert text.endswith(
            f"### Instruction:\ni{n}\n\n### Input:\n{expected_input}\n\n### Response:\no{n}</s>"
        )


def test_alpaca_system_column_formats_from_a_numpy_formatted_dataset():
    dataset = Dataset.from_dict(
        {
            "instruction": ["a", "b"],
            "output": ["1", "2"],
            "system": ["Be brief.", ""],
        }
    ).with_format("numpy")

    texts = _format(dataset)

    assert texts[0].startswith("Be brief.\n\n### Instruction:\na\n")
    assert texts[1].endswith("### Instruction:\nb\n\n### Input:\n\n\n### Response:\n2</s>")


def test_alpaca_rows_use_the_existing_instruct_template():
    class InstructTokenizer:
        chat_template = "native"
        eos_token = "<end>"

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            assert not tokenize and not add_generation_prompt
            return "".join(f'<{m["role"]}>{m["content"]}<end>' for m in messages)

    result = _format_result(
        Dataset.from_list(
            [
                {
                    "instruction": "Say hello",
                    "input": "  in French",
                    "system": "Be brief.",
                    "output": "Bonjour",
                }
            ]
        ),
        InstructTokenizer(),
        prefer_native_alpaca = True,
    )
    assert result["dataset"][0]["text"] == (
        "<system>Be brief.<end><user>Say hello\n\n  in French<end><assistant>Bonjour<end>"
    )
    assert result["dataset_template"] is None


def test_explicit_alpaca_and_older_runs_keep_legacy_headings():
    class InstructTokenizer:
        chat_template = "native"
        eos_token = "<end>"

        def apply_chat_template(self, *args, **kwargs):
            raise AssertionError("legacy Alpaca should keep its selected serialization")

    dataset = Dataset.from_list(
        [{"instruction": "Question", "input": "  context", "output": "Answer"}]
    )
    for options in (
        {"format_type": "alpaca", "prefer_native_alpaca": True},
        {"prefer_native_alpaca": False},
    ):
        result = _format_result(dataset, InstructTokenizer(), **options)
        assert result["dataset_template"] == "alpaca"
        assert result["dataset"][0]["text"].endswith(
            "### Instruction:\nQuestion\n\n### Input:\n  context\n\n### Response:\nAnswer<end>"
        )


@pytest.mark.parametrize("name", ["context", "passage", "article", "paragraph", "document"])
@pytest.mark.parametrize("stream", [False, True])
def test_the_text_of_an_instruction_is_its_input_whatever_the_column_is_called(name, stream):
    rows = {
        "instruction": ["Who won?", "Say hi", "A beat B. Who won?", "Who won?"],
        name: ["A beat B.", None, "A beat B.", "A beat B."],
        "output": ["A", "hi", "A", "A"],
        "system": [None, None, None, "Read: A beat B."],
    }
    dataset = Dataset.from_dict(rows)
    if stream:
        dataset = dataset.to_iterable_dataset()
    texts = _format(dataset)
    shown = [text.split("### Input:\n")[1].split("\n\n### Response")[0] for text in texts]
    assert shown == ["A beat B.", "", "", ""]
    assert all(text.count("A beat B.") == (i != 1) for i, text in enumerate(texts))
    chats = format_dataset(dataset, format_type = "chatml")["dataset"]
    assert next(iter(chats))["conversations"][0]["content"] == "Who won?\n\nA beat B."


@pytest.mark.parametrize(
    "more",
    [
        {"input": ["Own text."] * 4, "context": ["Other text."] * 4},
        {"input": [""] * 4, "context": ["Other text."] * 4},
        {"context": ["family", "school"] * 2},
        {"passage": ["One text."] * 4, "article": ["Other text."] * 4},
        {"category": ["A long name of a category."] * 4},
    ],
)
def test_other_alpaca_columns_do_not_become_the_input(more):
    rows = {"instruction": ["Say hi"] * 4, "output": ["hi"] * 4}
    plain = {k: v for k, v in more.items() if k == "input"}
    assert _format(Dataset.from_dict({**rows, **more})) == _format(
        Dataset.from_dict({**rows, **plain})
    )


@pytest.mark.parametrize("cells", [["A beat B."], ["family", "travel"], [None]])
def test_a_stream_without_column_names_is_formatted(cells):
    rows = [{"instruction": "Who won?", "context": c, "output": "A"} for c in cells * 6]
    stream = IterableDataset.from_generator(lambda: iter(rows))
    assert stream.column_names is None
    assert _format(stream) == _format(Dataset.from_list(rows))
    assert ("A beat B." in _format(stream)[0]) == (cells == ["A beat B."])


@pytest.mark.parametrize("more", [{}, {"context": "A beat B."}])
def test_a_streamed_json_file_is_formatted(tmp_path, more):
    from utils.datasets.local_stream import stream_local_files

    path = tmp_path / "rows.jsonl"
    row = {"instruction": "Who won?", "output": "A", **more}
    path.write_text(f"{json.dumps(row)}\n" * 3, encoding = "utf-8")
    texts = _format(stream_local_files("json", [str(path)]))
    assert len(texts) == 3
    assert texts[0].count("A beat B.") == len(more)


@pytest.mark.parametrize("name", ["system", "system_prompt", "system_instruction"])
def test_a_text_the_system_message_holds_is_not_the_input_too(name):
    row = {"instruction": "Who won?", "context": "A beat B.", "output": "A"}
    text = _format(Dataset.from_list([{**row, name: "Read: A beat B."}]))[0]
    assert text.count("A beat B.") == 1


def test_an_eval_set_follows_its_training_set():
    def rows(cells, **more):
        return Dataset.from_list(
            [{"instruction": "Who won?", "context": c, "output": "A", **more} for c in cells]
        )

    def shows(cells, train = None):
        return "input" in format_dataset(rows(cells), train_dataset = train)["dataset"].column_names

    topics, texts = ["family", "travel"], ["A beat B.", "C beat D."]
    assert shows(topics) and not shows(topics, rows(topics * 3))
    assert not shows(topics * 3) and shows(topics * 3, rows(texts))
    assert shows(texts, rows(texts, input = "")) and not shows(topics * 3, rows(texts, input = ""))


@pytest.mark.parametrize("name", ["passage", "Article", "paragraph", "document", "context"])
def test_an_eval_set_can_name_its_text_differently(name):
    def rows(**more):
        return Dataset.from_list([{"instruction": "Who won?", "output": "A", **more}])

    train = rows(context = "A beat B.")
    shown = format_dataset(rows(**{name: "C beat D."}), train_dataset = train)["dataset"]
    assert shown["input"][0] == "C beat D."
    numbers = format_dataset(rows(**{name: 123}), train_dataset = train)["dataset"]
    assert numbers["input"][0] == "123"
    # Two texts do not say which one is meant, and a training set without a text gives none.
    both = rows(passage = "C beat D.", article = "E beat F.")
    for evals, trained in ((both, train), (rows(**{name: "C beat D."}), rows())):
        assert "input" not in format_dataset(evals, train_dataset = trained)["dataset"].column_names
