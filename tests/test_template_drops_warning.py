# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""One warning at the start of training names the text that the chat template leaves out of the dataset."""

import logging

import pytest

pytest.importorskip("transformers")
pytest.importorskip("unsloth", exc_type = ImportError)

from datasets import Dataset  # noqa: E402
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402
from unsloth import _template_drops as drops  # noqa: E402

PLAIN = (
    "{%- for m in messages if m.role != 'tool' %}{{- '<' + m.role + '>' + m.content }}{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<assistant>' }}{%- endif %}"
)
NO_SYSTEM = PLAIN.replace("m.role != 'tool'", "m.role not in ('tool', 'system')")
ALL = (
    "{%- if tools %}{{- tools | tojson }}{%- endif %}"
    "{%- for m in messages %}{{- '<' + m.role + '>' + (m.reasoning_content or '') + m.content }}"
    "{%- if m.tool_calls %}{{- m.tool_calls | tojson }}{%- endif %}{%- endfor %}"
)
CALL = {"id": "c", "type": "function", "function": {"name": "f", "arguments": {"a": "b"}}}


def _tokenizer(template):
    core = Tokenizer(models.WordLevel({"<unk>": 0}, unk_token = "<unk>"))
    core.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object = core, unk_token = "<unk>")
    tokenizer.chat_template = template
    return tokenizer


def _rows(count, calls):
    plain = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}]
    called = [
        {"role": "system", "content": "S"},
        plain[0],
        {"role": "assistant", "content": "", "tool_calls": [CALL]},
        {"role": "tool", "content": "R"},
        plain[1],
    ]
    rows = [called if i < calls else plain for i in range(count)]
    return [[*row[:-1], {"role": "assistant", "content": f"A{i}"}] for i, row in enumerate(rows)]


@pytest.fixture
def warnings_(monkeypatch):
    records = []
    handler = logging.Handler()
    handler.emit = lambda record: records.append(record.getMessage())
    drops.logger.addHandler(handler)
    monkeypatch.setattr(drops, "_warned", set())
    yield records
    drops.logger.removeHandler(handler)


@pytest.mark.parametrize("workers", [None, 2])
def test_the_rows_are_counted_while_they_are_mapped(warnings_, workers):
    tokenizer = _tokenizer(NO_SYSTEM)
    data = Dataset.from_dict({"id": list(range(20))})
    rows = _rows(20, calls = 7)
    with drops.counting_dropped_text("some/model"):
        data.map(
            lambda row: {"text": tokenizer.apply_chat_template(rows[row["id"]], tokenize = False)},
            num_proc = workers,
        )
        # A trainer renders some rows once more to look at them.
        tokenizer.apply_chat_template(rows[:3], tokenize = False)
    (message,) = warnings_
    assert "the chat template of some/model leaves out text of your dataset" in message
    assert "system messages (7 chats), tool calls (7 chats), tool results (7 chats)" in message


def test_rows_whose_text_is_the_same_are_counted_one_by_one(warnings_):
    """A template that drops everything writes the same text for each row."""
    tokenizer = _tokenizer("{{- 'fixed' }}")
    with drops.counting_dropped_text("some/model"):
        tokenizer.apply_chat_template(_rows(5, calls = 2), tokenize = False)
    assert "messages (5 chats), system messages (2 chats)" in warnings_[0]


def test_text_rendered_before_the_trainer_warns_once(warnings_):
    tokenizer = _tokenizer(PLAIN)
    for row in _rows(5, calls = 5):
        tokenizer.apply_chat_template(row, tokenize = False)
    (message,) = warnings_
    assert "tool calls, tool results." in message


def test_nothing_is_said_when_nothing_is_lost(warnings_):
    for template, rows in ((ALL, _rows(5, calls = 5)), (PLAIN, _rows(5, calls = 0))):
        with drops.counting_dropped_text("some/model"):
            _tokenizer(template).apply_chat_template(rows, tokenize = False)
    # A prompt is no training row: earlier turns of a chat with the model.
    _tokenizer(PLAIN).apply_chat_template(
        _rows(1, calls = 1)[0][:4], tokenize = False, add_generation_prompt = True
    )
    assert warnings_ == []


@pytest.mark.parametrize(
    "answer, label",
    [
        ({"content": "A", "reasoning_content": "R"}, "reasoning (reasoning_content) (1 chats)"),
        ({"content": "<think>R</think>A"}, "reasoning (<think> in the answer) (1 chats)"),
    ],
)
def test_reasoning_of_the_last_answer(warnings_, answer, label):
    template = PLAIN.replace("m.content }}", "m.content.split('</think>')[-1] }}")
    with drops.counting_dropped_text("some/model"):
        _tokenizer(template).apply_chat_template(
            [{"role": "user", "content": "Q"}, {"role": "assistant", **answer}], tokenize = False
        )
    assert label in warnings_[0]


@pytest.mark.parametrize("without, warns", [(6, True), (5, False)])
def test_most_rows_have_no_reasoning_but_the_prompt_opens_a_think_block(warnings_, without, warns):
    template = PLAIN.replace("'<assistant>' }}", "'<assistant><think>' }}")
    plain = _rows(10, calls = 0)
    rows = [
        row if i < without else [row[0], {"role": "assistant", "content": f"<think>R{i}</think>A"}]
        for i, row in enumerate(plain)
    ]
    # Whoever renders the text sees no total, so nothing is said there.
    _tokenizer(template).apply_chat_template(rows, tokenize = False)
    assert warnings_ == []
    for prompt in (template, PLAIN):
        with drops.counting_dropped_text("some/model"):
            _tokenizer(prompt).apply_chat_template(rows, tokenize = False)
    assert [f"{without} of 10 chats in your dataset have no reasoning" in m for m in warnings_] == (
        [True] if warns else []
    )


def test_the_trainer_warns(warnings_, tmp_path):
    transformers = pytest.importorskip("transformers")
    from trl import SFTConfig, SFTTrainer

    config = transformers.LlamaConfig(
        vocab_size = 64, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1,
        num_attention_heads = 2, num_key_value_heads = 2,
    )  # fmt: skip
    model = transformers.LlamaForCausalLM(config)
    model.config._name_or_path = "some/model"
    tokenizer = _tokenizer(PLAIN)
    tokenizer.pad_token = tokenizer.eos_token = "<unk>"
    data = Dataset.from_list([{"messages": row} for row in _rows(12, calls = 5)])
    args = SFTConfig(output_dir = str(tmp_path), report_to = "none", max_steps = 1, use_cpu = True)
    SFTTrainer(model = model, processing_class = tokenizer, train_dataset = data, args = args)
    (message,) = [m for m in warnings_ if "leaves out" in m]
    assert "some/model" in message and "tool calls (5 chats)" in message
