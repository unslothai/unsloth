# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import logging
import types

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


@pytest.fixture(autouse = True)
def _no_templates_checked_before(monkeypatch):
    monkeypatch.setattr(drops, "_dropped", {})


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
        tokenizer.apply_chat_template(rows[:3], tokenize = False)
    (message,) = warnings_
    assert "the chat template of some/model leaves out text of your dataset" in message
    assert "system messages (7 chats), tool calls (7 chats), tool results (7 chats)" in message


def test_rows_whose_text_is_the_same_are_counted_one_by_one(warnings_):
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


def test_text_rendered_by_workers_warns_once_after_an_earlier_pool(tmp_path, monkeypatch):
    seen = tmp_path / "seen"
    monkeypatch.setattr(drops, "_warned", set())
    folder = types.SimpleNamespace(gettempdir = lambda: str(tmp_path))
    monkeypatch.setattr(drops, "tempfile", folder)

    class Append(logging.Handler):
        def emit(self, record):
            with open(seen, "a", encoding = "utf-8") as file:
                file.write(record.getMessage() + "\n")

    handler = Append()
    drops.logger.addHandler(handler)
    tokenizer, rows = _tokenizer(PLAIN), _rows(8, calls = 8)
    data = Dataset.from_dict({"id": list(range(8))})
    try:
        data.map(lambda row: {"same": row["id"]}, num_proc = 2)
        for _ in range(2):
            data.map(
                lambda row: {
                    "text": tokenizer.apply_chat_template(rows[row["id"]], tokenize = False)
                },
                num_proc = 2,
                load_from_cache_file = False,
            )
    finally:
        drops.logger.removeHandler(handler)
    (message,) = seen.read_text(encoding = "utf-8").splitlines()
    assert "tool calls, tool results." in message


def test_a_template_with_only_the_last_question_loses_nothing_of_a_short_chat(warnings_):
    template = PLAIN.replace("in messages if", "in messages[-2:] if")
    short = _rows(4, calls = 0)
    with drops.counting_dropped_text("some/model"):
        _tokenizer(template).apply_chat_template(short, tokenize = False)
    assert warnings_ == []
    with drops.counting_dropped_text("some/model"):
        _tokenizer(template).apply_chat_template([*short, [*short[0], *short[1]]], tokenize = False)
    assert ": messages (1 chats)." in warnings_[0]


def test_the_name_in_a_tool_result_is_no_tool_call(warnings_):
    template = "{%- for m in messages %}{{- (m.name or '') + '>' + m.content }}{%- endfor %}"
    _tokenizer(template).apply_chat_template(_rows(1, calls = 1), tokenize = False)
    assert "tool calls." in warnings_[0]


def test_the_options_of_the_render_count(warnings_, monkeypatch):
    monkeypatch.setattr(drops, "_dropped", {})
    template = PLAIN.replace(
        "+ m.content", "+ (m.reasoning_content or '' if enable_thinking else '') + m.content"
    )
    row = [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "A", "reasoning_content": "R"},
    ]
    tokenizer = _tokenizer(template)
    tokenizer.apply_chat_template(row, tokenize = False, enable_thinking = True)
    assert warnings_ == []
    for i in range(2 * drops._MOST_CHECKS):
        tokenizer.apply_chat_template(row, tokenize = False, enable_thinking = True, date = str(i))
    assert warnings_ == []
    assert len(drops._dropped) == drops._MOST_CHECKS
    monkeypatch.setattr(drops, "_dropped", {})
    drops._warned.clear()
    warnings_.clear()
    tokenizer.apply_chat_template(row, tokenize = False)
    assert "reasoning (reasoning_content)." in warnings_[0]


@pytest.mark.parametrize("kept", ["reasoning_content", "reasoning", "thinking"])
def test_each_reasoning_field_is_checked_by_its_name(warnings_, monkeypatch, kept):
    fields = ("reasoning_content", "reasoning", "thinking")

    def render(
        conversations,
        tools = None,
        **kwargs,
    ):
        row = conversations[0]
        return ["".join(m["content"] + (m.get(kept) or "") for m in row)], None

    monkeypatch.setattr(drops, "_dropped", {})
    question = {"role": "user", "content": "Q"}
    for name in fields:
        drops._warned.clear()
        warnings_.clear()
        both = {"role": "assistant", "content": "A", name: "R", kept: "R"}
        drops.note_dropped_text([[question, both]], None, "template", render)
        assert warnings_ == []
        one = {"role": "assistant", "content": "A", name: "R"}
        drops.note_dropped_text([[question, one]], None, "template", render)
        assert [f"reasoning ({name})." in m for m in warnings_] == ([] if name == kept else [True])


def test_a_kept_system_message_is_not_reported_when_earlier_turns_are_lost(warnings_):
    template = (
        "{%- if messages[0].role == 'system' %}{{- messages[0].content }}{%- endif %}"
        "{%- for m in messages[-2:] %}{{- '<' + m.role + '>' + m.content }}{%- endfor %}"
    )
    system = {"role": "system", "content": "S"}
    with drops.counting_dropped_text("some/model"):
        _tokenizer(template).apply_chat_template(
            [[system, *row] for row in _rows(3, calls = 0)], tokenize = False
        )
    assert warnings_ == []


def test_nothing_is_said_when_nothing_is_lost(warnings_):
    for template, rows in ((ALL, _rows(5, calls = 5)), (PLAIN, _rows(5, calls = 0))):
        with drops.counting_dropped_text("some/model"):
            _tokenizer(template).apply_chat_template(rows, tokenize = False)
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
    _tokenizer(template).apply_chat_template(rows, tokenize = False)
    assert warnings_ == []
    for prompt in (template, PLAIN):
        with drops.counting_dropped_text("some/model"):
            _tokenizer(prompt).apply_chat_template(rows, tokenize = False)
    assert ["60% of the chats in your dataset have no reasoning" in m for m in warnings_] == (
        [True] if warns else []
    )


THINKS = (
    "{%- for m in messages %}{%- if m.role == 'user' %}{{- '<|User|>' + m.content }}"
    "{%- elif m.role == 'assistant' %}{{- '<|Assistant|>' + (m.content or '').split('</think>')[-1] + '<|end|>' }}"
    "{%- endif %}{%- endfor %}{%- if add_generation_prompt %}{{- '<|Assistant|><think>' }}{%- endif %}"
)


def _thinking_tokenizer():
    marks = ["<|User|>", "<|Assistant|>", "<|end|>"]
    core = Tokenizer(models.WordLevel({t: i for i, t in enumerate(["<unk>", *marks])}, "<unk>"))
    core.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object = core,
        unk_token = "<unk>",
        eos_token = "<|end|>",
        additional_special_tokens = marks[:2],
    )
    tokenizer.chat_template = THINKS
    return tokenizer


def test_the_chats_train_on_responses_only_makes_up_are_no_dataset(warnings_):
    from unsloth.chat_templates import train_on_responses_only

    tokenizer = _thinking_tokenizer()
    train_on_responses_only(
        None,
        tokenizer = tokenizer,
        return_function = True,
        instruction_part = "<|User|>",
        response_part = "<|Assistant|>",
    )
    assert warnings_ == []
    answer = {"role": "assistant", "content": "A", "reasoning_content": "R"}
    tokenizer.apply_chat_template([{"role": "user", "content": "Q"}, answer], tokenize = False)
    assert len(warnings_) == 1


def test_the_chats_trl_makes_up_are_no_dataset(warnings_):
    try:
        from trl.chat_template_utils import get_chat_template_end_of_turn_token_id as end_of_turn
    except ImportError:
        pytest.skip("this TRL makes up no chat")
    with drops.counting_dropped_text("some/model"):
        end_of_turn(_thinking_tokenizer())
    assert warnings_ == []


def test_the_start_of_an_answer_is_a_prompt(warnings_):
    _tokenizer(PLAIN).apply_chat_template(
        _rows(1, calls = 1)[0], tokenize = False, continue_final_message = True
    )
    assert warnings_ == []


def test_a_trainer_starts_without_a_folder_for_temporary_files(warnings_, monkeypatch):
    def refuse(**kwargs):
        raise FileNotFoundError("No usable temporary directory found")

    monkeypatch.setattr(drops.tempfile, "mkstemp", refuse)
    with drops.counting_dropped_text("some/model"):
        _tokenizer(PLAIN).apply_chat_template(_rows(1, calls = 1), tokenize = False)
    assert len(warnings_) == 1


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
