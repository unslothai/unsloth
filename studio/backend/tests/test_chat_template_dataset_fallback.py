# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""dataset template fallback and consistency across splits (#11321)."""

import pytest
from datasets import Dataset

from utils.datasets import apply_chat_template_to_dataset
from utils.datasets import chat_templates

OWN = "own-template"
OVERRIDE = "unsloth-override"

_WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "parameters": {"type": "object", "properties": {}},
    },
}


class _TemplatedTokenizer:
    eos_token = "</s>"

    def __init__(self):
        self.chat_template = OWN

    def apply_chat_template(self, conversation, **_kwargs):
        if any(turn["role"] == "broken" for turn in conversation):
            raise ValueError("Invalid content type")
        if self.chat_template == OVERRIDE and any(turn["role"] == "tool" for turn in conversation):
            raise ValueError("Conversation roles must alternate user/assistant/user/assistant/...")
        turns = "\n".join(f"{turn['role']}: {turn['content']}" for turn in conversation)
        return f"[{self.chat_template}] {turns}"


class _OwnToolTemplateTokenizer(_TemplatedTokenizer):
    def apply_chat_template(
        self,
        conversation,
        tools = None,
        **kwargs,
    ):
        rendered = super().apply_chat_template(conversation, **kwargs)
        if self.chat_template == OWN and tools:
            return f"[tools] {rendered}"
        return rendered


def _plain_convo(index):
    return [
        {"role": "user", "content": f"question {index}"},
        {"role": "assistant", "content": f"answer {index}"},
    ]


def _agentic_convo(index):
    return [
        {"role": "user", "content": f"question {index}"},
        {"role": "assistant", "content": "calling a tool"},
        {"role": "tool", "content": "tool result"},
        {"role": "assistant", "content": f"answer {index}"},
    ]


def _dataset_info(convo_factory, rows = 8):
    return {
        "dataset": Dataset.from_dict({"messages": [convo_factory(i) for i in range(rows)]}),
        "detected_format": "chatml_messages",
        "final_format": "chatml_messages",
        "chat_column": "messages",
        "is_standardized": True,
        "warnings": [],
    }


def _apply_override(tokenizer, _model_name):
    tokenizer.chat_template = OVERRIDE
    return tokenizer


def _format(dataset_info, tokenizer, monkeypatch):
    monkeypatch.setattr(chat_templates, "get_tokenizer_chat_template", _apply_override)
    return apply_chat_template_to_dataset(
        dataset_info,
        tokenizer,
        model_name = "unsloth/gemma-4-E4B-it",
        num_proc = 1,
    )


def test_agentic_rows_fall_back_to_the_checkpoints_own_template(monkeypatch):
    tokenizer = _TemplatedTokenizer()

    result = _format(_dataset_info(_agentic_convo), tokenizer, monkeypatch)

    assert result["success"] is True
    assert result["errors"] == []
    assert len(result["dataset"]) == 8
    assert all("tool: tool result" in text for text in result["dataset"]["text"])
    assert tokenizer.chat_template == OWN


def test_override_is_kept_when_it_renders_the_dataset(monkeypatch):
    tokenizer = _TemplatedTokenizer()

    result = _format(_dataset_info(_plain_convo), tokenizer, monkeypatch)

    assert result["success"] is True
    assert len(result["dataset"]) == 8
    assert tokenizer.chat_template == OVERRIDE


def test_own_template_replaces_an_override_that_silently_drops_tools(monkeypatch):
    tokenizer = _OwnToolTemplateTokenizer()
    dataset_info = _dataset_info(_plain_convo)
    dataset_info["dataset"] = dataset_info["dataset"].add_column(
        "tools", [[_WEATHER] for _ in range(8)]
    )

    result = _format(dataset_info, tokenizer, monkeypatch)

    assert result["success"] is True
    assert all(text.startswith("[tools]") for text in result["dataset"]["text"])
    assert tokenizer.chat_template == OWN


class _CallTokenizer(_TemplatedTokenizer):
    def apply_chat_template(
        self,
        conversation,
        tools = None,
        **kwargs,
    ):
        text = super().apply_chat_template(conversation, **kwargs)
        if tools:
            text += " catalog: get_weather"
        for turn in conversation:
            calls = turn.get("tool_calls") or []
            if self.chat_template == OVERRIDE:
                calls = calls[: self.limit]
            for call in calls:
                text += " call: " + call["function"]["name"]
        return text


def _call_convo(index, count = 1):
    return [
        {"role": "user", "content": "Use get_weather"},
        {"role": "assistant", "content": "", "tool_calls": [_WEATHER] * count},
    ]


def test_assistant_call_survives_without_a_catalog(monkeypatch):
    tokenizer = _CallTokenizer()
    tokenizer.limit = 0
    result = _format(_dataset_info(_call_convo), tokenizer, monkeypatch)
    assert result["success"] and tokenizer.chat_template == OWN
    assert all(text.endswith(" call: get_weather") for text in result["dataset"]["text"])


def test_catalog_and_first_call_do_not_hide_a_missing_second_call(monkeypatch):
    tokenizer = _CallTokenizer()
    tokenizer.limit = 1
    info = _dataset_info(lambda i: _call_convo(i, 2))
    info["dataset"] = info["dataset"].add_column("tools", [[_WEATHER]] * 8)
    result = _format(info, tokenizer, monkeypatch)
    assert result["success"] and tokenizer.chat_template == OWN
    assert all(text.count(" call: get_weather") == 2 for text in result["dataset"]["text"])


def test_sparse_assistant_call_on_a_selected_split(monkeypatch):
    tokenizer = _CallTokenizer()
    tokenizer.limit = 0
    info = _dataset_info(lambda i: _call_convo(i) if i == 2 else _plain_convo(i), rows = 40)
    info["dataset"] = info["dataset"].select(range(39, -1, -1))
    result = _format(info, tokenizer, monkeypatch)
    assert result["success"] and tokenizer.chat_template == OWN
    assert result["dataset"][37]["text"].endswith(" call: get_weather")


def test_override_kept_when_it_renders_calls(monkeypatch):
    tokenizer = _CallTokenizer()
    tokenizer.limit = 1
    result = _format(_dataset_info(_call_convo), tokenizer, monkeypatch)
    assert result["success"] and tokenizer.chat_template == OVERRIDE


@pytest.mark.parametrize("parts", [False, True])
def test_restored_mistral_call_keeps_system_in_the_last_instruction(monkeypatch, parts):
    # The v0.3 and NeMo templates add the system only when the last turn is a user.
    class Mistral(_CallTokenizer):
        limit = 0

        def apply_chat_template(self, conversation, **kwargs):
            if self.chat_template != OVERRIDE and conversation[-1]["role"] != "user":
                conversation = [t for t in conversation if t["role"] != "system"]
            return super().apply_chat_template(conversation, **kwargs)

    tokenizer = Mistral()
    tokenizer.chat_template = "[INST] loop.last and system_message is defined [TOOL_CALLS]"

    def convo(i):
        turns = _plain_convo(i) + _call_convo(i)
        if parts:
            turns = [{"role": "system", "content": "Use Celsius"}, *turns]
            turns = [{**t, "content": [{"type": "text", "text": t["content"]}]} for t in turns]
        return turns

    info = _dataset_info(convo)
    if not parts:
        info["dataset"] = info["dataset"].add_column("system", ["Use Celsius"] * 8)
    result = _format(info, tokenizer, monkeypatch)
    assert result["success"]
    for text in result["dataset"]["text"]:
        assert text.count("Use Celsius") == 1
        assert "user: Use Celsius\n\nUse get_weather" in text
        assert text.endswith(" call: get_weather")


class _NineCharIdTokenizer(_CallTokenizer):
    limit = 0

    def __init__(self):
        self.chat_template = "{% if tool_call.id|length != 9 %} own {% endif %}"

    def apply_chat_template(self, conversation, **kwargs):
        if self.chat_template == OVERRIDE:
            return super().apply_chat_template(conversation, **kwargs)
        text = ""
        for turn in conversation:
            text += f"{turn['role']}: {turn.get('content')}"
            for call in turn["tool_calls"] if "tool_calls" in turn else ():
                assert len(call["id"]) == 9
                text += f" call {call['function']['name']} {call['id']}"
            if "tool_calls" in turn and not turn["tool_calls"]:
                text += " [TOOL_CALLS] ["
            if turn["role"] == "tool":
                assert len(turn["tool_call_id"]) == 9
                text += f" for {turn['tool_call_id']}"
            text += "\n"
        return text


@pytest.mark.parametrize(
    "ids", [("call_abc", "call_def"), (None, None), ("abcdef001", "abcdef002")]
)
def test_calls_with_other_ids_are_trained(monkeypatch, ids):
    results = ids if ids[0] is None else ids[::-1]
    convo = [
        {"role": "user", "content": "Two calls"},
        {"role": "assistant", "content": "", "tool_calls": [{**_WEATHER, "id": i} for i in ids]},
        *({"role": "tool", "content": f"result {i}", "tool_call_id": i} for i in results),
        {"role": "assistant", "content": "done", "tool_calls": []},
    ]
    tokenizer = _NineCharIdTokenizer()
    result = _format(_dataset_info(lambda i: convo), tokenizer, monkeypatch)
    assert result["success"], result["errors"]
    first, second = ids if len(ids[0] or "") == 9 else ("call00001", "call00002")
    shown = (first, second) if ids[0] is None else (second, first)
    for text in result["dataset"]["text"]:
        assert f"call get_weather {first} call get_weather {second}\n" in text
        assert text.endswith(
            f"tool: result {results[0]} for {shown[0]}\n"
            f"tool: result {results[1]} for {shown[1]}\nassistant: done\n"
        )


@pytest.mark.parametrize(
    "call_ids, result_ids, order",
    [
        ((None, None), ("call_abc", "call_def"), (1, 2)),
        (("", ""), ("call_abc", "call_def"), (1, 2)),
        (("call_a", None), (None, "call_a"), (2, 1)),
        (("call_a", None), (None, None), (1, 2)),
    ],
)
def test_results_that_name_no_call_follow_the_call_order(monkeypatch, call_ids, result_ids, order):
    convo = [
        {"role": "user", "content": "Two calls"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{**_WEATHER, "id": i} for i in call_ids],
        },
        *({"role": "tool", "content": "result", "tool_call_id": i} for i in result_ids),
    ]
    result = _format(_dataset_info(lambda i: convo), _NineCharIdTokenizer(), monkeypatch)
    assert result["success"], result["errors"]
    for text in result["dataset"]["text"]:
        assert text.endswith("".join(f"tool: result for call0000{n}\n" for n in order))


def test_sparse_tool_catalog_is_included_in_the_template_probe(monkeypatch):
    tokenizer = _OwnToolTemplateTokenizer()
    dataset_info = _dataset_info(_plain_convo, rows = 40)
    dataset_info["dataset"] = dataset_info["dataset"].add_column(
        "tools", [[_WEATHER] if index == 37 else [] for index in range(40)]
    )

    result = _format(dataset_info, tokenizer, monkeypatch)

    assert result["success"] is True
    assert result["dataset"][37]["text"].startswith("[tools]")
    assert tokenizer.chat_template == OWN


def test_override_is_kept_when_neither_template_renders(monkeypatch):
    tokenizer = _TemplatedTokenizer()
    broken = lambda index: [{"role": "broken", "content": f"row {index}"}]

    result = _format(_dataset_info(broken), tokenizer, monkeypatch)

    assert result["success"] is False
    assert "Chat template failed on all 8 rows" in result["errors"][0]
    assert tokenizer.chat_template == OVERRIDE


def test_only_the_rows_the_own_template_rejects_are_dropped(monkeypatch):
    tokenizer = _TemplatedTokenizer()
    mixed = lambda index: (
        [{"role": "broken", "content": f"row {index}"}]
        if index in (2, 5)
        else _agentic_convo(index)
    )

    result = _format(_dataset_info(mixed), tokenizer, monkeypatch)

    assert result["success"] is True
    assert len(result["dataset"]) == 6
    assert tokenizer.chat_template == OWN


def test_plain_rows_at_the_front_do_not_decide_it_for_the_agentic_rows_behind(monkeypatch):
    tokenizer = _TemplatedTokenizer()
    plain_then_agentic = lambda index: (_plain_convo(index) if index < 8 else _agentic_convo(index))

    result = _format(_dataset_info(plain_then_agentic, rows = 20), tokenizer, monkeypatch)

    assert result["success"] is True
    assert len(result["dataset"]) == 20
    assert tokenizer.chat_template == OWN


def test_a_small_dataset_probes_its_last_row(monkeypatch):
    tokenizer = _TemplatedTokenizer()
    agentic_tail = lambda index: (_agentic_convo(index) if index == 11 else _plain_convo(index))

    result = _format(_dataset_info(agentic_tail, rows = 12), tokenizer, monkeypatch)

    assert result["success"] is True
    assert len(result["dataset"]) == 12
    assert tokenizer.chat_template == OWN


def test_tool_rows_between_the_sampled_rows_are_still_dropped(monkeypatch):
    tokenizer = _TemplatedTokenizer()
    one_agentic = lambda index: (_agentic_convo(index) if index == 37 else _plain_convo(index))

    result = _format(_dataset_info(one_agentic, rows = 40), tokenizer, monkeypatch)

    assert result["success"] is True
    assert len(result["dataset"]) == 39
    assert tokenizer.chat_template == OVERRIDE
    assert "Dropped 1 of 40 rows" in result["dropped_rows_warning"]


def test_a_separate_eval_split_renders_with_the_template_training_chose(monkeypatch):
    tokenizer = _TemplatedTokenizer()

    train = _format(_dataset_info(_agentic_convo), tokenizer, monkeypatch)
    evaluation = _format(_dataset_info(_plain_convo), tokenizer, monkeypatch)

    assert all(text.startswith(f"[{OWN}]") for text in train["dataset"]["text"])
    assert all(text.startswith(f"[{OWN}]") for text in evaluation["dataset"]["text"])
    assert tokenizer.chat_template == OWN


def test_an_eval_split_does_not_move_the_template_training_chose(monkeypatch):
    tokenizer = _TemplatedTokenizer()

    train = _format(_dataset_info(_plain_convo), tokenizer, monkeypatch)
    evaluation = _format(_dataset_info(_agentic_convo), tokenizer, monkeypatch)

    assert all(text.startswith(f"[{OVERRIDE}]") for text in train["dataset"]["text"])
    assert evaluation["success"] is False
    assert "Chat template failed on all 8 rows" in evaluation["errors"][0]
    assert tokenizer.chat_template == OVERRIDE


def test_fallback_restores_the_template_on_a_processor_and_its_tokenizer():
    class _Processor(_TemplatedTokenizer):
        def __init__(self):
            super().__init__()
            self.tokenizer = _TemplatedTokenizer()

    processor = _Processor()
    processor.chat_template = OVERRIDE
    processor.tokenizer.chat_template = OVERRIDE
    dataset = Dataset.from_dict({"messages": [_agentic_convo(i) for i in range(4)]})

    note = chat_templates.keep_renderable_chat_template(processor, dataset, "messages", OWN)

    assert note
    assert processor.chat_template == OWN
    assert processor.tokenizer.chat_template == OWN
