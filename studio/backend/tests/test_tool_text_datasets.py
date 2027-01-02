# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Rows that write tools, calls and results as tagged text must reach the template as real tool turns."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from datasets import Dataset

from utils.datasets import apply_chat_template_to_dataset, format_and_template_dataset
from utils.datasets import chat_templates, tool_text

_GEMMA4 = (
    Path(__file__).resolve().parent.parent / "assets" / "chat_templates" / "gemma-4.jinja"
).read_text(encoding = "utf-8")

_CATALOG = """
{%- if messages[0].role == 'system' %}{%- set system = messages[0].content %}{%- else %}{%- set system = '' %}{%- endif %}
{%- if system or tools %}{{- '<|im_start|>system\\n' + system }}
{%- if tools %}{{- '\\n# Tools' }}{%- for tool in tools %}{{- '\\n' + tool | tojson }}{%- endfor %}{%- endif %}
{{- '<|im_end|>\\n' }}{%- endif %}
"""
_TURNS = """
{%- for message in messages %}
{%- if message.role in ('user', 'assistant') %}
{{- '<|im_start|>' + message.role + '\\n' + (message.content or '') }}
{%- for call in message.tool_calls or [] %}CALL{%- endfor %}
{{- '<|im_end|>\\n' }}
{%- elif message.role == 'tool' %}
{%- if loop.previtem.role != 'tool' %}{{- '<|im_start|>user' }}{%- endif %}
{{- '\\n<tool_response>\\n' + message.content + '\\n</tool_response>' }}
{%- if loop.last or loop.nextitem.role != 'tool' %}{{- '<|im_end|>\\n' }}{%- endif %}
{%- endif %}
{%- endfor %}
"""
_JSON_CALL = """
{%- if message.content or not loop.first %}{{- '\\n' }}{%- endif %}
{{- '<tool_call>\\n{"name": "' + call.function.name + '", "arguments": ' + call.function.arguments | tojson + '}\\n</tool_call>' }}
"""
_XML_CALL = """
{{- '<tool_call>\\n<function=' + call.function.name + '>' }}
{%- for key, value in call.function.arguments | items %}{{- '\\n<parameter=' + key + '>\\n' + value | string }}{%- endfor %}
{{- '\\n</function>\\n</tool_call>' }}
"""
# Tools, calls and results as Qwen3 and as Qwen3.5 write them, and a template that knows no tools at all.
_QWEN3 = _CATALOG + _TURNS.replace("CALL", _JSON_CALL)
_QWEN35 = _CATALOG + _TURNS.replace("CALL", _XML_CALL)
# As gpt-oss: the text before an earlier call is left out, and a result needs a call before it.
_STRICT = _QWEN35.replace(
    "(message.content or '')", "('' if message.tool_calls else message.content)"
).replace(
    "{%- if loop.previtem.role != 'tool' %}",
    "{%- if loop.previtem.role != 'tool' %}{%- if not loop.previtem.tool_calls %}"
    "{{- raise_exception('no call') }}{%- endif %}",
)
_NO_TOOLS = (
    "{%- for message in messages %}{{- '[' + message.role + ']' + message.content }}{%- endfor %}"
)

_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "weather",
            "description": "Weather of one city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "City"}},
            },
        },
    }
]
_BEFORE = (
    "You are a function calling AI model. You are provided with function signatures within <tools> </tools> XML tags. "
    "You may call one or more functions to assist with the user query. "
    "Don't make assumptions about what values to plug into functions."
)
_AFTER = (
    "\nFor each function call return a json object with function name and arguments within <tool_call> </tool_call> "
    "tags with the following schema:\n<tool_call>\n"
    '{"name": <function-name>, "arguments": <args-dict>}\n</tool_call>\n'
)
_SCHEMA = "{'title': 'FunctionCall', 'type': 'object', 'required': ['arguments', 'name']}"
_WORDINGS = [
    (_BEFORE + "\n", _AFTER),
    (
        _BEFORE.replace("<tools> <", "<tools><").replace("tags. You", "tags.You")
        + "Here are the available tools:",
        f"Use the following pydantic model json schema for each tool call you will make: {_SCHEMA}For each function "
        "call return a json object with function name and arguments within <tool_call></tool_call> XML tags as "
        "follows:\n<tool_call>\n{tool_call}\n</tool_call>",
    ),
    (
        _BEFORE.replace(
            "Don't",
            "If available tools are not relevant in assisting with user query, just respond in natural "
            "conversational language. Don't",
        )
        + " After calling & executing the functions, you will be provided with function results within "
        "<tool_response> </tool_response> XML tags. Here are the available tools:\n",
        "\nFor each function call return a JSON object, with the following pydantic model json schema for each:\n"
        f"{_SCHEMA}\nEach function call should be enclosed within <tool_call> </tool_call> XML tags.\nExample:\n"
        "<tool_call>\n{'name': <function-name>,'arguments': <args-dict>}\n</tool_call>",
    ),
    (
        _BEFORE + " Here are the available tools:\n",
        "\nFor each function call return a JSON object, with the following pydantic model json schema:\n"
        f"{_SCHEMA}\nEach function call should be enclosed within <tool_call> </tool_call> XML tags.\n"
        "<tool_call>\n{'arguments': <args-dict>, 'name': <function-name>}\n</tool_call>\n\n",
    ),
]


class _Tokenizer:
    eos_token = ""

    def __init__(self, template):
        self.chat_template = template
        self.renders = 0

    def apply_chat_template(
        self,
        conversation,
        tokenize = False,
        tools = None,
        **_kwargs,
    ):
        jinja2 = pytest.importorskip("jinja2")
        sandbox = pytest.importorskip("jinja2.sandbox")

        def _raise(message):
            raise jinja2.exceptions.TemplateError(message)

        self.renders += 1
        env = sandbox.ImmutableSandboxedEnvironment(
            trim_blocks = True, lstrip_blocks = True, extensions = ["jinja2.ext.loopcontrols"]
        )
        env.filters["tojson"] = lambda value, **opts: json.dumps(value, ensure_ascii = False)
        env.globals["raise_exception"] = _raise
        return env.from_string(self.chat_template).render(
            messages = conversation, tools = tools, add_generation_prompt = False, bos_token = ""
        )


def _call(city):
    return '<tool_call>\n{"name": "weather", "arguments": {"city": %s}}\n</tool_call>' % json.dumps(
        city
    )


def _turns(
    system = None,
    answer = None,
    results = ("12", "17"),
):
    turns = [
        ("human", "Compare Oslo and Rome."),
        ("gpt", answer or _call("Oslo") + "\n" + _call("Rome") + "\n"),
        ("tool", "\n".join(f"<tool_response>\n{result}\n</tool_response>" for result in results)),
        ("gpt", "Rome is warmer.\n"),
    ]
    return [("system", system), *turns] if system else turns


def _hermes(before = _WORDINGS[0][0], after = _WORDINGS[0][1]):
    return f"{before}<tools>\n{json.dumps(_TOOLS)}\n</tools>{after}"


def _native(
    system = None,
    text = "",
    cities = ("Oslo", "Rome"),
):
    calls = [
        {
            "id": f"call{number:05d}",
            "type": "function",
            "function": {"name": "weather", "arguments": {"city": city}},
        }
        for number, city in enumerate(cities, 1)
    ]
    turns = [
        {"role": "user", "content": "Compare Oslo and Rome."},
        {"role": "assistant", "content": text, "tool_calls": calls},
        *(
            {"role": "tool", "content": result, "tool_call_id": call["id"], "name": "weather"}
            for call, result in zip(calls, ("12", "17"))
        ),
        {"role": "assistant", "content": "Rome is warmer."},
    ]
    return [{"role": "system", "content": system}, *turns] if system else turns


def _texts(
    rows,
    template,
    tools = _TOOLS,
    tokenizer = None,
):
    rows = [
        {
            "conversations": [{"from": role, "value": text} for role, text in row],
            **({"tools": json.dumps(tools)} if tools else {}),
        }
        for row in rows
    ]
    result = format_and_template_dataset(
        Dataset.from_list(rows),
        model_name = "unit-test/unmapped-model",
        tokenizer = tokenizer or _Tokenizer(template),
        num_proc = 1,
    )
    assert result["success"], result["errors"]
    return result["dataset"]["text"]


@pytest.mark.parametrize("template", [_QWEN3, _QWEN35, _GEMMA4], ids = ["qwen3", "qwen3.5", "gemma4"])
@pytest.mark.parametrize("before, after", _WORDINGS)
def test_hermes_row_trains_the_templates_own_tool_format(template, before, after):
    (text,) = _texts([_turns(_hermes(before, after))], template)

    assert text == _Tokenizer(template).apply_chat_template(_native(), tools = _TOOLS)
    assert text.count("Weather of one city") == 1


def test_own_instructions_and_text_before_a_call_are_kept():
    before, after = _WORDINGS[2]
    system = _hermes("Answer in Norwegian.\n\n" + before, after + "\nNever guess.")
    answer = "<think>\nTwo cities.\n</think>\n" + _call("Oslo") + "\n" + _call("Rome")
    (text,) = _texts([_turns(system, answer)], _QWEN35)

    assert text == _Tokenizer(_QWEN35).apply_chat_template(
        _native("Answer in Norwegian.\n\nNever guess.", "<think>\nTwo cities.\n</think>"),
        tools = _TOOLS,
    )


@pytest.mark.parametrize(
    "system, answer",
    [
        (_hermes("You help in a shop. Tools: "), None),
        (_hermes(), '<tool_call>\n{"name": "weather", "arguments": {broken}}\n</tool_call>'),
        (_hermes(), _call("Oslo") + "\nOslo first, then Rome."),
    ],
    ids = ["other-wording", "broken-call", "text-after-call"],
)
def test_row_that_cannot_be_converted_keeps_its_text_with_one_catalog(system, answer):
    (text,) = _texts([_turns(system, answer)], _QWEN3)

    assert system in text
    assert (answer or _call("Rome")) in text
    assert text.count("Weather of one city") == 1
    assert text.count("<tool_response>") == 2


@pytest.mark.parametrize("template", [_GEMMA4, _STRICT], ids = ["gemma4", "strict"])
def test_results_after_a_call_that_stays_text_are_not_lost(template):
    answer = _call("Oslo") + "\n" + _call("Rome") + "\nOslo first."
    row = _turns(_hermes("You help in a shop. Tools: "), answer)
    row.insert(4, ("tool", "raw result"))
    (text,) = _texts([row], template)

    assert "Oslo first." in text
    assert (
        "user\n<tool_response>\n12\n</tool_response>\n<tool_response>\n17\n</tool_response>\n"
        "<tool_response>\nraw result\n</tool_response><" in text
    )


def test_catalog_that_differs_from_the_tools_column_is_kept():
    tools = json.loads(json.dumps(_TOOLS))
    tools[0]["function"]["parameters"]["properties"] = {"zip_code": {"type": "string"}}
    (text,) = _texts([_turns(_hermes())], _QWEN3, tools = tools)

    assert _hermes() in text
    assert "zip_code" in text


def test_nulls_do_not_make_a_catalog_differ():
    tools = json.loads(json.dumps(_TOOLS))
    tools[0]["function"]["parameters"]["properties"]["city"]["default"] = None
    (text,) = _texts([_turns(_hermes())], _QWEN3, tools = tools)

    assert text.count("Weather of one city") == 1


def test_indentation_of_an_answer_is_kept():
    row = [*_turns(_hermes())[:-1], ("gpt", "    print(12)\n")]
    (text,) = _texts([row], _QWEN35)

    assert "<|im_start|>assistant\n    print(12)<|im_end|>" in text


def test_results_in_separate_turns_are_paired_with_their_calls():
    turns = tool_text._as_tool_turns(
        [
            {
                "role": "assistant",
                "content": _call("Oslo") + _call("Rome").replace("weather", "time"),
            },
            {"role": "tool", "content": "12"},
            {"role": "tool", "content": "<tool_response>\n17\n</tool_response>"},
        ]
    )

    assert [(turn["tool_call_id"], turn["name"], turn["content"]) for turn in turns[1:]] == [
        ("call00001", "weather", "12"),
        ("call00002", "time", "17"),
    ]


def test_text_after_the_format_example_on_the_same_line_is_kept():
    after = "".join(_AFTER.splitlines()) + " Never guess. <tool_call>{x}</tool_call> is one call."
    system = _hermes(after = after)
    (text,) = _texts([_turns(system)], _QWEN35)

    assert "Never guess. <tool_call>{x}</tool_call> is one call." in text


def test_hostile_prompt_is_read_in_linear_time():
    schema = "{}For each function call return a json object, with the following pydantic model json schema: "
    end = "{}Each function call should be enclosed within <tool_call></tool_call> XML tags.<tool_call>"
    after = "Use the following pydantic model json schema for each tool call you will make: "
    # A subprocess: a regex that backtracks cannot be interrupted.
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); from utils.datasets import tool_text; "
        f"tool_text._AFTER_CATALOG.match({after!r} + ({schema!r} + {end!r}) * 20000)"
    )
    backend = str(Path(__file__).resolve().parent.parent)
    subprocess.run([sys.executable, "-c", code, backend], check = True, timeout = 120)


def test_row_without_a_tools_column_gets_no_second_result_tag():
    (text,) = _texts([_turns(_hermes())], _QWEN3, tools = None)

    assert _hermes() in text
    assert (
        "<|im_start|>user\n<tool_response>\n12\n</tool_response>\n<tool_response>\n17\n</tool_response><|im_end|>"
        in text
    )


def test_tagged_calls_without_a_catalog_follow_the_template():
    (own,) = _texts([_turns()], _QWEN35)
    (json_calls,) = _texts([_turns()], _QWEN3)

    assert own == _Tokenizer(_QWEN35).apply_chat_template(_native(), tools = _TOOLS)
    assert _call("Oslo") + "\n" + _call("Rome") + "\n<|im_end|>" in json_calls


def test_strict_template_trains_the_calls_even_if_it_drops_earlier_reasoning():
    answer = "<think>\nTwo cities.\n</think>\n" + _call("Oslo") + "\n" + _call("Rome")
    (text,) = _texts([_turns(_hermes(), answer)], _STRICT)

    assert text == _Tokenizer(_STRICT).apply_chat_template(_native(), tools = _TOOLS)


def test_call_arguments_written_as_a_json_string_are_read():
    answer = (
        '<tool_call>\n{"name": "weather", "arguments": "{\\"city\\": \\"Oslo\\"}"}\n</tool_call>\n'
        + _call("Rome")
    )
    (text,) = _texts([_turns(_hermes(), answer)], _QWEN35)

    assert text == _Tokenizer(_QWEN35).apply_chat_template(_native(), tools = _TOOLS)


def test_template_without_tools_still_gets_the_text():
    row = _turns(_hermes())
    roles = {"human": "user", "gpt": "assistant"}

    assert _texts([row], _NO_TOOLS) == [
        "".join(f"[{roles.get(role, role)}]{text}" for role, text in row)
    ]


def test_own_template_is_kept_when_only_it_renders_the_tools():
    # As Mistral v0.3, whose template in Unsloth knows neither tools nor their results.
    tokenizer = _Tokenizer(
        "{%- for message in messages %}{%- if message.role == 'tool' %}{{- raise_exception('no tools') }}"
        "{%- endif %}{{- message.content }}{%- endfor %}"
    )
    roles = {"human": "user", "gpt": "assistant"}
    rows = [
        {
            "messages": [
                {"role": roles.get(role, role), "content": text}
                for role, text in _turns(_hermes(), answer)
            ],
            "tools": json.dumps(_TOOLS),
        }
        for answer in (None, _call("Oslo") + "\nOslo first.")
    ]

    assert chat_templates.keep_renderable_chat_template(
        tokenizer, Dataset.from_list(rows), "messages", _STRICT
    )
    assert tokenizer.chat_template == _STRICT


def test_rows_without_tool_text_are_unchanged():
    turns = [("system", "Use <b>."), ("human", "Hi"), ("gpt", "Hello \n")]

    assert _texts([turns], _QWEN3) == [
        _Tokenizer(_QWEN3).apply_chat_template(
            [
                {"role": "system", "content": "Use <b>."},
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello \n"},
            ],
            tools = _TOOLS,
        )
    ]


def test_one_probe_answers_for_all_rows_of_a_shape(monkeypatch):
    monkeypatch.setattr(tool_text, "_SHAPES", {})
    row = {
        "messages": [
            {"role": {"human": "user", "gpt": "assistant"}.get(role, role), "content": text}
            for role, text in _turns(_hermes())
        ],
        "tools": json.dumps(_TOOLS),
    }
    renders = []
    for count in (1, 41):
        tokenizer = _Tokenizer(_QWEN3)
        info = {
            "dataset": Dataset.from_list([row] * count),
            "detected_format": "chatml_messages",
            "final_format": "chatml_messages",
            "chat_column": "messages",
            "is_standardized": True,
        }
        assert apply_chat_template_to_dataset(info, tokenizer, num_proc = 1)["success"]
        renders.append(tokenizer.renders)

    assert renders[1] - renders[0] <= 40
