# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.


import ast
import copy
import functools
import importlib
import importlib.util
import json
import os
import types
from pathlib import Path

import pytest

pytest.importorskip("transformers")
from tokenizers import Tokenizer, models  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
_MODULES = (
    "transformers.utils.chat_template_utils",
    "transformers.tokenization_utils_base",
    "transformers.processing_utils",
)
TRAINED_CALL = 'call:get_weather{city:<|"|>Paris<|"|>,days:3}'


def _load_import_fixes():
    path = os.environ.get("UNSLOTH_IMPORT_FIXES", str(REPO / "unsloth" / "import_fixes.py"))
    spec = importlib.util.spec_from_file_location("unsloth_import_fixes_gemma4_args", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _template(name):
    path = REPO / "unsloth" / "chat_templates.py"
    for node in ast.parse(path.read_text(encoding = "utf-8")).body:
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) == name for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(name)


@pytest.fixture
def fixed():
    saved = {name: importlib.import_module(name).render_jinja_template for name in _MODULES}
    # conftest imports unsloth, which may already have patched these: start from upstream's.
    for name, function in saved.items():
        while getattr(function, "_unsloth_patched_gemma4_tool_arguments", False):
            function = function.__wrapped__
        importlib.import_module(name).render_jinja_template = function
    fixes = _load_import_fixes()
    fixes.fix_gemma4_string_tool_arguments()
    yield fixes
    for name, original in saved.items():
        importlib.import_module(name).render_jinja_template = original


def _tokenizer(chat_template):
    vocab = {"<unk>": 0, "<bos>": 1, "<eos>": 2}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>")),
        bos_token = "<bos>",
        eos_token = "<eos>",
        unk_token = "<unk>",
    )
    tokenizer.chat_template = chat_template
    return tokenizer


def _messages(arguments):
    return [
        {"role": "user", "content": "Weather in Paris?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"type": "function", "function": {"name": "get_weather", "arguments": arguments}}
            ],
        },
        {"role": "tool", "content": "sunny"},
        {"role": "assistant", "content": "It is sunny."},
    ]


def _render(template, arguments):
    return _tokenizer(template).apply_chat_template(_messages(arguments), tokenize = False)


@pytest.mark.parametrize("name", ["gemma4_template", "gemma4_thinking_template"])
def test_json_string_arguments_render_like_a_dict(fixed, name):
    template = _template(name)
    string_render = _render(template, '{"days": 3, "city": "Paris"}')
    assert string_render == _render(template, {"city": "Paris", "days": 3})
    assert TRAINED_CALL in string_render


def test_batched_render_and_input_untouched(fixed):
    template = _template("gemma4_template")
    conversation = _messages('{"city": "Paris", "days": 3}')
    before = copy.deepcopy(conversation)
    rendered = _tokenizer(template).apply_chat_template(
        [conversation, conversation], tokenize = False
    )
    assert all(TRAINED_CALL in r for r in rendered)
    assert conversation == before


@pytest.mark.parametrize(
    "name, field", [("llama31_template", "parameters"), ("qwen25_template", "arguments")]
)
def test_tool_call_renders_a_json_object(fixed, name, field):
    arguments = {"city": "Paris", "options": {"days": 3, "alerts": True, "units": None}}
    tools = [
        {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}
    ]
    batch = [_messages(json.dumps(arguments)), _messages(arguments)]
    before = copy.deepcopy(batch)
    string_render, dict_render = _tokenizer(_template(name)).apply_chat_template(
        batch, tools = tools, tokenize = False
    )
    start = string_render.rindex('{"name": "get_weather", "')
    call, _ = json.JSONDecoder().raw_decode(string_render, start)
    assert call[field] == arguments
    assert string_render == dict_render
    assert batch == before


def test_qwen3_preserves_argument_string_formatting(fixed):
    arguments = '{"city":"Paris"}'
    assert arguments in _render(_template("qwen3_instruct_template"), arguments)


@pytest.mark.parametrize("name", ["gemma4_template", "llama31_template", "qwen25_template"])
@pytest.mark.parametrize(
    "arguments", ["not-json", "[1, 2]", '{"city": ', "[" * 100000 + "]" * 100000]
)
def test_non_object_strings_render_as_before(fixed, arguments, name):
    template = _template(name)
    patched = _render(template, arguments)
    for module_name in _MODULES:
        module = importlib.import_module(module_name)
        module.render_jinja_template = module.render_jinja_template.__wrapped__
    assert patched == _render(template, arguments)


def test_other_templates_are_not_touched(fixed):
    template = (
        "{% for m in messages %}{% for c in m.tool_calls or [] %}"
        "{{ c.function.arguments is string }}|{{ c.function.arguments }}{% endfor %}{% endfor %}"
    )
    assert _render(template, '{"city": "Paris"}') == 'True|{"city": "Paris"}'


_CALLS = (
    "{% for m in messages %}{% for c in m.tool_calls or [] %}"
    "{% set c = c.function if c.function is defined else c %}<{{ c.name }}"
)
_END = ">{% endfor %}{% endfor %}"
_PAIRS = "{% for k, v in c.arguments|items %} {{ k }}={{ v }}{% endfor %}"
MISREADS = {
    "drops": _CALLS + "{% if c.arguments is mapping %}" + _PAIRS + "{% endif %}" + _END,
    "raises": _CALLS
    + "{% if c.arguments is string %}{{ raise_exception('not an object') }}{% endif %}"
    + _PAIRS
    + _END,
    "iterates": _CALLS + _PAIRS + _END,
    "encodes twice": _CALLS + " {{ c.arguments | tojson }}" + _END,
}


@pytest.mark.parametrize("how", MISREADS)
def test_any_template_that_expects_an_object_gets_one(fixed, how):
    template = MISREADS[how]
    arguments = {"city": "Paris", "days": 3}
    expected = _render(template, arguments)
    assert "Paris" in expected
    assert _render(template, json.dumps(arguments)) == expected


def test_a_call_without_the_function_level(fixed):
    template = MISREADS["drops"]
    messages = _messages(None)
    messages[1]["tool_calls"] = [{"name": "get_weather", "arguments": '{"city": "Paris"}'}]
    before = copy.deepcopy(messages)
    rendered = _tokenizer(template).apply_chat_template(messages, tokenize = False)
    assert rendered == "<get_weather city=Paris>"
    assert messages == before


def test_conversation_objects_render(fixed):
    render = importlib.import_module(_MODULES[0]).render_jinja_template
    conversation = types.SimpleNamespace(messages = _messages('{"city": "Paris"}'))
    rendered = render([conversation], chat_template = MISREADS["drops"])
    assert (rendered[0] if isinstance(rendered, tuple) else rendered) == [
        "<get_weather city=Paris>"
    ]
    assert conversation.messages == _messages('{"city": "Paris"}')


@pytest.mark.parametrize(
    "template",
    [
        _CALLS + " {{ c.arguments if c.arguments is string else c.arguments | tojson }}" + _END,
        _CALLS + "{{ ' ' + c.arguments }}" + _END,
    ],
)
def test_a_template_that_reads_strings_keeps_them(fixed, template):
    assert _render(template, '{"city":"Paris"}') == '<get_weather {"city":"Paris"}>'


def test_only_string_arguments_are_looked_at(fixed, monkeypatch):
    def fail(*args):
        raise AssertionError("rendered a sample call without need")

    monkeypatch.setattr(fixed, "_template_misreads_string_arguments", fail)
    template = MISREADS["drops"]
    assert _render(template, {"city": "Paris"}) == "<get_weather city=Paris>"
    assert _render(template, "not-json") == "<get_weather>"
    plain = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    assert _tokenizer(template).apply_chat_template(plain, tokenize = False) == ""


def _tool(name, required, **properties):
    parameters = {"type": "object", "properties": properties, "required": required}
    return {"type": "function", "function": {"name": name, "parameters": parameters}}


def _calling(name, arguments):
    messages = _messages(arguments)
    messages[1]["tool_calls"][0]["function"]["name"] = name
    return messages


_TEXT, _NULLABLE = {"type": "string"}, {"type": ["string", "null"]}
_NOTE = {"type": "object", "properties": {"note": _NULLABLE}, "required": ["note"]}
_TOOLS = [
    _tool("weather", ["city"], city = _TEXT, days = {"type": "integer", "default": None}),
    _tool(
        "setting",
        ["key"],
        key = _TEXT,
        default = _TEXT,
        filter = {"type": "object", "properties": {"note": _TEXT}},
    ),
    _tool("order", ["note"], items = {"type": "array", "items": {"type": "object"}}, note = _NULLABLE),
    _tool("search", ["filter"], filter = {"anyOf": [_NOTE, {"type": "null"}]}),
]
_WRITTEN_CALLS = [
    ("weather", {"city": "Paris"}),
    ("setting", {"key": "theme", "filter": {}}),
    ("order", {"items": [{"sku": "a1"}, {"count": 2}], "note": None}),
    ("search", {"filter": {"note": None}}),
    ("lights_off", {}),
]


@pytest.mark.parametrize("name", ["gemma4_template", "qwen25_template", "qwen3_template"])
@pytest.mark.parametrize("tools_in_dataset", [True, "as JSON text", False])
def test_dataset_rows_render_as_they_were_written(fixed, name, tools_in_dataset):
    # datasets gives every definition and call the parameters of all the tools, None where it had none.
    lights_off = _tool("lights_off", [])
    if not tools_in_dataset:
        del lights_off["function"]["parameters"]
    tools = [*_TOOLS, lights_off]
    stored = [json.dumps(tool) for tool in tools] if tools_in_dataset == "as JSON text" else tools
    rows = [{"messages": _calling(*call), "tools": stored} for call in _WRITTEN_CALLS]
    render = functools.partial(_tokenizer(_template(name)).apply_chat_template, tokenize = False)
    for row, written in zip(pytest.importorskip("datasets").Dataset.from_list(rows), rows):
        row_tools = row["tools"] if tools_in_dataset else tools
        before = copy.deepcopy((row["messages"], row_tools))
        assert render(row["messages"], tools = row_tools) == render(written["messages"], tools = tools)
        assert (row["messages"], row_tools) == before


_ROWS = _tool("rows", ["table"], table = _TEXT, limit = _NULLABLE)
_OPEN = _tool("rows", ["table"], table = _TEXT)
_OPEN["function"]["parameters"]["additionalProperties"] = {}
_FREE = {"type": "function", "function": {"name": "rows"}}
_FREE["function"]["parameters"] = {"type": "object", "additionalProperties": True}


@pytest.mark.parametrize(
    "tools",
    [
        [_ROWS],
        [
            _tool("rows", ["table"], table = _TEXT, limit = _NULLABLE, city = None),
            _tool("weather", ["city"], table = None, limit = None, city = _TEXT),
        ],
        [_OPEN],
        [_FREE, _tool("list", [], limit = _TEXT)],
        [_tool("weather", [], limit = _NULLABLE)],
    ],
    ids = [
        "its own parameter",
        "arguments not from the dataset",
        "open schema",
        "open schema without properties",
        "unknown tool",
    ],
)
def test_nulls_the_author_wrote_stay(fixed, tools):
    # An SDK export has None in its definitions, and some templates print those fields unchecked.
    tools = [{**t, "function": {"description": None, **t["function"]}} for t in tools]
    render = importlib.import_module(_MODULES[0]).render_jinja_template
    template = MISREADS["encodes twice"] + (
        "{% for tool in tools %}{{ tool.function.description | tojson }}{% endfor %}"
    )
    messages = _calling("rows", {"table": "orders", "limit": None})
    expected = render.__wrapped__([messages], tools, None, template)
    assert '"limit": null' in str(expected)
    assert render([messages], tools, None, template) == expected
    assert render([messages], tools = tools, chat_template = template) == expected


def test_a_tool_without_parameters_stays_without(fixed):
    lights_off = {"type": "function", "function": {"name": "lights_off"}}
    render = functools.partial(
        _tokenizer(_template("qwen3_template")).apply_chat_template,
        _calling("lights_off", {}),
        tokenize = False,
    )
    filled, written = (
        [lights_off, _tool("weather", ["city"], city = _TEXT, **null)]
        for null in ({"table": None}, {})
    )
    assert render(tools = filled) == render(tools = written)


@pytest.mark.parametrize("parameters", [{}, {"parameters": None}, {"parameters": {}}])
def test_calls_of_a_tool_without_parameters_lose_every_null(fixed, parameters):
    # The row lists only this tool: nothing in it names the parameters of the other rows' tools.
    lights_off = {"type": "function", "function": {"name": "lights_off", **parameters}}
    render = functools.partial(
        _tokenizer(_template("qwen3_template")).apply_chat_template,
        tools = [lights_off],
        tokenize = False,
    )
    assert render(_calling("lights_off", {"city": None})) == render(_calling("lights_off", {}))


def test_literal_values_in_a_definition_stay(fixed):
    literal = {"timezone": None}
    when = {"type": "object", "default": literal, "enum": [literal, None], "examples": [literal]}
    tool = _tool("plan", [], when = when, default = {"type": "string", "enum": None}, city = None)
    _, (cleaned,) = fixed._without_dataset_nulls([[]], [tool])
    assert cleaned == _tool("plan", [], when = when, default = _TEXT)


def test_nothing_is_rebuilt_without_nulls(fixed, monkeypatch):
    def rebuilt(*_):
        raise AssertionError("rebuilt")

    monkeypatch.setattr(fixed, "_without_left_out", rebuilt)
    monkeypatch.setattr(fixed, "_with_clean_parameters", rebuilt)
    conversations = [_calling("weather", {"city": "Paris"})]
    result, tools = fixed._without_dataset_nulls(conversations, _TOOLS)
    assert result is conversations and tools is _TOOLS


def test_tools_given_as_functions(fixed):
    def weather(city: str):
        """Weather of a city.

        Args:
            city: Its name.
        """

    def joke(topic: str):
        """A joke.

        Args:
            topic: What it is about.
        """

    render = functools.partial(
        _tokenizer(_template("qwen3_template")).apply_chat_template,
        tools = [weather, joke],
        tokenize = False,
    )
    filled, written = (
        _calling("weather", {"city": "Paris", **null}) for null in ({"topic": None}, {})
    )
    assert render(filled) == render(written)
    positional = importlib.import_module(_MODULES[0]).render_jinja_template
    template = MISREADS["encodes twice"] + "{{ tools | tojson }}"
    assert positional([filled], [weather, joke], None, template) == positional(
        [written], [weather, joke], None, template
    )


def _weather_schema():
    return {
        "name": "weather",
        "description": "The forecast",
        "parameters": {"type": "object", "properties": {"unit": {"default": None}}},
    }


@pytest.mark.parametrize("form", ["flat", "typed", "function", "wrapped"])
def test_individually_serialized_tools(fixed, form):
    schema = _weather_schema()
    wrapped = {"type": "function", "function": schema}
    second = {"type": "function", "function": {"name": "forecast"}}
    serialized = {
        "flat": schema,
        "typed": {"type": "function", **schema},
        "function": {"function": schema},
        "wrapped": wrapped,
    }
    tools = [json.dumps(serialized[form]), json.dumps(second)]
    before = list(tools)
    tokenizer = _tokenizer("{{ tools | tojson }}")
    messages = [{"role": "user", "content": "Weather?"}]
    results = tokenizer.apply_chat_template([messages, messages], tools = tools, tokenize = False)
    assert [json.loads(s) for s in results] == [[wrapped, second]] * 2
    assert tools == before


def test_serialized_schema_positional_tools_and_mixed_list(fixed):
    render = importlib.import_module(_MODULES[0]).render_jinja_template
    existing = {"type": "function", "function": {"name": "existing"}}
    tools = [existing, json.dumps(_weather_schema())]
    before = copy.deepcopy(tools)
    result = render([[{"role": "user", "content": "Test"}]], tools, None, "{{ tools | tojson }}")
    text = (result[0] if isinstance(result, tuple) else result)[0]
    assert json.loads(text) == [existing, {"type": "function", "function": _weather_schema()}]
    assert tools == before


@pytest.mark.parametrize("bad", ["no", "null", "[]", "{}", '{"function": null}', "[" * 5000])
def test_invalid_serialized_tool_still_raises(fixed, bad):
    tokenizer = _tokenizer("{{ tools | tojson }}")
    with pytest.raises(ValueError, match = "Tools should either"):
        tokenizer.apply_chat_template(
            [{"role": "user", "content": "Test"}],
            tools = [json.dumps(_weather_schema()), bad],
            tokenize = False,
        )


@pytest.mark.parametrize("encoded", [False, True])
def test_flat_tools_render_where_the_template_reads_function(fixed, encoded):
    # {"name", "parameters"} without the function wrapper, as many datasets store their tools.
    tools = [_weather_schema(), {"name": "forecast"}]
    wrapped = [{"type": "function", "function": tool} for tool in tools]
    given = [json.dumps(tool) for tool in tools] if encoded else tools
    before = copy.deepcopy(given)
    tokenizer = _tokenizer("{% for tool in tools %}{{ tool.function.name.upper() }} {% endfor %}")
    messages = [{"role": "user", "content": "Test"}]
    render = functools.partial(tokenizer.apply_chat_template, messages, tokenize = False)
    assert render(tools = given) == render(tools = wrapped) == "WEATHER FORECAST "
    assert given == before


def test_other_template_errors_stay(fixed):
    from jinja2.exceptions import UndefinedError

    tokenizer = _tokenizer("{{ tools[0].missing.field }}")
    messages = [{"role": "user", "content": "Test"}]
    for tools in ([_weather_schema()], [{"type": "function", "function": _weather_schema()}]):
        with pytest.raises(UndefinedError):
            tokenizer.apply_chat_template(messages, tools = tools, tokenize = False)


def test_native_tools_are_not_rewritten(fixed):
    def weather(city: str):
        """Get the forecast.

        Args:
            city: The city name.
        """
        return city

    tokenizer = _tokenizer("{{ tools | tojson }}")
    tools = [_weather_schema(), weather]
    messages = [{"role": "user", "content": "Test"}]
    rendered = json.loads(tokenizer.apply_chat_template(messages, tools = tools, tokenize = False))
    assert rendered[0] == _weather_schema()
    assert rendered[1]["function"]["name"] == "weather"
    assert tools == [_weather_schema(), weather]


def test_every_import_site_patched_once(fixed):
    fixed.fix_gemma4_string_tool_arguments()
    wrappers = {importlib.import_module(name).render_jinja_template for name in _MODULES}
    assert len(wrappers) == 1
    (wrapper,) = wrappers
    assert getattr(wrapper, "_unsloth_patched_gemma4_tool_arguments", False)
    assert not getattr(wrapper.__wrapped__, "_unsloth_patched_gemma4_tool_arguments", False)
