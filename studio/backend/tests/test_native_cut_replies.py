# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import re

import pytest

from core.inference import safetensors_agentic, tools
from core.inference.context_refusal import ContextBudgetExceeded
from core.inference.cut_replies import CutReplies, _closed, _half_written
from core.inference.orchestrator import InferenceOrchestrator
from core.inference.tool_call_parser import (
    bare_calls_alone,
    MAX_ACT_REPROMPTS,
    continue_after_length_message,
    parse_tool_calls_from_text,
)
from core.inference.tool_loop_controller import TRUNCATED_TOOL_TURN_MESSAGE, unrun_calls_card

_LINES = [f'<p class="row{n}">row {n} \u2600 "quoted" \\ done</p>' for n in range(400)]
_PAGE = "\n".join(["<!doctype html>", *_LINES, "</html>"])
_THOUGHT = " ".join(f"idea{n}" for n in range(1600))
_THINKS = f"<think>{_THOUGHT}</think>\n\n"
# Few functions, each long enough for an outline of them all to be short.
_LONG = "".join(
    f"def step_{n}(value):\n"
    + "".join(f"    value = value + {n} * {k}  # one more line\n" for k in range(26))
    + "    return value\n\n\n"
    for n in range(14)
)
_GO_ON = continue_after_length_message()
_NOTES = "Ideas so far hold; the last ones are open."


def _tool(name):
    schema = {
        "type": "object",
        "properties": {"content": {"type": "string"}},
        "required": ["content"],
    }
    return {
        "type": "function",
        "function": {"name": name, "description": "Save a page.", "parameters": schema},
    }


_TOOL, _TERMINAL = _tool("save_page"), _tool("terminal")


def _json(value):
    return json.dumps(value, ensure_ascii = False)


def _text(value):
    return value if isinstance(value, str) else _json(value)


def _xml(name, arguments):
    values = "".join(
        f"<parameter={key}>\n{_text(value)}\n</parameter>\n" for key, value in arguments.items()
    )
    return f"<tool_call>\n<function={name}>\n{values}</function>\n</tool_call>"


def _gemma(value):
    if isinstance(value, str):
        return f'<|"|>{value}<|"|>'
    if isinstance(value, list):
        return "[" + ",".join(map(_gemma, value)) + "]"
    return "{" + ",".join(f"{key}:{_gemma(item)}" for key, item in value.items()) + "}"


_WRITES = {
    "json": lambda name, arguments: (
        f'<tool_call>\n{{"name": "{name}", "arguments": {_json(arguments)}}}\n</tool_call>'
    ),
    "xml": _xml,
    "gemma": lambda name, arguments: f"<|tool_call>call:{name}{_gemma(arguments)}<tool_call|>",
    "mistral": lambda name, arguments: f"[TOOL_CALLS]{name}[ARGS]{_json(arguments)}",
    "llama": lambda name, arguments: _json({"name": name, "parameters": arguments}),
    "keys": lambda name, arguments: (
        f"<tool_call>{name}\n"
        + "".join(
            f"<arg_key>{key}</arg_key>\n<arg_value>{_text(value)}</arg_value>\n"
            for key, value in arguments.items()
        )
        + "</tool_call>"
    ),
    "invoke": lambda name, arguments: (
        f'<minimax:tool_call>\n<invoke name="{name}">\n'
        + "".join(
            f'<parameter name="{key}">{_text(value)}</parameter>\n'
            for key, value in arguments.items()
        )
        + "</invoke>\n</minimax:tool_call>"
    ),
    "sections": lambda name, arguments: (
        f"<|tool_calls_section_begin|><|tool_call_begin|>functions.{name}:0"
        f"<|tool_call_argument_begin|>{_json(arguments)}<|tool_call_end|><|tool_calls_section_end|>"
    ),
    "fullwidth": lambda name, arguments: (
        f"<\uff5ctool\u2581calls\u2581begin\uff5c><\uff5ctool\u2581call\u2581begin\uff5c>{name}"
        f"<\uff5ctool\u2581sep\uff5c>{_json(arguments)}"
        "<\uff5ctool\u2581call\u2581end\uff5c><\uff5ctool\u2581calls\u2581end\uff5c>"
    ),
    "seed": lambda name, arguments: _xml(name, arguments).replace("tool_call>", "seed:tool_call>"),
    "python": lambda name, arguments: (
        f"<|tool_call_start|>[{name}("
        + ", ".join(f"{key}={_json(value)}" for key, value in arguments.items())
        + ")]<|tool_call_end|>"
    ),
}
_MARKED = [style for style in _WRITES if style != "llama"]
# The parser reads the open value of these.
_TAGGED = ("xml", "keys", "invoke", "seed")


def _call(
    style,
    content,
    name = "save_page",
):
    return _WRITES[style](name, {"content": content})


def _story(lines):
    return "\n".join(f"{n}. line {n} of the story" for n in range(lines))


def _tokens(text):
    return len(text) // 4


def _count(messages, tools = None):
    return sum(
        20
        + _tokens(str(message.get("content") or ""))
        + _tokens(str(message.get("reasoning_content") or ""))
        + _tokens(json.dumps(message.get("tool_calls") or ""))
        for message in messages
    ) + _tokens(json.dumps(tools or ""))


class _Writer:
    pieces = 200

    def __init__(
        self,
        replies,
        window,
        *,
        cut_as = {"finish_reason": "length"},
        drops_thoughts = False,
        notes = _NOTES,
        instead = (),
    ):
        self.replies, self.window, self.cut_as = list(replies), window, cut_as
        self.prompts, self.flags, self.caps, self.asked, self.notes = [], [], [], [], notes
        self.branches = []
        # What it writes instead of the rest of a reply, why it stops there, and whether it is done.
        self.instead = list(instead)
        self.engine = InferenceOrchestrator()
        self.engine.active_model_name = "m"
        self.engine.models["m"] = {
            "is_mlx": True,
            "context_length": window,
            "chat_template_info": {"template": "<think>"},
            "native_chat_template": "<think>",
            # Looked up already: that imports unsloth, which patches what later test files look at.
            "mapped_chat_template": None,
        }
        self.engine.count_chat_tokens = lambda messages, system = "", *a, **k: (
            _count(
                [{**m, "reasoning_content": None} for m in messages]
                if drops_thoughts
                else messages,
                k.get("tools"),
            ),
            "m",
        )
        self.engine.generate_chat_response = self.reply

    def reply(
        self,
        *,
        messages,
        stats_holder,
        max_new_tokens = None,
        **kwargs,
    ):
        prompt, last = _count(messages, kwargs.get("tools")), messages[-1]
        goes_on = last["role"] == "assistant" and not last.get("tool_calls")
        assert kwargs["continue_final_message"] is goes_on
        if goes_on and "The context is almost full" in last["content"]:
            assert prompt + max_new_tokens <= self.window
            self.asked.append(list(messages))
            if isinstance(self.notes, Exception):
                raise self.notes
            yield self.notes
            stats_holder["stats"] = {"usage": {"prompt_tokens": prompt, "completion_tokens": 12}}
            return
        self.prompts.append(list(messages))
        if last["role"] == "tool" and "did not run" in last["content"]:
            self.replies.pop(0)
        self.flags.append(kwargs.get("thought_goes_on"))
        self.caps.append(max_new_tokens)
        if goes_on and self.instead:
            said, finish, done = self.instead.pop(0)
            if said.startswith("@"):
                # Some lines of the rest first.
                at = self.replies[0].index(last["content"][-60:]) + 60
                own = self.replies[0][at : self.replies[0].index("\n", at + 300)]
                said = own + said[1:]
            yield said
            usage = {"prompt_tokens": prompt, "completion_tokens": _tokens(said)}
            stats_holder["stats"] = {"finish_reason": finish, "usage": usage}
            del self.replies[:done]
            return
        whole, at, opener = self.replies[0], 0, ""
        if goes_on or last["content"] == _GO_ON:
            shown = messages[-1 if goes_on else -2]["content"]
            at = whole.index(shown[-60:]) + len(shown[-60:])
            opener = "" if goes_on else "<think>"
        room = min(self.window - prompt, max_new_tokens or self.window)
        assert room > 0
        said = whole[at : at + 4 * room]
        cut = at + len(said) < len(whole)
        if not cut:
            self.replies.pop(0)
        for end in range(self.pieces, len(said) + self.pieces, self.pieces):
            yield opener + said[:end]
        stats_holder["stats"] = {
            **(self.cut_as if cut else {}),
            "usage": {"prompt_tokens": prompt, "completion_tokens": max(1, _tokens(said))},
        }

    def run(
        self,
        monkeypatch,
        asked = "Write page.html.",
        reply = None,
        **kwargs,
    ):
        ran = []
        if reply:
            self.engine.generate_chat_response = reply
        monkeypatch.setattr(
            "core.inference.tools.execute_tool",
            lambda _name, arguments, conversation_branch = None, **_: (
                self.branches.append(conversation_branch) or ran.append(arguments) or "ok"
            ),
        )
        options = {
            "messages": [{"role": "user", "content": asked}],
            "context_overflow": "truncate_oldest",
            "tools": [_TOOL],
            "max_tool_iterations": 4,
            "session_id": "cut",
            **kwargs,
        }
        self.events = list(
            self.engine.generate_chat_completion_with_tools(
                permission_mode = "off", sandbox_level = "low", **options
            )
        )
        return ran, [event["text"] for event in self.events if event.get("type") == "content"]


@pytest.mark.parametrize("window", [2048, 4096])
@pytest.mark.parametrize(
    "style, thought",
    [*((style, "") for style in _WRITES), *((style, _THINKS) for style in _MARKED)],
)
def test_a_cut_call_runs_whole(monkeypatch, window, style, thought):
    writer = _Writer([thought + _call(style, _PAGE), "Finished."], window)
    ran, shown = writer.run(monkeypatch)
    assert [call["content"].strip() for call in ran] == [_PAGE]
    assert len(writer.prompts) > 2 and shown[-1] == "Finished."
    # Nothing is said about the call: each request ends in the model's own words.
    said = {m["content"] for prompt in writer.prompts for m in prompt if m["role"] == "user"}
    assert said == {"Write page.html.", *([_GO_ON] if writer.asked else [])}
    assert bool(writer.asked) is bool(thought and window == 2048)
    assert [message["role"] for message in writer.prompts[-1]][-2:] == ["assistant", "tool"]
    assert _count(writer.prompts[-1], [_TOOL]) <= window * 3 // 4


@pytest.mark.parametrize(
    "style, spelled, text",
    [
        ("python", lambda call: call.replace("\u2600", "\\u2600"), _PAGE),
        ("json", lambda call: call.replace('\\"', '"'), _PAGE),
        ("python", lambda call: call.replace('\\"', '"'), _PAGE),
        ("invoke", str, _json([{"name": f"row {n}", "text": "word"} for n in range(500)])),
    ],
    ids = ["ascii", "bare quotes in JSON", "bare quotes in Python", "a list as text"],
)
def test_a_cut_call_runs_whole_however_its_text_is_spelled(monkeypatch, style, spelled, text):
    writer = _Writer([spelled(_call(style, text)), "Finished."], 4096)
    ran, shown = writer.run(monkeypatch)
    assert ran == [{"content": text}] and shown[-1] == "Finished."


@pytest.mark.parametrize("style", _WRITES)
def test_only_a_format_that_keeps_line_breaks_shows_an_outline(monkeypatch, style):
    writer = _Writer([_call(style, _LONG), "Finished."], 4096)
    writer.run(monkeypatch)
    assert ("lines\u2026]" in writer.prompts[1][-1]["content"]) is (style in (*_TAGGED, "gemma"))


@pytest.mark.parametrize(
    "rest", ["", '"}]\n</parameter>\n<parameter=path>\npage.h'], ids = ["in", "after"]
)
@pytest.mark.parametrize("quote", ['"', '\\"'], ids = ["bare quotes", "escaped"])
def test_a_call_goes_on_wherever_it_is_cut_and_however_it_is_escaped(quote, rest):
    opening = (
        '<tool_call>\n<function=edit_file>\n<parameter=edits>\n[{"old_string": "", "new_string": "'
    )
    text = opening + _PAGE.replace("\\", "/").replace("\n", "\\n").replace('"', quote) + rest
    cut = CutReplies(4096)
    stats = {"truncated": True, "usage": {"prompt_tokens": 1000, "completion_tokens": 3096}}
    assert cut.goes_on(
        text,
        stats,
        calls_in = lambda text: parse_tool_calls_from_text(text, enabled_tool_names = {"edit_file"}),
        schemas = {"edit_file": tools.EDIT_FILE_TOOL["function"]["parameters"]},
    )
    shown = cut.message["content"]
    assert shown.startswith(opening) and shown.endswith(text[-1000:])
    assert len(shown) <= len(text) // 2


def test_a_call_with_many_texts_goes_on():
    edits = [{"old_string": f"line {n} " * 60, "new_string": f"row {n} " * 60} for n in range(20)]
    text = _WRITES["python"]("edit_file", {"path": "a.py", "edits": edits})[:-200].rstrip()
    stats = {"truncated": True, "usage": {"prompt_tokens": 1000, "completion_tokens": 3096}}
    cut = CutReplies(4096)
    assert cut.goes_on(text, stats, calls_in = _calls_in, schemas = {})
    shown = cut.message["content"]
    assert shown.startswith(text[:200]) and shown.endswith(text[-1000:])
    assert len(shown) <= len(text) // 2


def _words(text):
    return "".join(text.replace("<think>", " ").replace("</think>", " ").split())


@pytest.mark.parametrize("drops", [False, True], ids = ["shown", "dropped by the template"])
@pytest.mark.parametrize("opens", ["opened", "prefilled", "closed"])
@pytest.mark.parametrize("rest", ["The answer is 7.", _call("json", "short")], ids = ["said", "call"])
def test_a_cut_thought_goes_on_from_the_models_notes(monkeypatch, drops, opens, rest):
    """A native reasoning channel is "closed" at the end of every reply."""
    ideas = " ".join(f"idea{n}" for n in range(4000))
    writer = _Writer([f"<think>{ideas}</think>\n\n{rest}", "Finished."], 2048, drops_thoughts = drops)

    def reply(**kwargs):
        part = ""
        for part in writer.reply(**kwargs):
            yield part.removeprefix("<think>") if opens == "prefilled" else part
        if opens == "closed" and part.startswith("<think>") and "</think>" not in part:
            yield part + "</think>"

    ran, shown = writer.run(monkeypatch, reply = reply, reasoning_prefilled = opens == "prefilled")
    called = rest != "The answer is 7."
    assert ran == [{"content": "short"}] * called and (shown.pop() if called else "Finished.")
    # The user reads one reply: each event extends the previous one, and nothing is missing.
    assert all(b.startswith(a) for a, b in zip(shown, shown[1:]))
    thought, _, said = shown[-1].rpartition("</think>")
    assert _words(thought) == _words(ideas) and (opens == "closed" or "</think>" not in thought)
    # A chunk can end inside the tag of a call.
    assert rest.startswith(said.strip()) and (called or said.strip() == rest)
    assert len(writer.asked) > 2
    for asked, prompt in zip(writer.asked, writer.prompts[1:]):
        own = asked[-1]
        assert bool(own.get("reasoning_content")) is not drops
        assert "idea" in (own["content"] if drops else own["reasoning_content"])
        # The newest notes replace the ones they were made from.
        _, note, go_on = prompt
        assert note["content"].startswith(_NOTES) and "idea" in note["content"]
        assert go_on == {"role": "user", "content": _GO_ON}
    # The engine is told not to close the thought near the end of the window.
    assert all(writer.flags)


def test_without_notes_the_last_half_of_the_thought_is_there(monkeypatch):
    writer = _Writer([_THINKS + "The answer is 7."], 2048, notes = RuntimeError("out of memory"))
    assert writer.run(monkeypatch)[1][-1].endswith("The answer is 7.")
    assert all(p[-2]["content"].startswith("Where I had got to:") for p in writer.prompts[1:])


def test_a_model_that_only_answers_after_its_notes_ends_the_thought(monkeypatch):
    writer = _Writer([f"<think>{_THOUGHT}"], 2048)

    def reply(*, messages, stats_holder, **kwargs):
        if messages[-1]["content"] != _GO_ON:
            yield from writer.reply(messages = messages, stats_holder = stats_holder, **kwargs)
            return
        yield "The answer"
        yield "The answer is 7."
        stats_holder["stats"] = {"usage": {"prompt_tokens": 900, "completion_tokens": 5}}

    said = writer.run(monkeypatch, reply = reply)[1][-1]
    assert said.endswith("\n</think>\n\nThe answer is 7.") and said.count("<think>") == 1


# The UI sends the window for "no limit".
@pytest.mark.parametrize("cut_as", [{"finish_reason": "length"}, {"truncated": True}])
@pytest.mark.parametrize("cap", [None, 2048, 2500])
@pytest.mark.parametrize("mlx", [True, False], ids = ["mlx", "transformers"])
def test_the_parts_of_an_answer_read_as_one_and_share_the_callers_cap(
    monkeypatch, cut_as, cap, mlx
):
    whole = _story(700)
    writer = _Writer([whole], 2048, cut_as = cut_as)
    writer.engine.models["m"].update(is_mlx = mlx, counts_prompts = True)
    said = writer.run(monkeypatch, max_tokens = cap)[1][-1]
    assert len(writer.prompts) > 1 and writer.caps[0] == (cap if mlx or cap != 2048 else None)
    if cap == 2500:
        assert writer.caps[1] < 2500 and whole.startswith(said) and _tokens(said) == 2500
    else:
        assert said == whole and not any(writer.caps[1:])


def _on_screen(events):
    """What the chat shows: a card or an empty status begins the text after it anew."""
    screen = before = ""
    for event in events:
        if event["type"] == "tool_start" or event == {"type": "status", "text": ""}:
            before = ""
        elif event["type"] == "content":
            screen, before = screen + event["text"][len(before) :], event["text"]
    return screen


@pytest.mark.parametrize("ahead", ["Here it is.\n\n", "<think>\nA page.\n</think>\n\n"])
@pytest.mark.parametrize("style", ["json", "mistral"])
def test_text_ahead_of_a_page_that_is_cut_is_shown_once(monkeypatch, style, ahead):
    call = _WRITES[style]("render_html", {"code": _PAGE})
    writer = _Writer([ahead + call, "Finished."], 2048)
    ran, _shown = writer.run(monkeypatch, tools = [tools.RENDER_HTML_TOOL])
    [begun] = [e for e in writer.events if e["type"] == "tool_start" and not e["arguments"]]
    assert [page["code"].strip() for page in ran] == [_PAGE] and len(writer.prompts) > 3
    assert _on_screen(writer.events).split() == (ahead + "Finished.").split()
    ends = [e["tool_call_id"] for e in writer.events if e["type"] == "tool_end"]
    assert ends == [begun["tool_call_id"]]


@pytest.mark.parametrize("thought", ["", "<think>A story first.</think>\n\n"], ids = ["", "thought"])
@pytest.mark.parametrize("lines", [100, 900])
def test_a_run_goes_on_after_a_long_answer_that_ends_in_a_call(monkeypatch, lines, thought):
    reply = f"{thought}{_story(lines)}\n\n{_call('xml', 'one line')}"
    writer = _Writer([reply, "Finished."], 4096)
    ran, shown = writer.run(monkeypatch)
    own, result = writer.prompts[-1][-2:]
    assert len(ran) == 1 and result["content"] == "ok" and shown[-1] == "Finished."
    assert _count(writer.prompts[-1], [_TOOL]) <= 4096 * 3 // 4
    assert own["content"].strip().endswith(f"line {lines - 1} of the story")
    assert own["content"].startswith(thought.strip())
    said = own["content"].removeprefix(thought.strip()).strip()
    assert said.startswith("0. line 0" if lines == 100 else "[… omitted …]")


def test_a_reply_that_fits_is_one_request(monkeypatch):
    writer = _Writer([_call("json", _PAGE), "Finished."], 65_536)
    assert len(writer.run(monkeypatch)[0]) == 1 and len(writer.prompts) == 2
    kept = json.loads(writer.prompts[-1][1]["tool_calls"][0]["function"]["arguments"])
    assert kept == {"content": _PAGE}


_SCRIPT = "".join(
    f"def step_{n}(state):\n    total = state['count'] + {n}\n    return total * {n}\n\n"
    for n in range(150)
)


@pytest.mark.parametrize("style", _WRITES)
def test_a_call_that_begins_again_is_kept_and_the_run_goes_on(monkeypatch, style):
    saved = []
    monkeypatch.setattr(
        "core.inference.tools._save_reader_output",
        lambda *text_and_chat: saved.append(text_and_chat) or (".unsloth/kept.txt", True),
    )
    writer = _Writer([_call(style, _SCRIPT * 9), _call(style, "short"), "Finished."], 4096)
    ran, shown = writer.run(monkeypatch, tools = [_TOOL, _TERMINAL], thread_id = "chat")
    assert ran == [{"content": "short"}] and shown[-1] == "Finished."
    assert saved == [(_SCRIPT.rstrip(), "cut", "chat")]
    # Not taken up once more: the next request already has its result.
    stopped = writer.prompts[1]
    call, result = stopped[-2:]
    assert "begun again from the top" in result["content"] and "kept.txt" in result["content"]
    assert len(json.dumps(call)) < 2000
    assert _count(stopped, [_TOOL, _TERMINAL]) <= 4096 * 3 // 4


_FOLDED = "def step_7(value):  […28 lines…]\ndef step_8(value):  […28 lines…]\n"
_ENDS = {"xml": "</parameter>\n</function>\n</tool_call>", "gemma": '<|"|>}<tool_call|>'}


@pytest.mark.parametrize("finish", ["length", "stop"])
@pytest.mark.parametrize("own", ["", "@"], ids = ["copy alone", "own words first"])
@pytest.mark.parametrize("style", _ENDS)
def test_an_outline_the_model_copies_gets_into_no_call(monkeypatch, style, own, finish):
    copy = f"{own}\n\n\n{_FOLDED}" + _ENDS[style] * (finish == "stop")
    writer = _Writer([_call(style, _LONG), "Finished."], 4096, instead = [(copy, finish, 0)])
    ran, shown = writer.run(monkeypatch)
    outlined = ["lines…]" in prompt[-1]["content"] for prompt in writer.prompts[1:3]]
    assert outlined == [True, False] and shown[-1] == "Finished."
    assert [call["content"].strip() for call in ran] == [_LONG.strip()]


@pytest.mark.parametrize("style", _ENDS)
def test_a_reply_that_only_copies_the_outline_is_asked_once_more_without_it(monkeypatch, style):
    copy = ("\n" + _FOLDED + _ENDS[style], "stop", 0)
    writer = _Writer([_call(style, _LONG), "Finished."], 4096, instead = [copy, copy])
    ran, shown = writer.run(monkeypatch)
    assert ran == [] and len(writer.prompts) == 4 and shown[-1] == "Finished."
    noted = writer.prompts[-1][-1]["content"]
    assert noted.startswith("This call did not run") and "lines…]" not in noted


_AGAIN = _SCRIPT[: _SCRIPT.index("def step_60")]


def _edits(text):
    return [{"old_string": "", "new_string": text}]


@pytest.mark.parametrize(
    "style", ["json", "xml", "gemma", "mistral", "sections", "fullwidth", "seed"]
)
@pytest.mark.parametrize("name", ["python", "edit_file"])
def test_a_text_that_begins_again_ends_where_it_did(monkeypatch, style, name):
    def arguments(text):
        return {"code": text} if name == "python" else {"path": "a.py", "edits": _edits(text)}

    writer = _Writer([_WRITES[style](name, arguments(_AGAIN + _SCRIPT * 9))], 2048)

    def reply(*, messages, **kwargs):
        if messages[-1]["role"] == "tool":
            writer.replies[:] = ["Finished."]
        yield from writer.reply(messages = messages, **kwargs)

    [did], shown = writer.run(
        monkeypatch, reply = reply, tools = [tools.PYTHON_TOOL, tools.EDIT_FILE_TOOL]
    )
    text = did["code"] if name == "python" else did["edits"][0]["new_string"]
    assert text.rstrip() == _AGAIN.rstrip() and did == arguments(text)
    assert shown[-1] == "Finished."


@pytest.mark.parametrize("style", _MARKED)
@pytest.mark.parametrize("name", ["terminal", "edit_file"])
def test_parts_with_the_same_headings_are_no_text_that_begins_again(monkeypatch, style, name):
    text = "\n\n".join(
        f"## Dish {n}\n\n"
        + "\n\n".join(
            f"{heading}:\n" + "\n".join(f"  - {heading} {n}.{k} of the dish" for k in range(9))
            for heading in ("Ingredients", "Preparation", "Nutrition")
        )
        for n in range(1, 15)
    )
    asked = {"content": text} if name == "terminal" else {"path": "a.md", "edits": _edits(text)}
    writer = _Writer([_WRITES[style](name, asked), "Finished."], 2048)
    ran, shown = writer.run(monkeypatch, tools = [_TERMINAL, tools.EDIT_FILE_TOOL])
    assert ran == [asked] and len(writer.prompts) > 3 and shown[-1] == "Finished."


@pytest.mark.parametrize(
    "style, opening, rest",
    [
        ("xml", "<parameter=path>", "\na.py\n</parameter>\n</function>\n</tool_call>"),
        ("json", '"path": "', 'a.py"}}\n</tool_call>'),
        ("gemma", 'path:<|"|>', 'a.py<|"|>}<tool_call|>'),
        ("mistral", '"path": "', 'a.py"}'),
    ],
    ids = ["xml", "json", "gemma", "mistral"],
)
def test_a_finished_text_is_closed_and_only_what_is_missing_asked_for(
    monkeypatch, style, opening, rest
):
    call = _WRITES[style]("edit_file", {"edits": _edits(_AGAIN + _SCRIPT * 9)})
    writer = _Writer([call, "Finished."], 4096, instead = [(rest, "stop", 1)])
    ran, shown = writer.run(monkeypatch, tools = [tools.EDIT_FILE_TOOL, _TERMINAL])
    assert writer.prompts[1][-1]["content"].endswith(opening) and len(writer.prompts) == 3
    assert ran == [{"path": "a.py", "edits": _edits(_AGAIN.rstrip() + "\n")}]
    assert shown[-1] == "Finished."


_PATCH = {
    "edits": [{"new": "", "old": "z"}, {"new": 'y = {3: "4', "old": "x = {1: [2"}],
    "path": "a.py",
}


def _calls_in(text):
    names = {"patch", "edit_file"}
    return parse_tool_calls_from_text(text, allow_incomplete = True, enabled_tool_names = names)


@pytest.mark.parametrize("style", [style for style in _WRITES if style not in _TAGGED])
@pytest.mark.parametrize("key, value", _PATCH["edits"][1].items())
def test_a_call_cut_inside_a_value_is_read(style, key, value):
    whole = _WRITES[style]("patch", _PATCH)
    begins = whole.index(value if style == "gemma" else json.dumps(value)[1:-1])
    for size in range(1, len(value)):
        [call] = _calls_in(_closed(whole[: begins + size]))
        written = json.loads(call["function"]["arguments"])["edits"][1][key]
        assert call["function"]["name"] == "patch" and value.startswith(written)
        assert len(written) >= size - 1


def test_text_that_calls_nothing_is_left_as_it_is():
    for text in ("Use {braces} and [this", "", "{not json", '{"a": 1'):
        assert not parse_tool_calls_from_text(_closed(text))


def test_a_model_whose_calls_never_end_stops(monkeypatch):
    writer = _Writer([_call("xml", _SCRIPT * 9)] * 20, 4096)
    ran, shown = writer.run(monkeypatch)
    kept = [prompt for prompt in writer.prompts if prompt[-1]["role"] == "tool"]
    assert ran == [] and len(kept) == 6
    assert shown[-1].endswith(TRUNCATED_TOOL_TURN_MESSAGE)


@pytest.mark.parametrize("cap", [1978, 1979, 1990, 2100])
def test_notes_leave_some_of_the_callers_cap(monkeypatch, cap):
    writer, caps, spent = _Writer([f"<think>{_THOUGHT * 3}"], 2048), [], []

    def reply(*, messages, stats_holder, max_new_tokens, **kwargs):
        caps.append(max_new_tokens)
        yield from writer.reply(
            messages = messages, stats_holder = stats_holder, max_new_tokens = max_new_tokens, **kwargs
        )
        if "The context is almost full" in str(messages[-1]["content"]):
            stats_holder["stats"]["usage"]["completion_tokens"] = max_new_tokens
        spent.append(stats_holder["stats"]["usage"]["completion_tokens"])

    writer.run(monkeypatch, reply = reply, max_tokens = cap)
    # The notes and what follows them share what is left, and each gets something.
    assert len(caps) == 3 and min(caps) > 0 and caps[1] + caps[2] <= max(2, cap - spent[0])


@pytest.mark.parametrize("words", ["", "more words"])
@pytest.mark.parametrize("style", _WRITES)
def test_a_call_the_model_leaves_half_written_does_not_run(monkeypatch, style, words):
    call = _call(style, _PAGE.replace("\\", "/"))
    writer = _Writer([call, "Finished."], 4096, instead = [(words, "stop", 0)])
    ran, shown = writer.run(monkeypatch)
    assert ran == [] and len(writer.prompts) == 3 and shown[-1] == "Finished."
    assert writer.prompts[-1][-1]["content"].startswith("This call did not run")


@pytest.mark.parametrize("ends", ["<arg_key>pa", "<arg_key>path</arg", "<arg_key>path</arg_key>\n"])
def test_a_call_that_ends_at_the_name_of_an_argument_does_not_run(monkeypatch, ends):
    call = _call("keys", _PAGE).replace("</tool_call>", ends)
    writer = _Writer([call, "", "Finished."], 2048)
    ran, shown = writer.run(monkeypatch)
    assert ran == [] and shown[-1] == "Finished."
    assert writer.prompts[-1][-1]["content"].startswith("This call did not run")


# Of two calls in full-width marks the parser reads the first.
@pytest.mark.parametrize("style", [style for style in _MARKED if style != "fullwidth"])
def test_only_a_call_with_an_open_value_is_half_written(style):
    text = "x = {1: 2}\n<b>"
    call = _WRITES[style]("edit_file", {"path": "a.py", "edits": _edits(text)})
    for ahead in ("", call + "\n"):
        for after in ("", "\n", "\nDone."):
            assert not _half_written(ahead + call + after, _calls_in)
        first = len(ahead) + call.index("x = {1")
        for end in range(first, first + len(text)):
            assert _half_written((ahead + call)[:end], _calls_in)
        if style in _TAGGED:
            # From inside the tag that opens the next value up to the value.
            name = len(ahead) + call.index("edits")
            for end in range((ahead + call).rindex("<", 0, name) + 2, first):
                assert _half_written((ahead + call)[:end], _calls_in), (ahead + call)[:end]


@pytest.mark.parametrize(
    "whole", [_story(700), _call("json", _PAGE), _THINKS], ids = ["answer", "call", "thought"]
)
def test_a_reply_the_window_has_no_room_for_ends_as_it_is(monkeypatch, whole):
    writer, stats = _Writer([whole], 4096), {}

    def reply(**kwargs):
        if writer.prompts:
            raise ContextBudgetExceeded(4097, 4096)
        yield from writer.reply(**kwargs)

    ran, shown = writer.run(monkeypatch, "x " * 6500, reply, stats_holder = stats)
    assert ran == [] and len(writer.prompts) == 1 and len(shown[-1]) > 100
    assert whole.startswith(shown[-1]) or shown[-1].endswith(TRUNCATED_TOOL_TURN_MESSAGE)
    assert stats["stats"]["finish_reason"] == "length"


@pytest.mark.parametrize(
    "whole, asked, least, most",
    [
        ("the same line again\n" * 5000, "Go on.", 1, 1),
        (_story(40_000), "Go on.", 32_768 // 4096 + 1, 23),
        (_story(9000), "x " * 6880, 3, 32_768 // (4096 // 16) + 1),
    ],
    ids = ["repeats itself", "without end", "little room"],
)
def test_a_reply_is_not_taken_up_for_ever(monkeypatch, whole, asked, least, most):
    writer = _Writer([whole], 4096)
    writer.run(monkeypatch, asked)
    assert least <= len(writer.prompts) <= most


@pytest.mark.parametrize("cut_in", ["thought", "call"])
def test_a_tool_is_forced_only_where_its_call_begins(monkeypatch, cut_in):
    whole = _THINKS + _call("json", "short") if cut_in == "thought" else _call("json", _PAGE)
    writer, forced = _Writer([whole, "Finished."], 2048), []

    def reply(**kwargs):
        forced.append(kwargs.get("forced_tools"))
        yield from writer.reply(**kwargs)

    ran, _shown = writer.run(monkeypatch, reply = reply, tool_choice = "required")
    assert len(ran) == 1 and len(forced) > 3
    names = {"names": ["save_page"], "parallel": True}
    if cut_in == "thought":
        # The part of the thought, its notes, the rest with the call, and the answer.
        assert forced == [names, None, names, None]
    else:
        assert forced[0] == names and not any(forced[1:])


def test_the_callers_own_partial_keeps_room_for_its_answer(monkeypatch):
    seen = []

    def reply(**kwargs):
        seen.append(kwargs["thought_goes_on"])
        yield " the end."

    asked = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "This is"}]
    writer = _Writer([], 4096)
    writer.run(monkeypatch, reply = reply, messages = asked, continue_final_message = True)
    writer.run(monkeypatch, reply = reply, messages = asked[:1])
    assert seen == [False, True]


@pytest.mark.parametrize("why", ["the caller's cap", "not fitted", "an engine of its own"])
def test_a_call_the_app_cannot_take_up_ends_the_turn(monkeypatch, why):
    writer = _Writer([_call("xml", _PAGE), "Finished."], 2048)
    if why == "an engine of its own":
        monkeypatch.setattr(writer.engine, "_managed_engine", object())
        monkeypatch.setattr(writer.engine, "reap_dead_managed_engine", lambda: False)
    options = {"the caller's cap": {"max_tokens": 700}, "not fitted": {"context_overflow": None}}
    ran, shown = writer.run(monkeypatch, **options.get(why, {}))
    assert ran == [] and len(writer.prompts) == 1
    assert shown[-1].endswith(TRUNCATED_TOOL_TURN_MESSAGE)


def test_the_rest_of_a_reply_is_no_step(monkeypatch):
    writer = _Writer([*(_call("xml", _PAGE + str(n)) for n in range(3)), "Finished."], 2048)
    ran, shown = writer.run(monkeypatch, max_tool_iterations = 3)
    assert len(ran) == 3 and shown[-1] == "Finished."


def test_an_answer_cut_on_the_last_pass_goes_on(monkeypatch):
    # Every retry and the one tool turn are spent before it.
    stalls = [f"I will now save page {n} with the tool." for n in range(MAX_ACT_REPROMPTS)]
    writer = _Writer([*stalls, _call("xml", "a"), _story(700)], 2048)
    ran, shown = writer.run(monkeypatch, max_tool_iterations = 1, nudge_tool_calls = True)
    assert len(ran) == 1 and shown[-1] == _story(700)


def test_a_last_answer_that_is_only_a_cut_bare_call_goes_on_and_is_then_explained(monkeypatch):
    final = _call("llama", _story(400), "python")
    writer = _Writer([_call("xml", "a"), final], 2048)
    ran, shown = writer.run(monkeypatch, tools = [_TOOL, _tool("python")], max_tool_iterations = 1)
    assert writer.prompts[-1][-1]["role"] == "assistant" and not writer.replies
    assert len(ran) == 1 and not any("{" in text for text in shown), shown
    assert "".join(shown).count("its tools ran out") == 1, shown


def test_the_history_holds_a_shortened_call_once_and_whole(monkeypatch):
    writer = _Writer([_call("xml", _PAGE), _call("xml", "a"), "Finished."], 4096)
    writer.run(monkeypatch)
    calls = [
        json.loads(call["function"]["arguments"])["content"]
        for message in writer.branches[-1]
        for call in message.get("tool_calls") or ()
    ]
    # The prompt had the call shortened by then.
    assert "elided" in json.dumps(writer.prompts[-2])
    assert [len(call) for call in calls] == [len(_PAGE), 1]


@pytest.mark.parametrize("window", [2048, 4096])
@pytest.mark.parametrize("ahead", ["", _THINKS], ids = ["", "thought"])
def test_calls_after_a_shortened_one_keep_their_place(monkeypatch, window, ahead):
    calls = [_PAGE, "second", _PAGE.replace("row", "line"), "fourth"]
    whole = ahead + "\n".join(_call("xml", call) for call in calls)
    writer = _Writer([whole, "Finished."], window)
    ran, _shown = writer.run(monkeypatch)
    assert [call["content"].strip() for call in ran] == calls
    prompt = writer.prompts[-1]
    [asked] = [message for message in prompt if message.get("tool_calls")]
    answered = [message["tool_call_id"] for message in prompt if message["role"] == "tool"]
    assert [call["id"] for call in asked["tool_calls"]] == answered and len(answered) == 4


def test_a_cut_call_beside_whole_ones_no_window_holds_ends_the_turn(monkeypatch):
    writer = _Writer([_call("xml", _PAGE) + "\n" + _call("xml", _SCRIPT * 9)], 4096)
    ran, shown = writer.run(monkeypatch)
    assert ran == [] and writer.prompts[-1][-1]["role"] == "assistant"
    assert shown[-1].endswith(TRUNCATED_TOOL_TURN_MESSAGE)


def test_thoughts_cut_again_and_again_leave_room(monkeypatch):
    """Newer notes replace older ones, whose last part of the thought goes first."""
    replies = [
        f"<think>{' '.join(f'idea{n}.{k}' for k in range(900))}</think>\n\n{_call('json', f'page {n}')}"
        for n in range(4)
    ]
    writer = _Writer([*replies, "Finished."], 4096)
    question = "Write the pages. " + "They are short. " * 330
    ran, shown = writer.run(monkeypatch, question, max_tool_iterations = 8)
    assert ran == [{"content": f"page {n}"} for n in range(4)]
    assert shown[-1] == "Finished." and len(writer.asked) >= 3
    for before, prompt in zip(writer.prompts, writer.prompts[1:]):
        # Without a cut or a full window a prompt only grows at its end.
        cut = _GO_ON in (before[-1]["content"], prompt[-1]["content"])
        assert cut or prompt[: len(before)] == before or _count(prompt) < _count(before)
    for prompt in writer.prompts:
        assert prompt[0]["content"] == question
        whole = [m for m in prompt if "The last part of my reasoning" in str(m.get("content"))]
        assert len(whole) <= 1
        # The question and newest step always stay; everything older makes room.
        assert len(prompt) <= 3 or _count(prompt, [_TOOL]) <= 4096 * 3 // 4 + 64


def test_a_full_prompt_gives_up_the_last_part_of_a_cut_thought_first(monkeypatch):
    ideas = " ".join(f"idea{n}" for n in range(3000))
    calls = [_call("json", f"page {n} " + "word " * 120) for n in range(12)]
    writer = _Writer([f"<think>{ideas}</think>\n\n{calls[0]}", *calls[1:], "Finished."], 4096)
    ran, _shown = writer.run(monkeypatch, max_tool_iterations = 20)
    first = next(n for n, prompt in enumerate(writer.prompts) if len(prompt) > 1)
    prompts = writer.prompts[first:]
    whole = ["The last part of my reasoning" in prompt[1]["content"] for prompt in prompts]
    gone = whole.index(False)
    assert len(ran) == 12 and all(whole[:gone]) and gone > 3
    # Nothing else has to go for it: the notes and every step so far are there.
    assert prompts[gone][1]["content"] == _NOTES
    assert prompts[gone][2 : len(prompts[gone - 1])] == prompts[gone - 1][2:]


@pytest.mark.parametrize("session, kept", [("cut-alone", 1), ("project-1", 0)])
def test_the_text_of_a_cut_call_stays_out_of_a_shared_project_folder(
    monkeypatch, tmp_path, session, kept
):
    monkeypatch.setattr(tools, "_get_workdir", lambda _session: str(tmp_path))
    writer = _Writer([_call("xml", _SCRIPT * 9), "Finished."], 4096)
    writer.run(monkeypatch, tools = [_TOOL, _TERMINAL], session_id = session, thread_id = "chat")
    assert len(list(tmp_path.rglob("*.txt"))) == kept


def _list_of_calls(
    style,
    count,
    last = None,
):
    calls = [_call(style, f"page {n}") for n in range(count)]
    return "; ".join([*calls, *([last] if last else [])])


@pytest.mark.parametrize("window", [4096, 8192])
@pytest.mark.parametrize("style", ["llama", "json", "xml"])
def test_a_list_of_more_calls_than_run_is_not_written_on(monkeypatch, style, window):
    writer = _Writer([_list_of_calls(style, 2000), "Eight are read."], window)
    whole = writer.reply

    def reply(**kwargs):
        if kwargs["messages"][-1]["role"] == "user" and len(writer.prompts) == 1:
            writer.replies.pop(0)
        return whole(**kwargs)

    ran, shown = writer.run(monkeypatch, reply = reply)
    assert len(writer.prompts) == 2
    assert [call["content"] for call in ran] == [f"page {n}" for n in range(8)]
    assert "more tool call(s) in this batch were not executed" in writer.prompts[1][-1]["content"]
    assert _count(writer.prompts[1], [_TOOL]) < window // 2
    assert shown[-1] == "Eight are read."


@pytest.mark.parametrize("style", ["json", "xml"])
@pytest.mark.parametrize("before", [1, 7])
def test_the_last_call_that_runs_is_written_to_its_end(monkeypatch, style, before):
    story = _story(700)
    writer = _Writer([_list_of_calls(style, before, _call(style, story)), "Done."], 4096)
    ran, _ = writer.run(monkeypatch)
    assert len(writer.prompts) > 2
    assert [call["content"] for call in ran] == [*(f"page {n}" for n in range(before)), story]


@pytest.mark.parametrize("window", [4096, 8192])
@pytest.mark.parametrize("style", ["llama", "json", "xml"])
@pytest.mark.parametrize("pages", [1, 2])
def test_a_list_that_only_repeats_its_calls_is_not_written_on(monkeypatch, style, window, pages):
    calls = "; ".join(_call(style, f"page {n % pages} " + "word " * 12) for n in range(2000))
    writer = _Writer([calls, "The page is read."], window)
    whole = writer.reply

    def reply(**kwargs):
        if kwargs["messages"][-1]["role"] in ("user", "tool") and len(writer.prompts) == 1:
            writer.replies.pop(0)
        return whole(**kwargs)

    ran, shown = writer.run(monkeypatch, reply = reply)
    assert len(writer.prompts) == 2
    assert [call["content"].strip() for call in ran] == [
        (f"page {n} " + "word " * 12).strip() for n in range(pages)
    ]
    assert shown[-1] == "The page is read."


def test_the_same_call_again_leaves_room_for_another(monkeypatch):
    story = _story(700)
    same = "; ".join([_call("json", "page 0")] * 9)
    writer = _Writer([f"{same}; {_call('json', story)}", "Done."], 4096)
    ran, _ = writer.run(monkeypatch)
    assert [call["content"] for call in ran] == ["page 0", story]


def test_one_call_a_reply_ends_with_the_second(monkeypatch):
    writer = _Writer([_list_of_calls("xml", 1, _call("xml", _story(3000))), "Done."], 4096)
    whole = writer.reply

    def reply(**kwargs):
        if kwargs["messages"][-1]["role"] == "tool":
            writer.replies.pop(0)
        return whole(**kwargs)

    ran, _ = writer.run(monkeypatch, reply = reply, disable_parallel_tool_use = True)
    assert [call["content"] for call in ran] == ["page 0"] and len(writer.prompts) == 2


# Without an open last call the parser reads one call of a list in the format left out.
_LISTED = [style for style in _WRITES if style != "fullwidth"]


def _read(text, whole = False):
    return parse_tool_calls_from_text(
        text, allow_incomplete = not whole, enabled_tool_names = {"save_page"}
    )


def _answers_next(writer):
    whole = writer.reply

    def reply(**kwargs):
        if kwargs["messages"][-1]["role"] in ("user", "tool") and len(writer.prompts) == 1:
            writer.replies.pop(0)
        return whole(**kwargs)

    return reply


@pytest.mark.parametrize("style", _LISTED)
@pytest.mark.parametrize("before", [7, 8])
def test_a_long_call_behind_all_that_run_is_not_written_on(monkeypatch, style, before):
    last = [_call(style, _story(30))] * (8 - before) + [_call(style, _story(3000))]
    writer = _Writer(["; ".join([_list_of_calls(style, before), *last]), "Done."], 4096)
    ran, shown = writer.run(monkeypatch, reply = _answers_next(writer))
    texts = [call["content"].strip() for call in ran]
    assert texts == [*(f"page {n}" for n in range(before)), _story(30)][:8]
    assert len(writer.prompts) == 2 and shown[-1] == "Done."


@pytest.mark.parametrize("style", _WRITES)
def test_a_whole_call_ahead_of_one_that_repeats_its_own_text_is_kept(monkeypatch, style):
    calls = [_call(style, "page 0")] * 10 + [_call(style, "page 1")]
    text = "; ".join([*calls, _call(style, "<tr><td>0</td></tr>\n" * 3000)])
    cut = CutReplies(4096)
    stats = {"truncated": True, "usage": {"prompt_tokens": 1000, "completion_tokens": 3096}}
    cut.goes_on(
        text[:12000],
        stats,
        calls_in = _read,
        schemas = {},
        runs = 8,
    )
    assert stats.get("finish_reason") != "tool_calls" and not cut.drops_last


@pytest.mark.parametrize("style", _LISTED)
def test_a_list_cut_behind_its_last_call_that_runs_loses_none(style):
    cut = CutReplies(4096)
    stats = {"truncated": True, "usage": {"prompt_tokens": 1000, "completion_tokens": 3096}}
    assert not cut.goes_on(
        _list_of_calls(style, 8),
        stats,
        calls_in = _read,
        schemas = {},
        runs = 8,
    )
    assert stats["finish_reason"] == "tool_calls" and not cut.drops_last


_CODE_CALLS = {
    "counting": "; ".join(_call("llama", f"echo {n}", "terminal") for n in range(2000)),
    "the same": "; ".join([_call("llama", "echo", "terminal")] * 2000),
    "a broken quote": '{"name": "terminal", "parameters": {"content": """}}; '
    + "; ".join(_call("llama", f"echo {n}", "terminal") for n in range(2000)),
    # Closed, but no JSON.
    "bare quotes": "; ".join([_call("llama", 'echo "a"', "terminal").replace('\\"', '"')] * 2000),
}


def _cards(writer):
    return [event for event in writer.events if event["type"].startswith("tool_")]


@pytest.mark.parametrize("window, limit", [(4096, 4096), (8192, 8192), (8192, 1500)])
@pytest.mark.parametrize("calls", _CODE_CALLS.values(), ids = _CODE_CALLS)
@pytest.mark.parametrize("mlx", [True, False], ids = ["mlx", "transformers"])
def test_a_cut_list_of_code_calls_without_a_marker_is_one_card_and_answered(
    monkeypatch, calls, window, limit, mlx
):
    writer = _Writer([calls, "1. item-1"], window)
    writer.engine.models["m"].update(is_mlx = mlx, counts_prompts = True)
    ran, shown = writer.run(
        monkeypatch, reply = _answers_next(writer), tools = [_TOOL, _TERMINAL], max_tokens = limit
    )
    assert ran == [] and shown == ["1. item-1"] and len(writer.prompts) == 2
    start, end = _cards(writer)
    assert start["tool_name"] == end["tool_name"] == "terminal"
    assert start["tool_call_id"] == end["tool_call_id"]
    assert {start["provenance"]["approval_outcome"], end["provenance"]["approval_outcome"]} == {
        "not_run"
    }
    # The user sees what the model is told: which calls came, and how many.
    assert writer.prompts[1][-1]["content"] == end["result"]
    assert calls[: calls.index("}}") + 2] in end["result"] and len(end["result"]) < 1600
    assert re.search(r"None of these \d\d+ calls ran.*(times\)|and \d+ more)", end["result"], re.S)


@pytest.mark.parametrize("calls", _CODE_CALLS.values(), ids = _CODE_CALLS)
@pytest.mark.parametrize("size", [7, 4000])
def test_no_call_of_the_card_stands_in_the_text_too(monkeypatch, calls, size):
    writer = _Writer([calls[:9000]] * 2, 4096)
    monkeypatch.setattr(writer, "pieces", size)
    ran, shown = writer.run(monkeypatch, tools = [_TOOL, _TERMINAL])
    assert ran == [] and len(_cards(writer)) == 4 and shown == [TRUNCATED_TOOL_TURN_MESSAGE]


def test_a_list_that_is_on_the_page_already_gets_no_card(monkeypatch):
    monkeypatch.setattr(
        safetensors_agentic, "blocked_bare_json_chain_may_continue", lambda *_: False
    )
    read, asked = safetensors_agentic.bare_calls_alone, []
    monkeypatch.setattr(
        safetensors_agentic,
        "bare_calls_alone",
        lambda *said: read(*said) if asked else asked.append(said),
    )
    writer = _Writer([_THREE], 4096)
    ran, shown = writer.run(monkeypatch, tools = [_TOOL, _TERMINAL])
    assert ran == [] and _cards(writer) == [] and shown[-1] == _THREE


def test_a_model_that_writes_such_calls_again_ends(monkeypatch):
    writer = _Writer([_CODE_CALLS["the same"]] * 2, 4096)
    ran, shown = writer.run(monkeypatch, reply = _answers_next(writer), tools = [_TOOL, _TERMINAL])
    assert ran == [] and shown == [TRUNCATED_TOOL_TURN_MESSAGE] and len(writer.prompts) == 2
    assert len(_cards(writer)) == 4


def test_a_card_takes_no_step_of_the_loop():
    cut, taken = CutReplies(None), []
    for step in cut.steps(2):
        taken.append(step)
        cut.unrun = ["call"] if len(taken) == 1 else []
    assert taken == [0, 0, 1]


_THREE = "; ".join(_call("llama", f"echo {n}", "terminal") for n in range(3))


@pytest.mark.parametrize("window", [4096, None])
def test_a_whole_list_of_such_calls_is_one_card_too(monkeypatch, window):
    writer = _Writer([_THREE, "1. item-1"], 4096)
    writer.engine.models["m"]["context_length"] = window
    ran, shown = writer.run(monkeypatch, tools = [_TOOL, _TERMINAL])
    assert ran == [] and shown == ["1. item-1"] and len(writer.prompts) == 2
    start, end = _cards(writer)
    assert all(call in end["result"] for call in _THREE.split("; "))


@pytest.mark.parametrize(
    "answer",
    [
        f"Three calls:\n{_THREE}",
        f"{_THREE}\n\nThese are three calls.",
        f"```json\n{_THREE}\n```",
        _THREE.replace("terminal", "shell"),
        "[" + _THREE.replace(";", ",") + "]",
        "; ".join(['{"name": "terminal", "version": 3}'] * 3),
        f'{_THREE}\n{{"result": 5}}',
        f"{_THREE}; {_call('llama', 'ls', 'shell')}\n\nThese are four calls.",
        "\n".join(['{"name": "terminal", "parameters": {"type": "object", "properties": {}}}'] * 3),
    ],
    ids = [
        "words before",
        "words after",
        "a fence",
        "other tools",
        "an array",
        "no calls",
        "another object",
        "one other tool",
        "schemas",
    ],
)
def test_calls_in_an_answer_stay_the_text_they_are(monkeypatch, answer):
    writer = _Writer([answer], 4096)
    ran, shown = writer.run(monkeypatch, tools = [_TOOL, _TERMINAL])
    assert ran == [] and _cards(writer) == [] and shown[-1] == answer and len(writer.prompts) == 1


@pytest.mark.parametrize(
    "ahead", ["\n\ncall", '\n{"result": 5}'], ids = ["the word call", "another object"]
)
def test_words_behind_such_a_call_come_as_they_are_written(monkeypatch, ahead):
    ahead = _call("llama", "echo", "terminal") + ahead
    writer = _Writer([ahead + "ing this runs the command. " * 20], 4096)
    monkeypatch.setattr(writer, "pieces", 4)
    writer.run(monkeypatch, tools = [_TOOL, _TERMINAL])
    first = next(event["text"] for event in writer.events if event["type"] == "content")
    assert len(first) <= len(ahead) + 8


def test_the_card_of_a_long_first_call_is_short_and_has_its_name():
    long = json.dumps({"parameters": {"name": "Bob", "command": "x" * 9000}, "name": "terminal"})
    name, arguments, result = unrun_calls_card([long, *_THREE.split("; ")])
    assert name == "terminal" and arguments == {} and len(result) < 1600


def test_one_call_whose_arguments_look_like_calls_is_one():
    nested = json.dumps(
        {"name": "terminal", "parameters": {"calls": [json.loads(_THREE.split("; ")[0])] * 4}}
    )
    assert bare_calls_alone(nested[:-3], {"terminal"}) == []


@pytest.mark.parametrize("count, listed", [(1, 0), (2, 0), (3, 3)])
def test_fewer_than_three_are_no_list_where_one_call_runs(count, listed):
    cut = CutReplies(8192, 100)
    said = "; ".join(_THREE.split("; ")[:count])
    stats = {"finish_reason": "length", "usage": {"prompt_tokens": 100, "completion_tokens": 100}}
    cut.goes_on(
        said,
        stats,
        calls_in = _read,
        schemas = {},
        runs = 1,
        bare = lambda text: bare_calls_alone(text, {"terminal"}),
    )
    assert len(cut.unrun) == listed


@pytest.mark.parametrize(
    "rest, count", [("", 3), ('{"na', 3), ('{"name": "sh', 3), ('{"name": "shell", "pa', None)]
)
def test_the_object_the_end_cuts_may_be_no_other_tool(rest, count):
    calls = bare_calls_alone(f"{_THREE}; {rest}", {"terminal"})
    assert (calls and len(calls)) == count


@pytest.mark.parametrize("count", [1, 2])
def test_one_or_two_such_calls_stay_the_text_they_are(monkeypatch, count):
    whole = "; ".join(
        [_call("llama", "echo", "terminal")] * (count - 1)
        + [_call("llama", _story(700), "terminal")]
    )
    writer = _Writer([whole], 4096)
    ran, shown = writer.run(monkeypatch, tools = [_TOOL, _TERMINAL])
    assert ran == [] and _cards(writer) == [] and shown[-1] == whole


def test_only_the_calls_that_may_run_do_in_a_mixed_list(monkeypatch):
    calls = "; ".join(
        _call("llama", f"page {n}", "save_page" if n % 3 == 0 else "terminal") for n in range(2000)
    )
    writer = _Writer([calls, "Done."], 4096)
    ran, shown = writer.run(
        monkeypatch, reply = _answers_next(writer), tools = [_TOOL, _TERMINAL], max_tokens = 4096
    )
    assert [call["content"] for call in ran] == [f"page {3 * n}" for n in range(8)]
    assert shown[-1] == "Done." and len(writer.prompts) == 2


@pytest.mark.parametrize("style", _LISTED)
def test_no_call_of_a_list_cut_at_the_callers_limit_runs(monkeypatch, style):
    writer = _Writer([_list_of_calls(style, 2000)], 8192)
    ran, shown = writer.run(monkeypatch, max_tokens = 1500)
    assert ran == [] and _cards(writer) == [] and writer.caps == [1500]
    assert shown[-1].endswith(TRUNCATED_TOOL_TURN_MESSAGE)


def test_a_callers_own_tools_keep_the_length_of_the_callers_limit():
    cut = CutReplies(8192, 1500)
    stats = {"finish_reason": "length", "usage": {"prompt_tokens": 100, "completion_tokens": 1500}}
    listed = _list_of_calls("json", 90)
    assert not cut.goes_on(listed, stats, calls_in = _read, schemas = {}, runs = 8)
    assert stats["finish_reason"] == "length"


@pytest.mark.parametrize("name", ["save_page", "terminal"])
def test_one_call_cut_at_the_callers_limit_ends_the_reply(monkeypatch, name):
    writer = _Writer([_call("llama", _story(3000), name)], 4096)
    ran, shown = writer.run(monkeypatch, tools = [_TOOL, _TERMINAL], max_tokens = 300)
    assert ran == [] and len(writer.prompts) == 1 and len(shown) == 1


def test_an_answer_behind_such_a_call_goes_on(monkeypatch):
    whole = _call("llama", "echo", "terminal") + "\n\n" + _story(700)
    writer = _Writer([whole], 4096)
    ran, shown = writer.run(monkeypatch, tools = [_TOOL, _TERMINAL])
    assert ran == [] and shown[-1] == whole and len(writer.prompts) > 1
