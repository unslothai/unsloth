# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MLX and transformers: a reply that fills the window goes on where it stopped, as one reply."""

import json

import pytest

from core.inference import tools
from core.inference.context_refusal import ContextBudgetExceeded
from core.inference.cut_replies import CutReplies, _closed, _half_written
from core.inference.orchestrator import InferenceOrchestrator, fits_prompts
from core.inference.tool_call_parser import (
    TOOL_XML_SIGNALS,
    continue_after_length_message,
    parse_tool_calls_from_text,
)
from core.inference.tool_loop_controller import TRUNCATED_TOOL_TURN_MESSAGE

_LINES = [f'<p class="row{n}">row {n} \u2600 "quoted" \\ done</p>' for n in range(400)]
_PAGE = "\n".join(["<!doctype html>", *_LINES, "</html>"])
_THOUGHT = " ".join(f"idea{n}" for n in range(1600))
_GO_ON = continue_after_length_message()
_NOTES = "Ideas so far hold; the last ones are open."
_TOOL = {
    "type": "function",
    "function": {
        "name": "save_page",
        "description": "Save a page.",
        "parameters": {
            "type": "object",
            "properties": {"content": {"type": "string"}},
            "required": ["content"],
        },
    },
}
_CALLS = {
    "json": lambda content: (
        '<tool_call>\n{"name": "save_page", "arguments": '
        + json.dumps({"content": content}, ensure_ascii = False)
        + "}\n</tool_call>"
    ),
    "xml": lambda content: (
        f"<tool_call>\n<function=save_page>\n<parameter=content>\n{content}\n</parameter>\n"
        "</function>\n</tool_call>"
    ),
    "gemma": lambda content: f'<|tool_call>call:save_page{{content:<|"|>{content}<|"|>}}<tool_call|>',
    "mistral": lambda content: (
        "[TOOL_CALLS]save_page[ARGS]" + json.dumps({"content": content}, ensure_ascii = False)
    ),
    "llama": lambda content: json.dumps(
        {"name": "save_page", "parameters": {"content": content}}, ensure_ascii = False
    ),
}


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
    """A model that means to give ``replies`` one after the other and stops where its window ends."""

    def __init__(
        self,
        replies,
        window,
        *,
        template = "<think>",
        cut_as = {"finish_reason": "length"},
        drops_thoughts = False,
        notes = _NOTES,
        instead = (),
    ):
        self.replies, self.window, self.cut_as = list(replies), window, cut_as
        self.prompts, self.flags, self.caps, self.asked, self.notes = [], [], [], [], notes
        # What it writes instead of the rest of a reply, why it stops there, and whether it is done.
        self.instead = list(instead)
        self.engine = InferenceOrchestrator()
        self.engine.active_model_name = "m"
        self.engine.models["m"] = {
            "is_mlx": True,
            "context_length": window,
            "chat_template_info": {"template": template},
            "native_chat_template": template,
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
        self.engine.generate_chat_response = self._reply

    def _reply(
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
        for end in range(200, len(said) + 200, 200):
            yield opener + said[:end]
        stats_holder["stats"] = {
            **(self.cut_as if cut else {}),
            "usage": {"prompt_tokens": prompt, "completion_tokens": max(1, _tokens(said))},
        }

    def run(self, monkeypatch, **kwargs):
        ran = []
        monkeypatch.setattr(
            "core.inference.tools.execute_tool",
            lambda name, arguments, **_: ran.append(arguments) or "ok",
        )
        kwargs.setdefault("messages", [{"role": "user", "content": "Write page.html."}])
        kwargs.setdefault("context_overflow", "truncate_oldest")
        events = list(
            self.engine.generate_chat_completion_with_tools(
                tools = kwargs.pop("tools", [_TOOL]),
                session_id = "cut",
                max_tool_iterations = kwargs.pop("max_tool_iterations", 4),
                permission_mode = "off",
                sandbox_level = "low",
                **kwargs,
            )
        )
        return ran, events


def _shown(events):
    return [event["text"] for event in events if event.get("type") == "content"]


@pytest.mark.parametrize("window", [2048, 4096])
@pytest.mark.parametrize(
    "style, thought",
    [(style, "") for style in _CALLS] + [(style, _THOUGHT) for style in _CALLS if style != "llama"],
    ids = [*_CALLS, *(f"thought and {style}" for style in _CALLS if style != "llama")],
)
def test_a_cut_call_runs_whole(monkeypatch, window, style, thought):
    start = f"<think>\n{thought}\n</think>\n\n" if thought else ""
    writer = _Writer([start + _CALLS[style](_PAGE), "Finished."], window)
    ran, events = writer.run(monkeypatch)
    assert [call["content"].strip() for call in ran] == [_PAGE]
    assert len(writer.prompts) > 2 and _shown(events)[-1] == "Finished."
    # Nothing is said about the call: each request ends in the model's own words.
    said = {m["content"] for prompt in writer.prompts for m in prompt if m["role"] == "user"}
    assert said == {"Write page.html.", *([_GO_ON] if writer.asked else [])}
    assert bool(writer.asked) is bool(thought and window == 2048)
    # The next prompt holds the call as an ordinary exchange, with room for a reply.
    assert [message["role"] for message in writer.prompts[-1]][-2:] == ["assistant", "tool"]
    assert _count(writer.prompts[-1], [_TOOL]) <= window * 3 // 4


@pytest.mark.parametrize(
    "rest", ["", '"}]\n</parameter>\n<parameter=path>\npage.h'], ids = ["in", "after"]
)
@pytest.mark.parametrize("quote", ['"', '\\"'], ids = ["bare quotes", "escaped"])
def test_a_call_goes_on_wherever_it_is_cut_and_however_it_is_escaped(quote, rest):
    opening = (
        '<tool_call>\n<function=edit_file>\n<parameter=edits>\n[{"old_string": "", "new_string": "'
    )
    page = _PAGE.replace("\\", "/").replace("\n", "\\n").replace('"', quote)
    cut = CutReplies(4096)
    text = opening + page + rest
    stats = {"truncated": True, "usage": {"prompt_tokens": 1000, "completion_tokens": 3096}}
    assert cut.goes_on(text, stats, prefilled = False, calls_begin = ("<tool_call>", "<function="))
    shown = cut.message["content"]
    assert shown.startswith(opening) and shown.endswith(text[-1000:])
    assert len(shown) <= len(text) // 2


@pytest.mark.parametrize("window", [2048, 4096])
def test_a_long_thought_before_a_call_leaves_room_for_the_next_reply(monkeypatch, window):
    """The reply just fits, so nothing cut it; its thought would still fill the next prompt."""
    thought = "idea " * (4 * window // 5 - 120)
    call = _CALLS["json"]("short")
    writer = _Writer([f"<think>\n{thought}</think>\n\n{call}", "Finished."], window)
    ran, events = writer.run(monkeypatch)
    assert [ran, _shown(events)[-1]] == [[{"content": "short"}], "Finished."]


def _words(text):
    return text.replace("<think>", " ").split()


@pytest.mark.parametrize("prefilled", [False, True], ids = ["opens it", "prefilled"])
@pytest.mark.parametrize("drops", [False, True], ids = ["shown", "dropped by the template"])
def test_a_cut_thought_goes_on_from_the_models_notes(monkeypatch, drops, prefilled):
    ideas = [f"idea{n}" for n in range(5000)]
    whole = f"<think>{' '.join(ideas)}</think>\n\nThe answer is 7."
    writer = _Writer([whole], 2048, drops_thoughts = drops)
    if prefilled:
        given = writer.engine.generate_chat_response
        writer.engine.generate_chat_response = lambda **kwargs: (
            part.removeprefix("<think>") for part in given(**kwargs)
        )
    _ran, events = writer.run(monkeypatch, reasoning_prefilled = prefilled)
    # The user reads one reply: each event extends the one before it.
    shown = _shown(events)
    assert all(b.startswith(a) for a, b in zip(shown, shown[1:]))
    assert shown[-1].count("</think>") == 1 and shown[-1].endswith("The answer is 7.")
    assert len(writer.asked) == len(writer.prompts) - 1 > 3
    # Nothing is missing; a word can be cut in two.
    missing = set(ideas) - set(_words(shown[-1].replace("</think>", " ")))
    assert len(missing) <= len(writer.asked)
    assert "".join(_words(shown[-1])) == "".join(_words(whole))
    for asked, prompt in zip(writer.asked, writer.prompts[1:]):
        own = asked[-1]
        assert bool(own.get("reasoning_content")) is not drops
        assert "idea" in (own["content"] if drops else own["reasoning_content"])
        note, go_on = prompt[-2:]
        assert note["content"].startswith(_NOTES) and "idea" in note["content"]
        assert go_on == {"role": "user", "content": _GO_ON}
        # The newest notes replace the ones they were made from.
        assert len(prompt) == 3
    # The engine is told not to close the thought near the end of the window.
    assert writer.flags == [True] * len(writer.prompts)


@pytest.mark.parametrize("drops", [False, True], ids = ["shown", "dropped by the template"])
@pytest.mark.parametrize(
    "rest", ["The answer is 7.", _CALLS["json"]("short")], ids = ["said", "call"]
)
def test_a_thought_the_engine_closes_where_it_is_cut_goes_on(monkeypatch, drops, rest):
    """A native reasoning channel is closed at the end of every reply."""
    ideas = [f"idea{n}" for n in range(3000)]
    whole = f"<think>{' '.join(ideas)}</think>\n\n{rest}"
    writer = _Writer([whole, "Finished."], 2048, drops_thoughts = drops)
    given = writer.engine.generate_chat_response

    def reply(**kwargs):
        part = ""
        for part in given(**kwargs):
            yield part
        if part.startswith("<think>") and "</think>" not in part:
            yield part + "</think>"

    writer.engine.generate_chat_response = reply
    ran, events = writer.run(monkeypatch)
    shown = [text for text in _shown(events) if text != "Finished."]
    assert all(b.startswith(a) for a, b in zip(shown, shown[1:]))
    thought, _, said = shown[-1].rpartition("</think>")
    assert "".join(_words(thought.replace("</think>", " "))) == "".join(ideas)
    assert len(writer.asked) > 2 and ran == ([] if "7" in rest else [{"content": "short"}])
    # A chunk can end inside the tag of a call.
    assert said.strip() == "The answer is 7." or rest.startswith(said.strip())
    assert all(len(prompt) <= 5 for prompt in writer.prompts)


def test_without_notes_the_last_half_of_the_thought_is_there(monkeypatch):
    whole = f"<think>{_THOUGHT}</think>\n\nThe answer is 7."
    writer = _Writer([whole], 2048, notes = RuntimeError("out of memory"))
    _ran, events = writer.run(monkeypatch)
    assert _shown(events)[-1].endswith("The answer is 7.")
    assert all(p[-2]["content"].startswith("Where I had got to:") for p in writer.prompts[1:])


def test_a_model_that_only_answers_after_its_notes_ends_the_thought(monkeypatch):
    writer = _Writer([f"<think>{_THOUGHT}"], 2048)
    given = writer.engine.generate_chat_response

    def reply(*, messages, stats_holder, **kwargs):
        if messages[-1]["content"] != _GO_ON:
            yield from given(messages = messages, stats_holder = stats_holder, **kwargs)
            return
        yield "The answer"
        yield "The answer is 7."
        stats_holder["stats"] = {"usage": {"prompt_tokens": 900, "completion_tokens": 5}}

    writer.engine.generate_chat_response = reply
    _ran, events = writer.run(monkeypatch)
    said = _shown(events)[-1]
    assert said.endswith("\n</think>\n\nThe answer is 7.") and said.count("<think>") == 1


@pytest.mark.parametrize("cut_as", [{"finish_reason": "length"}, {"truncated": True}])
def test_a_cut_answer_reads_as_one(monkeypatch, cut_as):
    whole = "\n".join(f"{n}. line {n} of the story" for n in range(700))
    writer = _Writer([whole], 2048, cut_as = cut_as)
    _ran, events = writer.run(monkeypatch)
    assert _shown(events)[-1] == whole and len(writer.prompts) > 2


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
    call = _CALLS[style](_PAGE).replace("save_page", "render_html").replace("content", "code")
    writer = _Writer([ahead + call, "Finished."], 2048)
    ran, events = writer.run(monkeypatch, tools = [tools.RENDER_HTML_TOOL])
    [begun] = [e for e in events if e["type"] == "tool_start" and not e["arguments"]]
    assert [page["code"].strip() for page in ran] == [_PAGE] and len(writer.prompts) > 3
    assert _on_screen(events).split() == (ahead + "Finished.").split()
    ends = [e["tool_call_id"] for e in events if e["type"] == "tool_end"]
    assert ends == [begun["tool_call_id"]]


def test_a_reply_that_fits_is_one_request(monkeypatch):
    writer = _Writer([_CALLS["json"](_PAGE), "Finished."], 65_536)
    ran, _events = writer.run(monkeypatch)
    assert len(ran) == 1 and len(writer.prompts) == 2
    kept = json.loads(writer.prompts[-1][1]["tool_calls"][0]["function"]["arguments"])
    assert kept == {"content": _PAGE}


_SCRIPT = "".join(
    f"def step_{n}(state):\n    total = state['count'] + {n}\n    return total * {n}\n\n"
    for n in range(150)
)
_TERMINAL = {**_TOOL, "function": {**_TOOL["function"], "name": "terminal"}}


@pytest.mark.parametrize("style", _CALLS)
def test_a_call_that_begins_again_is_kept_and_the_run_goes_on(monkeypatch, style):
    saved = []
    monkeypatch.setattr(
        "core.inference.tools.save_cut_call",
        lambda text, session: saved.append((text, session)) or (".unsloth/kept.txt", True),
    )
    writer = _Writer([_CALLS[style](_SCRIPT * 9), _CALLS[style]("short"), "Finished."], 4096)
    ran, events = writer.run(monkeypatch, tools = [_TOOL, _TERMINAL])
    assert ran == [{"content": "short"}] and _shown(events)[-1] == "Finished."
    assert saved == [(_SCRIPT.rstrip(), "cut")]
    stopped = next(prompt for prompt in writer.prompts if prompt[-1]["role"] == "tool")
    call, result = stopped[-2:]
    assert "begun again from the top" in result["content"] and "kept.txt" in result["content"]
    assert len(json.dumps(call)) < 2000
    assert _count(stopped, [_TOOL, _TERMINAL]) <= 4096 * 3 // 4


# Few functions, each long enough for an outline of them all to be short.
_LONG = "".join(
    f"def step_{n}(value):\n"
    + "".join(f"    value = value + {n} * {k}  # one more line\n" for k in range(26))
    + "    return value\n\n\n"
    for n in range(14)
)
_FOLDED = "def step_7(value):  […28 lines…]\ndef step_8(value):  […28 lines…]\n"
_ENDS = {"xml": "</parameter>\n</function>\n</tool_call>", "gemma": '<|"|>}<tool_call|>'}


@pytest.mark.parametrize("finish", ["length", "stop"])
@pytest.mark.parametrize("own", ["", "@"], ids = ["copy alone", "own words first"])
@pytest.mark.parametrize("style", _ENDS)
def test_an_outline_the_model_copies_gets_into_no_call(monkeypatch, style, own, finish):
    copy = f"{own}\n\n\n{_FOLDED}" + _ENDS[style] * (finish == "stop")
    writer = _Writer([_CALLS[style](_LONG), "Finished."], 4096, instead = [(copy, finish, 0)])
    ran, events = writer.run(monkeypatch)
    shown = [prompt[-1]["content"] for prompt in writer.prompts[1:3]]
    assert ["lines…]" in text for text in shown] == [True, False]
    assert [call["content"].strip() for call in ran] == [_LONG.strip()]
    assert _shown(events)[-1] == "Finished."


@pytest.mark.parametrize("style", _ENDS)
def test_a_reply_that_only_copies_the_outline_is_asked_once_more_without_it(monkeypatch, style):
    copy = ("\n" + _FOLDED + _ENDS[style], "stop", 0)
    writer = _Writer([_CALLS[style](_LONG), "Finished."], 4096, instead = [copy, copy])
    ran, events = writer.run(monkeypatch)
    assert ran == [] and len(writer.prompts) == 4 and _shown(events)[-1] == "Finished."
    noted = writer.prompts[-1][-1]["content"]
    assert noted.startswith("This call did not run") and "lines…]" not in noted


_AGAIN = _SCRIPT[: _SCRIPT.index("def step_60")]
_WRITES = {
    "xml": lambda name, arguments: (
        f"<tool_call>\n<function={name}>\n"
        + "".join(
            f"<parameter={key}>\n{value if isinstance(value, str) else json.dumps(value)}\n</parameter>\n"
            for key, value in arguments.items()
        )
        + "</function>\n</tool_call>"
    ),
    "json": lambda name, arguments: (
        "<tool_call>\n" + json.dumps({"name": name, "arguments": arguments}) + "\n</tool_call>"
    ),
    "gemma": lambda name, arguments: (
        f"<|tool_call>call:{name}"
        + json.dumps(arguments, ensure_ascii = False)
        .replace('"edits": ', "edits:")
        .replace('"path": ', "path:")
        .replace('"code": ', "code:")
        .replace('"old_string": ', "old_string:")
        .replace('"new_string": ', "new_string:")
        .replace('"', '<|"|>')
        .replace("\\n", "\n")
        + "<tool_call|>"
    ),
    "mistral": lambda name, arguments: f"[TOOL_CALLS]{name}[ARGS]{json.dumps(arguments)}",
}


def _edits(text):
    return [{"old_string": "", "new_string": text}]


@pytest.mark.parametrize("style", _WRITES)
@pytest.mark.parametrize("name", ["python", "edit_file"])
def test_a_text_that_begins_again_ends_where_it_did(monkeypatch, style, name):
    def arguments(text):
        return {"code": text} if name == "python" else {"path": "a.py", "edits": _edits(text)}

    call = _WRITES[style](name, arguments(_AGAIN + _SCRIPT * 9))
    writer = _Writer([call], 2048)
    given = writer.engine.generate_chat_response

    def reply(*, messages, stats_holder, **kwargs):
        if messages[-1]["role"] == "tool":
            writer.replies[:] = ["Finished."]
        yield from given(messages = messages, stats_holder = stats_holder, **kwargs)

    writer.engine.generate_chat_response = reply
    ran, events = writer.run(monkeypatch, tools = [tools.PYTHON_TOOL, tools.EDIT_FILE_TOOL])
    [did] = ran
    text = did["code"] if name == "python" else did["edits"][0]["new_string"]
    assert text.rstrip() == _AGAIN.rstrip() and did == arguments(text)
    assert _shown(events)[-1] == "Finished."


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
    ran, events = writer.run(monkeypatch, tools = [tools.EDIT_FILE_TOOL, _TERMINAL])
    assert writer.prompts[1][-1]["content"].endswith(opening) and len(writer.prompts) == 3
    [did] = ran
    assert did == {"path": "a.py", "edits": _edits(_AGAIN.rstrip() + "\n")}
    assert _shown(events)[-1] == "Finished."


_OLD, _NEW = "x = {1: [2", 'y = {3: "4'
_PATCH = json.dumps({"path": "a.py", "edits": [{"old": _OLD, "new": _NEW}]})
_PATCHES = {
    "json": f'<tool_call>\n{{"name": "patch", "arguments": {_PATCH}}}\n</tool_call>',
    "gemma": f'<|tool_call>call:patch{{edits:[{{new:<|"|>{_NEW}<|"|>,old:<|"|>{_OLD}<|"|>}}],'
    'path:<|"|>a.py<|"|>}<tool_call|>',
    "mistral": f"[TOOL_CALLS]patch[ARGS]{_PATCH}",
    "llama": f'{{"name": "patch", "parameters": {_PATCH}}}',
}


@pytest.mark.parametrize("style", _PATCHES)
@pytest.mark.parametrize("key, value", [("old", _OLD), ("new", _NEW)])
def test_a_call_cut_inside_a_value_is_read(style, key, value):
    whole = _PATCHES[style]
    spelled = value if style == "gemma" else json.dumps(value)[1:-1]
    for size in range(1, len(value)):
        end = whole.index(spelled) + size
        [call] = parse_tool_calls_from_text(
            _closed(whole[:end], TOOL_XML_SIGNALS), enabled_tool_names = {"patch"}
        )
        written = json.loads(call["function"]["arguments"])["edits"][0][key]
        assert call["function"]["name"] == "patch" and value.startswith(written)
        assert len(written) >= size - 1


def test_text_that_calls_nothing_is_left_as_it_is():
    for text in ("Use {braces} and [this", "", "{not json", '{"a": 1'):
        assert not parse_tool_calls_from_text(_closed(text, TOOL_XML_SIGNALS))


def test_a_model_whose_calls_never_end_stops(monkeypatch):
    writer = _Writer([_CALLS["xml"](_SCRIPT * 9)] * 20, 4096)
    ran, events = writer.run(monkeypatch)
    kept = [prompt for prompt in writer.prompts if prompt[-1]["role"] == "tool"]
    assert ran == [] and len(kept) == 6
    assert _shown(events)[-1].endswith(TRUNCATED_TOOL_TURN_MESSAGE)


def test_a_call_the_callers_cap_cuts_ends_the_turn(monkeypatch):
    writer = _Writer([_CALLS["xml"](_PAGE), "Finished."], 4096)
    ran, events = writer.run(monkeypatch, max_tokens = 700)
    assert ran == [] and len(writer.prompts) == 1
    assert _shown(events)[-1].endswith(TRUNCATED_TOOL_TURN_MESSAGE)


def test_the_parts_share_the_callers_cap(monkeypatch):
    whole = "\n".join(f"{n}. line {n} of the story" for n in range(700))
    writer = _Writer([whole], 2048)
    _ran, events = writer.run(monkeypatch, max_tokens = 2500)
    assert writer.caps[0] == 2500 and writer.caps[1] < 2500
    said = _shown(events)[-1]
    assert whole.startswith(said) and _tokens(said) == 2500


def test_the_window_as_a_cap_is_no_cap(monkeypatch):
    """The UI sends the window for "no limit"."""
    whole = "\n".join(f"{n}. line {n} of the story" for n in range(700))
    writer = _Writer([whole], 2048)
    _ran, events = writer.run(monkeypatch, max_tokens = 2048)
    assert _shown(events)[-1] == whole and writer.caps[1:] == [None] * (len(writer.caps) - 1)


@pytest.mark.parametrize("cap", [1978, 1979, 1990, 2100])
def test_notes_leave_some_of_the_callers_cap(monkeypatch, cap):
    writer = _Writer([f"<think>{' '.join(f'idea{n}' for n in range(5000))}"], 2048)
    given, caps = writer.engine.generate_chat_response, []

    def reply(*, stats_holder, max_new_tokens, **kwargs):
        caps.append(max_new_tokens)
        yield from given(stats_holder = stats_holder, max_new_tokens = max_new_tokens, **kwargs)
        if "The context is almost full" in str(kwargs["messages"][-1]["content"]):
            stats_holder["stats"]["usage"]["completion_tokens"] = max_new_tokens

    writer.engine.generate_chat_response = reply
    writer.run(monkeypatch, max_tokens = cap)
    assert len(caps) == 3 and min(caps) > 0


@pytest.mark.parametrize("words", ["", "more words"])
@pytest.mark.parametrize("style", _CALLS)
def test_a_call_the_model_leaves_half_written_does_not_run(monkeypatch, style, words):
    call = _CALLS[style](_PAGE.replace("\\", "/"))
    writer = _Writer([call, "Finished."], 4096, instead = [(words, "stop", 0)])
    ran, events = writer.run(monkeypatch)
    assert ran == [] and len(writer.prompts) == 3 and _shown(events)[-1] == "Finished."
    assert writer.prompts[-1][-1]["content"].startswith("This call did not run")


@pytest.mark.parametrize("style", _WRITES)
def test_only_a_call_with_an_open_value_is_half_written(style):
    def calls_in(text):
        return parse_tool_calls_from_text(
            text, allow_incomplete = True, enabled_tool_names = {"edit_file"}
        )

    text = "x = {1: 2}\n<b>"
    call = _WRITES[style]("edit_file", {"path": "a.py", "edits": _edits(text)})
    for ahead in ("", call + "\n"):
        for after in ("", "\n", "\nDone."):
            assert not _half_written(ahead + call + after, calls_in, TOOL_XML_SIGNALS)
        first = len(ahead) + call.index("x = {1")
        for end in range(first, first + len(text)):
            assert _half_written((ahead + call)[:end], calls_in, TOOL_XML_SIGNALS)


@pytest.mark.parametrize("kind", ["answer", "call", "thought"])
def test_a_reply_the_window_has_no_room_for_ends_as_it_is(monkeypatch, kind):
    whole = {
        "answer": "\n".join(f"{n}. line {n} of the story" for n in range(700)),
        "call": _CALLS["json"](_PAGE),
        "thought": f"<think>{_THOUGHT}</think>\n\nThe answer is 7.",
    }[kind]
    writer = _Writer([whole], 4096)
    given = writer.engine.generate_chat_response

    def reply(**kwargs):
        if writer.prompts:
            raise ContextBudgetExceeded(4097, 4096)
        yield from given(**kwargs)

    writer.engine.generate_chat_response = reply
    question, stats = {"role": "user", "content": "x " * 6500}, {}
    ran, events = writer.run(monkeypatch, messages = [question], stats_holder = stats)
    said = _shown(events)[-1]
    assert ran == [] and len(writer.prompts) == 1
    assert said.endswith(TRUNCATED_TOOL_TURN_MESSAGE) if kind == "call" else whole.startswith(said)
    assert stats["stats"]["finish_reason"] == "length" and len(said) > 100


def test_a_reply_with_little_room_ends_too(monkeypatch):
    writer = _Writer(["\n".join(f"{n}. line {n} of the story" for n in range(9000))], 4096)
    writer.run(monkeypatch, messages = [{"role": "user", "content": "x " * 6880}])
    assert 2 < len(writer.prompts) <= 32_768 // (4096 // 16) + 1


def test_a_forced_tool_is_still_forced_after_a_cut_thought(monkeypatch):
    whole = f"<think>{_THOUGHT}</think>\n\n{_CALLS['json']('short')}"
    writer = _Writer([whole, "Finished."], 2048)
    given, forced = writer.engine.generate_chat_response, []

    def reply(**kwargs):
        forced.append(kwargs.get("forced_tools"))
        yield from given(**kwargs)

    writer.engine.generate_chat_response = reply
    ran, _events = writer.run(monkeypatch, tool_choice = "required")
    names = {"names": ["save_page"], "parallel": True}
    # The part of the thought, its notes, the rest with the call, and the answer.
    assert ran == [{"content": "short"}] and forced == [names, None, names, None]


def test_the_callers_own_partial_keeps_room_for_its_answer(monkeypatch):
    writer = _Writer([], 4096)
    seen = []

    def reply(*, stats_holder, **kwargs):
        seen.append(kwargs["thought_goes_on"])
        yield " the end."

    writer.engine.generate_chat_response = reply
    asked = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "This is"}]
    writer.run(monkeypatch, messages = asked, continue_final_message = True)
    writer.run(monkeypatch, messages = asked[:1])
    assert seen == [False, True]


def test_a_reply_that_repeats_itself_ends(monkeypatch):
    writer = _Writer(["the same line again\n" * 5000], 2048)
    writer.run(monkeypatch)
    assert len(writer.prompts) == 1


def test_a_reply_without_end_stops_at_the_limit(monkeypatch):
    whole = "\n".join(f"{n}. line {n} of the story" for n in range(40_000))
    writer = _Writer([whole], 4096)
    writer.run(monkeypatch)
    assert 32_768 // 4096 < len(writer.prompts) < 24


@pytest.mark.parametrize("managed", [False, True], ids = ["not fitted", "an engine of its own"])
def test_a_reply_the_app_cannot_take_up_ends(monkeypatch, managed):
    writer = _Writer([_CALLS["json"](_PAGE), "Finished."], 2048)
    if managed:
        monkeypatch.setattr(writer.engine, "_managed_engine", object())
        monkeypatch.setattr(writer.engine, "reap_dead_managed_engine", lambda: False)
    overflow = "truncate_oldest" if managed else None
    ran, _events = writer.run(monkeypatch, context_overflow = overflow)
    assert ran == [] and len(writer.prompts) == 1


def test_the_rest_of_a_reply_is_no_step(monkeypatch):
    calls = [_CALLS["xml"](_PAGE + str(n)) for n in range(3)]
    writer = _Writer([*calls, "Finished."], 2048)
    ran, events = writer.run(monkeypatch, max_tool_iterations = 3)
    assert len(ran) == 3 and _shown(events)[-1] == "Finished."


def test_the_rest_of_a_reply_has_the_number_of_its_step():
    cut, seen = CutReplies(2048), []
    for step in cut.steps(3):
        seen.append(step)
        cut.text = "cut" if seen == [0] else ""
    assert seen == [0, 0, 1, 2]


def test_the_history_holds_a_shortened_call_once_and_whole(monkeypatch):
    writer = _Writer([_CALLS["xml"](_PAGE), _CALLS["xml"]("a"), "Finished."], 4096)
    branches = []
    monkeypatch.setattr(
        "core.inference.tools.execute_tool",
        lambda *_a, conversation_branch = None, **_k: branches.append(conversation_branch) or "ok",
    )
    list(
        writer.engine.generate_chat_completion_with_tools(
            messages = [{"role": "user", "content": "Write page.html."}],
            tools = [_TOOL],
            session_id = "cut",
            max_tool_iterations = 4,
            permission_mode = "off",
            sandbox_level = "low",
            context_overflow = "truncate_oldest",
        )
    )
    calls = [
        json.loads(call["function"]["arguments"])["content"]
        for message in branches[-1]
        for call in message.get("tool_calls") or ()
    ]
    # The prompt had the call shortened by then.
    assert "elided" in json.dumps(writer.prompts[-2])
    assert [len(call) for call in calls] == [len(_PAGE), 1]


@pytest.mark.parametrize("window", [2048, 4096])
@pytest.mark.parametrize("ahead", ["", f"<think>{_THOUGHT}</think>\n\n"], ids = ["", "thought"])
def test_calls_after_a_shortened_one_keep_their_place(monkeypatch, window, ahead):
    calls = [_PAGE, "second", _PAGE.replace("row", "line"), "fourth"]
    writer = _Writer([ahead + "\n".join(map(_CALLS["xml"], calls)), "Finished."], window)
    ran, _events = writer.run(monkeypatch)
    assert [call["content"].strip() for call in ran] == calls
    prompt = writer.prompts[-1]
    [asked] = [message for message in prompt if message.get("tool_calls")]
    answered = [message["tool_call_id"] for message in prompt if message["role"] == "tool"]
    assert [call["id"] for call in asked["tool_calls"]] == answered and len(answered) == 4


def test_a_cut_call_beside_whole_ones_no_window_holds_ends_the_turn(monkeypatch):
    call = _CALLS["xml"]
    writer = _Writer([call(_PAGE) + "\n" + call(_SCRIPT * 9)], 4096)
    ran, events = writer.run(monkeypatch)
    assert ran == [] and writer.prompts[-1][-1]["role"] == "assistant"
    assert _shown(events)[-1].endswith(TRUNCATED_TOOL_TURN_MESSAGE)


def test_thoughts_cut_again_and_again_leave_room(monkeypatch):
    """Newer notes take the place of older ones, whose last part of the thought goes first."""
    replies = [
        f"<think>{' '.join(f'idea{n}.{k}' for k in range(900))}</think>\n\n{_CALLS['json'](f'page {n}')}"
        for n in range(4)
    ]
    writer = _Writer([*replies, "Finished."], 4096)
    question = {"role": "user", "content": "Write the pages. " + "They are short. " * 330}
    ran, events = writer.run(monkeypatch, messages = [question], max_tool_iterations = 8)
    assert ran == [{"content": f"page {n}"} for n in range(4)]
    assert _shown(events)[-1] == "Finished." and len(writer.asked) >= 3
    for prompt in writer.prompts:
        assert prompt[0]["content"] == question["content"]
        whole = [m for m in prompt if "The last part of my reasoning" in str(m.get("content"))]
        assert len(whole) <= 1
        # The question and the newest step stay whatever they take; everything older makes room.
        assert len(prompt) <= 3 or _count(prompt, [_TOOL]) <= 4096 * 3 // 4 + 64
