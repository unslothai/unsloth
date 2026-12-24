# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""UNSLOTH_STUDIO_STREAM_FUNCTION_CLOSE and UNSLOTH_STUDIO_STREAM_JSON_DATA skip per-token full rescans.

Both are default on. Visible text and tool dispatch must match the kill-switched path exactly, including
on turns that do carry a real call after the text that used to trigger the rescan."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from routes import inference
from routes.inference import _StreamingDisplayStrip, _strip_tool_xml_for_display

from .test_llama_cpp_tool_loop import (
    _make_backend,
    _record_tool_calls,
    _run_tool_loop,
    _web_search_tool,
)
from .test_llama_final_pass_bare_json_call import _content_stream, _final_pass

BACKEND_ROOT = Path(__file__).resolve().parents[1]
_NAMES = {"web_search", "python", "terminal"}
_PROSE = "A hash map stores keys in buckets chosen by a hash function. Collisions chain or probe. "
_DISPLAY_TEXTS = [
    _PROSE * 4,
    "<think>Consider </function> and </functions> here. " + _PROSE + "</think>" + _PROSE * 2,
    _PROSE + "</function>" + _PROSE + "</function> tail",
    "```xml\n<functions>\n<function>x</function>s\n</functions>\n</function_results>\n```\n"
    + _PROSE,
    "<functions>schema</functions>\n"
    + _PROSE
    + "<function=web_search><parameter=query>x</parameter></function>"
    + _PROSE,
    "<functions>schema</functions>\n"
    + _PROSE
    + '<tool_call>{"name": "web_search"}</tool_call>'
    + _PROSE,
    "<function_results>a</function_results>" + _PROSE + "</function" + " >" + _PROSE,
]


@pytest.mark.parametrize("text", _DISPLAY_TEXTS)
@pytest.mark.parametrize("names", [None, set(), _NAMES])
@pytest.mark.parametrize("auto_heal", [True, False])
def test_function_close_every_prefix_matches_the_full_strip(monkeypatch, text, names, auto_heal):
    monkeypatch.setattr(inference, "_STREAM_SCAN_FAST", True)
    for enabled in (True, False):
        monkeypatch.setattr(inference, "_STREAM_FUNCTION_CLOSE", enabled)
        strip = _StreamingDisplayStrip(auto_heal_tool_calls = auto_heal, enabled_tool_names = names)
        for end in range(1, len(text) + 1):
            assert strip.strip(text[:end]) == _strip_tool_xml_for_display(
                text[:end], auto_heal_tool_calls = auto_heal, enabled_tool_names = names
            )


def test_function_close_real_call_after_plural_tag_still_runs(monkeypatch):
    monkeypatch.setattr(inference, "_STREAM_FUNCTION_CLOSE", True)
    text = (
        "<functions>schema</functions>\n"
        + _PROSE * 40
        + "<function=web_search><parameter=query>late</parameter></function>"
    )
    payloads = []
    backend = _make_backend(
        monkeypatch,
        [_content_stream(text, 5), _content_stream("Done.", 5)],
        payloads,
    )
    calls = _record_tool_calls(monkeypatch, "RESULT_OK")
    events = _run_tool_loop(
        backend,
        [{"role": "user", "content": "Search."}],
        [_web_search_tool()],
        max_tool_iterations = 8,
        auto_heal_tool_calls = True,
    )
    assert calls == [("web_search", {"query": "late"})]
    assert len(payloads) == 2
    shown = "".join(e["text"] for e in events if e.get("type") == "content")
    assert "Done." in shown


_ROWS = [
    {"name": f"plan{i}", "kinds": ["a", "b]"], "meta": {"function": "x", "name": "y"}}
    for i in range(260)
]
_NESTED = json.dumps({"rows": _ROWS}, separators = (",", ":"))


@pytest.mark.parametrize(
    "answer, hidden",
    [
        (_NESTED, False),
        (_NESTED[:-1] + ',"name":"web_search","parameters":{"query":"q"}}', True),
        (_NESTED + '; {"name":"web_search","parameters":{"query":"z"}}', False),
        ('{"name":"web_search","parameters":{"query":"q","pad":' + json.dumps(_ROWS) + "}}", True),
    ],
)
@pytest.mark.parametrize("step", [7])
def test_json_data_matches_full_classifier(monkeypatch, answer, hidden, step):
    from core.inference import llama_cpp

    assert len(answer) > 16384
    monkeypatch.setattr(llama_cpp, "_STREAM_JSON_DATA", False)
    baseline = _final_pass(monkeypatch, answer, step = step)
    monkeypatch.setattr(llama_cpp, "_STREAM_JSON_DATA", True)
    assert _final_pass(monkeypatch, answer, step = step) == baseline
    # A real top-level call is never shown, whichever key comes first.
    assert (answer not in baseline) is hidden


@pytest.mark.parametrize(
    "env, expected",
    [
        ({}, "True True"),
        (
            {"UNSLOTH_STUDIO_STREAM_FUNCTION_CLOSE": "1", "UNSLOTH_STUDIO_STREAM_JSON_DATA": "1"},
            "True True",
        ),
        ({"UNSLOTH_STUDIO_STREAM_FUNCTION_CLOSE": "0"}, "False True"),
        ({"UNSLOTH_STUDIO_STREAM_JSON_DATA": " 0 "}, "True False"),
        ({"UNSLOTH_STUDIO_STREAM_XML_PREFIX": "0"}, "False True"),
        ({"UNSLOTH_STUDIO_STREAM_SCAN_FAST": "0"}, "False True"),
    ],
)
def test_default_on_and_kill_switches(env, expected):
    drop = (
        "UNSLOTH_STUDIO_STREAM_FUNCTION_CLOSE",
        "UNSLOTH_STUDIO_STREAM_JSON_DATA",
        "UNSLOTH_STUDIO_STREAM_XML_PREFIX",
        "UNSLOTH_STUDIO_STREAM_SCAN_FAST",
    )
    child_env = {k: v for k, v in os.environ.items() if k not in drop}
    child_env.update(env)
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "from core.inference import llama_cpp as l;"
        "from routes import inference as i;"
        "print(i._STREAM_FUNCTION_CLOSE, l._STREAM_JSON_DATA)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code, str(BACKEND_ROOT)],
        env = child_env,
        capture_output = True,
        text = True,
        check = True,
    )
    assert out.stdout.strip().splitlines()[-1] == expected
