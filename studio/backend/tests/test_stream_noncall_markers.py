# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from core.inference import tool_call_parser as parser  # noqa: E402
from routes import inference  # noqa: E402

NAMES = {"web_search", "python", "terminal", "write_file"}
GATES = (None, set(), NAMES, {"read_file", "search-docs"})


def _set_flags(fast: bool, noncall: bool) -> None:
    parser._STREAM_SCAN_FAST = fast
    inference._STREAM_SCAN_FAST = fast
    parser._STREAM_NONCALL_MARKERS = noncall
    inference._STREAM_NONCALL_MARKERS = noncall


@pytest.fixture(autouse = True)
def _restore_flags():
    saved = (
        parser._STREAM_SCAN_FAST,
        inference._STREAM_SCAN_FAST,
        parser._STREAM_NONCALL_MARKERS,
        inference._STREAM_NONCALL_MARKERS,
    )
    yield
    (
        parser._STREAM_SCAN_FAST,
        inference._STREAM_SCAN_FAST,
        parser._STREAM_NONCALL_MARKERS,
        inference._STREAM_NONCALL_MARKERS,
    ) = saved


def _count_strips(
    monkeypatch,
    text: str,
    step: int,
    gate = NAMES,
):
    calls = [0, 0]
    real_display = inference._strip_tool_xml_for_display
    real_full = parser.StreamingMarkupStripper._full_strip

    def display(*args, **kwargs):
        calls[0] += 1
        return real_display(*args, **kwargs)

    def full(self, *args, **kwargs):
        calls[1] += 1
        return real_full(self, *args, **kwargs)

    monkeypatch.setattr(inference, "_strip_tool_xml_for_display", display)
    monkeypatch.setattr(parser.StreamingMarkupStripper, "_full_strip", full)
    disp = inference._StreamingDisplayStrip(auto_heal_tool_calls = True, enabled_tool_names = gate)
    prep = parser.StreamingMarkupStripper(gate)
    out = []
    for end in range(step, len(text) + step, step):
        prefix = text[:end]
        out.append((prep.strip(prefix), disp.strip(prefix)))
    monkeypatch.undo()
    return calls, out


@pytest.mark.parametrize(
    "env_updates, expected",
    [
        ({}, ["True", "True"]),
        ({"UNSLOTH_STUDIO_STREAM_NONCALL_MARKERS": "1"}, ["True", "True"]),
        ({"UNSLOTH_STUDIO_STREAM_NONCALL_MARKERS": ""}, ["True", "True"]),
        ({"UNSLOTH_STUDIO_STREAM_NONCALL_MARKERS": "0"}, ["True", "False"]),
        ({"UNSLOTH_STUDIO_STREAM_NONCALL_MARKERS": " 0 "}, ["True", "False"]),
        ({"UNSLOTH_STUDIO_STREAM_SCAN_FAST": "0"}, ["False", "False"]),
        (
            {
                "UNSLOTH_STUDIO_STREAM_SCAN_FAST": "0",
                "UNSLOTH_STUDIO_STREAM_NONCALL_MARKERS": "1",
            },
            ["False", "False"],
        ),
    ],
)
def test_env_default_on_and_kill_switch(env_updates, expected):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_STUDIO_STREAM_SCAN_FAST", "UNSLOTH_STUDIO_STREAM_NONCALL_MARKERS")
    }
    env.update(env_updates)
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "from core.inference import tool_call_parser as p;"
        "from routes import inference as i;"
        "assert p._STREAM_NONCALL_MARKERS == i._STREAM_NONCALL_MARKERS;"
        "print(p._STREAM_SCAN_FAST, p._STREAM_NONCALL_MARKERS)"
    )
    res = subprocess.run(
        [sys.executable, "-c", code, str(BACKEND_ROOT)],
        env = env,
        capture_output = True,
        text = True,
        check = True,
    )
    assert res.stdout.strip().split()[-2:] == expected


def test_pipe_output_keeps_first_marker_and_partial_holds(monkeypatch):
    from core.inference import stream_call_filter

    _set_flags(True, True)
    result = "<｜tool▁outputs▁begin｜><｜tool▁output▁begin｜>r1<｜tool▁output▁end｜><｜tool▁outputs▁end｜>"
    tail = (
        "\n"
        + "".join(f"`x{i}` " for i in range(18))
        + "</tool_call|>[THINK]x[/THINK]\n`<function=web_search>` <|tool_calls_section_end|>"
    )
    for marker in (result, "<|tool_call|>"):
        text = marker + " ordinary text " * 48
        outputs = []
        for enabled in (False, True):
            with monkeypatch.context() as flags:
                flags.setattr(stream_call_filter, "STREAM_PIPE_CALLS", enabled)
                with monkeypatch.context() as count:
                    calls, prefixes = _count_strips(count, text, 1)
                if enabled:
                    # Short prefixes reset the sampled extension guard.
                    assert max(calls) < 160, calls
                else:
                    assert min(calls) > 600, calls
                assert parser._first_sentinel(marker, 0) == 0
                snapshots = []
                for names in GATES:
                    for end in (False, True):
                        g = parser.StreamingMarkupStripper(names, seg_final = end)
                        d = inference._StreamingDisplayStrip(
                            auto_heal_tool_calls = True, enabled_tool_names = names
                        )
                        for n in range(1, len(tail) + 1):
                            prefix = marker + tail[:n]
                            snapshots.append((g.strip(prefix), d.strip(prefix)))
                outputs.append((prefixes, snapshots))
        assert outputs[0] == outputs[1]


def test_noncall_markers_stay_incremental_and_match_stock(monkeypatch):
    body = "    acc += compute_step(idx)  # steady prose line\n" * 60
    text = (
        "Prompt format uses `<thinking>...</thinking>` and `[THINKING]...[/THINKING]` tags.\n"
        "DeepSeek chat template emits <｜begin▁of▁sentence｜><｜User｜>hi<｜Assistant｜>"
        " and closes with <｜end▁of▁sentence｜>.\n"
        'Helper syntax: foo_helper[ARGS]{"alpha": 1}, call_api(cb), and python[ARGS]{"code": "x = 1"}.\n'
        + body
    )
    _set_flags(True, True)
    fast_calls, fast_out = _count_strips(monkeypatch, text, 4, NAMES)
    _set_flags(True, False)
    stock_calls, stock_out = _count_strips(monkeypatch, text, 4, NAMES)
    assert fast_out == stock_out
    assert fast_calls == [0, 0]
    assert stock_calls[0] > len(text) // 4 - 80
    assert stock_calls[1] > len(text) // 4 - 40


@pytest.mark.parametrize("gate", GATES)
@pytest.mark.parametrize(
    "sample",
    [
        'prefix <think>hidden <tool_call>{"name":"web_search"}</tool_call></think> visible',
        'prefix [THINK]chain [TOOL_CALLS]web_search{"q":1}[/THINK] answer',
        "lead <thinking>still visible</thinking> then <think>inner</think> done",
        'lead <｜Assistant｜>answer<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>web_search\n```json\n{"q":"x"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>',
        "lead <｜end▁of▁sentence｜> then <｜tool_calls_begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>web_search\n{}\n<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
        'prose foo_helper[ARGS]{"a": 1} then web_search[ARGS]{"q": "hi"}',
        'bullet -web_search[ARGS]{"q": "hi"}',
        'hyphen -search-docs[ARGS]{"q": "hi"}',
        '[TOOL_CALLS]foo_helper[CALL_ID]12-web_search[ARGS]{"q": 1}',
        'exec python[ARGS]{"code": "<tool_call>{\\"name\\": \\"web_search\\"}</tool_call>"}',
        'exec python[ARGS]{"code": "call:web_search{q:1}"}',
        'prose call_helper() + foo_helper[ARGS]{"a": 1} then call' + " " * 60 + ":web_search{q:1}",
    ],
)
def test_char_by_char_and_split_boundaries_exact_parity(gate, sample):
    prefixes = [sample[:i] for i in range(1, len(sample) + 1)]
    for seg_final in (True, False):
        _set_flags(True, False)
        disp_ref = inference._StreamingDisplayStrip(
            auto_heal_tool_calls = True, enabled_tool_names = gate
        )
        prep_ref = parser.StreamingMarkupStripper(gate, seg_final = seg_final)
        ref = [(disp_ref.strip(p), prep_ref.strip(p)) for p in prefixes]

        _set_flags(True, True)
        disp_on = inference._StreamingDisplayStrip(
            auto_heal_tool_calls = True, enabled_tool_names = gate
        )
        prep_on = parser.StreamingMarkupStripper(gate, seg_final = seg_final)
        got = [(disp_on.strip(p), prep_on.strip(p)) for p in prefixes]

        assert got == ref
        for p, (d_out, p_out) in zip(prefixes, got):
            assert d_out == inference._strip_tool_xml_for_display(
                p, auto_heal_tool_calls = True, enabled_tool_names = gate
            )
            if not seg_final:
                assert p_out == parser.strip_tool_markup(p, final = False, enabled_tool_names = gate)


def test_randomized_chunks_and_rewinds_exact_parity():
    atoms = (
        "plain prose ",
        "<thinking>outline</thinking>",
        "[THINKING]notes[/THINKING]",
        "<think>secret</think>",
        "[THINK]plan[/THINK]",
        "<｜begin▁of▁sentence｜>",
        "<｜end▁of▁sentence｜>",
        "<｜User｜>",
        "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>web_search\n{}\n<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
        'foo_helper[ARGS]{"x": 1}',
        'python[ARGS]{"code": "1+1"}',
        'web_search[ARGS]{"q": "ok"}',
        '-web_search[ARGS]{"q": "dash"}',
        "#include <functional>\n",
        '<tool_call>{"name": "web_search", "arguments": {}}</tool_call>',
        "/// </param>\n",
        "\n",
    )
    rng = random.Random(20261217)
    for _ in range(300):
        gate = rng.choice(GATES)
        heal = rng.random() > 0.1
        text = "".join(rng.choice(atoms) for _ in range(rng.randint(3, 8)))
        seq = []
        pos = 0
        while pos < len(text):
            pos = min(len(text), pos + rng.randint(1, 7))
            seq.append(text[:pos])
            if rng.random() < 0.08 and len(seq) > 2:
                back = rng.randint(0, pos - 1)
                pos = back
                seq.append(text[:pos])

        _set_flags(True, False)
        d0 = inference._StreamingDisplayStrip(auto_heal_tool_calls = heal, enabled_tool_names = gate)
        p0 = parser.StreamingMarkupStripper(gate)
        prev = ""
        exp = []
        for s in seq:
            if not s.startswith(prev):
                p0.reset()
            exp.append((d0.strip(s), p0.strip(s)))
            prev = s

        _set_flags(True, True)
        d1 = inference._StreamingDisplayStrip(auto_heal_tool_calls = heal, enabled_tool_names = gate)
        p1 = parser.StreamingMarkupStripper(gate)
        prev = ""
        act = []
        for s in seq:
            if not s.startswith(prev):
                p1.reset()
            act.append((d1.strip(s), p1.strip(s)))
            prev = s

        assert act == exp
