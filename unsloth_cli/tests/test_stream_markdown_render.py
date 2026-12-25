# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""`unsloth chat` parses its Markdown when a frame is drawn, not once per streamed chunk."""

from __future__ import annotations

import io
import re
from types import SimpleNamespace

import pytest
import rich.live
import rich.markdown
from rich.console import Console

import unsloth_cli._inference as inference
from unsloth_cli._inference import stream_markdown

PARA = "Some **bold** text with `code` and a list:\n\n- one\n- two\n\n"


def _chunks(text, step = 3):
    return [text[:n] for n in range(step, len(text) + step, step)]


def _render(chunks, show_thinking, *, terminal):
    buf = io.StringIO()
    console = Console(file = buf, width = 80, force_terminal = terminal, color_system = None)
    raw = stream_markdown(iter([*chunks, {"meta": 1}]), show_thinking, console = console)
    return raw, buf.getvalue()


def test_parses_per_frame_not_per_chunk(monkeypatch):
    built, filtered = [], []
    real_init = rich.markdown.Markdown.__init__
    real_visible = inference.visible_text

    def _counting(self, *args, **kwargs):
        built.append(1)
        real_init(self, *args, **kwargs)

    def _counting_visible(*args, **kwargs):
        filtered.append(1)
        return real_visible(*args, **kwargs)

    monkeypatch.setattr(rich.markdown.Markdown, "__init__", _counting)
    monkeypatch.setattr(inference, "visible_text", _counting_visible)
    text = PARA * 60
    chunks = _chunks(text)
    raw, _ = _render(chunks, False, terminal = False)
    assert raw == text
    assert len(chunks) > 1000
    assert len(built) < 50
    assert len(filtered) < 50


def test_final_output_matches_the_full_reply():
    for text, show in [
        (PARA * 5, False),
        ("<think>hidden reasoning</think>" + PARA, False),
        ("<think>shown reasoning</think>" + PARA, True),
        ("partial <thi", False),
        ("   ", False),
    ]:
        raw, out = _render(_chunks(text), show, terminal = False)
        assert raw == text
        assert out == _render([text], show, terminal = False)[1]


def test_terminal_stream_renders():
    raw, out = _render(_chunks(PARA * 20), False, terminal = True)
    assert raw == PARA * 20
    assert "bold" in out


def test_tag_like_text_is_shown_as_written():
    text = (
        "Replace <your-api-key> with your key.\n\n"
        "Run git clone <repo-url> <directory>, a Vec<T> lives in /home/<user>/models/.\n\n"
        "<placeholder>\n\n"
        "Press <kbd>Ctrl</kbd>.\n\n"
        "</kbd> first\n\n"
        "**bold** and `code`\n"
    )
    raw, out = _render(_chunks(text), False, terminal = False)
    assert raw == text
    for kept in (
        "<your-api-key>",
        "<repo-url> <directory>",
        "Vec<T>",
        "/home/<user>/models/",
        "<placeholder>",
        "<kbd>Ctrl</kbd>",
        "</kbd> first",
    ):
        assert kept in out
    assert "bold and code" in out
    assert "**" not in out and "`" not in out


def test_table_preserves_rich_markdown_rendering():
    text = "| left | right |\n|---|---|\n| 12 | 34 |\n"
    buf = io.StringIO()
    console = Console(file = buf, width = 80, force_terminal = False, color_system = None)
    console.print(rich.markdown.Markdown(text))
    raw, out = _render(_chunks(text), False, terminal = False)
    assert raw == text
    assert out.strip() == buf.getvalue().strip()


_ANSI = re.compile(
    r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b\[([?\d;]*)([A-Za-z])|\r|\n|[^\x1b\r\n]+"
)


def _on_screen(output, height):
    """Scrollback and window of a terminal after *output*: the cursor cannot go above the window."""
    scrollback, window, row = [], [""], 0
    for match in _ANSI.finditer(output):
        part, count, code = match.group(0), match.group(1), match.group(2)
        if part == "\n":
            row += 1
            if row == len(window):
                window.append("")
            if len(window) > height:
                scrollback.append(window.pop(0))
                row -= 1
        elif code == "A":
            row = max(0, row - int(count))
        elif code == "K":
            window[row] = ""
        elif part != "\r" and not part.startswith("\x1b"):
            window[row] += part
    return "\n".join(line.rstrip() for line in scrollback + window).rstrip()


def _play(
    monkeypatch,
    chunks,
    *,
    height = 12,
    width = 60,
    on_frame = None,
):
    """Stream *chunks* with one redraw per chunk; return the bytes and what is left on the screen."""
    started = []
    real_start = rich.live.Live.start
    idle_thread = SimpleNamespace(start = lambda: None, stop = lambda: None, join = lambda: None)
    monkeypatch.setattr(rich.live, "_RefreshThread", lambda *_args: idle_thread)
    monkeypatch.setattr(
        rich.live.Live,
        "start",
        lambda self, *a, **k: started.append(self) or real_start(self, *a, **k),
    )
    monkeypatch.setenv("TERM", "xterm-256color")  # TERM=dumb (conftest.py) has no live area
    # A stopped clock: no frame is skipped because the one before it was slow.
    monkeypatch.setattr(inference, "time", SimpleNamespace(monotonic = lambda: 0.0), raising = False)
    buf = io.StringIO()
    console = Console(
        file = buf, width = width, height = height, force_terminal = True, legacy_windows = False
    )

    def stream():
        for index, chunk in enumerate(chunks):
            if isinstance(chunk, BaseException):
                raise chunk
            yield chunk
            if on_frame:
                on_frame(index, console)
            started[-1].refresh()

    try:
        stream_markdown(stream(), False, console = console)
    except KeyboardInterrupt:
        pass
    monkeypatch.undo()
    return buf.getvalue(), _on_screen(buf.getvalue(), height)


def _printed_once(text, width = 60):
    buf = io.StringIO()
    console = Console(file = buf, width = width, height = 500, force_terminal = True, legacy_windows = False)
    console.print(inference._literal_html_markdown(text))
    return _on_screen(buf.getvalue(), 5000)


_CODE = "```python\n" + "".join(f"value_{i} = {i}\n\n" for i in range(40)) + "```\n"


@pytest.mark.parametrize(
    "text",
    [
        PARA * 30,
        "Before.\n\n" + _CODE + "\nAfter.\n",
        _CODE.rstrip("`\n"),
        "".join(f"{i}. item **{i}**\n\n   more\n\n" for i in range(1, 30)) + "End\n",
        "".join(f"{i if i < 12 else 1}. item {i}\n" for i in range(1, 40)) + "\nEnd\n",
        "".join(f"- item {i}\n  - nested {i}\n" for i in range(30)) + "\nEnd\n",
        "See [the docs][1] and [notes].\n\n"
        + PARA * 10
        + "[1]: http://docs.example\n[notes]: http://notes.example\n",
        "See [x].\n\n" + PARA * 10 + "[x]: http://x.example\n",
        "[1]: http://docs.example\n\n" + PARA * 10 + "Again [1].\n\n" + PARA * 3,
        "| a | b |\n|---|---|\n" + "".join(f"| {i} | {'x' * i} |\n" for i in range(30)) + "\nEnd\n",
        "".join(f"> quoted {i}\n>\n" for i in range(30)) + "\nTitle\n---\n\n" + PARA * 3,
        PARA.replace("\n", "\r\n") * 10,
        "<think>" + PARA * 10 + "</think>" + PARA * 10,
    ],
    ids = "blocks code open-code numbers repeated-numbers bullets late-links late-x links table quote crlf thinking".split(),
)
def test_a_reply_taller_than_the_window_is_on_the_screen_once(monkeypatch, text):
    # One character per frame for the numbers, so that a frame ends in a bare "2".
    _, screen = _play(monkeypatch, _chunks(text, 1 if text[0] == "1" else 7))
    assert screen == _printed_once(inference.visible_text(text, False, final = True))


def test_finished_blocks_are_not_parsed_again(monkeypatch):
    parsed = []
    real = inference._literal_html_markdown
    monkeypatch.setattr(
        inference,
        "_literal_html_markdown",
        lambda text, *args: parsed.append(len(text)) or real(text, *args),
    )
    chunks = _chunks(PARA * 100, 40)
    output, _ = _play(monkeypatch, chunks)
    assert sum(parsed) < 1000 * len(chunks)
    assert len(output) < 1500 * len(chunks)


def test_a_finished_code_line_scrolls_up_while_the_block_is_open(monkeypatch):
    seen = []

    def look(_index, console):
        seen.append(_on_screen(console.file.getvalue(), 12))

    _play(monkeypatch, _chunks(_CODE, 20), on_frame = look)
    assert seen[-1].count("value_0 = 0") == 1


def test_a_ticked_box_is_not_taken_for_a_link(monkeypatch):
    seen = []
    _play(
        monkeypatch,
        _chunks("- [x] done\n\n" + PARA * 20, 20),
        on_frame = lambda _index, console: seen.append(_on_screen(console.file.getvalue(), 12)),
    )
    assert "[x] done" in seen[-1]


def test_no_row_is_filled_up_with_spaces(monkeypatch):
    # They wrap into a second row when the window gets narrower or "^C" is echoed after them.
    output, _ = _play(monkeypatch, _chunks("- one\n- two\n\nWords **here**\n\n" * 9, 9))
    assert not re.search(r" (?:\x1b\[[\d;]*m)*(?:\n|$)", output)


def test_a_list_past_a_hundred_items_repeats_no_words(monkeypatch):
    # The number column gets wider at 100, and every tenth item would then need a second row.
    text = "".join(f"{i}. item{i:03} {'b' * (28 if i % 10 == 0 else 9)}\n" for i in range(1, 121))
    _, screen = _play(monkeypatch, _chunks(text, 40), width = 40)
    assert screen.split() == _printed_once(text, 40).split()


def test_an_interrupted_reply_stays_whole(monkeypatch):
    # The open table is taller than the window; its first rows come back when the reply stops.
    text = "Intro\n\n| a |\n|---|\n" + "".join(f"| row {i} |\n" for i in range(40))
    _, screen = _play(monkeypatch, [*_chunks(text, 9), KeyboardInterrupt()])
    assert screen == _printed_once(text)


def test_a_resized_window_loses_no_text(monkeypatch):
    def resize(index, console):
        console.width = 60 if index % 40 < 20 else 30
        console.height = 12 if index % 30 < 15 else 6

    text = "".join(f"word{i} " * 9 + "\n\n" for i in range(40)) + _CODE
    output, _ = _play(monkeypatch, _chunks(text, 11), on_frame = resize)
    for i in range(40):
        assert f"word{i} " in output and f"value_{i} = " in re.sub(r"\x1b\[[\d;]*m", "", output)


def test_a_reply_with_nothing_to_show_is_one_blank_line(monkeypatch):
    for text in ("", "  ", "<think>only thoughts</think>"):
        output, screen = _play(monkeypatch, [text])
        assert screen == "" and output.count("\n") == 1
