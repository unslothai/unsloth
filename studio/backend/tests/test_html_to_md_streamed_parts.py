# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from core.inference._html_to_md import html_to_markdown
from core.inference.tools import _render_page
from core.rag import parsers

_INTRO = " ".join(f"Install sentence {i} about setting up the project." for i in range(8))
_COMMAND = "docker run -d -v ${PWD}:/workspace/host unsloth/unsloth"
_RUNTIME = "$RC=function(b,a){document.getElementById(b)};"


def _slot(name: str, fallback: str = "<p>Loading...</p>") -> str:
    return f'<!--$?--><template id="B:{name}"></template>{fallback}<!--/$-->'


def _part(name: str, content: str) -> str:
    return f'<div hidden id="S:{name}">{content}</div>'


def _reveal(name: str) -> str:
    return f'<script>$RC("B:{name}","S:{name}")</script>'


def _page(body: str, tail: str) -> str:
    return (
        "<!DOCTYPE html><html><head><title>Docker</title></head><body><main><h1>Docker</h1>"
        f"<p>{_INTRO}</p>{body}<p>Requirement: a recent driver.</p></main>{tail}</body></html>"
    )


_DOCS = _page(
    f"<p>Run the following in PowerShell:</p>{_slot('0')}",
    f"{_part('0', f'<pre><code>{_COMMAND}</code></pre>')}"
    f'<script>{_RUNTIME}$RC("B:0","S:0")</script>',
)


def test_a_command_that_loads_last_is_read_where_it_belongs():
    out = _render_page(("html", "https://docs.example/docker", _DOCS), 20000)
    assert out.index("in PowerShell:") < out.index(_COMMAND) < out.index("Requirement:")
    assert out.count(_COMMAND) == 1
    assert "Loading" not in out


@pytest.mark.parametrize("main_content", [True, False])
def test_a_page_whose_whole_text_loads_last_is_read(main_content):
    article = f"<main><h1>RLS</h1><p>{_INTRO}</p></main>"
    page = f"<title>RLS</title><body>{_slot('1')}{_part('1', article)}{_reveal('1')}</body>"
    out = html_to_markdown(page, main_content = main_content)
    assert "Install sentence 7" in out
    assert "Loading" not in out


def test_a_saved_page_added_as_a_file_keeps_its_commands(tmp_path):
    saved = tmp_path / "docker.html"
    saved.write_text(_DOCS, encoding = "utf-8")
    text = "\n".join(page.text for page in parsers.parse(str(saved)))
    assert text.index("in PowerShell:") < text.index(_COMMAND) < text.index("Requirement:")
    assert "Loading" not in text


def test_nested_parts_and_late_segments_are_read_in_order():
    page = _page(
        _slot("0"),
        _part("0", f'<p>one</p><template id="P:2"></template>{_slot("1")}<p>five</p>')
        + _part("2", "<p>two</p>")
        + '<script>$RS("S:2","P:2")</script>'
        + _reveal("0")
        + _part("1", f"<div><div><p>three</p></div>{_slot('a')}</div>")
        + '<script>$RR("B:1","S:1",["app.css"])</script>'
        + _part("a", "<p>four</p>")
        + _reveal("a"),
    )
    out = html_to_markdown(page, main_content = True)
    places = [out.index(word) for word in ("one", "two", "three", "four", "five", "Requirement:")]
    assert places == sorted(places)
    assert "Loading" not in out


@pytest.mark.parametrize(
    "part",
    [
        '<table hidden><tbody id="S:3"><tr><td>8 GB</td></tr></tbody></table>',
        '<table hidden id="S:3"><tr><td>8 GB</td></tr></table>',
        '<table hidden><tr id="S:3"><td>8 GB</td></tr></table>',
    ],
)
def test_table_rows_that_load_last_join_their_table(part):
    slot = '<template id="P:3"></template>'
    if "<tr id" in part:
        slot = f"<tr>{slot}</tr>"
    page = _page(
        f"<table><tr><th>Memory</th></tr>{slot}</table>",
        part + '<script>$RS("S:3","P:3")</script>',
    )
    assert "| Memory |\n| --- |\n| 8 GB |" in html_to_markdown(page, main_content = True)


@pytest.mark.parametrize(
    "tail",
    [
        _part("0", "<p>Secret</p>"),
        _part("0", "<p>Secret</p>") + _reveal("1"),
        _part("0", "<p>Secret</p>") + '<script>$RC("B:9","S:0")</script>',
        _part("0", "<p>Secret</p>") + '<!-- <script>$RC("B:0","S:0")</script> -->',
        _part("0", "<p>Secret</p>") + '<pre>$RC("B:0","S:0")</pre>',
        _part("0", "<p>Secret</p>") + '<textarea>$RC("B:0","S:0")</textarea>',
        "<div hidden><p>Secret</p></div>" + _reveal("0"),
        '<div hidden id="S:0"><p>Secret</p>',
        "",
        _reveal("0"),
    ],
)
def test_a_part_that_no_script_places_stays_out(tail):
    out = html_to_markdown(_page(_slot("0"), tail), main_content = True)
    assert "Secret" not in out
    assert "Loading" in out
    assert "Requirement:" in out


def test_moving_a_part_leaves_what_is_hidden_around_it_hidden(tmp_path):
    page = _page(
        _slot("0"), f"<div hidden>{_part('0', '<p>late</p>')}<p>Secret</p></div>{_reveal('0')}"
    )
    saved = tmp_path / "page.html"
    saved.write_text(page, encoding = "utf-8")
    read = "\n".join(part.text for part in parsers.parse(str(saved)))
    for out in (html_to_markdown(page, main_content = False), read):
        assert out.index("late") < out.index("Requirement:")
        assert "Secret" not in out


def _many_parts(count: int) -> str:
    return _page(
        "".join(_slot(f"{i:x}") for i in range(count)),
        "".join(_part(f"{i:x}", f"<p>part {i}</p>") + _reveal(f"{i:x}") for i in range(count)),
    )


def _deep_parts(count: int) -> str:
    return _page(
        _slot("0"),
        "".join(
            _part(f"{i:x}", f"part {i} {_slot(f'{i + 1:x}')}") + _reveal(f"{i:x}")
            for i in range(count)
        ),
    )


def test_thousands_of_parts_convert_quickly():
    start = time.perf_counter()
    many = html_to_markdown(_many_parts(4000), main_content = True)
    deep = html_to_markdown(_deep_parts(4000), main_content = True)
    assert time.perf_counter() - start < 10
    assert many.count("part ") == deep.count("part ") == 4000
    assert many.index("part 3999") < many.index("Requirement:")


@pytest.mark.parametrize(
    "run",
    [
        '<div hidden id="S:0">',
        '<div hidden id="S:0"></div ',
        "<div hidden ",
        '<!--$?--><template id="B:0"></template>',
        '<template id="B:0',
        "<!--",
        "<script",
        '<table hidden><tr id="S:0">',
        '<div hidden id="S:0"><table hidden id="S:1"></div></table>',
        '$RC("B:0","S:0")',
    ],
)
def test_a_hostile_page_converts_quickly(run):
    page = _page("", _reveal("0") + run * (300_000 // len(run)))
    start = time.perf_counter()
    out = html_to_markdown(page, main_content = True)
    assert time.perf_counter() - start < 5
    assert "Requirement:" in out
