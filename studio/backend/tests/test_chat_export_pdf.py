# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import base64
import html
import io
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

pymupdf = pytest.importorskip("pymupdf")

from auth.authentication import get_current_subject
import routes.chat_export as chat_export


def _client(authenticated: bool = True) -> TestClient:
    app = FastAPI()
    app.include_router(chat_export.router, prefix = "/api/chat-export")
    if authenticated:
        app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    return TestClient(app)


def _text(pdf: bytes) -> str:
    with pymupdf.open("pdf", pdf) as document:
        return "".join(page.get_text() for page in document)


def test_renders_text_in_several_scripts_with_title_metadata():
    body = (
        '<section class="message user"><h3 class="role">User</h3>'
        "<div class='content'><p>Hello 你好 Привет</p></div></section>"
        "<pre><code>print(4)</code></pre>"
    )
    response = _client().post("/api/chat-export/pdf", json = {"title": "My chat", "html": body})
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    text = _text(response.content)
    for needle in ("My chat", "Hello", "你好", "Привет", "print(4)"):
        assert needle in text
    with pymupdf.open("pdf", response.content) as document:
        assert document.metadata["title"] == "My chat"


def test_a_reply_quant_is_grey_and_regular_beside_the_bold_model_name():
    body = (
        '<section class="message assistant"><h3 class="role model-name">gemma-4-E2B-it '
        '<span class="quant">UD-Q4_K_XL</span></h3>'
        "<div class='content'><p>Hi</p></div></section>"
    )
    response = _client().post(
        "/api/chat-export/pdf", json = {"title": "Chat", "html": body, "model": "Qwen3-0.6B"}
    )
    assert response.status_code == 200
    with pymupdf.open("pdf", response.content) as document:
        spans = {
            span["text"].strip(): span
            for block in document[0].get_text("dict")["blocks"]
            for line in block.get("lines", [])
            for span in line["spans"]
        }
    name, quant, header = spans["gemma-4-E2B-it"], spans["UD-Q4_K_XL"], spans["Model: Qwen3-0.6B"]
    assert "SemiBold" in name["font"] and "SemiBold" not in quant["font"]
    assert quant["color"] == header["color"] == 0x595C60 != name["color"]


@pytest.mark.parametrize("role", ["user", "system"])
def test_typed_messages_keep_line_breaks_and_indentation(role):
    body = (
        f'<section class="message {role}"><h3 class="role">{role}</h3>'
        '<div class="content">def f():\n    return 1\na,b\n1,2</div></section>'
    )
    response = _client().post("/api/chat-export/pdf", json = {"title": "x", "html": body})
    assert response.status_code == 200
    assert "def f():\n    return 1\na,b\n1,2" in _text(response.content)


def test_code_and_headings_copy_as_written():
    code = (
        "class Foo:\n    def __init__(self, s):\n        return s[::-1]\n"
        "const f = (x) => x === 1 && x != 2 || x <= 3;\n"
        "git clone https://github.com/unslothai/unsloth.git"
    )
    body = (
        '<section class="message assistant"><h3 class="role">Assistant</h3><div class="content">'
        f"<h2>Office flow fine-tuning</h2><pre><code>{html.escape(code)}</code></pre>"
        "<p>Use <code>x =&gt; y</code> here.</p></div></section>"
    )
    response = _client().post(
        "/api/chat-export/pdf", json = {"title": "Fine-tune office files", "html": body}
    )
    assert response.status_code == 200
    text = _text(response.content)
    for needle in ("Fine-tune office files", "Office flow fine-tuning", code, "x => y"):
        assert needle in text


@pytest.mark.parametrize("letter", ["ü", "ğ", "ă", "ů", "Ţ", "ĳ", "Ẽ"])
def test_letters_the_title_font_warns_about_still_export(letter):
    body = f"<h2>Vorteile f{letter}r <strong>alle</strong></h2><p>Text</p>"
    response = _client().post(
        "/api/chat-export/pdf", json = {"title": f"Rezept f{letter}r Apfelkuchen", "html": body}
    )
    assert response.status_code == 200
    assert response.content.startswith(b"%PDF")
    text = _text(response.content)
    assert f"Rezept f{letter}r Apfelkuchen" in text and f"Vorteile f{letter}r alle" in text


def test_a_link_the_library_refuses_does_not_stop_the_export():
    body = '<p><a href="https://example.com/a)b">Careers</a></p>'
    response = _client().post("/api/chat-export/pdf", json = {"title": "x", "html": body})
    assert response.status_code == 200
    assert "Careers" in _text(response.content)


def test_long_chats_span_pages():
    body = "".join(f"<p>line {index}</p>" for index in range(400))
    response = _client().post("/api/chat-export/pdf", json = {"title": "", "html": body})
    assert response.status_code == 200
    with pymupdf.open("pdf", response.content) as document:
        assert document.page_count > 1
    assert "line 399" in _text(response.content)


def _message(role: str, content: str) -> str:
    return (
        f'<section class="message {role}"><h3 class="role">{role}</h3>'
        f'<div class="content">{content}</div></section>'
    )


def test_every_question_and_answer_is_exported():
    from core.chat_pdf import render_chat_pdf
    for length in range(50, 80, 6):
        body = "".join(
            _message("user", f"question{index}?")
            + _message("assistant", f"<p>answer{index}: {'word ' * length}end{index}.</p>")
            for index in range(6)
        )
        text = _text(render_chat_pdf("Six questions", body))
        for index in range(6):
            assert {f"question{index}?", f"answer{index}:", f"end{index}."} <= set(text.split())


@pytest.mark.parametrize(
    "block, gap",
    [
        ("<p>one</p>", 525),
        ("<p>one</p>\n&lt;div&gt;two&lt;/div&gt;\n", 525),
        ("<p>one</p><details><summary>two</summary><p>three</p></details>", 525),
        ("<ul><li>one<pre><code>two\n</code></pre>three</li><li>four</li></ul>", 495),
        ("<ul><li>one<ul><li>two</li></ul>three</li></ul>", 500),
        ("<ul><li>one<table><tr><td>two</td></tr></table>three</li></ul>", 497),
        ("<ul><li>one</li><li></li></ul>", 515),
    ],
    ids = ["text", "raw-html", "details", "code", "nested-list", "table", "empty-item"],
)
def test_nothing_after_a_block_at_the_end_of_a_page_is_lost(block, gap):
    from core.chat_pdf import render_chat_pdf
    for margin in (gap - 6, gap, gap + 6):
        body = (
            _message("assistant", f'<p style="margin-bottom: {margin}pt">start</p>{block}')
            + _message("user", "question")
            + _message("assistant", "<p>last answer</p>")
        )
        text = _text(render_chat_pdf("x", body))
        for word in ("one", "two", "three", "four", "question", "last answer"):
            assert (word in text) == (word in body), (margin, word)


def test_a_line_that_ends_exactly_with_the_page_does_not_hide_the_rest():
    from core.chat_pdf import render_chat_pdf
    body = _message(
        "assistant", '<p style="margin-bottom: 488.98pt">start</p><p>one</p>'
    ) + _message("user", "question")
    assert "question" in _text(render_chat_pdf("x", body))


def test_a_table_that_fills_a_page_is_exported_once(monkeypatch):
    import core.chat_pdf as chat_pdf
    monkeypatch.setattr(chat_pdf, "MAX_EXPORT_PAGES", 5)
    for lead in range(18, 24):
        cells = ["one line"] * lead + ["two<br>lines"] * 6 + ["one line"] * 16
        rows = "".join(f"<tr><td>{cell}</td></tr>" for cell in cells)
        body = _message("assistant", f"<table>{rows}</table><p>after</p>")
        assert _text(chat_pdf.render_chat_pdf("x", body)).count("one line") == lead + 16


def test_a_table_row_longer_than_a_page_keeps_its_end():
    from core.chat_pdf import render_chat_pdf

    cell = " ".join(f"word{index}" for index in range(500))
    body = (
        _message("assistant", f"<table><tr><td>{cell}</td><td>b</td><td>c</td></tr></table>")
        + _message("user", "question")
        + _message("assistant", "<p>last answer</p>")
    )
    words = _text(render_chat_pdf("x", body)).split()
    assert {f"word{index}" for index in range(500)} | {"question", "last"} <= set(words)


@pytest.mark.parametrize(
    "run",
    ["ภาษาไทยไม่เว้นวรรคระหว่างคำ" * 6, "a" * 200],
    ids = ["thai", "long-token"],
)
@pytest.mark.parametrize("template", ["<p>{}</p>", "<pre><code>{}</code></pre>"], ids = ["p", "pre"])
def test_text_without_break_points_wraps_inside_the_page(run, template):
    body = template.format(f"{run}TAILMARK")
    response = _client().post("/api/chat-export/pdf", json = {"title": "x", "html": body})
    assert response.status_code == 200
    assert "TAILMARK" in _text(response.content).replace("\n", "")


@pytest.mark.parametrize(
    "headers, cell",
    [
        (
            "Category January February March April May June July August September October November December",
            "$1,234.56",
        ),
        (
            "order_id customer_email shipping_address created_at updated_at total_amount status",
            "someone.with.a.long.name@example.com",
        ),
        ("Item Q1 Q2 Total", "$1,234.56"),
    ],
    ids = ["months", "wide-cells", "narrow"],
)
def test_tables_keep_every_column_and_whole_cells(headers, cell):
    headers = headers.split()
    row = "".join(f"<td>{cell}</td>" for _ in headers)
    body = (
        "<table><tr>"
        + "".join(f"<th>{header}</th>" for header in headers)
        + "</tr>"
        + f"<tr>{row}</tr>" * 3
        + "</table>"
    )
    response = _client().post("/api/chat-export/pdf", json = {"title": "x", "html": body})
    assert response.status_code == 200
    lines = _text(response.content).splitlines()
    assert set(headers + [cell]) <= set(lines)


def test_narrow_chats_keep_their_font_size():
    response = _client().post(
        "/api/chat-export/pdf", json = {"title": "x", "html": "<p>plain words</p>"}
    )
    with pymupdf.open("pdf", response.content) as document:
        sizes = {
            span["size"]
            for block in document[0].get_text("dict")["blocks"]
            for line in block.get("lines", [])
            for span in line["spans"]
            if "plain words" in span["text"]
        }
    assert [round(size, 1) for size in sizes] == [10.5]


def test_a_wide_table_shrinks_only_its_own_page():
    columns = "".join(f"<th>column{index}</th>" for index in range(13))
    paragraphs = "".join(f"<p>para {index}</p>" for index in range(90))
    body = f"{paragraphs}<table><tr>{columns}</tr></table>{paragraphs}"
    response = _client().post("/api/chat-export/pdf", json = {"title": "x", "html": body})
    with pymupdf.open("pdf", response.content) as document:
        sizes = [
            {
                round(span["size"], 1)
                for block in page.get_text("dict")["blocks"]
                for line in block.get("lines", [])
                for span in line["spans"]
                if span["text"].startswith(("para", "column"))
            }
            for page in document
        ]
        text = "".join(page.get_text() for page in document)
    assert "column12" in text
    assert text.count("para 89") == 2
    assert sizes[0] == {10.5} and sizes[-1] == {10.5}
    assert any(max(page) < 10.5 for page in sizes if page)


def test_links_keep_their_addresses():
    columns = "".join(f"<th>column{index}</th>" for index in range(13))
    paragraphs = "".join(f"<p>para {index}</p>" for index in range(90))
    body = (
        '<p><a href="https://example.com/x">Example</a> <a href="#fn1">note</a></p>'
        '<p><a href="https://example.com/r">one</a> gap <a href="https://example.com/r">two</a></p>'
        f'{paragraphs}<table><tr>{columns}<th><a href="https://example.com/t">cell</a></th></tr></table>'
        f'{paragraphs}<p><a href="mailto:a@example.com">mail</a></p>'
    )
    response = _client().post("/api/chat-export/pdf", json = {"title": "x", "html": body})
    assert response.status_code == 200
    with pymupdf.open("pdf", response.content) as document:
        links = [
            (link["uri"], page.get_textbox(link["from"] + (-1, -1, 1, 1)).strip())
            for page in document
            for link in page.get_links()
        ]
    assert links == [
        ("https://example.com/x", "Example"),
        ("https://example.com/r", "one"),
        ("https://example.com/r", "two"),
        ("https://example.com/t", "cell"),
        ("mailto:a@example.com", "mail"),
    ]


_CODE = "<pre><code>x = 1\n</code></pre>"


def _lines(body: str) -> list[tuple[str, float]]:
    response = _client().post("/api/chat-export/pdf", json = {"title": "x", "html": body})
    assert response.status_code == 200
    with pymupdf.open("pdf", response.content) as document:
        return [
            ("".join(span["text"] for span in line["spans"]), line["bbox"][0])
            for page in document
            for block in page.get_text("dict")["blocks"]
            for line in block.get("lines", [])
        ]


def test_steps_split_by_code_keep_their_numbers():
    body = (
        f"<ol><li>Make</li></ol>{_CODE}"
        f'<ol start="2"><li>Install <strong>it</strong></li></ol>{_CODE}'
        '<ol start="3">\n<li><p>Run</p>\n<p>Second paragraph</p>\n</li>\n<li><p>Stop</p>\n</li>\n</ol>'
    )
    lines = dict(_lines(body))
    steps = ["1. Make", "2. Install it", "3. Run", "4. Stop"]
    assert set(steps) <= set(lines)
    assert max(lines[step] for step in steps) - min(lines[step] for step in steps) < 0.2
    assert lines["Second paragraph"] > lines["3. Run"] + 10


@pytest.mark.parametrize(
    "start, items, expected",
    [
        ("0", 2, ["0. item", "1. item"]),
        ("9", 2, ["9. item", "10. item"]),
        ("1999", 1, ["1999. item"]),
        ("999999999", 1, ["999999999. item"]),
        ("1", 1001, ["1. item", "100. item", "1001. item"]),
    ],
)
def test_list_numbers_are_whole(start, items, expected):
    body = f'<ol start="{start}">' + "<li>item</li>" * items + "</ol>"
    lines = dict(_lines(body))
    assert set(expected) <= set(lines)
    assert min(lines[number] for number in expected) >= 59.9


def test_right_to_left_text_starts_on_the_right():
    body = (
        '<ol dir="rtl"><li><span dir="auto">حمّل PyCharm</span></li>'
        '<li><p dir="auto">ثانيًا</p></li><li><span dir="ltr">Done!</span></li></ol>'
        '<ol dir="rtl" start="100"><li>مئة</li></ol>'
        '<ul dir="rtl"><li>بند<ul dir="ltr"><li>inner</li></ul></li></ul>'
        '<blockquote dir="rtl"><p dir="auto">اقتباس</p></blockquote>'
        '<p dir="auto">استخدم <code>--help</code></p>'
    )
    response = _client().post("/api/chat-export/pdf", json = {"title": "كم سعر Pro", "html": body})
    assert response.status_code == 200
    with pymupdf.open("pdf", response.content) as document:
        words = {word[4]: word[0] for word in document[0].get_text("words")}
        bars = [drawing["rect"].x0 for drawing in document[0].get_drawings()]
    for marker in ("1", "2", "100", "\u2022"):
        assert words.get(marker, 0) > 500, marker
    assert words["Pro"] > 400
    assert next(left for word, left in words.items() if "inner" in word) < 100
    assert {"--help", "Done!"} <= set(words)
    assert max(bars) > 540


@pytest.mark.parametrize(
    "container",
    [
        '<ol dir="rtl"><li><p dir="auto">بند</p>{}</li></ol>',
        '<ul dir="rtl"><li><span dir="auto">بند</span>{}</li></ul>',
        '<blockquote dir="rtl"><p dir="auto">اقتباس</p>{}</blockquote>',
        '<blockquote dir="rtl"><ul dir="rtl"><li><p dir="auto">بند</p>{}</li></ul></blockquote>',
    ],
)
def test_code_blocks_in_right_to_left_lists_and_quotes_run_left_to_right(container):
    code = '<pre><code>print("hello");\nx = 1 # done!</code></pre>'
    response = _client().post(
        "/api/chat-export/pdf", json = {"title": "Chat", "html": container.format(code)}
    )
    assert response.status_code == 200
    with pymupdf.open("pdf", response.content) as document:
        words = {word[4]: word[0] for word in document[0].get_text("words")}
    assert {'print("hello");', "done!"} <= set(words)
    assert words['print("hello");'] < 120


def _drawn_lines(body: str) -> list[str]:
    response = _client().post("/api/chat-export/pdf", json = {"title": "Chat", "html": body})
    assert response.status_code == 200
    lines = {}
    with pymupdf.open("pdf", response.content) as document:
        for block in document[0].get_text("rawdict")["blocks"]:
            for line in block.get("lines", ()):
                for span in line["spans"]:
                    for char in span["chars"]:
                        if char["c"].strip():
                            lines.setdefault(round(char["origin"][1]), []).append(
                                (char["origin"][0], char["c"])
                            )
    return ["".join(char for _, char in sorted(line)) for _, line in sorted(lines.items())]


def test_code_formulas_and_items_keep_their_own_direction_when_scripts_mix():
    word = "שלום"
    drawn = word[::-1]
    lines = _drawn_lines(
        f'<p dir="auto">{word} <code>print("{word}");</code> {word}</p>'
        f'<p dir="auto">{word} <span class="formula">$a = {word} + b!$</span> {word}</p>'
        f'<p dir="auto">{word} <code>a.py</code>, <code>b.py</code></p>'
        f'<p dir="auto"><code>--</code> {word}</p>'
        f'<ul dir="rtl"><li><span dir="auto">Run {word} now!</span></li></ul>'
        f'<ol dir="ltr" start="3"><li><span dir="auto">{word} Python!</span></li></ol>'
        f'<ol dir="rtl"><li><p dir="auto">One!<br><em>two!<br>{word} b!</em></p></li></ol>'
    )
    assert lines[-9:] == [
        f'{drawn}print("{drawn}");{drawn}',
        f"{drawn}$a={drawn}+b!${drawn}",
        f"b.py,a.py{drawn}",
        f"{drawn}--",
        f"Run{drawn}now!\u2022",
        f"3.!Python{drawn}",
        "One!.1",
        "two!",
        f"{drawn}b!",
    ]


@pytest.mark.parametrize(
    "text", ['<p dir="auto">{}</p>', '<h2 dir="auto">{}</h2>', '<span dir="auto">{}</span>']
)
def test_markers_stay_on_the_side_of_their_list(text):
    hebrew, english = text.format("שלום"), text.format("English <code>x</code> item!")
    lines = _drawn_lines(
        f'<ol dir="rtl"><li>{hebrew}</li><li>{english}</li></ol>'
        f'<ul dir="rtl"><li>{hebrew}</li><li>{english}</li></ul>'
        f'<ol dir="ltr" start="3"><li>{english}</li><li>{hebrew}</li></ol>'
    )
    drawn = "שלום"[::-1]
    assert lines[-6:] == [
        f"{drawn}.1",
        "Englishxitem!.2",
        f"{drawn}\u2022",
        "Englishxitem!\u2022",
        "3.Englishxitem!",
        f"4.{drawn}",
    ]


def test_paragraphs_of_an_item_stand_on_the_side_of_their_list():
    hebrew, english = '<p dir="auto">שלום</p>', '<p dir="auto">English!</p>'
    body = f'<ul dir="rtl"><li>{hebrew}{english}</li></ul><ul dir="ltr"><li>{english}{hebrew}</li></ul>'
    response = _client().post("/api/chat-export/pdf", json = {"title": "Chat", "html": body})
    with pymupdf.open("pdf", response.content) as document:
        words = [
            word for word in document[0].get_text("words") if len(word[4]) > 3 and word[1] > 130
        ]
    assert [word[0] > 306 for word in sorted(words, key = lambda word: word[1])] == [
        True,
        True,
        False,
        False,
    ]


def test_a_right_to_left_title_of_an_english_chat_keeps_its_order():
    response = _client().post(
        "/api/chat-export/pdf", json = {"title": "מדריך Large Model (LLM)", "html": "<p>Hi (x)</p>"}
    )
    with pymupdf.open("pdf", response.content) as document:
        chars = [
            (char["origin"][0], char["c"])
            for block in document[0].get_text("rawdict")["blocks"]
            for line in block.get("lines", ())
            for span in line["spans"]
            for char in span["chars"]
            if span["size"] > 20 and char["c"].strip()
        ]
    assert "".join(char for _, char in sorted(chars)) == "LargeModel(LLM)" + "מדריך"[::-1]


def test_every_line_of_a_formula_runs_left_to_right():
    word = "שלום"
    drawn = word[::-1]
    formula = f'<span class="formula">$a = {word} + b!\n{word} = -c!$</span>'
    lines = _drawn_lines(
        f'<p dir="auto">{word} {formula}</p>'
        f'<ol dir="rtl"><li><p dir="auto">{word}</p></li><li><p dir="auto">See {formula} {word} ok!</p></li></ol>'
    )
    assert lines[-5:] == [
        f"$a={drawn}+b!{drawn}",
        f"{drawn}=-c!$",
        f"{drawn}.1",
        f"See$a={drawn}+b!.2",
        f"{drawn}=-c!${drawn}ok!",
    ]


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ('<p dir="auto">שלום Run <code>x</code> now!</p>', ["!Runxnowםולש"]),
        ('<p dir="auto">Hi שלום <code>x</code> אב!</p>', ["Hiבאxםולש!"]),
        ('<p dir="auto">שלום Large Model (LLM)</p>', ["LargeModel(LLM)םולש"]),
        (
            '<ul dir="rtl"><li><span dir="auto">שלום <span class="formula">$a!\nb + אב = -c!$</span></span></li></ul>',
            ["$a!םולש\u2022", "b+בא=-c!$"],
        ),
        (
            '<p dir="auto">\u062f\u0648\u0631 (\u0632\u0631) $12</p>',
            ["12$(\ufead\ufeaf)\ufead\ufeed\ufea9"],
        ),
        ('<p dir="auto">Hi (\u0632\u0631) $12</p>', ["Hi(\ufead\ufeaf)$12"]),
        ('<p dir="auto">\u062f\u0648\u0631 <code>x</code> 5%</p>', ["%5x\ufead\ufeed\ufea9"]),
        ('<div class="content" dir="auto">English אב\n(123) - 4</div>', ["Englishבא", "(123)-4"]),
        ('<p dir="auto">אב <code>x</code> $<strong>12</strong></p>', ["$12xבא"]),
        ('<p dir="auto">אמר "Run אב" x</p>', ['x"באRun"רמא']),
        ('<p dir="auto">אב</p><pre><code>f("אב") + 1</code></pre>', ['f("בא")+1']),
        ('<p dir="auto">Run (שלום) + 1 {אב}!</p>', ["Run(םולש)+{בא}1!"]),
    ],
)
def test_mixed_lines_are_drawn_in_the_order_a_browser_draws_them(body, expected):
    assert _drawn_lines(body)[-len(expected) :] == expected


@pytest.mark.parametrize(
    "outer",
    [
        '<ul dir="rtl"><li><span dir="auto">שלום</span>{}</li></ul>',
        '<blockquote dir="rtl"><p dir="auto">שלום</p>{}</blockquote>',
    ],
)
def test_lists_and_quotes_without_letters_take_the_side_around_them(outer):
    code = '<ul><li><span dir="ltr"><code>a.py</code></span></li></ul>'
    body = outer.format(
        f'{code}<ol><li><span dir="ltr">2025</span></li></ol><blockquote>{code}</blockquote>'
    )
    assert _drawn_lines(body)[-3:] == ["a.py\u2022", "2025.1", "a.py\u2022"]
    response = _client().post("/api/chat-export/pdf", json = {"title": "Chat", "html": body})
    with pymupdf.open("pdf", response.content) as document:
        bars = [
            box.x0
            for box in (drawing["rect"] for drawing in document[0].get_drawings())
            if box.width < 3
        ]
        assert (
            min(word[0] for word in document[0].get_text("words") if word[4] in ("a.py", "2025"))
            > 400
        )
    assert bars and min(bars) > 400


def test_nested_lists_keep_their_own_numbers():
    body = (
        f'<ol start="3"><li>outer<ol><li>one</li></ol></li><li>next<ol start="7"><li>seven{_CODE}'
        f"after</li></ol></li><li>{_CODE}</li><li></li><li><h3>Title</h3></li></ol>"
    )
    text = [line.strip() for line, _ in _lines(body)]
    order = ["3. outer", "1. one", "4. next", "7. seven", "after", "5.", "6.", "7. Title"]
    assert [line for line in text if line in order] == order


def test_done_and_open_tasks_differ():
    body = (
        '<ul><li><input checked="" disabled="" type="checkbox"> Read</li>'
        '<li><input disabled="" type="checkbox"> Write</li></ul>'
        '<ol start="2"><li><input checked="" disabled="" type="checkbox"> Ship</li></ol>'
    )
    text = "\n".join(line for line, _ in _lines(body))
    for needle in ("\u2611 Read", "\u2610 Write", "2. \u2611 Ship"):
        assert needle in text


def test_formulas_copy_as_written():
    tex = "$$\n\\begin{aligned}\na &= b \\\\\n&\\iff \\text{difference}\n\\end{aligned}\n$$"
    body = (
        '<p>So <span class="formula">$\\{1, n\\}$</span>:</p>'
        f'<p><span class="formula formula-display">{html.escape(tex)}</span></p>'
    )
    text = "\n".join(line for line, _ in _lines(body))
    assert "So $\\{1, n\\}$:" in text
    assert tex in text


def test_only_data_images_embed(tmp_path):
    png = io.BytesIO()
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 4, 4), False)
    png.write(pixmap.tobytes("png"))
    local = tmp_path / "secret.png"
    local.write_bytes(png.getvalue())
    encoded = base64.b64encode(png.getvalue()).decode()

    def image_count(source: str) -> int:
        response = _client().post(
            "/api/chat-export/pdf", json = {"title": "x", "html": f'<img src="{source}">'}
        )
        assert response.status_code == 200
        with pymupdf.open("pdf", response.content) as document:
            return sum(1 for image in document[0].get_images() if image[2:4] == (4, 4))

    assert image_count(f"data:image/png;base64,{encoded}") == 1
    assert image_count(str(local)) == 0
    assert image_count(local.as_uri()) == 0


@pytest.mark.parametrize(
    "mode, options, embedded",
    [("RGBA", {"lossless": True}, "png"), ("RGB", {"quality": 80}, "jpeg")],
)
def test_webp_attachment_embeds_in_pdf(mode, options, embedded):
    from PIL import Image, ImageCms

    size = (43, 29)
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB", 5000)).tobytes()
    webp = io.BytesIO()
    Image.new(mode, size, (50, 100, 200, 180)[: len(mode)]).save(
        webp, "WEBP", icc_profile = profile, **options
    )
    encoded = base64.b64encode(webp.getvalue()).decode("ascii")
    body = (
        '<section class="message user"><h3 class="role">User</h3>'
        f'<div class="content"><p><img src="data:image/webp;base64,{encoded}" alt=""></p>'
        "Can you read the route map?</div></section>"
    )
    response = _client().post("/api/chat-export/pdf", json = {"title": "Route map", "html": body})
    assert response.status_code == 200
    with pymupdf.open("pdf", response.content) as document:
        xrefs = [image[0] for page in document for image in page.get_images()]
        embedded_images = []
        for xref in xrefs:
            image = document.extract_image(xref)
            kind, space = document.xref_get_key(xref, "ColorSpace")
            if kind == "xref":
                space = document.xref_object(int(space.split()[0]))
            icc = re.search(r"/ICCBased (\d+) 0 R", space)
            embedded_images.append(
                (
                    image["width"],
                    image["height"],
                    image["ext"],
                    icc is not None and document.xref_stream(int(icc[1])) == profile,
                )
            )
        assert (*size, embedded, True) in embedded_images


def test_page_cap_returns_413(monkeypatch):
    import core.chat_pdf as chat_pdf

    monkeypatch.setattr(chat_pdf, "MAX_EXPORT_PAGES", 1)
    body = "".join(f"<p>line {index}</p>" for index in range(400))
    with pytest.raises(chat_pdf.ChatPdfTooLong):
        chat_pdf.render_chat_pdf("x", body)

    def too_long(*_args):
        raise chat_export.ChatPdfTooLong("export exceeds 1 pages")

    monkeypatch.setattr(chat_export, "render_chat_pdf_in_child", too_long)
    response = _client().post("/api/chat-export/pdf", json = {"title": "x", "html": body})
    assert response.status_code == 413


def test_renders_in_a_child_process_never_in_the_server(monkeypatch):
    """PyMuPDF is not thread safe: the route must hand the work to a child, and survive its crash."""
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(chat_export))
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }
    imported |= {
        node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module
    }
    assert not {"pymupdf", "fitz"} & imported

    with ThreadPoolExecutor(4) as pool:
        responses = list(
            pool.map(
                lambda index: _client().post(
                    "/api/chat-export/pdf",
                    json = {"title": f"t{index}", "html": f"<p>chat {index}</p>"},
                ),
                range(4),
            )
        )
    assert [response.status_code for response in responses] == [200] * 4
    assert all(f"chat {index}" in _text(r.content) for index, r in enumerate(responses))

    monkeypatch.setattr(
        chat_export.sys, "executable", str(Path(__file__).with_name("no-such-python"))
    )
    response = _client().post("/api/chat-export/pdf", json = {"title": "x", "html": "<p>x</p>"})
    assert response.status_code == 500


def test_requires_authentication():
    response = _client(authenticated = False).post(
        "/api/chat-export/pdf", json = {"title": "x", "html": "<p>x</p>"}
    )
    assert response.status_code in (401, 403)


def test_registered_under_api_chat_export():
    import routes
    assert routes.chat_export_router is chat_export.router


@pytest.mark.parametrize(
    "block",
    [
        "<pre><code>const x = 1;</code></pre>",
        "<table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table>",
    ],
)
def test_backgrounds_do_not_repeat_on_later_pages(block):
    from core.chat_pdf import render_chat_pdf
    body = block + "".join(
        '<section class="message"><h3 class="role">Assistant</h3>' "<p>Answer text.</p></section>"
        for _ in range(25)
    )
    with pymupdf.open("pdf", render_chat_pdf("Chat", body)) as document:
        assert len(document) > 1
        assert any(drawing["fill"] for drawing in document[0].get_drawings())
        for page in list(document)[1:]:
            assert not page.get_drawings()


def test_code_background_continues_with_code_across_pages():
    from core.chat_pdf import render_chat_pdf
    body = "<pre><code>" + "".join(f"line {index}\n" for index in range(150)) + "</code></pre>"
    with pymupdf.open("pdf", render_chat_pdf("Long code", body)) as document:
        assert len(document) >= 3
        assert "line 149" in document[-1].get_text()
        for page in document:
            assert any(
                drawing["fill"] and drawing["rect"].width > 400 and drawing["rect"].height > 20
                for drawing in page.get_drawings()
            )


def test_pdf_fonts_keep_valid_directories_and_shaping_features():
    import struct
    from fontTools.ttLib import TTFont
    from core.chat_pdf import _without_code_ligatures

    fonts = Path(__file__).resolve().parents[1] / "assets/pdf"
    for path in fonts.glob("*.ttf"):
        raw = _without_code_ligatures(path.read_bytes())
        count, search, _, shift = struct.unpack_from(">4H", raw, 4)
        assert search + shift == 16 * count
        assert sum(word for (word,) in struct.iter_unpack(">I", raw)) % (1 << 32) == 0xB1B0AFBA
        with TTFont(path) as old, TTFont(io.BytesIO(raw), checkChecksums = 2) as new:
            expected = old["GSUB"].table.FeatureList.FeatureRecord
            actual = new["GSUB"].table.FeatureList.FeatureRecord
            assert len(expected) == len(actual)
            for before, after in zip(expected, actual):
                assert after.FeatureTag == before.FeatureTag
                if before.FeatureTag in {"calt", "liga", "dlig"}:
                    assert not after.Feature.LookupListIndex
                else:
                    assert after.Feature.LookupListIndex == before.Feature.LookupListIndex
