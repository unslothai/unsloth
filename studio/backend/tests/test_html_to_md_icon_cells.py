# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from core.inference._html_to_md import html_to_markdown
from core.inference.tools import _render_page

_CHECK_PATH = '<path d="M5.5 11.5 10 16l8.25-8.25"></path>'


def _table(cell: str) -> str:
    return (
        "<table><tr><th>Feature</th><th>Plus</th></tr>"
        f"<tr><td>Remote device wipe</td><td>{cell}</td></tr></table>"
    )


@pytest.mark.parametrize(
    "cell",
    [
        f'<div><svg viewBox="0 0 32 32" role="img" aria-label="Included">{_CHECK_PATH}</svg></div>',
        f"<svg viewBox='0 0 17 17'><title>Included</title>{_CHECK_PATH}</svg>",
        '<span><i class="icon-check" role="img" aria-label="Included"></i></span>',
        '<img src="/check.png" alt="Included">',
        f'<svg aria-hidden="true">{_CHECK_PATH}</svg><span class="sr-only">Included</span>',
    ],
)
def test_icon_only_cell_keeps_its_label(cell):
    assert html_to_markdown(_table(cell)).splitlines()[-1] == "| Remote device wipe | Included |"


@pytest.mark.parametrize(
    "cell",
    [
        f"<svg>{_CHECK_PATH}</svg>",
        '<img src="/dot.png" alt="">',
        f'<svg aria-hidden="true" aria-label="Included">{_CHECK_PATH}</svg>',
        f'<span hidden><svg aria-label="Included">{_CHECK_PATH}</svg></span>',
    ],
)
def test_decorative_or_hidden_icon_cell_stays_empty(cell):
    assert html_to_markdown(_table(cell)).splitlines()[-1] == "| Remote device wipe |  |"


def test_icon_beside_cell_text_adds_nothing():
    tip = '<svg role="img" aria-label="Clear files from lost devices.">' + _CHECK_PATH + "</svg>"
    html = _table(f"2 TB {tip}").replace("Remote device wipe", f"Remote device wipe {tip}")
    assert html_to_markdown(html).splitlines()[-1] == "| Remote device wipe | 2 TB |"


def test_icons_outside_tables_add_nothing():
    html = (
        f'<p>Plans <svg role="img" aria-label="Included">{_CHECK_PATH}</svg></p>'
        '<p><img src="/logo.png" alt="Logo"> <span role="img" aria-label="star"></span>Ready</p>'
    )
    markdown = html_to_markdown(html)
    assert "Plans" in markdown and "Ready" in markdown
    assert not {"Included", "Logo", "star"} & set(markdown.split())


def test_nested_table_keeps_each_cell_label():
    inner = f'<table><tr><td><svg aria-label="Yes">{_CHECK_PATH}</svg></td></tr></table>'
    html = (
        "<table><tr><th>A</th><th>B</th></tr>"
        f'<tr><td><svg aria-label="Outer">{_CHECK_PATH}</svg>{inner}</td>'
        f'<td><img src="/x.png" alt="No"></td></tr></table>'
    )
    last = html_to_markdown(html).splitlines()[-1]
    assert "Yes" in last and last.endswith("| No |")


@pytest.mark.parametrize(
    "cell",
    [
        f'<svg aria-label="Included">{_CHECK_PATH}</svg><sup>*</sup>',
        '<b><i role="img" aria-label="Included"></i></b>*',
    ],
)
def test_icon_cell_keeps_footnote_marker(cell):
    assert html_to_markdown(_table(cell)).splitlines()[-1] == "| Remote device wipe | Included* |"


_PROSE = "<p>" + "Prices and weights of the parts in stock, updated daily. " * 5 + "</p>"


def _parts_table(head: str, row: str = "<th>Bolt</th><td>4</td><td>9</td>") -> str:
    return (
        f"<html><body><main>{_PROSE}<table><thead><tr>{head}</tr></thead>"
        f"<tbody><tr>{row}</tr></tbody></table></main></body></html>"
    )


@pytest.mark.parametrize(
    "head",
    [
        "<th>Name</th><th><button>Price</button></th>"
        '<th aria-sort="none"><button aria-label="Sort by weight">Weight <svg></svg></button></th>',
        "<th>Name<th><button>Price</button><th><button>Weight</button>",
        "<th>Name</th><th><button>Price</button><select><option>All</option></select></th>"
        '<th><button aria-label="Filter"><svg></svg></button><button>Weight</button></th>',
    ],
)
def test_sortable_column_names_are_kept(head):
    html = _parts_table(head)
    for out in (
        html_to_markdown(html, main_content = True),
        html_to_markdown(html),
        _render_page(("html", "https://example.com/parts", html), 20000),
    ):
        assert "| Name | Price | Weight |\n| --- | --- | --- |\n| Bolt | 4 | 9 |" in out


def test_row_name_in_a_button_is_kept():
    html = _parts_table(
        "<th></th><th>Small</th><th>Large</th>",
        "<th><button>Price</button></th><td>4</td><td>9</td>",
    )
    assert "| Price | 4 | 9 |" in html_to_markdown(html, main_content = True)


@pytest.mark.parametrize("role", ["table", "grid", "treegrid"])
def test_sortable_aria_headers_keep_names_but_data_cells_drop_buttons(role):
    html = (
        f'<main>{_PROSE}<div role="{role}"><div role="row">'
        '<div role="columnheader">Item</div><div role="columnheader"><button>Price</button></div>'
        '</div><div role="row"><div role="rowheader"><button>Bolt</button></div>'
        '<div role="cell">4 <button>Buy</button></div></div></div></main>'
    )
    out = _render_page(("html", "https://example.com/parts", html), 20000)
    assert "| Item | Price |\n| --- | --- |\n| Bolt | 4 |" in out


@pytest.mark.parametrize(
    "inner",
    [
        "<table><tr><td><button>Buy</button></td></tr></table>",
        '<div role="grid"><div role="row"><div role="gridcell"><button>Buy</button></div></div></div>',
    ],
)
def test_inner_table_action_cannot_name_outer_header(inner):
    html = _parts_table(f"<th>Name</th><th>{inner}<button>Price</button></th><th>Weight</th>")
    assert "| Name | Price | Weight |" in html_to_markdown(html)


@pytest.mark.parametrize(
    "price",
    [
        "Price <button>Sort</button>",
        "Price <button hidden>Filter</button>",
        'Price <button aria-label="Sort"><svg></svg></button>',
    ],
)
@pytest.mark.parametrize("main_content", [True, False])
def test_table_buttons_that_are_not_a_heading_stay_out(price, main_content):
    html = _parts_table(
        f'<th><button aria-label="Select all"><svg></svg></button></th><th>{price}</th><th>Weight</th>',
        "<td>Bolt</td><td>4 <button>Buy</button></td><td><button>Details</button></td>",
    )
    out = html_to_markdown(html, main_content = main_content)
    assert "|  | Price | Weight |\n| --- | --- | --- |\n| Bolt | 4 |  |" in out


@pytest.mark.parametrize(
    ("cell", "name"),
    [
        ('<img src="w.svg" alt="Weight"><button>Sort</button>', "Weight Sort"),
        ('<button>Sort</button><svg aria-label="Weight"></svg>', "Sort Weight"),
        ("<svg><title>Weight</title></svg><button>Sort</button>", "Weight Sort"),
        ('<button>Weight<img src="up.svg" alt="ascending"></button>', "Weight"),
        ('<button>Weight<svg aria-label="ascending"></svg></button>', "Weight"),
        ('<button>Weight <i role="img" aria-label="ascending"></i></button>', "Weight"),
        ('<i role="img" aria-label="Weight"></i><button>Sort</button>', "Weight Sort"),
        ('<img src="dot.svg" alt=""><button>Weight</button>', "Weight"),
        ("<svg></svg><button>Weight</button>", "Weight"),
        ("<svg></svg>Weight", "Weight"),
    ],
)
@pytest.mark.parametrize("main_content", [True, False])
def test_a_column_named_by_an_icon_keeps_its_name_beside_a_button(cell, name, main_content):
    html = _parts_table(f"<th>Name</th><th>{cell}</th><th>Stock</th>")
    out = html_to_markdown(html, main_content = main_content)
    assert f"| Name | {name} | Stock |\n" in out


def test_headings_with_buttons_inside_a_cell_are_written_once():
    questions = "".join(f"<h3><button>Question {n}</button></h3><p>Answer {n}</p>" for n in (1, 2))
    html = _table(f'<img src="faq.svg" alt="FAQ">{questions}')
    row = html_to_markdown(html).splitlines()[-1]
    assert [row.count(text) for text in ("Question 1", "Answer 1", "Question 2", "FAQ")] == [
        1,
        1,
        1,
        0,
    ]
