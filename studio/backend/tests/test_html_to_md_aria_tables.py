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

_INTRO = "<p>" + " ".join(f"Pricing sentence {i} about plans and seats." for i in range(8)) + "</p>"


def _pricing_page(table: str, cell: str, tag: str) -> str:
    def row(header: str, *cells: str) -> str:
        return (
            f'<div role="row"><{tag} role="rowheader">{header}</{tag}>'
            + "".join(f'<{tag} role="{cell}">{c}</{tag}>' for c in cells)
            + "</div>"
        )

    return (
        "<html><head><title>Pricing</title></head><body><main><h1>Pricing</h1>"
        f"{_INTRO}<h2>Compare all features</h2>"
        f'<div role="{table}" aria-label="Compare plans">'
        '<div role="rowgroup"><div role="row">'
        f'<{tag} role="columnheader">Features</{tag}><{tag} role="columnheader">Starter</{tag}>'
        f'<{tag} role="columnheader">Professional</{tag}></div></div>'
        '<div role="rowgroup">'
        '<div role="row"><div role="cell" aria-colspan="3">Design</div></div>'
        + row("Variable modes", "", "10 modes")
        + row("Projects", "3", "Unlimited")
        + f"</div></div>{_INTRO}</main></body></html>"
    )


@pytest.mark.parametrize(
    "table, cell", [("table", "cell"), ("grid", "gridcell"), ("treegrid", "gridcell")]
)
@pytest.mark.parametrize("tag", ["div", "span"])
def test_aria_table_rows_keep_their_columns(table, cell, tag):
    page = _pricing_page(table, cell, tag)
    for out in (
        html_to_markdown(page, main_content = True),
        html_to_markdown(page),
        _render_page(("html", "https://example.com/pricing", page), 20000),
    ):
        assert "| Features | Starter | Professional |\n| --- | --- | --- |\n" in out
        assert "| Design |  |  |\n" in out
        assert "| Variable modes |  | 10 modes |\n" in out
        assert "| Projects | 3 | Unlimited |\n" in out


def test_native_table_inside_an_aria_cell_stays_in_that_cell():
    page = (
        f"<main>{_INTRO}"
        '<div role="grid"><div role="row"><div role="columnheader">Plan</div>'
        '<div role="columnheader">Limits</div></div>'
        '<div role="row"><div role="gridcell">Starter</div><div role="gridcell">'
        "<table><tr><td>3 projects</td></tr></table></div></div></div>"
        f"<p>After the grid.</p>{_INTRO}</main>"
    )
    out = html_to_markdown(page, main_content = True)
    assert "| Starter | 3 projects |\n" in out
    assert "After the grid." in out


def test_aria_row_outside_a_table_stays_plain_text():
    page = f'<main>{_INTRO}<div role="row"><div role="cell">Alone</div></div>{_INTRO}</main>'
    out = html_to_markdown(page, main_content = True)
    assert "Alone" in out
    assert "|" not in out


@pytest.mark.parametrize(
    "table",
    [
        '<div role="table"><div role="row"><div role="cell" aria-hidden="true"></div>'
        '<div role="columnheader">Free</div><div role="columnheader">Starter</div></div>'
        '<div role="row"><div role="rowheader">Editable boards</div><div role="cell">3</div>'
        '<div role="cell">Unlimited</div></div></div>',
        '<table><tr><th aria-hidden="true"></th><th>Free</th><th>Starter</th></tr>'
        "<tr><td>Editable boards</td><td>3</td><td>Unlimited</td></tr></table>",
    ],
)
def test_screen_reader_hidden_corner_cell_keeps_the_header_aligned(table):
    out = html_to_markdown(f"<main>{_INTRO}{table}{_INTRO}</main>", main_content = True)
    assert (
        "|  | Free | Starter |\n| --- | --- | --- |\n| Editable boards | 3 | Unlimited |\n" in out
    )


def test_anchor_cells_and_rows_keep_their_links():
    page = (
        "<html><head><title>Plans</title></head><body><main><h1>Plans</h1>"
        f'{_INTRO}<div role="grid"><div role="row"><span role="columnheader">Plan</span>'
        '<span role="columnheader">Price</span></div><div role="row">'
        '<a role="gridcell" href="https://example.com/starter">Starter</a>'
        '<span role="gridcell">$5</span></div><a role="row" href="https://example.com/pro">'
        '<span role="gridcell">Pro</span><span role="gridcell">$20</span></a></div>'
        f"{_INTRO}</main></body></html>"
    )
    for out in (
        html_to_markdown(page, main_content = True),
        html_to_markdown(page),
        _render_page(("html", "https://example.com/plans", page), 20000),
    ):
        assert "| [Starter](https://example.com/starter) | $5 |\n" in out
        assert "| [Pro](https://example.com/pro) | $20 |\n" in out


@pytest.mark.parametrize(
    "body",
    [
        '<div role="row"><a href="/basic"><div role="gridcell">Basic</div></a>'
        '<div role="gridcell">$5</div></div>',
        '<a href="/basic"><div role="row"><div role="gridcell">Basic</div>'
        '<div role="gridcell">$5</div></div></a>',
    ],
)
def test_anchor_wrapping_a_cell_or_row_links_the_first_cell(body):
    page = (
        f'<main>{_INTRO}<div role="grid"><div role="row"><div role="columnheader">Plan</div>'
        f'<div role="columnheader">Price</div></div>{body}</div>{_INTRO}</main>'
    )
    out = html_to_markdown(page, main_content = True)
    assert "| Plan | Price |\n| --- | --- |\n| [Basic](/basic) | $5 |\n" in out


@pytest.mark.parametrize("roles", [True, False])
def test_native_table_wrapped_by_an_aria_grid_keeps_its_columns(roles):
    r = (lambda role: f' role="{role}"') if roles else (lambda role: "")
    page = (
        f'<main>{_INTRO}<div role="grid"><table{r("presentation")}>'
        f'<tr{r("row")}><th{r("columnheader")}>Plan</th><th{r("columnheader")}>Price</th></tr>'
        f'<tr{r("row")}><td{r("gridcell")}>Basic</td><td{r("gridcell")}>$5</td></tr>'
        f"</table></div>{_INTRO}</main>"
    )
    out = html_to_markdown(page, main_content = True)
    assert "| Plan | Price |\n| --- | --- |\n| Basic | $5 |\n" in out


@pytest.mark.parametrize(
    "ignored", ["<template><table></table></template>", "<table hidden></table>"]
)
def test_ignored_native_table_does_not_end_the_aria_grid(ignored):
    page = (
        f'<main>{_INTRO}<div role="grid"><div role="row"><div role="columnheader">Plan</div>'
        f'<div role="columnheader">Price</div></div>{ignored}<div role="row">'
        f'<div role="gridcell">Basic</div><div role="gridcell">$5</div></div></div>{_INTRO}</main>'
    )
    out = html_to_markdown(page, main_content = True)
    assert "| Plan | Price |\n| --- | --- |\n| Basic | $5 |\n" in out


def test_icon_only_aria_cell_keeps_its_label():
    page = (
        f'<main>{_INTRO}<div role="table"><div role="row"><div role="columnheader">Feature</div>'
        '<div role="columnheader">Plus</div></div><div role="row"><div role="cell">Wipe</div>'
        '<div role="cell"><svg aria-label="Included"><path d="M5 11l5 5"></path></svg></div></div>'
        f"</div>{_INTRO}</main>"
    )
    assert "| Wipe | Included |\n" in html_to_markdown(page, main_content = True)
