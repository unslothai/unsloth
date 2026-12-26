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
