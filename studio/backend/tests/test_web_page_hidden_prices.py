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

from core.inference import tools
from core.inference._html_to_md import html_to_markdown

PROSE = "Waterproof leather boots for long walks in the hills. " * 10


def _drawn(*texts):
    return "".join(f'<span aria-hidden="true">{text}</span>' for text in texts)


def _read(html):
    page = f"<body><main><h1>Boots</h1><p>{PROSE}</p>{html}<p>Leather.</p></main></body>"
    out = tools._render_page(("html", "https://shop.example/boots", page), 20000)
    return out.split(PROSE.strip())[1].removesuffix("Leather.").strip()


@pytest.mark.parametrize(
    "label,drawn",
    [
        ("Original Price: £74.99, Price: £49.99, You save 33%", ["£74.99", "£49.99"]),
        ("current price 97,99 €, original price 139,99 €", ["97,99 €", "139,99 €"]),
        ("Pris 1299 kr", ["1&nbsp;299,00 kr"]),
        ("価格 12,800円", ["¥12,800"]),
        ("₹1,29,999", ["₹1,29,999"]),
        ("السعر ٤٩٫٩٩ د.إ", ["٤٩٫٩٩ د.إ"]),
        ("49.99 euro", ["49,99 €"]),
        ("Now £8", ['<i aria-hidden="true">£8</i>']),
        ("Now £12.50", ["£12", ".50"]),
        ("Now $19.99, was $25.99", ["$", "19", "99", "$", "25", "99"]),
    ],
)
def test_the_label_stands_in_for_prices_hidden_from_screen_readers(label, drawn):
    assert _read(f'<div role="group" aria-label="{label}">{_drawn(*drawn)}</div>') == label


@pytest.mark.parametrize("wrap", ["{}", "<div>{}</div>"])
def test_a_price_beside_its_label_is_read_once(wrap):
    link = wrap.format('<a aria-label="Bun Pan, $32.95" href="/p">Bun Pan{}</a>')
    price = '<div aria-hidden="true"><b style="display:none">Was $40</b><b>$32.95</b></div>'
    for shown in ("", " $32.95"):
        out = _read(f"<ul><li>{link.format(shown)}{price}</li></ul>")
        assert out.count("$32.95") == 1 and "$40" not in out


def test_a_label_does_not_reach_the_next_card():
    card = '<li><a aria-label="{0}, 5 stars" href="/{0}">{0}</a></li>'
    assert "5" not in _read(f"<ul>{card.format('Pan')}<li>Lid {_drawn('5')}</li></ul>")


def test_prices_in_a_table_stay_in_their_cell():
    out = _read(
        "<table><tr><th>Size</th><th>Price</th></tr>"
        f'<tr aria-label="S for £5"><td>S</td><td>{_drawn("£5")}</td></tr>'
        f'<tr><td>M</td><td aria-label="Was £8, now £6">{_drawn("£8", "£6")}</td></tr></table>'
    )
    assert out.splitlines()[2:] == ["| S | £5 |", "| M | Was £8, now £6 |"]


@pytest.mark.parametrize("html", ["<p {0}>{1}<p>Next", "<ul><li {0}>{1}<li>Next</ul>"])
def test_a_label_without_an_end_tag_stays_in_its_place(html):
    out = _read(html.format('aria-label="Now £5"', _drawn("£5")))
    assert out.index("Now £5") < out.index("Next")


@pytest.mark.parametrize(
    "html",
    [
        f'<p>Lamp <span class="sr-only">$19.99</span>{_drawn("$19.99")}</p>',
        f'<p aria-label="$19.99">Lamp <span class="sr-only">$19.99</span>{_drawn("$19.99")}</p>',
    ],
)
def test_a_price_with_a_spoken_twin_is_not_doubled(html):
    assert _read(html).count("$19.99") == 1


@pytest.mark.parametrize(
    "html",
    [
        f"<p>€9.99 / month</p>{_drawn('€14.50 / user / month')}",
        f'<p>Ready <span role="img" aria-label="star">{_drawn("★")}</span></p>',
        f'<div aria-label="Slide 2 of 9">{_drawn("3 for 1 on all shirts")}</div>',
        '<div aria-label="Offer 10"><div aria-hidden="true" style="display:none">10</div></div>',
        f'<p aria-label="Listing 1">Code</p><pre>{_drawn("1")}a = b</pre>',
    ],
)
def test_other_hidden_text_stays_out(html):
    out = _read(html)
    for hidden in ("14.50", "star", "★", "Slide", "Offer", "1a", "1 a"):
        assert hidden not in out


def test_thousands_of_labels_take_no_longer_than_the_same_text():
    card = '<div aria-label="Shoe {0}, £{0}.50"><a aria-label="£{0}.50"></a><i aria-hidden="true">£{0}.50</i></div>'
    labels = "<main>" + "".join(card.format(i) for i in range(16_000))
    text = labels.replace("aria-", "data-")

    def seconds(html):
        start = time.process_time()
        assert "£7.50" in html_to_markdown(html, main_content = True)
        return time.process_time() - start

    # one good pair is enough, so a busy machine cannot fail it
    assert any(seconds(labels) < 5 * seconds(text) for _ in range(3))
