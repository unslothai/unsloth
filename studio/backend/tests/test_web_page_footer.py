# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from core.inference import tools

PROSE = "We roast our own coffee in the old station. " * 10
FOOTER = (
    "<footer><nav><a href='/menu'>Menu</a></nav><h3>Shop</h3><ul><li><a href='/top10'>Top 10 beans</a></li></ul>"
    "<h3>Opening hours</h3><p>Saturday 9am to 4pm</p><p>Sunday 9am to 4pm</p>"
    "<p>12 New Station Street</p><p><a href='tel:+441134960000'>0113 496 0000</a></p>"
    "<ul><li><a href='/privacy'>Privacy</a></li></ul><p>© 2026 Station Coffee</p></footer>"
)


@pytest.fixture(autouse = True)
def _unknown_window(monkeypatch):
    monkeypatch.setattr(tools, "_loaded_context_tokens", lambda: None)


def _read(
    rest,
    main = f"<h1>Station Coffee</h1><p>{PROSE}</p>",
    **kwargs,
):
    page = f"<body><main>{main}</main>{rest}</body>"
    return tools._render_page(("html", "https://coffee.example/", page), **kwargs)


def test_hours_address_and_phone_are_read_after_the_text():
    out = _read(FOOTER)
    assert out.index("old station") < out.index("Opening hours") < out.index("Saturday 9am to 4pm")
    for shown in ("Sunday 9am to 4pm", "12 New Station Street", "0113 496 0000"):
        assert shown in out
    for left_out in ("Menu", "Shop", "Top 10", "Privacy", "©"):
        assert left_out not in out


def test_days_that_share_their_hours_all_stay():
    days = "".join(f"<li>{day}<br>9:00 - 17:00</li>" for day in ("Monday", "Tuesday", "Wednesday"))
    assert _read(f"<footer><ul>{days}</ul></footer>").count("9:00 - 17:00") == 3


def test_an_address_or_hours_that_are_a_link_stay():
    out = _read(
        "<footer><a href='https://maps.example/x'>32 North Street, Dublin 1</a>"
        "<p><a href='#'>Mon-Thu 08:00-17:00</a></p><p><a href='tel:+35318745418'>Call us</a></p></footer>"
    )
    assert "\n32 North Street, Dublin 1\nMon-Thu 08:00-17:00\n[Call us](tel:+35318745418)" in out


@pytest.mark.parametrize(
    "footer",
    [FOOTER, f"<div>{FOOTER.removesuffix('</footer>')}</div>", f"<footer>{FOOTER}</footer>"],
)
def test_what_comes_after_the_footer_is_not_part_of_it(footer):
    out = _read(footer + "<div>Rated 5 stars by 200 guests</div>")
    assert "0113 496 0000" in out and "Rated" not in out


def test_footers_of_comments_stay_out():
    comment = (
        "<article><footer>Reader {0}, reader{0}@mail.example, 28.12.2026 10:15</footer>"
        "<p>I tried this recipe and it worked for {0}.</p></article>"
    )
    posts = f"<article><p>{PROSE}</p></article>" + "".join(comment.format(i) for i in range(40))
    out = _read(FOOTER, posts)
    assert "Sunday 9am to 4pm" in out and "@mail.example" not in out


def test_a_heading_stays_only_with_something_below_it():
    out = _read(
        "<footer><h4>Help</h4><a href='/faq'>FAQ</a><h4>Visit</h4><h4>9-5pm</h4><h4>hello@coffee.example</h4></footer>"
    )
    assert out.endswith("---\n\n#### Visit\n#### 9-5pm\n#### hello@coffee.example")


def test_the_last_footer_wins_the_room():
    cards = "".join(
        f"<section><footer>Agent {i}, agent{i}@homes.example</footer></section>" for i in range(90)
    )
    out = _read(cards + FOOTER)
    assert "Sunday 9am to 4pm" in out and "agent89@" in out
    assert len(out) <= len(_read("")) + 1500


def test_a_long_footer_without_contact_details_hides_no_other():
    teasers = "".join(f"<p>Our story, part {i}: beans from the hills</p>" for i in range(50))
    out = _read(f"<footer><p>Saturday 9am to 4pm</p></footer><footer>{teasers}</footer>")
    assert "Saturday 9am to 4pm" in out and "part 1:" not in out


@pytest.mark.parametrize("target", ["TEL:+441134960000", "Mailto:hello@coffee.example"])
def test_a_contact_link_in_capitals_keeps_its_target(target):
    assert target in _read(f"<footer><p><a href='{target}'>Contact us</a></p></footer>")


@pytest.mark.parametrize(
    "link",
    [
        "[Call us (9am to 5pm)](tel:+441134960000)",
        "[Write to us (9am to 5pm)](mailto:hello@coffee.example)",
        "[No answer on 0113 496 0000? Write](mailto:hello@coffee.example)",
        "[212-555-0123](tel:+12125550123;ext=456)",
        "[Call us](tel:%2B12125550123)",
        "[Email us](mailto:info%40coffee.example)",
    ],
)
def test_a_contact_link_keeps_its_target_unless_it_is_printed(link):
    label, target = link[1:-1].split("](")
    assert link in _read(f"<footer><p><a href='{target}'>{label}</a></p></footer>")


@pytest.mark.parametrize(
    "target, label",
    [
        ("tel:+441134960000", "0113 496 0000 (9am to 5pm)"),
        ("tel:+4930123456", "+49 (0)30 123456"),
        ("mailto:Hello_us@coffee.example?subject=Beans", "hello_us@coffee.example"),
    ],
)
def test_a_printed_contact_is_not_repeated(target, label):
    out = _read(f"<footer><p><a href='{target}'>{label}</a></p></footer>")
    assert target not in out and "](" not in out and label in out.replace("\\", "")


def _row(*cells):
    return "<tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>"


@pytest.mark.parametrize(
    "cells",
    [
        ("09:00", "17:00"),
        ("9:00 am", "5:00 pm"),
        ("9 a.m.", "to", "5 p.m."),
        ("<b>9h00</b>", "<b>18h00</b>"),
        ("9.00 Uhr", "-", "17.00 Uhr"),
        ("오전 10시", "오후 6시"),
    ],
)
def test_hours_in_two_table_cells_are_read(cells):
    out = _read(f"<footer><table>{_row('Saturday', *cells)}</table></footer>")
    assert "Saturday" in out and re.sub("<.*?>", "", cells[-1]) in out


@pytest.mark.parametrize("cells", [("3.50", "4.50"), ("$12.50", "$14.20"), ("12.10", "24.12")])
def test_prices_and_dates_in_table_cells_stay_out(cells):
    assert "Flat white" not in _read(
        f"<footer><table>{_row('Flat white', *cells)}</table></footer>"
    )


def test_a_footer_line_is_never_cut():
    lines = ["Saturday 9am to 4pm", "For questions please call our reception on 0113 496 0000"]
    footer = "<footer>" + "".join(f"<p>{line}</p>" for line in lines) + "</footer>"
    text = _read("")
    whole = [text, f"{text}\n\n---\n\n{lines[0]}", f"{text}\n\n---\n\n" + "\n".join(lines)]
    for size in range(len(text), len(whole[-1]) + 2):
        assert _read(footer, max_chars = size) == max(
            (page for page in whole if len(page) <= size), key = len
        )


@pytest.mark.parametrize(
    "line",
    [
        "Forum software footer",
        "Last updated 2026-12-28 10:15",
        "Some Company 2010-2026",
        "2024 2025 2026",
        "Beans from $12.99 - $24.99",
        "Delivery in 24 hours",
        "24/7 Support",
        "Final score: 9-5",
        "Sunday 24-12-2026",
        "Join us on Monday, room 9",
        "Last updated 24/7/2026",
    ],
)
def test_a_footer_without_contact_details_stays_out(line):
    assert line not in _read(f"<footer><p>{line}</p><a href='/x'>Terms</a></footer>")


@pytest.mark.parametrize(
    "line",
    [
        "9-5pm",
        "9h à 18h",
        "9 bis 18 Uhr",
        "10:00〜18:00",
        "上午9点至下午5点",
        "오전 10시 ~ 오후 6시",
        "с 9:00 до 18:00",
        "٩:٠٠ ص - ٥:٠٠ م",
        "01.45.67.89.10",
        "0113&nbsp;496&nbsp;0000",
        "０３－１２３４－５６７８",
        "+972-3-123-4567",
        "555–123–4567",
        "hello@coffee.example",
        "Saturday 9-5",
        "Mon-Fri 09-17",
        "Tues to Thurs: 10 to 4",
        "Mo-Fr 9 bis 18",
        "Open 24 hours",
        "Open 24/7",
        "24 hours a day",
    ],
)
def test_contact_details_are_known_in_other_spellings(line):
    assert line.replace("&nbsp;", " ") in _read(f"<footer><p>{line}</p></footer>")


@pytest.mark.parametrize("dense", [False, True])
def test_a_page_that_just_fits_keeps_its_links(dense, monkeypatch):
    main = f"<p>{PROSE}</p><p><a href='/beans'>Our beans</a></p>"
    size = len(_read("", main)) + 60
    if dense:
        monkeypatch.setattr(tools, "_dense_char_limit", lambda text, *_: min(size, len(text)))
    out = _read(FOOTER, main, max_chars = 16000 if dense else size)
    assert "[Our beans](/beans)" in out and "Saturday 9am to 4pm" in out and len(out) <= size


def test_a_page_that_fits_without_its_links_is_not_cut():
    links = "".join(f"<p><a href='/beans/{i}'>Bean {i}</a></p>" for i in range(40))
    main = f"<p>{PROSE}</p>{links}"
    plain = re.sub(r"\[(.*?)\]\(.*?\)", r"\1", _read("", main))
    out = _read(FOOTER, main, max_chars = len(plain) + 60)
    assert out.startswith(plain) and "truncated" not in out and "Saturday 9am to 4pm" in out


def test_on_a_long_page_the_footer_is_at_the_end():
    main = "".join(f"<p>{i}. {PROSE}</p>" for i in range(60))
    first = _read(FOOTER, main)
    assert "truncated" in first and "Sunday" not in first
    total = int(first.split("truncated, ")[1].split(" ")[0])
    assert "Sunday 9am to 4pm" in _read(FOOTER, main, start = total - 200)


@pytest.mark.parametrize("line", ["<li>Beans no 7</li>", "</footer><footer><p>Beans no 7</p>"])
def test_a_huge_footer_takes_no_longer_than_the_same_text(line):
    lines = "<p>9-5pm</p>" + line * 40_000 + "<p>9-5pm</p>"

    def seconds(*page):
        start = time.process_time()
        assert "9-5pm" in _read(*page)
        return time.process_time() - start

    assert any(
        seconds(f"<footer>{lines}</footer>") < 5 * seconds("", lines.replace("footer>", "section>"))
        for _ in range(3)
    )


def test_branch_hours_keep_their_own_address_and_special_dates():
    details = """<script type="application/ld+json">{"@graph":[
        {"name":"North","address":{"streetAddress":"42 Station Road"},"openingHours":"Mo 09:00-17:00"},
        {"name":"South","specialOpeningHoursSpecification":{
            "validFrom":"2026-12-25","opens":"10:00","closes":"12:00"}},
        {"name":"East","address":{"streetAddress":"7 Mill Lane"}}
    ]}</script>"""
    result = _read(FOOTER + details)
    assert "Saturday 9am to 4pm" in result
    assert '"North", "streetAddress": "42 Station Road", "hours": "Mo 09:00-17:00"' in result
    assert '{"source": "JSON-LD", "name": "East", "streetAddress": "7 Mill Lane"}' in result
    assert '"South", "specialOpeningHoursSpecification"' in result and "2026-12-25" in result
