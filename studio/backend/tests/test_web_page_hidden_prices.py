# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import re
import sys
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


@pytest.mark.parametrize(
    "label,price,read",
    [
        ("Pans, £12.50", "<b>£12<sup>.50</sup></b>", "£12.50"),
        ("Pans, £12.50", "<b>£</b><b>12.50</b>", "£12.50"),
        ("Pans, £12.50", "<b>£12<sup>50</sup></b>", "Pans, £12.50"),
        ("Pans, £12.50", "<s>£20<sup>.00</sup></s><b>£12<sup>.50</sup></b>", "Pans, £12.50"),
        ("12 pans, £12.50", "<b>£12<sup>.50</sup></b>", "12 pans, £12.50"),
        ("Was £20.99, now £12.50", "<s>£20.99</s><b>£12.50</b>", "Was £20.99, now £12.50"),
    ],
)
def test_a_price_in_pieces_beside_its_label_is_read_whole(label, price, read):
    link = f'<a aria-label="{label}" href="/p">Pans</a>'
    apart = re.sub(r"<(b|s)>", r'<\1 aria-hidden="true">', price)
    for drawn in (f'<div aria-hidden="true">{price}</div>', apart):
        assert _read(f"<div>{link}{drawn}</div>").split("](/p)")[1].strip() == read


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


@pytest.mark.parametrize("table,cell", [("table", "cell"), ("grid", "gridcell")])
def test_aria_prices_keep_their_cell_label(table, cell):
    out = _read(
        f'<div role="{table}"><div role="row"><div role="{cell}" aria-label="Was £8, now £6">'
        f'{_drawn("£8", "£6")}</div></div></div>'
    )
    assert out.splitlines()[0] == "| Was £8, now £6 |"


@pytest.mark.parametrize("first", ["", ' aria-label="£8"'])
def test_a_size_and_two_prices_can_have_the_same_number(first):
    price = f'<td>{_drawn("£8")}</td>'
    out = _read(
        f'<table><tr aria-label="Size 8, price £8"><td>8</td>'
        f'<td{first}>{_drawn("£8")}</td>{price}</tr></table>'
    )
    assert out.splitlines()[0] == "| 8 | £8 | £8 |"


@pytest.mark.parametrize(
    "html",
    [
        "<div>{0}</div><div><h2>Lid</h2>{1}</div>",
        "<div>{0}</div><div>{1}<h2>Lid</h2></div>",
        "<div>{0}<div>Lid {1}</div></div>",
        '{0}<img src="lid.png" alt="Lid">{1}',
        '<div aria-label="Pan, 12 pieces, £30">Pan</div><div>{1} Lid</div>',
        '<table><tr aria-label="Pan, 12 pieces, £30"><td>Pan</td></tr><tr><td>Lid {1}</td></tr></table>',
    ],
)
def test_a_label_gives_its_price_to_no_other_product(html):
    link = '<a aria-label="Pan, 12 pieces, £30" href="/pan">Pan</a>'
    assert "30" not in _read(html.format(link, _drawn("£12")))


@pytest.mark.parametrize("between", ["", "<h3>Pan</h3>", "<p>In stock</p>", '<img src="pan.png">'])
def test_the_only_price_of_a_label_is_read_further_on(between):
    link = '<a aria-label="Pan, £30" href="/pan">Pan</a>'
    assert "£30" in _read(f"<div><h3>{link}</h3>{between}<div>{_drawn('£30')}</div></div>")


def test_a_row_label_does_not_leave_half_a_price_in_a_cell():
    for drawn in (_drawn("£12<sup>.50</sup>"), _drawn("£", "12", ".50")):
        row = f'<tr aria-label="12 for £12.50"><td>S</td><td>{drawn} each</td></tr>'
        out = _read(f"<table><tr><th>Size</th><th>Price</th></tr>{row}</table>")
        assert " ".join(out.splitlines()[2].split()) == "| S | £12.50 each |"


@pytest.mark.parametrize(
    "html",
    [
        "<p {0}>{1}",
        "<blockquote><p {0}>{1}",
        "<table><tr><th>Price</th></tr><tr><td {0}>{1}",
        '<a href="/p" {0}>Boots {1}',
        '<a href="/p" {0}>Boots</a><div>{1}',
        '<p {0}><span aria-hidden="true">£49<sup>.99',
    ],
)
def test_a_price_still_open_at_the_end_of_the_page_is_read(html):
    page = html.format('aria-label="Now £49.99"', _drawn("£49<sup>.99</sup>"))
    assert html_to_markdown(f"<p>Was £74.99</p>{page}").count("£49.99") == 1


@pytest.mark.parametrize("html", ["<p {0}>{1}<p>Next", "<ul><li {0}>{1}<li>Next</ul>"])
def test_a_label_without_an_end_tag_stays_in_its_place(html):
    out = _read(html.format('aria-label="Now £5"', _drawn("£5")))
    assert out.index("Now £5") < out.index("Next")


@pytest.mark.parametrize("rest", ["<table><tr><th>Size<tr><td>M", '<a href="/m">M'])
def test_a_price_stays_out_of_what_is_open_at_the_end_of_the_page(rest):
    page = f'<div aria-label="Now £49.99">{_drawn("£49.99")}'
    assert "M Now" not in html_to_markdown(page + rest) and "£49.99" in html_to_markdown(
        page + rest
    )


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


@pytest.mark.parametrize("old", ["£149<sup>.99</sup>", "£149<i>.</i>99", "£99<sup>.99</sup>"])
def test_a_piece_of_an_old_price_is_not_the_new_price(old):
    was = re.sub("<[^>]+>", "", old)
    html = f'<div aria-label="Was {was}, now £99"><s>{old}</s>{_drawn("£99")}</div>'
    assert "now £99" in html_to_markdown(html)


def test_a_visible_split_price_is_not_repeated():
    out = _read(f'<div aria-label="Now £49.99">£49<sup>.99</sup>{_drawn("£49.99")}</div>')
    assert out == "£49.99"


@pytest.mark.parametrize("main_content", [False, True])
def test_a_price_after_a_link_left_open_by_its_paragraph_is_read(main_content):
    html = '<p><a href="/p">Pan<div aria-label="Now £5">£5</div>'
    assert "£5" in html_to_markdown(html, main_content = main_content)


def test_page_metadata_keeps_the_offer_and_variant_separate_from_visible_prices():
    details = """<script type="application/ld+json">{"@type":"Product","name":"Boots","offers":[
        {"@type":"Offer","sku":"red","price":"89.90","priceCurrency":"GBP"},
        {"@type":"Offer","sku":"blue","price":"99.99","priceCurrency":"EUR"},
        {"@type":"Offer","price":"missing currency"}]}</script>"""
    result = _read("<p>Now £49.99</p>" + details)
    assert "Now £49.99" in result and "report conflicting offers separately" in result
    offers = [json.loads(line) for line in result.splitlines() if line.startswith("{")]
    assert [(row["product"], row["sku"], row["offer"]) for row in offers] == [
        ("Boots", "red", "89.90 GBP"),
        ("Boots", "blue", "99.99 EUR"),
    ]
    assert "missing currency" not in result
    assert _read('<script type="application/ld+json">broken</script>') == _read("")


@pytest.mark.parametrize(
    "price",
    [
        '<p itemprop="price">89<p>123',
        '<p itemprop="price">89<div>123</div>',
        '<ul><li itemprop="price">89<li>123</ul>',
        '<dl><dt>Price<dd itemprop="price">89<dt>Stock<dd>123</dl>',
        '<table><tr><td itemprop="price">89<td>123</table>',
    ],
)
def test_a_metadata_price_without_an_end_tag_stops_at_the_next_element(price):
    out = _read(
        '<div itemscope itemtype="https://schema.org/Product"><h2 itemprop="name">Boots</h2>'
        '<div itemprop="offers" itemscope itemtype="https://schema.org/Offer">'
        f'<meta itemprop="priceCurrency" content="GBP">{price}</div></div>'
    )
    assert '"offer": "89 GBP"' in out


@pytest.mark.parametrize(
    "price",
    [
        '<span itemprop="price">89<template><span>123</span></template></span>',
        '<span itemprop="price">89</span><template><b><meta itemprop="price" content="0"></b></template>',
        '<table><tr><td itemprop="price">89<template><td itemprop="price">123</td></template></table>',
        '<data itemprop="price" value="89">8<sup>9</sup>00</data>',
        '<data itemprop="price" value="89" aria-label="8900">8900</data>',
        '<ins itemprop="price" datetime="2026-12-01">89</ins>',
    ],
)
def test_a_metadata_price_is_the_value_its_element_declares(price):
    out = _read(
        '<div itemscope itemtype="https://schema.org/Product"><h2 itemprop="name">Boots</h2>'
        '<div itemprop="offers" itemscope itemtype="https://schema.org/Offer">'
        f'<meta itemprop="priceCurrency" content="GBP">{price}</div></div>'
    )
    assert re.findall('"offer": "(.*?)"', out) == ["89 GBP"]


def test_the_last_field_of_a_page_without_end_tags_is_kept():
    from core.inference._html_to_md import business_details
    out = business_details(
        '<body itemscope itemtype="https://schema.org/LocalBusiness"><h2 itemprop="name">Cafe</h2>'
        '<p itemprop="openingHours">Mo-Fr 09:00-17:00'
    )
    assert '"hours": "Mo-Fr 09:00-17:00"' in out


def test_a_name_with_an_inner_field_is_whole_and_a_price_stays_a_number():
    out = _read(
        '<div itemscope itemtype="https://schema.org/Product">'
        '<h2 itemprop="name">Phone <span itemprop="model">X</span></h2>'
        '<div itemprop="offers" itemscope itemtype="https://schema.org/Offer">'
        '<span itemprop="price">89 <span itemprop="priceCurrency">GBP</span></span></div></div>'
    )
    assert '"product": "Phone X"' in out
    assert '"offer": "89 GBP"' in out


def test_an_excerpt_of_a_long_page_never_clips_a_metadata_record():
    offer = {"@type": "Offer", "price": "12345.67", "priceCurrency": "USD", "sku": "s" * 100}
    offer |= {"size": "large zephyr", "color": "c" * 80}
    data = {"@type": "Product", "name": "Zephyr telescope " + "n" * 90, "offers": offer}
    main = "".join(f"<p>{i}. {PROSE}</p>" for i in range(400))
    page = f'<main>{main}</main><script type="application/ld+json">{json.dumps(data)}</script>'
    token = tools._REQUEST_TEXT.set("What does the Zephyr telescope offer cost in USD?")
    try:
        out = tools._render_page(("html", "https://shop.example/", page), 16_000, 0)
    finally:
        tools._REQUEST_TEXT.reset(token)
    assert tools._PAGE_READ_ON_RE.search(out)
    for line in out.splitlines():
        if '"source"' in line or '"offer"' in line:
            assert '"offer": "12345.67 USD"' in line


def test_an_empty_offer_does_not_hide_the_next_one():
    offer = '<div itemprop="offers" itemscope itemtype="https://schema.org/Offer">'
    out = _read(
        '<div itemscope itemtype="https://schema.org/Product"><h2 itemprop="name">Boots</h2>'
        f'{offer}</div>{offer}<meta itemprop="priceCurrency" content="GBP">'
        '<span itemprop="price">89</span></div></div>'
    )
    assert '"offer": "89 GBP"' in out


def test_a_struck_out_offer_is_the_previous_price_and_a_fax_is_not_a_phone():
    def offer(price):
        return (
            '<div itemprop="offers" itemscope itemtype="https://schema.org/Offer">'
            '<meta itemprop="priceCurrency" content="GBP">'
            f'<span itemprop="price">{price}</span></div>'
        )

    out = _read(
        '<div itemscope itemtype="https://schema.org/Product"><h2 itemprop="name">Boots</h2>'
        f"<del>{offer(149)}</del>{offer(89)}</div>"
        '<div itemscope itemtype="https://schema.org/LocalBusiness"><h2 itemprop="name">Shop</h2>'
        '<a itemprop="faxNumber" href="tel:+44-20-12345678">Fax only</a></div>'
        '<div itemscope itemtype="https://schema.org/LocalBusiness"><h2 itemprop="name">Cafe</h2>'
        '<a itemprop="telephone" href="TEL:+44-20-87654321">Call us</a></div>'
    )
    assert re.findall('"role": "(.*?)", "offer": "(.*?)"', out) == [
        ("previousPrice", "149 GBP"),
        ("price", "89 GBP"),
    ]
    assert re.findall('"telephone": "(.*?)"', out) == ["+44-20-87654321"]


@pytest.mark.parametrize("paragraphs", [0, 30])
def test_metadata_records_stay_whole_across_reads(paragraphs, monkeypatch):
    monkeypatch.setattr(tools, "_loaded_context_tokens", lambda: None)
    offers = [
        {"sku": f"{i}" * 100, "size": "s" * 100, "color": "c" * 100, "price": f"{i}9.90"}
        for i in range(1, 5)
    ]
    data = {
        "@type": "Product",
        "name": "Boots",
        "offers": [{**offer, "priceCurrency": "GBP"} for offer in offers],
    }
    main = "".join(f"<p>{i}. {PROSE}</p>" for i in range(paragraphs))
    page = f'<main>{main}</main><script type="application/ld+json">{json.dumps(data)}</script>'
    for size in range(1000, 1500, 50):
        start, found = 0, []
        while True:
            out = tools._render_page(("html", "https://shop.example/", page), size, start)
            found += [line for line in out.splitlines() if '"source"' in line or "GBP" in line]
            notice = tools._PAGE_READ_ON_RE.search(out)
            if notice is None:
                break
            assert int(notice[2]) > start
            start = int(notice[2])
        assert [json.loads(line)["offer"] for line in found] == [
            f"{offer['price']} GBP" for offer in offers
        ]


def _json_ld(data, **kwargs):
    return f'<script type="application/ld+json">{json.dumps(data, **kwargs)}</script>'


def _product(name, price, **offer):
    return {
        "@type": "Product",
        "name": name,
        "offers": {"price": price, "priceCurrency": "GBP", **offer},
    }


def test_text_inside_a_metadata_value_belongs_to_it():
    out = _read(
        '<div itemscope itemtype="https://schema.org/Product">'
        '<h2 itemprop="name">Phone <span itemprop="model">X</span><template> old</template></h2>'
        '<div itemprop="offers" itemscope itemtype="https://schema.org/Offer">'
        '<meta itemprop="priceCurrency" content="GBP"><b itemprop="price">1<i>2</i>.50</b></div>'
        '<div itemprop="offers" itemscope itemtype="https://schema.org/Offer">'
        '<meta itemprop="priceCurrency" content="GBP">'
        '<b itemprop="price"><i>89</i>.<i>99</i></b></div></div>'
    )
    assert re.findall('"product": "(.*?)".*"offer": "(.*?)"', out) == [("Phone X", "89.99 GBP")]


def test_metadata_is_readable_in_any_script_and_can_be_sent():
    page = _json_ld(_product("防水ブーツ", 89, availability = "https://schema.org/InStock"))
    out = _read(
        page + _json_ld(_product("Pan \ud800", 12, itemCondition = "http://schema.org/UsedCondition"))
    )
    assert '"product": "防水ブーツ", "availability": "InStock"' in out
    assert '"product": "Pan ?", "itemCondition": "UsedCondition"' in out
    assert out.encode("utf-8")


@pytest.mark.parametrize("scope", ["", "<div itemscope>"])
def test_a_deep_page_keeps_the_metadata_read_before(scope):
    out = _read(_json_ld(_product("Boots", 89)) + scope + "<div>" * 200)
    assert '"offer": "89 GBP"' in out


def test_metadata_that_is_not_part_of_the_page_is_not_read():
    old = _json_ld(_product("Old", 1))
    old += (
        '<div itemscope itemtype="https://schema.org/Product"><b itemprop="name">Old</b>'
        '<meta itemprop="priceCurrency" content="GBP"><b itemprop="price">1</b></div>'
    )
    out = _read(
        f"<!--{old}--><template>{old}</template><textarea>{old}</textarea>"
        f"<iframe title='a>b' srcdoc='{old}'></iframe><i class=it's data-html = '{old}'>x</i>"
        + _json_ld(_product("Boots", 89))
    )
    assert re.findall('"product": "(.*?)"', out) == ["Boots"]


@pytest.mark.parametrize("size", range(900, 2600, 100))
def test_metadata_that_does_not_fit_beside_the_text_is_read_next(size, monkeypatch):
    monkeypatch.setattr(tools, "_loaded_context_tokens", lambda: None)
    links = "".join(f'<li><a href="/boots/{i}">Boots {i}</a></li>' for i in range(5))
    main = f"<main><p>{PROSE}</p><ul>{links}</ul></main><footer><p>Open 9am to 5pm</p></footer>"
    page = main + _json_ld([_product(f"Pan {i}", i, sku = "s" * 100) for i in range(1, 6)])
    page, start, found = ("html", "https://shop.example/", page), 0, []
    while True:
        out = tools._render_page(page, size, start)
        found += re.findall('"offer": "(.*?)"', out)
        notice = tools._PAGE_READ_ON_RE.search(out)
        if notice is None:
            break
        assert int(notice[2]) > start
        start = int(notice[2])
    assert found == [f"{i} GBP" for i in range(1, 6)]


def test_a_page_of_only_metadata_is_quoted_whole(monkeypatch):
    monkeypatch.setattr(tools, "_loaded_context_tokens", lambda: None)
    offers = [
        _product(f"Zephyr {i} " + "n" * 100, "12345.67", sku = "s" * 110, color = "c" * 60)
        for i in range(6)
    ]
    token = tools._REQUEST_TEXT.set("What does the Zephyr 5 cost?")
    try:
        out = tools._render_page(("html", "https://shop.example/", _json_ld(offers)), 1_000)
    finally:
        tools._REQUEST_TEXT.reset(token)
    records = re.findall(r'\{"source".*', out)
    assert records and all(record.endswith('"offer": "12345.67 GBP"}') for record in records)


def test_metadata_far_into_a_long_page_is_read():
    product = {**_product("Boots", 89), "description": "d" * 200_000}
    out = _read("<!-- filler -->" * 60_000 + _json_ld(product))
    assert '"offer": "89 GBP"' in out


def test_a_price_specification_is_a_price_unless_it_has_conditions():
    spec = {"@type": "UnitPriceSpecification", "priceCurrency": "GBP"}
    offer = {
        "priceSpecification": [
            {**spec, "price": "18.00"},
            {**spec, "price": "15.00", "valueAddedTaxIncluded": False},
            {**spec, "price": "20.00", "priceType": "https://schema.org/MSRP"},
            {**spec, "price": "25.00", "priceType": "https://schema.org/ListPrice"},
            {**spec, "price": "3.60", "referenceQuantity": {"value": "100", "unitCode": "GRM"}},
            {**spec, "price": "15.00", "validForMemberTier": {"name": "Gold"}},
        ]
    }
    later = {"price": "12.00", "priceCurrency": "GBP", "validFrom": "2099-01-01"}
    later["priceSpecification"] = {**spec, "price": "11.00", "validThrough": "2099-02-01"}
    bulk = {"price": "9.00", "priceCurrency": "GBP", "eligibleQuantity": {"minValue": 10}}
    out = _read(_json_ld({"@type": "Product", "name": "Coffee", "offers": [offer, later, bulk]}))
    assert re.findall('"role": "(.*?)", "offer": "(.*?)"', out) == [
        ("price", "18.00 GBP"),
        ("price", "15.00 GBP"),
        ("price", "20.00 GBP"),
        ("previousPrice", "25.00 GBP"),
        ("price", "12.00 GBP"),
        ("price", "11.00 GBP"),
    ]
    assert '"validFrom": "2099-01-01", "role": "price", "offer": "12.00 GBP"' in out
    assert '"validFrom": "2099-01-01", "validThrough": "2099-02-01", "role": "price"' in out
    assert re.findall('"valueAddedTaxIncluded": "(.*?)", .*"offer": "(.*?)"', out) == [
        ("false", "15.00 GBP")
    ]
    assert '"priceType": "MSRP", "role": "price", "offer": "20.00 GBP"' in out


def test_a_quoted_metadata_record_is_whole(monkeypatch):
    monkeypatch.setattr(tools, "_loaded_context_tokens", lambda: None)
    offer = _product("Zephyr trail. " + "n" * 100, "12345.67", sku = "s" * 110, color = "c" * 110)
    page = "".join(f"<p>{i}. {PROSE}</p>" for i in range(60)) + _json_ld(offer)
    token = tools._REQUEST_TEXT.set("price of the Zephyr trail")
    try:
        out = tools._render_page(("html", "https://shop.example/", page), 16_000)
    finally:
        tools._REQUEST_TEXT.reset(token)
    quoted = out.split(tools._PAGE_MATCHES)[1]
    assert "Zephyr" in quoted and '"offer": "12345.67 GBP"}' in quoted


def test_metadata_left_for_later_starts_where_the_shown_text_ends(monkeypatch):
    monkeypatch.setattr(tools, "_loaded_context_tokens", lambda: None)
    links = "".join(f'<li><a href="/boots/{i}">Boots {i}</a></li>' for i in range(5))
    main = f"<main><p>{PROSE}</p><ul>{links}</ul></main>"
    text = tools._render_page(("html", "https://shop.example/", main), 16_000)
    assert "/boots/1" in text
    offers = _json_ld([_product(f"Pan {i}", i, sku = "s" * 100) for i in range(1, 6)])
    out = tools._render_page(("html", "https://shop.example/", main + offers), len(text) + 50)
    notice = tools._PAGE_READ_ON_RE.search(out)
    # A result shortened further counts back from this position.
    assert notice.start() == int(notice[2])
