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

_FAQ = {
    "Can I upgrade only myself?": "Upgrades apply to the whole Workspace.",
    "What payment methods do you accept?": "All major credit cards.",
    "What is your refund policy?": "A full refund within 30 days.",
}
_INTRO = " ".join(f"Pricing sentence {i} about the plans on offer." for i in range(8))


def _faq_page(trigger: str, hide: str) -> str:
    items = "".join(
        f'<div class="faq-item"><{trigger} type="button" aria-expanded="{i == 0}" aria-controls="a{i}">'
        f'<span>{question}</span><svg><path d="M0 0"/></svg></{trigger.split()[0]}>'
        f'<div id="a{i}"{"" if i == 0 else hide}><p>{answer}</p></div></div>'
        for i, (question, answer) in enumerate(_FAQ.items())
    )
    return (
        "<html><body><main><h1>Pricing</h1>"
        f"<p>{_INTRO}</p><h2>Frequently asked questions</h2><div>{items}</div>"
        "<p>Free forever. No credit card.</p></main></body></html>"
    )


def _assert_faq_in_order(out: str) -> None:
    at = 0
    for question, answer in _FAQ.items():
        q = out.index(question, at)
        at = out.index(answer, q)
    assert at < out.index("Free forever.")


@pytest.mark.parametrize("trigger", ["button", 'div role="button"'])
@pytest.mark.parametrize("hide", [" hidden", ' style="display:none"', ' aria-hidden="true"'])
@pytest.mark.parametrize("main_content", [True, False])
def test_accordion_questions_and_collapsed_answers_are_read(trigger, hide, main_content):
    _assert_faq_in_order(html_to_markdown(_faq_page(trigger, hide), main_content = main_content))


def test_fetched_faq_page_reaches_the_model_with_every_question_and_answer():
    page = ("html", "https://example.com/pricing", _faq_page("button", " hidden"))
    _assert_faq_in_order(_render_page(page, 20000))


def test_menus_and_plain_buttons_stay_dropped():
    html = (
        f"<main><p>{_INTRO}</p>"
        '<button aria-expanded="false" aria-haspopup="menu" aria-controls="m">Products</button>'
        '<ul id="m" hidden><li>Menu entry</li></ul>'
        '<button aria-expanded="false">Tooltip</button><button>Sign up</button>'
        '<div id="other" hidden><p>Unrelated hidden text.</p></div>'
        "<h4><span>Create Artifacts</span>"
        '<button aria-expanded="false" aria-controls="x">More information</button></h4>'
        '<div id="x"><p>Body text.</p></div>'
        "<table><tr><th>Plan</th><th>Price</th></tr><tr><td>Mail"
        '<button aria-expanded="false" aria-controls="r">Expand features</button></td><td>$4</td></tr>'
        "</table></main>"
    )
    out = html_to_markdown(html, main_content = True)
    assert "#### Create Artifacts" in out
    assert "Body text." in out
    assert "| Mail | $4 |" in out
    for dropped in (
        "Products",
        "Menu entry",
        "Tooltip",
        "Sign up",
        "Unrelated",
        "More information",
        "Expand features",
    ):
        assert dropped not in out


@pytest.mark.parametrize(
    "button",
    [
        '<button hidden aria-expanded="false" aria-controls="old">Question</button>',
        '<div hidden><button aria-expanded="false" aria-controls="old">Question</button></div>',
        '<div style="display:none"><button aria-expanded="false" aria-controls="old">Q</button></div>',
    ],
)
@pytest.mark.parametrize("main_content", [True, False])
def test_hidden_trigger_does_not_reveal_its_panel(button, main_content):
    html = f'<main><p>{_INTRO}</p>{button}<div id="old" hidden><p>Old answer</p></div></main>'
    assert "Old answer" not in html_to_markdown(html, main_content = main_content)


@pytest.mark.parametrize("main_content", [True, False])
def test_unclosed_hidden_trigger_keeps_following_content(main_content):
    html = (
        f"<main><p>{_INTRO}</p>"
        '<button hidden aria-expanded="false" aria-controls="a">Old<button>Next</button>'
        "<p>After the buttons.</p></main>"
    )
    assert "After the buttons." in html_to_markdown(html, main_content = main_content)


@pytest.mark.parametrize("panel", ["<nav", "<div"])
@pytest.mark.parametrize("main_content", [True, False])
def test_menu_toggle_does_not_block_the_noscript_fallback(panel, main_content):
    html = (
        '<html><body><button aria-expanded="false" aria-controls="navigation">Menu</button>'
        f'{panel} id="navigation" hidden><nav><a href="/">Home</a></nav></{panel[1:]}>'
        f'<div id="root"></div><noscript><article><p>{_INTRO}</p></article></noscript></body></html>'
    )
    assert "Pricing sentence 7" in html_to_markdown(html, main_content = main_content)


def test_disclosed_article_does_not_replace_the_main_content():
    answer = " ".join(f"Answer sentence {i} explains the refund terms." for i in range(8))
    html = (
        f"<html><body><main><h1>Pricing</h1><p>{_INTRO}</p>"
        '<button aria-expanded="false" aria-controls="a">What is your refund policy?</button>'
        f'<article id="a" hidden><p>{answer}</p></article>'
        "<p>Free forever. No credit card.</p></main></body></html>"
    )
    out = html_to_markdown(html, main_content = True)
    for kept in (
        "Pricing sentence 0",
        "What is your refund policy?",
        "Answer sentence 7",
        "Free forever.",
    ):
        assert kept in out


def test_heading_question_in_a_disclosed_panel_survives_an_article_pass():
    import core.inference._html_to_md as h2m

    html = (
        f"<html><body><main><h1>Help</h1><p>{_INTRO}</p>"
        '<button aria-expanded="false" aria-controls="p">Billing</button>'
        '<div id="p" hidden><h3><button aria-expanded="false" aria-controls="q">Inner question</button></h3>'
        '<div id="q"><p>Inner answer.</p></div></div>'
        f"<article><p>Short card.</p></article><p>{_INTRO}</p></main></body></html>"
    )
    h2m._TITLE_BUTTON_CACHE.clear()
    assert "### Inner question\n\nInner answer." in html_to_markdown(html, main_content = True)


@pytest.mark.parametrize("main_content", [True, False])
def test_many_menu_toggles_do_not_block_the_noscript_fallback(main_content):
    toggles = "".join(
        f'<button aria-expanded="false" aria-controls="n{i}">Menu section number {i}</button>'
        f'<nav id="n{i}" hidden><a href="/{i}">Link</a></nav>'
        for i in range(15)
    )
    html = (
        f'<html><body>{toggles}<div id="root"></div>'
        f"<noscript><article><p>{_INTRO}</p></article></noscript></body></html>"
    )
    assert "Pricing sentence 7" in html_to_markdown(html, main_content = main_content)


def test_unterminated_noscript_starts_stay_linear():
    import gc
    import time

    label = "Menu " * 60
    button = f'<button aria-expanded="false" aria-controls="n">{label}</button>'

    def cost(starts):
        """CPU time, so that a busy runner does not count; the collector would walk what other tests left."""
        best = float("inf")
        for _ in range(3):
            began = time.process_time()
            html_to_markdown(button + "<noscript>x" * starts, main_content = True)
            best = min(best, time.process_time() - began)
        return best

    collects = gc.isenabled()
    gc.disable()
    try:
        # Eight times the starts: 8 when linear, 64 when each start reads the rest of the page.
        assert cost(16000) < 24 * cost(2000)
    finally:
        if collects:
            gc.enable()


@pytest.mark.parametrize("main_content", [True, False])
def test_header_menu_toggle_stays_dropped(main_content):
    html = (
        '<html><body><header><a href="/">Logo</a>'
        '<button aria-expanded="false" aria-controls="mm">Open main menu</button>'
        '<div id="mm" hidden><ul><li><a href="/p">Products</a></li></ul></div></header>'
        f"<p>{_INTRO}</p></body></html>"
    )
    out = html_to_markdown(html, main_content = main_content)
    assert "Open main menu" not in out and "Products" not in out
    assert "Pricing sentence 7" in out


@pytest.mark.parametrize("main_content", [True, False])
def test_table_row_expander_keeps_its_row_hidden(main_content):
    html = (
        f"<html><body><p>{_INTRO}</p><table><tr><th>Name</th></tr>"
        '<tr><td>Mail<button aria-expanded="false" aria-controls="r">Expand</button></td></tr>'
        '<tr id="r" hidden><td>Secret row</td></tr></table></body></html>'
    )
    out = html_to_markdown(html, main_content = main_content)
    assert "Secret row" not in out and "Expand" not in out


@pytest.mark.parametrize("main_content", [True, False])
def test_panel_inside_heading_keeps_its_question(main_content):
    import core.inference._html_to_md as h2m

    html = (
        f"<html><body><p>{_INTRO}</p><h3>"
        '<button aria-expanded="false" aria-controls="a">Question</button>'
        '<span id="a" hidden>Answer</span></h3><p>After.</p></body></html>'
    )
    h2m._TITLE_BUTTON_CACHE.clear()
    assert "### Question" in html_to_markdown(html, main_content = main_content)


@pytest.mark.parametrize("main_content", [True, False])
def test_heading_panel_shows_regardless_of_cache(main_content):
    import core.inference._html_to_md as h2m

    html = (
        f"<html><body><p>{_INTRO}</p><h3>Question "
        '<button aria-expanded="false" aria-controls="a">Details</button>'
        '<span id="a" hidden>Answer</span></h3><p>After.</p></body></html>'
    )
    h2m._TITLE_BUTTON_CACHE.clear()
    first = html_to_markdown(html, main_content = main_content)
    assert "Answer" in first
    assert html_to_markdown(html, main_content = main_content) == first


@pytest.mark.parametrize("main_content", [True, False])
def test_noscript_probe_counts_spaces_like_visible_text(main_content):
    toggles = "".join(
        f'<button aria-expanded="false" aria-controls="n{i}">Menu section number {i}</button>'
        f'<nav id="n{i}" hidden><a href="/{i}">Link</a></nav>'
        for i in range(15)
    )
    para = " ".join(["Plan costs ten per seat."] * 9) + " Refunds ok."
    html = f'<html><body>{toggles}<div id="root"></div><noscript><p>{para}</p>'
    for tail in ("</noscript></body></html>", ""):  # "" = fetch cap cut the page
        assert "Refunds ok." in html_to_markdown(html + tail, main_content = main_content)


def test_answer_inside_the_only_article_does_not_replace_main():
    answer = "Full refund within thirty days of purchase for every plan we sell. " * 4
    html = (
        f"<html><body><main><h1>Pricing</h1><p>{_INTRO}</p><p>Free forever</p><article>"
        '<button aria-expanded="false" aria-controls="a">Refund?</button>'
        f'<div id="a" hidden><p>{answer}</p></div></article></main></body></html>'
    )
    out = html_to_markdown(html, main_content = True)
    for kept in ("Pricing sentence 7", "Free forever", "Refund?", "Full refund"):
        assert kept in out


def test_visible_faq_labels_do_not_promote_the_article_over_main():
    questions = "".join(
        f'<button aria-expanded="true" aria-controls="a{i}">'
        f"Question number {i} about the billing cycle and refunds?</button>"
        f'<div id="a{i}"><p>Short visible answer {i}.</p></div>'
        for i in range(3)
    )
    html = (
        f"<html><body><main><h1>Pricing</h1><p>{_INTRO}</p><p>Free forever</p>"
        f"<article>{questions}</article></main></body></html>"
    )
    out = html_to_markdown(html, main_content = True)
    for kept in (
        "Pricing sentence 7",
        "Free forever",
        "Question number 2",
        "Short visible answer 2",
    ):
        assert kept in out


@pytest.mark.parametrize("main_content", [True, False])
def test_noscript_estimate_counts_icon_labels(main_content):
    toggles = "".join(
        f'<button aria-expanded="false" aria-controls="n{i}">Menu section number {i}</button>'
        f'<nav id="n{i}" hidden><a href="/{i}">Link</a></nav>'
        for i in range(15)
    )
    rows = "".join(
        f'<tr><td>Feature {i}</td><td><svg aria-label="Included in free plan"></svg></td></tr>'
        for i in range(10)
    )
    html = (
        f'<html><body>{toggles}<div id="root"></div><noscript><table>'
        f"<tr><th>Feature</th><th>Free</th></tr>{rows}</table></noscript></body></html>"
    )
    assert "Included in free plan" in html_to_markdown(html, main_content = main_content)


_LONG_ANSWER = " ".join(f"Answer sentence {i} covers refunds and invoices." for i in range(20))


def test_disclosed_article_does_not_outrank_a_readable_article():
    pricing = " ".join(f"Pricing line {i} lists the plan cost." for i in range(12))
    html = (
        f"<html><body><main><article><p>{pricing}</p></article><article>"
        '<button aria-expanded="false" aria-controls="a">Refunds?</button>'
        f'<div id="a" hidden><p>{_LONG_ANSWER}</p></div></article></main></body></html>'
    )
    assert "Pricing line 11" in html_to_markdown(html, main_content = True)


@pytest.mark.parametrize("main_content", [True, False])
def test_menu_toggles_keep_a_plain_noscript_table(main_content):
    toggles = "".join(
        f'<button aria-expanded="false" aria-controls="n{i}">Menu section number {i}</button>'
        f'<nav id="n{i}" hidden><a href="/{i}">Link</a></nav>'
        for i in range(15)
    )
    rows = "".join(f"<tr><td>Plan {i}</td><td>Free</td></tr>" for i in range(12))
    html = (
        f'<html><body>{toggles}<div id="root"></div><noscript><table>'
        f"<tr><th>Feature</th><th>Price</th></tr>{rows}</table></noscript></body></html>"
    )
    assert "Plan 11" in html_to_markdown(html, main_content = main_content)


def test_author_disclosure_does_not_drop_the_headline():
    body = " ".join(f"Story sentence {i} reports the news." for i in range(10))
    html = (
        "<html><body><h1>Big headline today</h1><p>By Jane Doe</p><div>"
        '<button aria-expanded="false" aria-controls="bio">About the author</button>'
        f'<div id="bio" hidden><p>{_LONG_ANSWER}</p></div></div>'
        f"<article><p>{body}</p></article></body></html>"
    )
    out = html_to_markdown(html, main_content = True)
    assert "Big headline today" in out and "By Jane Doe" in out and "Story sentence 9" in out


def _help_page(extra):
    return (
        f"<html><body><main><h1>Help</h1><p>{_INTRO}</p>{extra}"
        '<button aria-expanded="false" aria-controls="a">Can I get a refund?</button>'
        '<div id="a" hidden><p>Yes, within 30 days.</p></div></main></body></html>'
    )


@pytest.mark.parametrize("main_content", [True, False])
def test_same_site_links_do_not_close_the_faq(main_content):
    from core.inference._html_to_md import SiteLinks

    html = _help_page('<p>View our <a href="/pricing">plans</a> and terms.</p>')
    links = SiteLinks("https://example.com/help")
    out = html_to_markdown(html, main_content = main_content, site_links = links)
    assert "Can I get a refund?" in out and "Yes, within 30 days." in out
    assert "[plans](/pricing)" in out


@pytest.mark.parametrize("main_content", [True, False])
def test_aria_expanded_in_page_text_is_left_alone(main_content):
    out = html_to_markdown(
        _help_page("<p>Set aria-expanded to false.</p>"), main_content = main_content
    )
    assert "Set aria-expanded to false." in out and "Yes, within 30 days." in out


@pytest.mark.parametrize("main_content", [True, False])
def test_inline_disclosure_label_keeps_the_faq_open(main_content):
    html = _help_page(
        '<p>See <button aria-expanded="false" aria-controls="t">details</button> for terms.</p>'
        '<div id="t" hidden><p>Terms text.</p></div>'
    )
    out = html_to_markdown(html, main_content = main_content)
    assert "details" in out and "for terms." in out and "Yes, within 30 days." in out


def test_noscript_fallback_keeps_its_byline_when_links_open():
    links = "".join(
        f'<li><a href="/s{i}">Primary source document number {i} for this story</a></li>'
        for i in range(10)
    )
    body = " ".join(f"Story sentence {i} reports the news." for i in range(12))
    html = (
        '<html><body><div id="root"></div><noscript><article>'
        '<button aria-expanded="false" aria-controls="src">Sources</button>'
        f'<header><p>By Jane Doe</p><div id="src" hidden><ul>{links}</ul></div></header>'
        f"<p>{body}</p></article></noscript></body></html>"
    )
    out = html_to_markdown(html, main_content = True)
    assert "Story sentence 11" in out
    assert "By Jane Doe" in out


@pytest.mark.parametrize("main_content", [True, False])
def test_label_only_shell_stays_empty_for_caller_fallbacks(main_content):
    html = (
        "<html><head><title>Video - YouTube</title></head><body>"
        '<button aria-expanded="false" aria-controls="g">Guide</button>'
        '<nav id="g" hidden><a href="/">Home</a></nav></body></html>'
    )
    assert html_to_markdown(html, main_content = main_content).strip() == ""
