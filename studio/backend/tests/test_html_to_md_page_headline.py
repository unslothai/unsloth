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

from core.inference._html_to_md import SiteLinks, html_to_markdown

_BODY = "".join(
    f"<p>Body paragraph {i} explains the topic with enough words to read as prose.</p>"
    for i in range(12)
)
_SIDEBAR = (
    "<aside>"
    + "".join(f"<p>Related story teaser {i} for the sidebar.</p>" for i in range(30))
    + "</aside>"
)


def _convert(html: str, site: bool) -> str:
    if not site:
        return html_to_markdown(html, main_content = True)
    links = SiteLinks("https://news.example.com/2026/12/15/story")
    return html_to_markdown(html, main_content = True, site_links = links)


@pytest.mark.parametrize("site", [False, True])
def test_title_and_lede_in_main_before_the_article_are_kept(site):
    html = (
        "<body><header><a href='/'>Health site</a></header><main id='maincontent'>"
        "<div><h1>Flu</h1><p class='lede'>Flu will often get better on its own, but it can make some people seriously ill.</p></div>"
        f"<article><section><h2>Symptoms of flu</h2>{_BODY}</section></article></main></body>"
    )
    out = _convert(html, site)
    assert out.startswith("# Flu\n\nFlu will often get better on its own")
    assert "## Symptoms of flu" in out


@pytest.mark.parametrize("site", [False, True])
def test_headline_byline_and_date_before_the_article_are_kept(site):
    html = (
        "<body><nav><a href='/politics'>Politics</a></nav><section class='headline'>"
        "<h1>Envoys decline to answer the question</h1>"
        "<div class='byline'>By <a href='/profiles/a'>Alayna Treene</a>, <a href='/profiles/b'>Alejandra Jaramillo</a></div>"
        "<div class='timestamp'>Published Dec 15, 2026, 12:53 PM ET</div></section>"
        f"<section class='layout'><article><main class='article__main'>{_BODY}</main></article>{_SIDEBAR}</section></body>"
    )
    out = _convert(html, site)
    assert out.startswith("# Envoys decline to answer the question")
    assert "Alayna Treene" in out and "Dec 15, 2026" in out
    assert "Related story teaser" not in out


@pytest.mark.parametrize("site", [False, True])
def test_recipe_ingredients_between_two_articles_are_kept(site):
    instructions = "".join(
        f"<li>Step {i}: knead, shape and bake the dough until it is golden and done.</li>"
        for i in range(10)
    )
    html = (
        "<body><main>"
        "<article class='quickview'><h1>Classic Sandwich Bread</h1><p>Yield 1 loaf.</p>"
        "<ul class='share'><li><a href='#'>Share on Facebook</a></li><li><a href='#'>Share by Email</a></li></ul></article>"
        "<div class='ingredients'><h2>Ingredients</h2><ul><li>3 cups (360g) all-purpose flour</li>"
        "<li>1/2 cup (113g) milk</li><li>2 teaspoons instant yeast</li></ul></div>"
        f"<article class='instructions'><h2>Instructions</h2><ol>{instructions}</ol></article>"
        "</main></body>"
    )
    out = _convert(html, site)
    assert out.startswith("# Classic Sandwich Bread")
    assert "3 cups (360g) all-purpose flour" in out
    assert "Step 9: knead" in out
    assert "Share on Facebook" not in out


def test_title_before_main_is_kept_when_main_wins():
    html = (
        "<body><div class='hero'><h1>Release notes</h1><p>Everything that changed in this version of the tool.</p></div>"
        f"<main>{_BODY}<article><p>Short card.</p></article><article><p>Another card.</p></article></main></body>"
    )
    out = html_to_markdown(html, main_content = True)
    assert out.startswith("# Release notes\n\nEverything that changed")
    assert "Body paragraph 11" in out


_LINKS = " | ".join(f"<a href='/section-{i}'>Section {i}</a>" for i in range(15))


@pytest.mark.parametrize(
    "before",
    [
        "<div class='top'><h1><a href='/'>Example News</a></h1><p>Section 3 is our daily briefing for readers.</p></div>",
        "<div class='top'><h1><img src='/logo.png'></h1><p>Section 3 is our daily briefing for readers.</p></div>",
        f"<div class='top'><h1>Example News</h1><p>{_LINKS}</p></div>",
        f"<div hidden><h1>Example News</h1></div><p>Section 3 notice.</p>",
        f"<h1>Example News</h1>{_BODY}{_BODY}<p>Section 3 notice.</p>",
        "<aside><h1>Example News</h1><p>Section 3 teaser about another topic entirely.</p></aside>",
    ],
    ids = ["linked", "empty", "link-heavy", "hidden", "longer-than-article", "aside"],
)
@pytest.mark.parametrize("site", [False, True])
def test_site_heading_and_furniture_stay_out(before, site):
    out = _convert(f"<body>{before}<main><article>{_BODY}</article>{_SIDEBAR}</main></body>", site)
    assert out.startswith("Body paragraph 0")
    assert "Section 3" not in out and "Example News" not in out


@pytest.mark.parametrize("site", [False, True])
def test_title_with_a_bracketed_prefix_is_kept(site):
    html = (
        "<body><div class='p-title'><h1><span class='label'>[SOLVED]</span> Disk dies on boot</h1>"
        f"<p>Thread starter Alice</p></div><article>{_BODY}</article></body>"
    )
    assert _convert(html, site).startswith("# [SOLVED] Disk dies on boot\n\nThread starter Alice")


def test_article_with_its_own_title_is_unchanged():
    html = (
        "<body><main><h1>Site section</h1><p>About this section of the site and its many pages.</p>"
        f"<article><h1>Story title</h1>{_BODY}</article>{_SIDEBAR}</main></body>"
    )
    out = html_to_markdown(html, main_content = True)
    assert out.startswith("# Story title")
    assert "Site section" not in out


def test_sibling_article_before_the_chosen_one_is_not_pulled_in():
    question = "<p>The question post asks how to set up the storage array here.</p>"
    replies = "".join(
        f"<p>Reply line {i} with a long detailed answer about the setup.</p>" for i in range(20)
    )
    html = (
        "<body><div class='p-title'><h1>Storage array support</h1><p>Thread starter Alice</p></div>"
        f"<article class='promo'>{question}</article><article class='message'>{replies}</article></body>"
    )
    out = html_to_markdown(html, main_content = True)
    assert out.startswith("# Storage array support\n\nThread starter Alice")
    assert "question post" not in out


@pytest.mark.parametrize(
    "between, reply_head", [("", ""), ("<h1>Answers</h1>", "<h1>Solution</h1>")]
)
@pytest.mark.parametrize("site", [False, True])
def test_two_post_thread_keeps_the_thread_title(site, between, reply_head):
    question = "<p>The question post asks how to set up the storage array here.</p>"
    replies = "".join(
        f"<p>Reply line {i} with a long detailed answer about the setup.</p>" for i in range(20)
    )
    posts = (
        f"<article class='message' data-author='alice'>{question}</article>{between}"
        f"<article class='message' data-author='bob'>{reply_head}{replies}</article>"
    )
    html = (
        "<body><div class='p-title'><h1>Storage array support</h1><p>Thread starter Alice</p></div>"
        f"<div>{posts}</div></body>"
    )
    out = _convert(html, site)
    assert out.startswith("# Storage array support\n\nThread starter Alice\n\nThe question post")
    assert out.count("Storage array support") == 1 and "Reply line 19" in out


def test_site_logo_heading_inside_a_link_stays_out():
    menu = "".join(f"<li><a href='/section-{i}'>Section {i}</a></li>" for i in range(15))
    html = (
        f"<body><header><a href='/'><h1>Example News</h1></a><nav><ul>{menu}</ul></nav></header>"
        f"<main><article>{_BODY}</article>{_SIDEBAR}</main></body>"
    )
    out = html_to_markdown(html, main_content = True)
    assert out.startswith("Body paragraph 0")
    assert "Example News" not in out


def test_unmatched_brackets_before_the_article_stay_linear():
    html = f"<body><h1>Title</h1><p>{'[' * 40000}</p><article>{_BODY * 40}</article></body>"
    start = time.perf_counter()
    html_to_markdown(html, main_content = True)
    assert time.perf_counter() - start < 1.5


@pytest.mark.parametrize("site", [False, True])
def test_article_with_a_linked_title_is_unchanged(site):
    html = (
        "<body><div><h1>Latest News</h1></div><main><article>"
        f"<a href='/story'><h1>Actual story title</h1></a>{_BODY}</article>{_SIDEBAR}</main></body>"
    )
    out = _convert(html, site)
    assert out.startswith("[# Actual story title]")
    assert "Latest News" not in out


@pytest.mark.parametrize(
    "first",
    [
        "<pre><code># install the dependencies\npip install foo</code></pre>",
        "<h1><img src='/x.png'></h1>",
    ],
    ids = ["code-comment", "empty-heading"],
)
def test_title_is_kept_when_the_article_has_no_real_heading(first):
    html = f"<body><div class='hero'><h1>How to install Foo</h1></div><article>{first}{_BODY}</article></body>"
    assert html_to_markdown(html, main_content = True).startswith("# How to install Foo\n\n")


def test_article_heading_after_a_code_block_is_its_title():
    html = (
        "<body><div class='hero'><h1>How to install Foo</h1></div><article>"
        f"<pre><code>pip install foo</code></pre><h1>Story title</h1>{_BODY}</article></body>"
    )
    out = html_to_markdown(html, main_content = True)
    assert "# Story title" in out and "How to install Foo" not in out


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_headline_across_source_lines_is_sliced_at_the_right_offsets(newline):
    html = newline.join(
        [
            "<body>",
            "<div class='hero'>",
            "  <h1>Grippe saisonnière : ce qu’il faut savoir</h1>",
            "  <p>Par Zoë Martin</p>",
            "</div>",
            "<div><button aria-expanded='false' aria-haspopup='menu' aria-controls='p'>Plus</button><div id='p' hidden>x</div></div>",
            f"<article>{_BODY}</article>",
            "</body>",
        ]
    )
    out = html_to_markdown(html, main_content = True)
    assert out.startswith(
        "# Grippe saisonnière : ce qu’il faut savoir\n\nPar Zoë Martin\n\nBody paragraph 0"
    )
