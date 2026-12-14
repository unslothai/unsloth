# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest
from markdown_it import MarkdownIt

from core.research.citations import _validate_report


def _links(markdown):
    return [
        child.attrGet("href")
        for token in MarkdownIt("commonmark").enable("table").parse(markdown)
        for child in (token.children or [])
        if child.type == "link_open"
    ]


@pytest.mark.parametrize("reference", ["[Report][report]", "[Report][]", "[Report]"])
@pytest.mark.parametrize("heading", ["", "## Sources\n\n"])
def test_catalogued_reference_link_stays_with_the_claim(reference, heading):
    url = "https://example.com/report"
    claim = f"The finding is documented in {reference}."
    report = f'{claim}\n\n{heading}[report]: <{url}> "Model title"'

    assert _links(report) == [url]
    validated = _validate_report(report, [{"url": url, "title": "Gathered report"}], [])

    claim = validated.split("\n\n", 1)[0]
    assert _links(claim) == [url]
    assert validated == f"The finding is documented in [Gathered report]({url})."


def test_uncatalogued_reference_link_cannot_link_the_claim():
    url = "https://example.com/unknown"
    report = f"The finding is documented in [Report][source].\n\n[source]: {url}"

    assert _links(report) == [url]
    validated = _validate_report(report, [], [])

    assert _links(validated) == []
    assert validated == "The finding is documented in Report."


@pytest.mark.parametrize("reference", ["[1]", "[Report][1]", "[1][source]"])
def test_explicit_reference_takes_precedence_over_catalog_position(reference):
    url = "https://example.com/actual"
    other = "https://example.com/other"
    sources = [{"url": other}, {"url": url, "title": "Actual source"}]
    report = f"See {reference} and [2].\n\n[1]: {url}\n[source]: {url}"

    assert (
        _validate_report(report, sources, [])
        == f"See [Actual source]({url}) and [Actual source]({url})."
    )


@pytest.mark.parametrize(
    ("url", "destination"),
    [
        ("https://example.com/caf\u00e9", "https://example.com/caf\u00e9"),
        ("https://example.com/caf\u00e9", "HTTPS://example.com/caf%C3%A9"),
        ("https://m\u00fcnich.example/report", "https://xn--mnich-kva.example/report"),
    ],
)
def test_reference_matches_normalized_catalog_url_and_emits_original(url, destination):
    report = f"See [1].\n\n[1]: {destination}"
    sources = [{"url": url, "title": "Source"}]

    assert _validate_report(report, sources, []) == f"See [Source]({url})."


@pytest.mark.parametrize(
    "report",
    [
        "1. [r]: https://example.com/report\n   First finding.\n2. Second finding.",
        "Findings:\n1. [r]: https://example.com/report\n   First finding.\n2. Second finding.",
        '> 1. - [r]:\n>      https://example.com/report "Title"\n>      First finding.\n'
        "> 2. Second finding.",
    ],
)
def test_definition_removal_preserves_rendered_list_items(report):
    md = MarkdownIt("commonmark")
    validated = _validate_report(report, [], [])

    def blocks(markdown):
        return [
            (token.type, token.attrs, token.content)
            for token in md.parse(markdown)
            if token.type != "html_block"
        ]

    assert "https://example.com/report" not in validated
    assert blocks(validated) == blocks(report)


def test_later_definition_does_not_replace_uncatalogued_first_definition():
    actual = "https://example.com/actual"
    unknown = "https://example.com/unknown"
    report = f"Read [the report][source].\n\n[source]: {unknown}\n[SOURCE]: {actual}"

    assert _validate_report(report, [{"url": actual}], []) == "Read the report."


def test_code_preserves_reference_syntax():
    url = "https://example.com/actual"
    code = f"```md\n[example]: {url}\n```"
    report = f"Read `[literal][source]` and [the report][source].\n\n{code}\n\n[source]: {url}"

    assert _validate_report(report, [{"url": url, "title": "Source"}], []) == (
        f"Read `[literal][source]` and [Source]({url}).\n\n{code}"
    )


@pytest.mark.parametrize(
    ("claim", "label", "expected"),
    [
        ("> See [Report][long\n> label].", "long label", "> See {citation}."),
        (
            "| A | B |\n|---|---|\n| [Report][a\\|b] | text |",
            "a|b",
            "| A | B |\n|---|---|\n| {citation} | text |",
        ),
    ],
)
def test_reference_matches_the_inline_content_of_its_block(claim, label, expected):
    url = "https://example.com/actual"
    report = f"{claim}\n\n[{label}]: {url}"

    assert _links(report) == [url]
    validated = _validate_report(report, [{"url": url, "title": "Source"}], [])
    assert validated == expected.format(citation = f"[Source]({url})")
    assert _links(validated) == [url]


@pytest.mark.parametrize("prefix", ["", "> 1. - "])
def test_reference_definition_in_sources_does_not_remove_the_next_section(prefix):
    url = "https://example.com/actual"
    report = (
        f"See [Report][source].\n\n## Sources\n\n{prefix}[source]: {url}\n\n## Details\nMore text."
    )

    assert _validate_report(report, [{"url": url, "title": "Source"}], []) == (
        f"See [Source]({url}).\n\n## Details\nMore text."
    )
