# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Chunking unit tests (no DB, no model)."""

from core.rag.chunking import chunk_pages
from core.rag.parsers import Page, parse_text

from collections import Counter
from functools import lru_cache

import pytest

WORDS = lambda t: len(t.split())  # noqa: E731


def _page(text: str, page_number = None) -> Page:
    return Page(text = text, page_number = page_number, char_count = len(text))


def test_chunk_token_bounds_and_overlap():
    text = " ".join(f"w{i}" for i in range(300))
    chunks = chunk_pages([_page(text)], max_tokens = 128, overlap = 24, count = WORDS)
    assert len(chunks) >= 3
    assert all(c.token_count <= 128 for c in chunks)
    a, b = chunks[0].text.split(), chunks[1].text.split()
    shared = next((n for n in range(60, 0, -1) if a[-n:] == b[:n]), 0)
    assert shared == 24


def test_chunk_never_exceeds_max_with_overlap_carry():
    """Overlap carry is trimmed so no chunk exceeds max_tokens (else the embedder overflows)."""
    s1 = " ".join("a" for _ in range(10))
    s2 = " ".join("b" for _ in range(95))
    chunks = chunk_pages([_page(f"{s1}. {s2}")], max_tokens = 100, overlap = 24, count = WORDS)
    assert all(c.token_count <= 100 for c in chunks), [c.token_count for c in chunks]


@pytest.mark.parametrize("batched", [False, True])
def test_chunk_limit_uses_the_count_of_the_assembled_text(batched):
    text = "aa bb cc dd"

    def count(value):
        return len(value.split()) + 2 * value.count("bb cc")

    if batched:
        count.many = lambda values: [count(value) for value in values]

    chunks = chunk_pages([_page(text, 7)], max_tokens = 3, overlap = 1, count = count, hard_token_limit = 3)
    covered = set()
    previous_end = 0
    for index, chunk in enumerate(chunks):
        start, end = chunk.page_char_start, chunk.page_char_end
        assert chunk.chunk_index == index
        assert chunk.page_number == 7
        assert chunk.text == text[start:end]
        assert chunk.token_count == count(chunk.text) <= 3
        unique = text[max(start, previous_end) : end].lstrip("\r\n")
        assert chunk.whole_document_token_count == count(unique)
        covered.update(range(start, end))
        previous_end = max(previous_end, end)
    assert all(index in covered for index, char in enumerate(text) if not char.isspace())


def test_chunk_indices_are_sequential():
    chunks = chunk_pages([_page("alpha. " * 200)], max_tokens = 32, overlap = 0, count = WORDS)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_chunk_tracks_source_page_index():
    pages = [_page("alpha bravo " * 80, 1), _page("charlie delta " * 80, 2)]
    chunks = chunk_pages(pages, max_tokens = 32, overlap = 0, count = WORDS)
    page0 = [c for c in chunks if c.source_page_index == 0]
    page1 = [c for c in chunks if c.source_page_index == 1]
    assert page0 and page1
    assert all(c.page_number == 1 for c in page0)
    assert all(c.page_number == 2 for c in page1)


def test_chunk_char_offsets_locate_text_in_page():
    page_text = "alpha bravo charlie delta echo foxtrot golf hotel " * 30
    pages = [_page(page_text, 1)]
    chunks = chunk_pages(pages, max_tokens = 16, overlap = 0, count = WORDS)
    assert len(chunks) > 1
    for c in chunks:
        assert 0 <= c.page_char_start < c.page_char_end <= len(page_text)
        sliced = page_text[c.page_char_start : c.page_char_end]
        assert c.text in sliced or sliced.strip() == c.text


def test_empty_page_yields_no_chunks():
    chunks = chunk_pages([_page("   \n  ")], max_tokens = 32, overlap = 0, count = WORDS)
    assert chunks == []


def test_parse_text_single_page():
    pages = parse_text("hello world")
    assert len(pages) == 1
    assert pages[0].char_count == len("hello world")


def test_large_document_does_not_retokenize_every_piece_after_cache_eviction():
    requests = Counter()

    @lru_cache(maxsize = 4096)
    def count(text):
        requests[text] += 1
        return len(text.split())

    text = " ".join(f"word{i}" for i in range(10_000))
    chunks = chunk_pages([_page(text)], max_tokens = 500, overlap = 64, count = count)
    assert max(requests.values()) == 1
    assert len(chunks) > 20
    assert all(c.token_count <= 500 for c in chunks)
    assert chunks[-1].page_char_end == len(text)


def test_text_without_spaces_is_cut_between_sentences():
    chunks = chunk_pages([_page("本店周一至周五营业。" * 40)], max_tokens = 100, overlap = 0, count = len)
    assert len(chunks) > 1 and all(c.text.endswith("。") for c in chunks)


def test_hash_prefixes_stay_with_their_lines_in_rendered_passages():
    from core.rag import tool
    class BatchWords:
        def __call__(self, text):
            return WORDS(text)

        def many(self, texts):
            return [WORDS(text) for text in texts]

    for filename, line in (
        ("prices.py", "# discount = 0.75"),
        ("prices.toml", "# discount = 0.75"),
        ("prices.yaml", "# discount: 0.75"),
        ("prices.md", "## National prices"),
        ("prices.md", "### National prices"),
    ):
        text = "item " * 480 + "discount = 0.10\n" + line + "\n" + "rate " * 480
        options = dict(max_tokens = 500, overlap = 64)
        chunks = chunk_pages([_page(text)], count = WORDS, **options)
        assert chunks == chunk_pages([_page(text)], count = BatchWords(), **options)
        assert len(chunks) == 2
        assert chunks[1].text.startswith(line + "\n")
        for chunk in chunks:
            assert chunk.text == text[chunk.page_char_start : chunk.page_char_end]
            assert chunk.token_count == WORDS(chunk.text) <= 500
        rows = [
            dict(vars(c), id = str(i), document_id = "doc", filename = filename)
            for i, c in enumerate(chunks)
        ]
        assert line in tool.render_sources(tool._sources_in_order(rows))


def test_adjacent_headings_and_a_long_section_keep_their_markers():
    text = "alpha beta gamma\n## One\n## Two\n" + "word " * 30
    chunks = chunk_pages([_page(text)], max_tokens = 5, overlap = 1, count = WORDS)
    assert all(any(line in chunk.text for chunk in chunks) for line in ("## One", "## Two"))
    assert all(chunk.text == text[chunk.page_char_start : chunk.page_char_end] for chunk in chunks)
    assert all(chunk.token_count <= 5 for chunk in chunks)
    assert any(a.page_char_end > b.page_char_start for a, b in zip(chunks, chunks[1:]))
