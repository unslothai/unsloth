# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from types import SimpleNamespace

from routes import rag as rag_routes


def _page(
    text,
    number = 1,
):
    return SimpleNamespace(text = text, page_number = number)


def test_ocr_does_not_drop_typed_text_that_is_only_a_substring():
    assert rag_routes._page_text(_page("cat"), {1: "category listing"}) == "cat\n\ncategory listing"
    assert rag_routes._page_text(_page("Hello"), {1: "Hello world"}) == "Hello world"
    assert rag_routes._page_text(_page("Hello"), {1: "Hello"}) == "Hello"
    assert rag_routes._page_text(_page(""), {1: "ocr only"}) == "ocr only"
    assert (
        rag_routes._page_text(_page("typed unique"), {1: "ocr unique"})
        == "typed unique\n\nocr unique"
    )
