# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from core.rag import captioner, ingestion, parsers, pdf_ocr
from routes import rag as rag_routes


def _page(text, number = 1):
    return parsers.Page(text, number, len(text))


def test_ocr_does_not_drop_typed_text_that_is_only_a_substring():
    assert rag_routes._page_text(_page("cat"), {1: "category listing"}) == "cat\n\ncategory listing"
    assert rag_routes._page_text(_page("Hello"), {1: "Hello world"}) == "Hello world"
    assert rag_routes._page_text(_page("Hello"), {1: "Hello"}) == "Hello"
    assert rag_routes._page_text(_page(""), {1: "ocr only"}) == "ocr only"
    assert (
        rag_routes._page_text(_page("typed unique"), {1: "ocr unique"})
        == "typed unique\n\nocr unique"
    )


def test_typed_text_ocr_did_read_is_not_repeated():
    for typed, ocr in (
        ("张三", "申请人张三\n签字确认"),
        ("田中", "申請者田中"),
        ("3", "第3页"),
        ("\U00030000", "姓\U00030000\U00030001"),
        ("二〇", "二〇〇三年"),
        ("สมชาย", "ชื่อสมชาย"),
        ("ꦗꦮ", "ꦧꦱꦗꦮꦏꦭ"),
        ("ᬩᬮᬶ", "ᬩᬲᬩᬮᬶᬓ"),
        ("ᨾᩮᩬᩥᨦ", "ᨣᩴᩣᨾᩮᩬᩥᨦᨶ"),
        ("Name:", "Name:Smith"),
        ("(copy)", "Invoice(copy)"),
        ("cat", "category of cat"),
    ):
        assert rag_routes._page_text(_page(typed), {1: ocr}) == ocr


def test_typed_text_inside_a_longer_word_is_kept():
    for typed, ocr in (
        ("cat", "concat"),
        ("3", "34"),
        ("कर", "करीब"),
        ("사과", "사과나무 아래"),
    ):
        assert rag_routes._page_text(_page(typed), {1: ocr}) == f"{typed}\n\n{ocr}"


def test_recipe_keeps_typed_text_inside_a_longer_word(monkeypatch):
    pages = [parsers.Page("cat\n", 1, 4, needs_ocr = True), _page("next", 2)]
    monkeypatch.setattr(parsers, "parse", lambda path: pages)
    monkeypatch.setattr(pdf_ocr, "ocr_pages", lambda path, numbers: {1: "category listing"})
    assert (
        pdf_ocr.extract_text("scan.pdf", ocr = True, max_pages = 1) == "cat\n\ncategory listing\n\nnext"
    )


def test_index_keeps_typed_text_inside_a_longer_word(monkeypatch):
    pages = [parsers.Page("cat\n", 1, 4, needs_ocr = True)]
    monkeypatch.setattr(ingestion, "_progress", lambda *args: None)
    monkeypatch.setattr(captioner, "vision_endpoint", lambda: None)
    monkeypatch.setattr(pdf_ocr, "ocr_pages", lambda path, numbers: {1: "category listing"})
    out, scanned = ingestion._ocr_scanned_pages(pages, "scan.pdf", None, "job", ocr = True)
    assert scanned == {1}
    assert out[0].text == "cat\n\ncategory listing"
    assert out[0].char_count == len(out[0].text)
