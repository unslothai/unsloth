# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from types import SimpleNamespace

from routes import rag as rag_routes


def _page(text, number = 1):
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


def test_typed_text_ocr_did_read_is_not_repeated():
    # These scripts put no space between words, so a letter always sits beside the match.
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
    # A combining mark continues the word, and Korean puts spaces between words.
    for typed, ocr in (
        ("cat", "concat"),
        ("3", "34"),
        ("कर", "करीब"),
        ("사과", "사과나무 아래"),
    ):
        assert rag_routes._page_text(_page(typed), {1: ocr}) == f"{typed}\n\n{ocr}"
