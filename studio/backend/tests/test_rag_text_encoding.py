# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import codecs
import ctypes
import sys
import types

import pytest

from core.rag import parsers

GREETING = "Sehr geehrte Frau Müller,\nviele Grüße aus Köln – 5 €.\n"


def _text(tmp_path, name: str, data: bytes) -> str:
    path = tmp_path / name
    path.write_bytes(data)
    return "\n".join(page.text for page in parsers.parse(str(path)))


def test_a_windows_1252_text_file_keeps_its_accented_letters(tmp_path):
    assert _text(tmp_path, "letter.txt", GREETING.encode("cp1252")) == GREETING


def test_a_latin_1_markdown_file_keeps_its_accented_letters(tmp_path):
    markdown = "# Überblick\nCafé und Crème brûlée\n"
    assert _text(tmp_path, "notes.md", markdown.encode("latin-1")) == markdown


def test_utf8_is_read_as_before(tmp_path):
    assert _text(tmp_path, "plain.txt", GREETING.encode("utf-8")) == GREETING
    assert _text(tmp_path, "bom.txt", GREETING.encode("utf-8-sig")) == GREETING


def test_a_damaged_byte_in_utf8_costs_only_that_byte(tmp_path):
    data = GREETING.encode("utf-8") + b"\xff"
    assert _text(tmp_path, "damaged.txt", data) == GREETING + "�"


def test_a_short_utf8_file_with_a_truncated_character_stays_utf8(tmp_path):
    assert _text(tmp_path, "cut.txt", b"caf\xc3\xa9\xc3") == "caf\u00e9\ufffd"
    page = b"<meta charset=utf-8><p>caf\xc3\xa9\xff</p>"
    assert _text(tmp_path, "cut.html", page) == "caf\u00e9\ufffd"


def test_a_utf8_byte_order_mark_wins_over_a_damaged_byte_and_a_declared_charset(tmp_path):
    assert _text(tmp_path, "bom.txt", b"\xef\xbb\xbfhello\xff") == "hello\ufffd"
    page = '<meta charset="shift_jis"><p>café \xff</p>'.encode("utf-8").replace(
        b"\xc3\xbf", b"\xff"
    )
    assert _text(tmp_path, "bom.html", codecs.BOM_UTF8 + page) == "café \ufffd"


def test_a_utf16_file_is_read_by_its_byte_order_mark(tmp_path):
    assert _text(tmp_path, "wide.txt", GREETING.encode("utf-16")) == GREETING


def test_a_utf16_file_without_a_byte_order_mark_still_reads_as_text(tmp_path):
    for codec in ("utf-16-le", "utf-16-be"):
        assert _text(tmp_path, f"no_bom_{codec}.txt", GREETING.encode(codec)) == GREETING, codec
    assert _text(tmp_path, "tiny.txt", b"H\x00i\x00!\x00!\x00") == "Hi!!"


def test_a_utf16_source_file_without_a_byte_order_mark_is_not_mistaken_for_binary(tmp_path):
    table = "name,score\nalpha,1\nbeta,2\n"
    assert _text(tmp_path, "scores.csv", table.encode("utf-16-le")) == table


def test_utf16_detection_survives_an_astral_or_ideographic_character(tmp_path):
    text = "first line 😀 second line, more text follows here. 次\u3000の行\n"
    for codec in ("utf-16-le", "utf-16-be"):
        assert _text(tmp_path, f"astral_{codec}.txt", text.encode(codec)) == text


def test_a_jpeg_header_is_not_read_as_utf16(tmp_path):
    jpeg = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x01\x00\x48\x00\x48\x00\x00" + bytes(64)
    assert "JFIF" in _text(tmp_path, "photo.txt", jpeg)


def test_a_binary_file_is_still_refused_under_a_source_extension(tmp_path):
    blob = bytes(range(256)) * 8
    path = tmp_path / "blob.csv"
    path.write_bytes(blob)
    with pytest.raises(ValueError, match = "binary"):
        parsers.parse(str(path))


def test_a_nul_shaped_binary_is_still_refused_under_a_source_extension(tmp_path):
    for name, blob in (("readings.csv", b"\x01\x00" * 300), ("flags.csv", b"\x80\x00" * 300)):
        path = tmp_path / name
        path.write_bytes(blob)
        with pytest.raises(ValueError, match = "binary"):
            parsers.parse(str(path))


def test_a_short_utf16_fragment_is_left_to_the_existing_heuristics(tmp_path):
    assert _text(tmp_path, "short.txt", b"H\x00i\x00") == "H\x00i\x00"


def test_an_html_page_is_read_in_the_charset_it_declares(tmp_path):
    for charset, text in (("shift_jis", "日本語のページ"), ("gbk", "中文网页")):
        page = f'<html><head><meta charset="{charset}"></head><body><p>{text}</p></body></html>'
        assert _text(tmp_path, f"{charset}.html", page.encode(charset)) == text


def test_a_declared_iso_2022_jp_page_is_not_read_as_its_escape_sequences(tmp_path):
    page = (
        '<html><head><meta charset="iso-2022-jp"></head><body><p>日本語のページ</p></body></html>'
    )
    assert _text(tmp_path, "jis.html", page.encode("iso2022_jp")) == "日本語のページ"


def test_an_http_equiv_content_type_declares_the_charset_too(tmp_path):
    page = (
        '<html><head><meta http-equiv="Content-Type" content="text/html; charset=iso-8859-2">'
        "</head><body><p>Dobrý den, Łódź</p></body></html>"
    )
    assert _text(tmp_path, "latin2.html", page.encode("iso-8859-2")) == "Dobrý den, Łódź"


def test_an_undeclared_windows_1252_page_keeps_its_accented_letters(tmp_path):
    page = "<html><body><p>Grüße aus Köln</p></body></html>"
    assert _text(tmp_path, "page.html", page.encode("cp1252")) == "Grüße aus Köln"


def test_a_declared_charset_that_cannot_have_written_the_page_is_ignored(tmp_path):
    for charset in ("no-such-charset", "utf-16", "punycode", "idna"):
        page = f'<html><head><meta charset="{charset}"></head><body><p>Grüße</p></body></html>'
        assert _text(tmp_path, "odd.html", page.encode("cp1252")) == "Grüße", charset


def test_crlf_and_cr_line_endings_become_newlines(tmp_path):
    windows = "Para one.\r\nStill one.\r\n\r\nPara two.\r\n"
    expected = "Para one.\nStill one.\n\nPara two.\n"
    assert _text(tmp_path, "crlf.txt", windows.encode("utf-8")) == expected
    assert _text(tmp_path, "crlf_ansi.txt", windows.encode("cp1252")) == expected
    assert _text(tmp_path, "crlf_wide.txt", windows.encode("utf-16")) == expected
    assert _text(tmp_path, "cr.md", b"a\rb\r") == "a\nb\n"


def test_a_stray_valid_utf8_sequence_does_not_keep_a_windows_1252_file_as_utf8(tmp_path):
    # Word puts a no-break space before "»" in French; "à\xa0»" is also valid UTF-8.
    french = "Il a dit «\xa0voilà\xa0» à l'été, café, crème.\n"
    assert _text(tmp_path, "fr.txt", french.encode("cp1252")) == french


def test_a_declared_charset_decodes_as_its_browser_superset(tmp_path):
    for charset, codec, text in (
        ("iso-8859-1", "cp1252", "“smart” quotes cost €5"),
        ("shift_jis", "cp932", "① 髙橋"),
        ("gb2312", "gbk", "镕"),
    ):
        page = f'<html><head><meta charset="{charset}"></head><body><p>{text}</p></body></html>'
        assert _text(tmp_path, f"{charset}.html", page.encode(codec)) == text, charset


def test_a_chinese_japanese_korean_or_russian_text_file_is_read_in_its_own_encoding(tmp_path):
    for codec, text in (
        ("gbk", "退货政策：收到商品后三十天内可以退货。请保留原始包装和发票。\n"),
        ("shift_jis", "返品ポリシー：商品到着後三十日以内に返品できます。\n"),
        ("euc_kr", "반품 정책: 상품 수령 후 30일 이내에 반품할 수 있습니다.\n"),
        ("big5", "退貨政策：收到商品後三十天內可以退貨。請保留原始包裝和發票。\n"),
        ("cp1251", "Политика возврата: товар можно вернуть в течение тридцати дней.\n"),
        (
            "cp1253",
            "Πολιτική επιστροφών: μπορείτε να επιστρέψετε το προϊόν εντός τριάντα ημερών.\n",
        ),
        ("cp1255", "מדיניות החזרות: ניתן להחזיר את המוצר תוך שלושים יום.\n"),
        ("cp1256", "سياسة الإرجاع: يمكنك إرجاع المنتج خلال ثلاثين يومًا.\n"),
    ):
        assert _text(tmp_path, f"{codec}.txt", text.encode(codec)) == text, codec


@pytest.mark.parametrize(
    "code_page, text",
    [
        ("cp1250", "Zamówienie zostało wysłane w środę. Proszę potwierdzić odbiór.\n"),
        # Read in cp1252 its only letter is "ê", which is French; "wzros³y" gives it away.
        ("cp1250", "Ceny wzrosły w zeszłym miesiącu, więc firma ograniczyła zużycie.\n"),
        # "ü" is no Polish letter, yet "odby³o" still gives the cp1252 reading away.
        ("cp1250", "Spotkanie z dr. Müllerem odbyło się w środę i zostało nagrane.\n"),
        ("cp1250", "Objednávka byla odeslána ve středu. Potvrďte přijetí zásilky.\n"),
        ("cp1250", "A csomagot szerdán küldtük el. Kérjük, erősítse meg az átvételt.\n"),
        ("cp1254", "Sipariş çarşamba günü gönderildi. Teslim aldığınızı onaylayın.\n"),
        ("cp1257", "Užsakymas buvo išsiųstas trečiadienį. Prašome patvirtinti gavimą.\n"),
        ("cp1257", "Pasūtījums tika nosūtīts trešdien. Lūdzu, apstipriniet saņemšanu.\n"),
        # cp1252 leaves "ť" (0x9D) and "Ź" (0x8F) undefined, so neither file can be Western.
        ("cp1250", "Chcel by som to vedieť skôr.\n"),
        ("cp1250", "Źródło: Wikipedia.\n"),
    ],
)
def test_an_ansi_file_on_a_central_european_turkish_or_baltic_windows_is_read_in_its_code_page(
    tmp_path, monkeypatch, code_page, text
):
    monkeypatch.setattr(parsers, "_ansi_code_page", lambda: code_page)
    assert _text(tmp_path, "note.txt", text.encode(code_page)) == text
    assert _text(tmp_path, "note_utf8.txt", text.encode("utf-8")) == text


@pytest.mark.parametrize("code_page", ["cp1250", "cp1254", "cp1257"])
@pytest.mark.parametrize(
    "text",
    [
        GREETING,
        # Each also reads as one Czech or Slovak alphabet in cp1250 ("mercoledě", "pĺ").
        "L'ordine è stato spedito mercoledì.\n",
        "Beställningen skickades på onsdagen.\n",
        "La pièce a été expédiée à Lyon.\n",
        # cp1257 leaves "œ" (0x9C) undefined; without it, "ö" alone would pass for Estonian.
        "This is Björk's œuvre.\n",
        # Exponents between one-letter names read as "xły" in cp1250, but they sit in no word.
        "# Factoring\nThe polynomial x³y + x³z factors to x³(y + z).\n",
        "# Trig\nWe have sin³x + cos³x, and log³n grows slowly.\n",
        "NºCliente,NºFactura,1ªFecha\n1,2,3\n",
    ],
)
def test_a_western_ansi_file_still_reads_as_windows_1252_on_a_central_european_windows(
    tmp_path, monkeypatch, code_page, text
):
    monkeypatch.setattr(parsers, "_ansi_code_page", lambda: code_page)
    assert _text(tmp_path, "letter.txt", text.encode("cp1252")) == text


@pytest.mark.parametrize(
    "platform, acp, expected",
    [
        ("win32", 1250, "cp1250"),
        ("win32", 1254, "cp1254"),
        ("win32", 1257, "cp1257"),
        ("win32", 1252, "cp1252"),
        # Cyrillic, Greek and East Asian files are told apart by their bytes, before this fallback.
        ("win32", 1251, "cp1252"),
        ("win32", 932, "cp1252"),
        ("win32", 65001, "cp1252"),
        ("linux", 1250, "cp1252"),
        ("darwin", 1250, "cp1252"),
    ],
)
def test_only_a_latin_windows_ansi_code_page_replaces_windows_1252(
    monkeypatch, platform, acp, expected
):
    windll = types.SimpleNamespace(kernel32 = types.SimpleNamespace(GetACP = lambda: acp))
    monkeypatch.setattr(ctypes, "windll", windll, raising = False)
    monkeypatch.setattr(sys, "platform", platform)
    parsers._ansi_code_page.cache_clear()
    try:
        assert parsers._ansi_code_page() == expected
    finally:
        parsers._ansi_code_page.cache_clear()


def test_a_chinese_japanese_korean_or_russian_file_with_code_in_it_is_read_in_its_own_encoding(
    tmp_path,
):
    for codec, text in (
        (
            "gbk",
            "# Unsloth 微调指南\n\n本文档介绍如何使用 Unsloth 在单张 GPU 上微调 Llama 3 模型。\n\n```bash\npip install unsloth\npip install --upgrade transformers datasets\n```\n\n注意：如果显存不足，请将 `max_seq_length` 调小，或者使用 `load_in_4bit = True`。\n",
        ),
        (
            "shift_jis",
            "このドキュメントでは、Docker を使って PostgreSQL サーバーを起動する方法を説明します。\n```\ndocker run -d --name pg -e POSTGRES_PASSWORD=secret postgres:16\n```\n",
        ),
        (
            "euc_kr",
            "이 문서는 Kubernetes 클러스터에서 nginx ingress controller 를 설정하는 방법을 설명합니다.\n```yaml\napiVersion: networking.k8s.io/v1\nkind: Ingress\n```\n",
        ),
        (
            "cp1251",
            "Установите пакет командой `pip install requests` и выполните скрипт `python main.py --config config.yaml`.\n",
        ),
    ):
        assert _text(tmp_path, f"{codec}.md", text.encode(codec)) == text, codec


def test_a_short_windows_1252_line_is_not_mistaken_for_another_language(tmp_path):
    for line in (
        "Copyright © 2024 Acme Inc. All rights reserved ®",
        "Price: 25 € – shipping included.",
        "Temperature: 25°C ± 2°C",
        "naïve résumé",
        "Jürgen Weiß",
        "São Paulo",
        "café",
        "é",
        "€ 12,50",
        "£50",
        "½ ¼ ¾",
        "“”",
        "1. Ä\n2. Ö\n3. Ü",
        "é" * 8,
        "Ü Ö Ä ß ü ö ä é",
        "° ± µ ½ ¼ ¾ © ®",
        "é è ê ë à â ä ô ö û ü ç",
        "Æ Ø Å æ ø å Æ Ø",
        "élève, für, está, bênção, égalité, âgé, forêt, café",
        "à é è ù â ê î ô û ë ï ü ç œ æ",
        "À É È Ê Ë Ù Û Ü Ô Ö Î Ï Â Ä Ç Œ Æ à é è ê ë ù û ü ô ö î ï â ä ç œ æ",
    ):
        assert _text(tmp_path, "short.txt", line.encode("cp1252")) == line, line
