# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Files the English-only default search model cannot tell apart are pointed out."""

from core.rag import config, language, store
from core.rag.chunking import Chunk

FOREIGN = {
    "zh": "员工每年享有二十天带薪休假，办公室在法定节假日和十二月二十四日关闭。",
    "ru": "Сотрудники получают двадцать дней оплачиваемого отпуска в год, а офис закрыт в праздники.",
    "de": "Die Mitarbeiter erhalten jährlich zwanzig Tage Urlaub und das Büro ist an Feiertagen nicht geöffnet.",
    "vi": "Nhân viên được nghỉ hai mươi ngày mỗi năm và văn phòng không mở cửa trong các ngày lễ của năm.",
}
ENGLISH = {
    "prose": "Employees receive twenty days of paid vacation each year and the office is closed on holidays.",
    "table": "Order,Net,Gross,Fee,Duty,Units\nORD-1,10,20,30,40,50\nORD-2,11,21,31,41,51\n" * 4,
    "short": "Öffnungszeiten",
}


def test_only_text_in_another_language_is_foreign():
    assert all(map(language.is_foreign, FOREIGN.values()))
    assert not any(map(language.is_foreign, ENGLISH.values()))


def _add(conn, name, text):
    store.create_document(conn, scope = "kb_K", filename = name, sha256 = name, document_id = name)
    store.add_chunks(conn, "kb_K", name, [Chunk(text, 9, None, 0, 0, 0, len(text))], [[1.0, 0.0]])
    store.set_document_status(conn, name, "completed", num_chunks = 1)


def test_notice_needs_a_fair_share_and_an_english_only_model(rag_conn, monkeypatch):
    model = config.DEFAULT_EMBEDDING_MODEL
    monkeypatch.setattr(config, "effective_embedding_model", lambda fresh = False: model)
    assert not language.needs_multilingual_model(rag_conn, ["kb_K"])
    for i in range(9):
        _add(rag_conn, f"en{i}", ENGLISH["prose"])
    _add(rag_conn, "de", FOREIGN["de"])
    assert not language.needs_multilingual_model(rag_conn, ["kb_K"])
    _add(rag_conn, "zh", FOREIGN["zh"])
    _add(rag_conn, "ru", FOREIGN["ru"])
    assert language.needs_multilingual_model(rag_conn, ["kb_K"])
    model = language.MULTILINGUAL_MODEL
    assert not language.needs_multilingual_model(rag_conn, ["kb_K"])
