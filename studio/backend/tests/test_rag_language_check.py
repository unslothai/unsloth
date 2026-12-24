# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Files the English-only default search model cannot tell apart are pointed out."""

import pytest

from core.rag import config, language, store
from core.rag.chunking import Chunk

FOREIGN = {
    "zh": "员工每年享有二十天带薪休假，办公室在法定节假日和十二月二十四日关闭。" * 3,
    "ja": "社員は毎年二十日の有給休暇を取得でき、オフィスは祝日に閉まります。" * 3,
    "ru": "Сотрудники получают двадцать дней оплачиваемого отпуска в год, а офис закрыт в праздники.",
    "ar": "يحصل الموظفون على عشرين يوما من الإجازة المدفوعة كل عام والمكتب مغلق في العطل الرسمية.",
    "hi": "कर्मचारियों को हर साल बीस दिन का सवेतन अवकाश मिलता है और कार्यालय छुट्टियों में बंद रहता है।",
    "de": "Die Mitarbeiter erhalten jährlich zwanzig Tage Urlaub und das Büro ist an Feiertagen nicht geöffnet.",
    "fr": "Les employés ont vingt jours de congés par an et le bureau est fermé pendant les jours fériés.",
    "es": "Los empleados tienen veinte días de vacaciones al año y la oficina está cerrada en los días festivos.",
    "it": "I dipendenti hanno venti giorni di ferie e gli uffici sono chiusi nei giorni festivi della regione.",
    "pl": "Pracownicy mają dwadzieścia dni urlopu w roku, a biuro nie jest otwarte w święta, że tak się umówiono.",
    "vi": "Nhân viên được nghỉ hai mươi ngày mỗi năm và văn phòng không mở cửa trong các ngày lễ của năm.",
    "id": "Karyawan mendapat dua puluh hari cuti dan kantor tidak buka pada hari libur yang ditetapkan untuk itu.",
}
ENGLISH = {
    "prose": "Employees receive twenty days of paid vacation each year and the office is closed on holidays.",
    "code": "def merge(a, b):\n    out = []\n    for x in a:\n        if x not in b:\n            out.append(x)\n"
    * 3,
    "table": "Order,Net,Gross,Fee,Duty,Units\nORD-1,10,20,30,40,50\nORD-2,11,21,31,41,51\n" * 4,
    "names": "Falcon Harbor Indigo Juniper Krypton Lumen Aurora Borealis Cobalt Drift Ember Glacier Falcon",
    "short": "Öffnungszeiten",
    "loanwords": "The café on the plaza serves a la carte dishes and the el Niño special for two people as well.",
}


@pytest.mark.parametrize("name", FOREIGN)
def test_other_languages_are_recognised(name):
    assert language.is_foreign(FOREIGN[name])


def test_one_short_sentence_in_another_script_is_enough():
    assert language.is_foreign("仓库从早上六点开始收货。")
    assert not language.is_foreign("員工")


@pytest.mark.parametrize("name", ENGLISH)
def test_english_code_and_tables_are_not(name):
    assert not language.is_foreign(ENGLISH[name])


@pytest.mark.parametrize(
    ("model", "english"),
    [
        (config.DEFAULT_EMBEDDING_MODEL, True),
        ("BAAI/bge-base-en-v1.5", True),
        ("sentence-transformers/all-MiniLM-L6-v2", True),
        ("unsloth/embeddinggemma-2", False),
        ("Qwen/Qwen3-Embedding-0.6B", False),
        ("intfloat/multilingual-e5-small", False),
        ("connection:abc:text-embedding-3-small", False),
    ],
)
def test_which_models_read_only_english(model, english):
    assert language.model_reads_only_english(model) is english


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
