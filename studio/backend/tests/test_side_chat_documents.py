# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest

from core.inference import tools as inf_tools
from core.rag import embeddings, store, tool
from core.rag.chunking import Chunk
from routes import inference as inference_route

# The stub embeddings carry no meaning, so the ranking is left to the words.
SCOPE = {
    "thread_id": "side",
    "main_thread_id": "main",
    "context_length": 32_768,
    "mode": "lexical",
}


pytestmark = pytest.mark.usefixtures("stub_embeddings")


def _add(
    conn,
    thread_id,
    doc_id,
    filename,
    *texts,
    status = "completed",
):
    scope = store.thread_scope(thread_id)
    store.create_document(conn, scope = scope, filename = filename, sha256 = doc_id, document_id = doc_id)
    chunks = [
        Chunk(
            text = text,
            token_count = max(1, len(text) // 4),
            page_number = None,
            source_page_index = 0,
            chunk_index = i,
            page_char_start = i * 10_000,
            page_char_end = i * 10_000 + len(text),
        )
        for i, text in enumerate(texts)
    ]
    store.add_chunks(conn, scope, doc_id, chunks, embeddings.encode(list(texts)))
    store.set_document_status(conn, doc_id, status, num_chunks = len(texts))
    conn.commit()


def _long(fact, pages = 40):
    filler = "The house rules are read out at the meeting and hang behind the door. " * 12
    return [filler + (fact if i == pages // 2 else "") for i in range(pages)]


def _found(
    question,
    scope = SCOPE,
    **kwargs,
):
    found = inf_tools.build_rag_autoinject([{"role": "user", "content": question}], scope, **kwargs)
    return found["messages"][1]["content"] if found else ""


VOUCHER = "A voucher is at most 15 pounds."
GYM = "The Premium membership costs 52 a month."


def test_a_side_chat_reads_the_main_chats_file(rag_conn):
    _add(rag_conn, "main", "m", "handbook.txt", VOUCHER)
    assert VOUCHER in _found("How much may a voucher be?")
    assert VOUCHER in _found("How much may a voucher be?", {**SCOPE, "thread_id": None})
    assert _found("How much may a voucher be?", {**SCOPE, "main_thread_id": None}) == ""


def test_its_own_file_and_the_main_chats_both_count(rag_conn):
    _add(rag_conn, "main", "m1", "handbook.txt", VOUCHER)
    _add(rag_conn, "main", "m2", "rota.txt", "Lena opens on Mondays.")
    _add(rag_conn, "side", "s", "gym.txt", GYM)
    found = _found("What is in these files?")
    assert all(fact in found for fact in (VOUCHER, "Lena opens", GYM))
    answer = inf_tools._search_knowledge_base({"query": "voucher Premium"}, SCOPE)
    assert VOUCHER in answer and GYM in answer


def test_its_own_file_goes_whole_when_the_main_chats_does_not_fit(rag_conn):
    own = [f"{GYM} Rule {i} of the gym." for i in range(6)]
    _add(rag_conn, "side", "s", "gym.txt", *own)
    _add(rag_conn, "main", "m", "handbook.txt", *_long(VOUCHER))
    for scope in (SCOPE, {**SCOPE, "context_length": 8_192}):
        found = _found("How much may a voucher be?", scope)
        assert all(text in found for text in own)
        assert VOUCHER in found


@pytest.mark.parametrize("mode", ["lexical", "hybrid", "dense"])
@pytest.mark.parametrize("question", ["Summarize these files", "Summarize these three files"])
def test_a_general_question_reaches_every_long_file_of_the_main_chat(rag_conn, mode, question):
    _add(rag_conn, "side", "s", "gym.txt", GYM)
    _add(rag_conn, "main", "m1", "handbook.txt", *_long(VOUCHER))
    scope = {**SCOPE, "mode": mode}
    found = _found("Summarize these files", scope)
    assert GYM in found and 'source="handbook.txt"' in found
    _add(rag_conn, "main", "m2", "rota.txt", *(f"Rota. {text}" for text in _long("Lena")))
    found = _found(question, scope)
    assert GYM in found
    assert 'source="handbook.txt"' in found and 'source="rota.txt"' in found


def test_a_named_long_file_of_the_main_chat_gives_more_than_its_opening(rag_conn, monkeypatch):
    _add(rag_conn, "side", "s", "gym.txt", GYM)
    _add(rag_conn, "main", "m1", "handbook.txt", *_long(VOUCHER))
    assert _found("What does handbook.txt conclude?").count('source="handbook.txt"') > 1

    _add(rag_conn, "main", "m2", "rota.txt", *(f"Lena {text}" for text in _long("")))
    found = _found("Does handbook.txt mention Lena?")
    assert 'source="handbook.txt"' in found and 'source="rota.txt"' in found

    def broken(*args, **kwargs):
        raise RuntimeError("no embedder")

    monkeypatch.setattr(embeddings, "encode", broken)
    assert 'source="handbook.txt"' in _found("What does handbook.txt conclude?")


def test_the_trim_takes_extra_passages_before_it_drops_a_main_file(rag_conn):
    for name, fact, hits in (("handbook.txt", "voucher voucher", 3), ("rota.txt", "voucher", 1)):
        pages = [f"{fact if i < hits else ''} {text}" for i, text in enumerate(_long(""))]
        _add(rag_conn, "main", name, name, *pages)
    seen = set()
    for words in range(0, 4_000, 100):
        side = f"side{words}"
        own = f"{GYM} {'word ' * words}."
        _add(rag_conn, side, side, "gym.txt", own)
        found = _found("What does a voucher cost?", {**SCOPE, "thread_id": side})
        assert own in found
        counts = tuple(found.count(f'source="{name}"') for name in ("handbook.txt", "rota.txt"))
        assert sum(counts) < 2 or all(counts), (words, counts)
        seen.add(sum(counts))
    assert {0, 1, 2} <= seen


@pytest.mark.parametrize("window", [8_192, 32_768])
def test_files_too_long_to_send_whole_are_searched(rag_conn, window):
    _add(rag_conn, "main", "m", "handbook.txt", *_long(VOUCHER))
    scope = {**SCOPE, "context_length": window}
    assert VOUCHER in _found("How much may a voucher be?", scope)
    _add(rag_conn, "side", "s", "gym.txt", *_long(GYM))
    assert VOUCHER in _found("How much may a voucher be?", scope)
    assert GYM in _found("What does the Premium membership cost?", scope)
    assert _found("How much may a voucher be?", scope, whole_document_only = True) == ""


def test_a_long_file_of_its_own_fills_the_context_beside_the_main_chats(rag_conn):
    own = _long(GYM)
    _add(rag_conn, "side", "s", "gym.txt", *own)
    _add(rag_conn, "main", "m", "handbook.txt", *_long(VOUCHER, pages = 120))

    def room(messages):
        return 20_000 - sum(len(m.get("content") or "") // 4 for m in messages)

    found = _found("How much may a voucher be?", prompt_room = room)
    assert found.count('source="gym.txt"') == len(own)
    assert VOUCHER in found


def test_a_file_still_being_indexed_is_left_out(rag_conn):
    _add(rag_conn, "main", "m", "handbook.txt", status = "running")
    assert _found("How much may a voucher be?") == ""


def test_a_removed_file_is_gone_at_once(rag_conn):
    _add(rag_conn, "main", "m", "handbook.txt", VOUCHER)
    store.delete_document(rag_conn, "m")
    rag_conn.commit()
    assert _found("How much may a voucher be?") == ""


def test_a_knowledge_base_replaces_the_files_of_both(rag_conn):
    _add(rag_conn, "main", "m", "handbook.txt", VOUCHER)
    assert _found("How much may a voucher be?", {**SCOPE, "kb_id": "kb"}) == ""
    assert inference_route._roster_scopes({**SCOPE, "kb_id": "kb"}) == [store.kb_scope("kb")]


def test_the_model_is_told_the_names_of_both(rag_conn):
    _add(rag_conn, "main", "m", "handbook.txt", VOUCHER)
    _add(rag_conn, "side", "s", "gym.txt", GYM)
    assert inference_route._read_roster(SCOPE) == (["gym.txt", "handbook.txt"], 2)


def test_other_chats_send_the_same_as_before(rag_conn):
    seen = []
    original = tool.search_for_autoinject

    def search(**kwargs):
        seen.append(kwargs.get("scope_thread_id"))
        return original(**kwargs)

    _add(rag_conn, "main", "m", "handbook.txt", *_long(VOUCHER))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tool, "search_for_autoinject", search)
        assert VOUCHER in _found(
            "How much may a voucher be?", {"thread_id": "main", "mode": "lexical"}
        )
    assert set(seen) == {"main"}
