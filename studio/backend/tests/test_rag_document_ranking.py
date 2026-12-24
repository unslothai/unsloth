# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""How uploaded documents are ranked, cut off and searched for a follow-up question."""

import json
import math

import pytest

from core.inference import tools
from core.rag import retrieval, store, tool
from core.rag.chunking import Chunk

AXES = ("falcon", "harbor", "battery", "guarantee", "price")


def _unit(vector):
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


def _embed(text):
    return _unit([float(text.lower().count(word)) for word in AXES] + [0.4])


@pytest.fixture
def add(rag_conn, monkeypatch):
    from core.rag import embeddings

    monkeypatch.setattr(
        embeddings,
        "encode",
        lambda texts, *, model_name = None, normalize = True: [_embed(t) for t in texts],
    )
    monkeypatch.setattr(embeddings, "dim", lambda model_name = None: len(AXES) + 1)

    def _add(
        scope,
        name,
        text,
        vector = None,
    ):
        store.create_document(rag_conn, scope = scope, filename = name, sha256 = name, document_id = name)
        chunk = Chunk(text, len(text.split()), None, 0, 0, 0, len(text))
        store.add_chunks(rag_conn, scope, name, [chunk], [vector or _embed(text)])
        store.set_document_status(rag_conn, name, "completed", num_chunks = 1)

    return _add


def _names(found):
    return [source["filename"] for source in found[1]]


def test_passages_just_under_the_cutoff_stay_beside_one_above_it(add):
    query = "price"
    for name, score in (("basic", 0.79), ("team", 0.69), ("enterprise", 0.63)):
        vector = [math.sqrt(1 - score * score), 0, 0, 0, 0, 0]
        vector = [v + score * q for v, q in zip(vector, _axis("price"))]
        add("kb_K", name, f"{name} plan", vector)
    found = tool.search_for_autoinject(query = query, scope_kb_id = "K", top_k = 4)
    assert set(_names(found)) == {"basic", "team", "enterprise"}


def _axis(word):
    return [1.0 if axis == word else 0.0 for axis in AXES] + [0.0]


def test_words_that_only_phrase_the_question_do_not_rank(add, rag_conn):
    add("kb_K", "junk", "how do you do and how does it do what you do")
    add("kb_K", "right", "price")
    hits = retrieval.retrieve_documents(
        rag_conn, "kb_K", "how do you do it, what is the price?", mode = "lexical"
    )
    assert [h.chunk_id for h in hits] == ["right:0"]


def test_a_question_of_only_common_words_still_searches():
    assert store.content_match_query("what is it?") == '"what" OR "is" OR "it"'


def test_clear_best_match_by_meaning_beats_one_that_is_in_both_lists():
    dense = [retrieval.Hit(c, 0.0, dense_score = s) for c, s in (("a", 0.9), ("b", 0.5), ("c", 0.45))]
    lexical = [retrieval.Hit(c, 0.0, lexical_score = s) for c, s in (("b", 2.0), ("d", 1.9))]
    fused = retrieval._weighted(lexical, dense, 0.7, 10)
    assert [h.chunk_id for h in fused][0] == "a"
    assert {h.chunk_id: h.dense_score for h in fused}["d"] is None


def test_one_empty_leg_leaves_the_other_leg_in_order():
    lexical = [retrieval.Hit(c, 0.0, lexical_score = s) for c, s in (("a", 3.0), ("b", 1.0))]
    assert [(h.chunk_id, h.score) for h in retrieval._weighted(lexical, [], 0.7, 10)] == [
        ("a", 1.0),
        ("b", 0.0),
    ]


def _speakers(add, scope):
    for name in ("falcon", "harbor"):
        for part in ("battery", "guarantee"):
            add(scope, f"{name}-{part}", f"{name} {part}")


FIRST = {"role": "user", "content": "falcon battery"}
ANSWER = {"role": "assistant", "content": "Ten hours."}


@pytest.mark.parametrize("scope", [{"kb_id": "K"}, {"project_id": "K"}])
@pytest.mark.parametrize("mode", ["hybrid", "dense", "lexical"])
def test_follow_up_finds_the_thing_the_earlier_question_named(add, scope, mode):
    _speakers(add, "kb_K" if "kb_id" in scope else "project_K")
    chat = [FIRST, ANSWER, {"role": "user", "content": "and its guarantee?"}]
    built = tools.build_rag_autoinject(
        chat, {**scope, "autoinject": True, "mode": mode, "default_top_k": 1}
    )
    assert built is not None
    assert "falcon guarantee" in json.dumps(built["messages"])


def test_a_new_topic_is_not_pulled_back_to_the_old_one(add):
    _speakers(add, "kb_K")
    add("kb_K", "prices", "price")
    chat = [FIRST, ANSWER, {"role": "user", "content": "price"}]
    built = tools.build_rag_autoinject(chat, {"kb_id": "K", "autoinject": True, "default_top_k": 1})
    assert '"prices' in json.dumps(built["messages"]).replace('\\"', '"')


def test_thanks_after_a_question_adds_nothing(add):
    _speakers(add, "project_P")
    chat = [FIRST, ANSWER, {"role": "user", "content": "thanks, that is all"}]
    assert tools.build_rag_autoinject(chat, {"project_id": "P", "autoinject": True}) is None


def test_earlier_questions_skip_filler_and_repeats():
    turns = ["falcon battery", "ok", "falcon battery", "x" * 900, "and its guarantee?"]
    chat = [{"role": "user", "content": t} for t in turns]
    assert tools._earlier_questions(chat) == ["x" * 300, "falcon battery"]
    assert tools._earlier_questions(chat[:1]) == []
