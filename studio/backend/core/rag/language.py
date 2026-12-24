# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Spots documents an English-only embedder cannot search well: it scores every passage of theirs alike."""

from __future__ import annotations

import re
import sqlite3

from . import config, store

MULTILINGUAL_MODEL = "unsloth/embeddinggemma-2"

_ENGLISH_ONLY = re.compile(r"(?:^|[-_/])en(?:[-_.]|$)|all-(?:minilm|mpnet)", re.IGNORECASE)
_WORD = re.compile(r"[^\W\d_]+")
_MIN_LETTERS = 40
# Another script gives itself away sooner, and a Chinese sentence has few characters.
_MIN_OTHER_SCRIPT = 10
_SAMPLED_PASSAGES = 40
_FOREIGN_SHARE = 0.2

_ENGLISH = frozenset(
    "the and of to in is that for it with as are on be this by or from you not".split()
)
# The commonest words of Latin-script languages, minus those that are also English ones.
_LATIN = (
    {
        word
        for words in (
            "der die das und ist nicht ein eine zu den mit von für auf dem des im werden sich",  # German
            "le la les des une est et dans que pour pas qui sur avec sont ce au par",  # French
            "el los las una es en que por con para del se como más su al está",  # Spanish
            "o os as um uma é em não que para com do da dos na no se mais",  # Portuguese
            "il lo gli una è di che non per con del della sono si nel alla",  # Italian
            "de het een en van is dat niet op te zijn voor met die aan er",  # Dutch
            "i w nie na się z do jest że to jak o za po przez",  # Polish
            "och att det som en på är av för med den till inte har ett",  # Swedish
            "ve bir bu için ile de da çok olarak olan daha gibi ya ne",  # Turkish
            "và của là có không được cho trong một các với người này để",  # Vietnamese
            "dan yang di untuk dengan ini itu tidak dari dalam adalah pada akan ke",  # Indonesian
            "a je se na že v s to si za do pro jsou jako ale by",  # Czech
        )
        for word in words.split()
    }
    - _ENGLISH
    - {"a", "i", "do", "no", "as", "to", "by", "is", "in", "on", "dan", "die", "per", "au"}
)


def is_foreign(text: str) -> bool:
    """True only on evidence of another language, so code, tables and short notes count as English."""
    words = _WORD.findall(text.lower())
    letters = sum(map(len, words))
    latin = sum(len(w) for w in words if w[0] < "\u0250" or "\u1e00" <= w[0] <= "\u1eff")
    if latin < 0.7 * letters:
        return letters >= _MIN_OTHER_SCRIPT
    if letters < _MIN_LETTERS:
        return False
    english = sum(w in _ENGLISH for w in words)
    foreign = sum(w in _LATIN for w in words)
    return foreign > 2 * english and foreign >= 0.12 * len(words)


def model_reads_only_english(model: str) -> bool:
    return bool(_ENGLISH_ONLY.search(model))


def needs_multilingual_model(conn: sqlite3.Connection, scopes: list[str]) -> bool:
    """Whether the embedder in use is English-only while a fair share of ``scopes`` is not in English."""
    if not scopes or not model_reads_only_english(config.effective_embedding_model()):
        return False
    texts = store.opening_passages(conn, scopes, _SAMPLED_PASSAGES)
    return bool(texts) and sum(map(is_foreign, texts)) >= _FOREIGN_SHARE * len(texts)
