# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Tells when a research request was not written in English, though its handed-off question may be."""

from __future__ import annotations

import re
import unicodedata

# Enough to show a language; the start and the end, as the request may follow a quote.
_MAX_OWN_WORDS_CHARS = 600
_URL = re.compile(r"https?://\S+", re.IGNORECASE)
_WORD = re.compile(r"[^\W\d_]+")
_SENTENCE_END = re.compile(r"[.!?\n\"]+")
_ONLY_ENGLISH_WORDS = frozenset(
    "could does have how it please should that the their these they this those what where which why "
    "with would you your".split()
)
_ENGLISH_WORDS = frozenset(
    "a about an and are as at be been best better but by can could did do does for from had has have "
    "he how i if in into is it its look me more most my no not of on or our please should so than "
    "that the their then there these they this those to we were what when where which who why "
    "with would you your".split()
)
# Small words of other languages. Names and acronyms use them too, so it takes two.
_FOREIGN_WORDS = frozenset(
    "am auf aus bei beste besten bitte die diese diesen dieser dieses durch ein eine einem einen "
    "einer erstelle gegen gibt hat ich im ist kann kostet lohnt mit nach nicht oder recherchiere "
    "sich sind soll und untersuche vergleich vergleiche wann war warum welche welchen welcher "
    "welches wie wir zu zum zur au aux avec ce ces cette combien comment comparez dans en est et "
    "fais par peut plus pour pourquoi qu quel quelle quelles quels qui sont sur un une como con "
    "compara cual cuales cuando cuanto cuesta dame donde entre es este estudiar hay investiga mejor "
    "mejores para por porque que se sin sobre son tiene una ao com custa dos em mais melhor melhores "
    "na nos o os pesquise quais qual quanto um uma vale al che chi come confronta conviene costa "
    "cosa dal della delle fai gli ha il migliori nel nella per perche piu quali si sono sulla een "
    "het hoe kost naar niet onderzoek op te vergelijk voor waarom wat werkt zijn czy dlaczego ile "
    "jaka jakie jest kosztuje porownaj w z av det er hur hva hvad hvorfor koster kostar och og vad "
    "varfor apa bagaimana bagi bandingkan berapa cara dengan untuk yang icin karsilastir nasil neden "
    "ve".split()
)
# Parts of names: together they count once, for "Rio de la Plata".
_NAME_WORDS = frozenset(
    "da das de del dem den der des di do du el la las le les los van von".split()
)
# "English" as Studio's page languages write it.
_NAMES_ENGLISH = re.compile(
    r"engl(?:ish|isch)|engels|angl(?:ais|ick|ičtin)|angielsk|ingl[eéê]s|ingilizce|inggris|tiếng anh"
    r"|английск|англійськ|אנגלית|ال(?:إ|ا)نجليزية|انگلیسی|अंग्रे(?:ज|ज़)|อังกฤษ|英[語语文]|영어",
    re.IGNORECASE,
)


def names_english(text: str) -> bool:
    return bool(_NAMES_ENGLISH.search(text))


def _words(text: str) -> list[str]:
    return [word.lower() for word in _WORD.findall(text)]


def _english_share(words: list[str], known: set[str]) -> float:
    return sum(word in _ENGLISH_WORDS or word in known for word in words) / max(1, len(words))


def _known_words(question: str) -> set[str]:
    """The topic, when the question is in English."""
    asked = _words(question)
    english_question = (
        not {"the", "and"}.isdisjoint(asked)
        or len(asked) < 8
        or _english_share(asked, set()) >= 0.2
    )
    return set(asked) if english_question else set()


def _plain(word: str) -> str:
    return unicodedata.normalize("NFKD", word).encode("ascii", "ignore").decode()


def _is_foreign(words: list[str], known: set[str]) -> bool:
    # A question may spell "São Paulo" without its accent.
    known = (known | {_plain(word) for word in known}) - {""}
    new = {word for word in words if word not in known and _plain(word) not in known}
    plain = {_plain(word) for word in new}
    # Nothing is left of a word in another script.
    accents = any(not word.isascii() for word in new)
    signs = len(plain & _FOREIGN_WORDS) + bool(plain & _NAME_WORDS) + accents
    return "" in plain or signs > 1


def _is_english(message: str, question: str) -> bool:
    """English shares its small words, and its topic with an English ``question``; names alone do not."""
    known = _known_words(question)
    message = _URL.sub(" ", message)
    # One English sentence is enough: the rest may be a quote.
    sentences = [words for words in map(_words, _SENTENCE_END.split(message)) if words]
    # A short one counts where a request stands, before or after the quote.
    for sentence in sentences[:1] + sentences[-1:]:
        if (
            len(sentence) > 1
            and not _ONLY_ENGLISH_WORDS.isdisjoint(sentence)
            and _english_share(sentence, known) >= 0.5
        ):
            return True
    for sentence in sentences:
        if (
            len(sentence) > 3
            and _english_share(sentence, known) >= 0.4
            and _english_share(sentence, set()) >= 0.25
        ):
            return True
    words = _words(message)
    share = _english_share(words, known)
    # Terse English scores low too, so something must show the other language.
    return share >= 0.4 or not _is_foreign(words, known)


def own_words(message: str, question: str, earlier: list[dict[str, str]]) -> str:
    """What the user wrote, cut to show its language, or "" when it is English or names English."""
    said = message
    for turn in reversed(earlier):
        if len(_words(said)) >= 4 or not said.isascii():
            break
        # "Yes please" does not show a language.
        if turn["role"] == "user":
            said = f"{turn['content']}\n{said}"
    if names_english(said) or _is_english(said, question):
        return ""
    half = _MAX_OWN_WORDS_CHARS // 2
    return said if len(said) <= 2 * half else f"{said[:half]}\n...\n{said[-half:]}"
