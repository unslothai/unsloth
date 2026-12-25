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
# Common words of other languages that are not English words or parts of well-known names.
_FOREIGN_WORDS = frozenset(
    "auf bei bitte dem diese diesen dieser dieses durch ein eine einem einen einer gegen gibt ich ist kann kostet nach nicht "
    "oder recherchiere sich sind soll und untersuche vergleich vergleiche warum wann welche welcher "
    "welches wie wir zum zur "
    "avec cette combien comparez dans fais pourquoi quel quelle quelles quels qui sont une "
    "compara cual cuales cuando cuanto cuesta donde entre investiga mejores para porque que sobre tiene "
    "melhor melhores pesquise quais quanto uma "
    "confronta conviene della delle fai migliori nel nella perche quali sono sulla "
    "beste een het kost naar niet onderzoek vergelijk voor waarom zijn "
    "czy dlaczego ile jaka jakie jest kosztuje porownaj hur hva hvad hvorfor koster kostar och og vad varfor "
    "apa bagaimana bagi bandingkan berapa dengan untuk yang karsilastir icin nasil neden kolik".split()
)
# These are parts of names too, so one is not enough.
_NAME_WORDS = frozenset(
    "av chi come costa da dame das de del den der des di die du el en er es est hat il im la las le les los "
    "por un van von war".split()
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


def _is_foreign(words: list[str], known: set[str]) -> bool | None:
    """None when only an accent hints at it: "naïve" is English too."""
    # A question may spell "São Paulo" without its accent.
    known = (known | {_plain(word) for word in known}) - {""}
    new = {word for word in words if word not in known and _plain(word) not in known}
    accents = {word for word in new if not word.isascii()}
    plain = {_plain(word) for word in new}
    # Nothing is left of a word in another script.
    if "" in plain or plain & _FOREIGN_WORDS:
        return True
    if len(new & _NAME_WORDS) + bool(accents) > 1 or len(accents) > 2:
        return True
    return None if accents else False


def _is_english(message: str, question: str) -> bool | None:
    """English shares its small words, and its topic with an English ``question``; None when unsure."""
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
    if share >= 0.4:
        return True
    foreign = _is_foreign(words, known)
    return None if foreign is None else not foreign


def own_words(message: str, question: str, earlier: list[dict[str, str]]) -> tuple[str, bool]:
    """What the user wrote, cut to show its language, "" for English; and whether to rule English out."""
    said = message
    for turn in reversed(earlier):
        if len(_words(said)) >= 4 or not said.isascii():
            break
        # "Yes please" does not show a language.
        if turn["role"] == "user":
            said = f"{turn['content']}\n{said}"
    english = _is_english(said, question)
    if english:
        return "", False
    asks_for_english = names_english(said)
    if len(said) > _MAX_OWN_WORDS_CHARS:
        # The cut could hide "answer in English".
        if asks_for_english:
            return "", False
        half = _MAX_OWN_WORDS_CHARS // 2
        said = f"{said[:half]}\n...\n{said[-half:]}"
    return said, english is False and not asks_for_english
