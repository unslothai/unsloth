# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable

_MAX_OWN_WORDS_CHARS = 600
_URL = re.compile(r"https?://\S+", re.IGNORECASE)
_WORD = re.compile(r"[^\W\d_]+")
# Words of another script; a lone Greek letter is a symbol.
_OTHER_SCRIPT = re.compile(r"[^\W\d_\u0000-\u02ff\u0370-\u03ff\u1e00-\u1eff]+|[\u0370-\u03ff]{3,}")
_LATIN_WORD = re.compile(r"[A-Za-z\u00c0-\u024f\u1e00-\u1eff]+")
_SENTENCE_END = re.compile(r"[.!?:\n\"]+")
# No opening mark inside, so unmatched ones do not make it quadratic.
_QUOTE = re.compile(r'"[^"]*"|“[^“”]*”|„[^„“”]*[“”]|«[^«»]*»')
_OUTPUT_LABEL = re.compile(
    r"\b(?:heading|title|subject(?: line)?|headline|caption|label)s?(?: (?:it|of|called|named))?\s*:?\s*$",
    re.IGNORECASE,
)
_ONLY_ENGLISH_WORDS = frozenset(
    "could does have how it please should that the their these they this those what where which why "
    "with would you your".split()
)
_ENGLISH_WORDS = frozenset(
    "a about after an and any are as at be because been before best better between but by can could "
    "did do does during each for from had has have he how i if in into is it its look me more most "
    "my no not of on only or other our please should so some such than that the their then there "
    "these they this those through to until using versus we were what when where which while who why "
    "with within without would you your".split()
)
# Names and acronyms use these too, so it takes two.
_FOREIGN_WORDS = frozenset(
    "aan aber aby ada adalah akan al albo ale alla alle als anche anda ao aos apa apakah aqui asi "
    "atau att au auf aus autre aux av avec bagaimana bagi bandingkan banyak bara bei beim berapa "
    "beste besten bez bij bir bisa bitte blir bu cada cara ce ces cette chaque che cok combien comme "
    "compara comparez confronta conviene cosa cual cuales cuando cuanto cuesta custa czy daha dai "
    "dal dalam dalla dans dapat dari dass dat degil degli dei della delle dello dengan depuis desde "
    "det deze diese diesem diesen dieser dieses din dit dla dlaczego doch donc donde door dove durch "
    "een efter egy ein eine einem einen einer eines ela ele ella elle eller elles ellos em entre "
    "erstelle essa esse esta este esto estos etre ett fai faire fais foi fran fur gdzie geen gegen "
    "gibi gibt gli haben hangi har hasta heeft het hogy hun hur hva hvad hvordan hvorfor ich ici "
    "icin ihr ik ikke ile ils inga ini inte investiga isso ist itu jag jak jaka jake jaki jakie jako "
    "jaky je jeg jego jeho jen jest jsou juga juz kadar kan kann karena karsilastir kde kdyz ke kein "
    "keine kenapa kiedy kolik konnen konnte kostar koster kostet kosztuje ktera ktere ktery ktora "
    "ktore ktory kunde lebih leur lohnt lub maar mais mas med meer mehr mein meine mejor mejores "
    "melhor melhores mellan mellem mellom meme mengapa mennyi mennyibe mezi miert mieux migliori "
    "milyen moins mozna muito muy naar nach nao nas nasil ne nebo neden nedir nel nella nelle nem "
    "neni nicht nie niet noch nog nous nur och od oder og ogni ohne olan olarak oleh om onde "
    "onderzoek ont ook oraz ou pada pela pelo pentru perche pero pesquise peut peux piu po pode "
    "porownaj porque posso pourquoi pri prima przed przez przy puede pueden puedo puo quais qual "
    "quale quali quand quando quanto quel quelle quelles quels questa questo qui quien quoi "
    "recherchiere saat sans sebagai sehr sera seu sich sie sind ska skal sobre soll som sono "
    "sont srovnej stoji sua sudah sul sulla sunt suo tego tej tem tento tidak tiene tienen til till "
    "todo todos toe toho tous tout toute tres tutti tutto tylko tym uber uit uma und une unos unter "
    "untersuche untuk vad vagy vara varfor ve vergelijk vergleiche veya viene vilka vilken vilket "
    "voce vom voor vos votre vous waarom wann wanneer warum welche welchen welcher welches welke "
    "wenn werden wie wir wird worden wordt wurde ya yang yok za ze zijn zu zum zur zwischen".split()
)
# Also English or parts of names: "Rio de la Plata" counts once, three of them twice.
_SHARED_WORDS = frozenset(
    "am chi com come comment como con costa da dame dan das de del dem den der des di die dos du el "
    "en es est et ha hat hay hoe il im la las le les lo los met mit na non nos op os par para pa per "
    "plus por pour pro que se si sin son su sur te um un vale van von w war wat".split()
)
_NAMES_ENGLISH = re.compile(
    r"engl(?:ish|isch)|engels|angl(?:ais|ick|ičtin)|angielsk|ingl[eéê]s|ingilizce|inggris|tiếng anh"
    r"|английск|англійськ|אנגלית|ال(?:إ|ا)نجليزية|انگلیسی|अंग्रे(?:ज|ज़)|อังกฤษ|英[語语文]|영어",
    re.IGNORECASE,
)


def names_english(text: str) -> bool:
    return bool(_NAMES_ENGLISH.search(text))


def _words(text: str) -> list[str]:
    return [word.lower() for word in _WORD.findall(unicodedata.normalize("NFKC", text))]


def _english_share(words: list[str], known: set[str]) -> float:
    return sum(word in _ENGLISH_WORDS or word in known for word in words) / max(1, len(words))


def _known_words(question: str) -> set[str]:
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
    known = (known | {_plain(word) for word in known}) - {""}
    new = {word for word in words if word not in known and _plain(word) not in known}
    plain = {_plain(word) for word in new}
    shared = len(plain & _SHARED_WORDS)
    accents = sum(not word.isascii() for word in new)
    signs = len(plain & _FOREIGN_WORDS)
    return signs + (shared > 0) + (shared > 2) + (accents > 0) + (accents > 2) > 1


def _unquoted(message: str) -> str:
    # NFKC makes "CO₂" plain "CO2".
    message = unicodedata.normalize("NFKC", _URL.sub(" ", message))
    asked = _QUOTE.sub("\n", message)
    return asked if _WORD.search(asked) else message


def _is_english(message: str, question: str) -> bool:
    known = _known_words(question)
    message = _unquoted(message)
    # One English sentence is enough: the rest may be a quote.
    sentences = [_WORD.findall(sentence) for sentence in _SENTENCE_END.split(message)]
    for sentence in ([word.lower() for word in sentence] for sentence in sentences):
        share = _english_share(sentence, known)
        english = len(sentence) > 1 and not _ONLY_ENGLISH_WORDS.isdisjoint(sentence)
        if english and (share >= 0.5 or not _is_foreign(sentence, known)):
            return True
        if len(sentence) > 3 and share >= 0.4 and _english_share(sentence, set()) >= 0.25:
            return True
    words = _words(message)
    other_script = _OTHER_SCRIPT.findall(" ".join(set(words) - known))
    latin = _LATIN_WORD.findall(message)
    opens_in_latin = bool(latin) and message.lstrip().startswith(latin[0])
    lower_latin = sum(word[0].islower() for word in latin[opens_in_latin:]) + opens_in_latin
    # "Investigate 東京 office rents" is English, "Сравни iPhone и Samsung Galaxy" is not.
    if len(other_script) >= max(1, lower_latin):
        return False
    share = _english_share(words, known)
    # Terse English scores low too, so something must show the other language.
    if share >= 0.4:
        return True
    # A capital inside a sentence marks a name: "El Niño", "Málaga Cádiz Córdoba".
    unnamed = [
        word.lower()
        for sentence in sentences
        for i, word in enumerate(sentence)
        if i == 0 or not word[0].isupper()
    ]
    return not _is_foreign(unnamed, known)


def _is_own_english_request(message: str, question: str) -> bool:
    words, known = _words(message), _known_words(question)
    topic = known.difference(_ENGLISH_WORDS).intersection(_WORD.findall(message))
    return not _ONLY_ENGLISH_WORDS.isdisjoint(words) or (
        bool(topic) and len(words) > 1 and _english_share(words, known) > 0.5
    )


def request_turns(
    message: str,
    earlier: list[dict[str, str]],
    asks_back: Callable[[str], bool] | None = None,
) -> list[str]:
    said = [message]
    for turn in reversed(earlier):
        if not said[0].isascii() or len(_words("\n".join(said))) >= 4:
            break
        if turn["role"] == "user":
            said.insert(0, turn["content"])
        elif asks_back and not asks_back(turn["content"]):
            break
    return said


def own_request(message: str) -> str:
    def label_or_placeholder(quote: re.Match[str]) -> str:
        if len(quote.group().split()) <= 3 or _OUTPUT_LABEL.search(
            message, max(0, quote.start() - 48), quote.start()
        ):
            return quote.group()
        return '"..."'

    said = _QUOTE.sub(label_or_placeholder, message)
    lines = [line for line in said.splitlines() if line.strip()]
    return said if len(lines) <= 2 and len(said) <= _MAX_OWN_WORDS_CHARS else ""


def is_all_english(message: str, question: str) -> bool:
    words = _words(message)
    if len(words) < 4 and not re.search(
        r"\b(?:words?|sentences?|paragraphs?|bullets?|lines?|headings?|email|table|list|briefly)\b",
        message,
        re.IGNORECASE,
    ):
        return False
    sentences = _SENTENCE_END.split(_URL.sub(" ", message))
    return all(_is_english(part, question) for part in sentences if _WORD.search(part))


def own_words(message: str, question: str, earlier: list[dict[str, str]]) -> str:
    """What the user wrote, cut to show its language, or "" when it is English or names English."""
    if _is_own_english_request(message, question) and _is_english(message, question):
        return ""
    said = "\n".join(request_turns(message, earlier))
    if names_english(said) or _is_english(said, question):
        return ""
    half = _MAX_OWN_WORDS_CHARS // 2
    if len(said) > 2 * half:
        said = _unquoted(said).strip()
    return said if len(said) <= 2 * half else f"{said[:half]}\n...\n{said[-half:]}"
