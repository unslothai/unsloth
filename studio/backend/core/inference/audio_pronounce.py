# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""How this account wants words said: only the model sees the respelling, never the history."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterable, Optional

from core.inference import audio_voices
from core.inference.audio_inputs import AudioInputError, _write_json

MAX_ENTRIES = 200
WORD_MAX = 80
SAY_MAX = 200

# Han, kana, Thai, Lao, Burmese and Khmer put no spaces between words: a word there has no edge.
_UNSPACED = re.compile(
    "[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff"
    "\uf900-\ufaff\U00020000-\U0003ffff]"
)
_HANGUL = re.compile("[\uac00-\ud7a3]")
# Korean writes these onto the end of a name, with no space.
_PARTICLES = re.compile(
    "(?:께서|에게서|에서|에게|에는|한테|으로서|으로써|으로|로서|로써|이랑|하고|부터|까지|보다|처럼|마다|"
    "조차|이라는|라는|이라고|라고|이라|이란|란|이나|이며|이고|이다|입니다|은|는|이|가|을|를|에|의|와|과|"
    "도|로|만|랑|나|야|아){1,2}(?![\uac00-\ud7a3])"
)
# Marks for the model, such as [laugh] or <sigh>, and links.
_LEFT_ALONE = re.compile(
    r"(<[^<>\s][^<>\n]*>|\[[^\[\]\n]*\]|(?:https?://|www\.)[!-~]+)", re.IGNORECASE
)


def _path() -> Path:
    return audio_voices.voices_dir() / "pronunciations.json"


def _exact(word: str) -> bool:
    """IT and WHO are not "it" and "who"."""
    return word.isupper() and sum(map(str.isalpha, word)) > 1


def _clean(entries: Iterable[Any]) -> list[dict[str, str]]:
    """Trimmed and one per word, the last one winning; an entry with a blank side is dropped."""
    kept: dict[str, dict[str, str]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        word, say = (
            " ".join(unicodedata.normalize("NFC", str(entry.get(side) or "")).split())[:limit]
            for side, limit in (("word", WORD_MAX), ("say", SAY_MAX))
        )
        if word and say:
            key = word.replace("’", "'")
            kept[key if _exact(word) else key.casefold()] = {"word": word, "say": say}
    return list(kept.values())


def load() -> list[dict[str, str]]:
    try:
        saved = json.loads(_path().read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return []
    entries = saved.get("entries") if isinstance(saved, dict) else None
    return _clean(entries) if isinstance(entries, list) else []


def save(entries: list[dict[str, Any]]) -> list[dict[str, str]]:
    cleaned = _clean(entries)
    if len(cleaned) > MAX_ENTRIES:
        raise AudioInputError(400, f"You can save up to {MAX_ENTRIES} pronunciations.")
    _write_json(_path(), {"entries": cleaned})
    return cleaned


def _in_word(char: str) -> bool:
    return char == "_" or char.isalnum() or unicodedata.category(char)[0] == "M"


def _joins(inside: str, outside: str) -> bool:
    if not (_in_word(inside) and _in_word(outside)):
        return False
    if bool(_HANGUL.match(inside)) != bool(_HANGUL.match(outside)):
        return False
    return not (_UNSPACED.match(inside) or _UNSPACED.match(outside))


def _in_number(around: str) -> bool:
    """The 5 of 2.5, 1,500 or 10:35, not of "in 2025, 5 came"."""
    return len(around) == 3 and around[1] in ".,:" and around[0].isdigit() and around[2].isdigit()


def _whole(text: str, begin: int, end: int) -> bool:
    if begin and (
        _joins(text[begin], text[begin - 1]) or _in_number(text[max(0, begin - 2) : begin + 1])
    ):
        return False
    if end == len(text):
        return True
    if unicodedata.category(text[end])[0] == "M" or _in_number(text[end - 1 : end + 2]):
        return False
    return not _joins(text[end - 1], text[end]) or _PARTICLES.match(text, end) is not None


def _pattern(word: str) -> str:
    spelled = r"\s+".join(map(re.escape, word.split()))
    spelled = re.sub("['’]", "['’]", spelled)
    return spelled if _exact(word) else f"(?i:{spelled})"


def apply(text: str, entries: list[dict[str, str]]) -> str:
    entries = _clean(entries)
    if not text or not entries:
        return text
    entries.sort(key = lambda entry: (len(entry["word"]), _exact(entry["word"])), reverse = True)
    words = [(re.compile(_pattern(entry["word"])), entry["say"]) for entry in entries]
    first = re.compile("|".join(pattern.pattern for pattern, _ in words))

    def said(piece: str) -> str:
        out, done, at = [], 0, 0
        while found := first.search(piece, at):
            at = found.start() + 1
            for pattern, say in words:
                match = pattern.match(piece, found.start())
                if match is not None and _whole(piece, *match.span()):
                    out += [piece[done : match.start()], say]
                    done = at = match.end()
                    break
        return "".join([*out, piece[done:]])

    spelled = unicodedata.normalize("NFC", text)
    pieces = _LEFT_ALONE.split(spelled)
    pieces[::2] = map(said, pieces[::2])
    changed = "".join(pieces)
    return text if changed == spelled else changed


def spoken(
    text: str,
    overrides: Optional[list[dict[str, str]]] = None,
    enabled: bool = True,
) -> str:
    """The text for the model: saved entries, with this run's own on top."""
    if not enabled:
        return text
    return apply(text, [*load(), *(overrides or ())])
