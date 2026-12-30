# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Mapping, Optional, Sequence

SPEAKER_OPTIONS = ("voice", "voice_id", "speaker")

VOICES_BESIDE = {"pocket_tts": "embeddings/*.safetensors", "zonos3": "voices/**/*.embedding.npy"}
SPEAKER_FILE_OPTION = "speaker_embedding_file"
SPEAKER_FILE_SUFFIX = ".embedding.npy"

_FILE_RE = re.compile(r"(?:^|/)embeddings/([A-Za-z0-9][A-Za-z0-9_-]*)\.safetensors$")
_SPEAKER_FILE_RE = re.compile(
    r"voices/(?:[^/.:\\][^/:\\]*/)?(\w[\w-]*)" + re.escape(SPEAKER_FILE_SUFFIX)
)
_PERSON_RE = re.compile(r"([^_]+)_([a-z]{2})(?:-([^_]+))?_([FM])_\d+")
_ACCENTS = ("American", "British", "Irish")
_STYLES = {"asrm": "ASMR", "announcervoice": "announcer"}
_EMBEDDED_RE = re.compile(r"(?:^|/)voices/([^/]+)\.(?:bin|mtv)$")

_KOKORO_RE = re.compile(r"^([a-z])([fm])_([a-z0-9_]+)$")
_KOKORO_LANGUAGES = {
    "a": "American English",
    "b": "British English",
    "e": "Spanish",
    "f": "French",
    "h": "Hindi",
    "i": "Italian",
    "j": "Japanese",
    "p": "Brazilian Portuguese",
    "z": "Mandarin Chinese",
}
_CODES = dict(
    pair.split(maxsplit = 1)
    for pair in """
    ar Arabic, da Danish, de German, el Greek, en English, es Spanish, fi Finnish, fr French,
    he Hebrew, hi Hindi, it Italian, ja Japanese, ko Korean, nl Dutch, pl Polish, pt Portuguese,
    ru Russian, sv Swedish, sw Swahili, te Telugu, tr Turkish, uk British English,
    us American English, zh Mandarin Chinese""".split(",")
)
_LANGUAGE_WORDS = {name.lower(): name for name in _CODES.values() if " " not in name} | {
    "chinese": "Mandarin Chinese",
    "indonesian": "Indonesian",
    "british": "British English",
    "american": "American English",
}
_FAMILY_LANGUAGES = {"plapre": "Danish"}
_QWEN_LANGUAGES = {
    "vivian": "Mandarin Chinese",
    "serena": "Mandarin Chinese",
    "uncle_fu": "Mandarin Chinese",
    "dylan": "Mandarin Chinese",
    "eric": "Mandarin Chinese",
    "ryan": "English",
    "aiden": "English",
    "ono_anna": "Japanese",
    "sohee": "Korean",
}
_WOMEN = frozenset(
    """aino alba aliya amy ana ananya anastasia anna aria astrid athina azelma beatriz bella camila
    camille carmen caro_davy charlotte chiara chloe cosette darlene diana edith eleanor eleni elif
    claire dolores elsa emily emma eponine estelle eve fantine fenna freja giulia grace greta haruka
    helmi ida iris jane juliette katerina kenzie kiki lena liv lola lucia luna maeve manon martha
    mary maya natasha neema nina ono_anna priya rosie sakura sanne saoirse seoyeon serena simone
    sofia sohee sophia sophie vera victoria vivian willow yuki zawadi zeynep""".split()
)
_MEN = frozenset(
    """aiden alfred antoine arjun ask baraka bill_boerst bob bram bruno charles daan danny dante dave
    diego dmitri dylan earl eero elliot eric etienne felix frank george giorgos giovanni haruto
    herbert hugo ivan jack jason jasper javert javier jean jihoon john jon jonas joris juergen juho
    julian julien juma kaj kostas laurence leo louis luca mads magnus marco marcus marius mateo
    mathis matthew max michael miles minjun nikos omar oskar otis owen paul peter_yearsley rafael
    rasmus reginald ryan spyros steven stuart_bell thiago toby tor uncle_fu victor vikram ville
    vincent walter""".split()
)


@dataclass(frozen = True)
class Voice:
    id: str
    name: str
    gender: Optional[str] = None
    language: Optional[str] = None


@dataclass(frozen = True)
class Listed:
    ids: tuple[str, ...]
    default: Optional[str] = None


def beside(files: Iterable[str]) -> list[str]:
    return sorted(m[1] for path in files if (m := _FILE_RE.search(path)))


def speaker_files(files: Iterable[str], primary: str = "") -> dict[str, str]:
    folder = primary.rpartition("/")[0]
    prefix = f"{folder}/" if folder else ""
    beside_it = sorted(path[len(prefix) :] for path in files if path.startswith(prefix))
    return {m[1]: path for path in beside_it if (m := _SPEAKER_FILE_RE.fullmatch(path))}


def spoken_code(voice: str) -> Optional[str]:
    return m[2] if (m := _PERSON_RE.fullmatch(voice)) else None


def voices_for(
    family: str,
    *,
    names: Sequence[str] = (),
    config: Optional[Mapping[str, Any]] = None,
    embedded_files: Sequence[str] = (),
    listed: Sequence[Listed] = (),
) -> tuple[list[Voice], Optional[str]]:
    if family == "lfm2_audio" and any(
        re.search(r"(^|[-_/])jp([-_/.]|$)", n.lower()) for n in names
    ):
        return [], None
    found = _from_file(family, config or {}, embedded_files)
    chosen = found or next((entry for entry in listed if entry.ids), Listed(()))
    ids = list(dict.fromkeys(chosen.ids))
    if family == "kokoro_tts" and embedded_files and not _reads_japanese(embedded_files):
        ids = [i for i in ids if not i.startswith(("jf_", "jm_"))]
    languages = (config or {}).get("voice_languages")
    languages = languages if isinstance(languages, dict) else {}
    aliases = (config or {}).get("voice_aliases")
    aliases = aliases if isinstance(aliases, dict) else {}
    voices = [
        _describe(family, i, str(languages.get(i) or ""), str(aliases.get(i) or "")) for i in ids
    ]
    defaults = [chosen.default, *(entry.default for entry in listed)]
    return voices, next((d for d in defaults if d in ids), _first(family, ids))


def _first(family: str, ids: Sequence[str]) -> Optional[str]:
    if family == "kokoro_tts" and ids:
        languages = [voice[:1] for voice in ids]
        most = max(dict.fromkeys(languages), key = languages.count)
        return ids[languages.index(most)]
    return next((i for i in ids if "_en-American_" in i), ids[0]) if ids else None


def _from_file(
    family: str, config: Mapping[str, Any], embedded_files: Sequence[str]
) -> Optional[Listed]:
    languages, aliases = config.get("voice_languages"), config.get("voice_aliases")
    if family == "kitten_tts" and isinstance(languages, dict) and languages:
        ids = tuple(i for i, language in languages.items() if language != "ja")
        starts = config.get("default_voices")
        return Listed(ids, starts.get("en") if isinstance(starts, dict) else None)
    if family == "kitten_tts" and isinstance(aliases, dict) and aliases:
        return Listed(tuple(aliases))
    talker = config.get("talker_config") if family == "qwen3_tts" else None
    speakers = talker.get("spk_id") if isinstance(talker, dict) else None
    if isinstance(speakers, dict) and speakers:
        return Listed(tuple(speakers))
    ids = tuple(m[1] for f in embedded_files if (m := _EMBEDDED_RE.search(f)))
    return Listed(ids) if ids else None


def _reads_japanese(embedded_files: Sequence[str]) -> bool:
    return any(f.startswith("unidic/") or "/unidic/" in f for f in embedded_files)


def _title(text: str) -> str:
    return " ".join(word[0].upper() + word[1:] for word in re.split(r"[_\s-]+", text) if word)


def _describe(
    family: str,
    voice: str,
    code: Optional[str] = None,
    alias: str = "",
) -> Voice:
    if family in ("kokoro_tts", "chotu_tts") and (m := _KOKORO_RE.match(voice)):
        gender = "female" if m[2] == "f" else "male"
        return Voice(voice, _title(m[3]), gender, _KOKORO_LANGUAGES.get(m[1]))
    if m := _PERSON_RE.fullmatch(voice):
        name, style, language = _title(m[1]), m[3], _CODES.get(m[2])
        if style in _ACCENTS:
            style, language = None, f"{style} {language}" if language else None
        name = f"{name} · {_STYLES.get(style, style)}" if style else name
        return Voice(voice, name, "female" if m[4] == "F" else "male", language)
    if code:
        name = voice.rpartition(".")[2]
        return Voice(voice, _title(name), _gender(name), _CODES.get(code))
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", voice)
    words = [w for w in re.split(r"[_\s-]+", spaced) if w]
    first = words[0].lower() if words else ""
    language = _LANGUAGE_WORDS.get(first) or (_CODES.get(first) if len(words) > 1 else None)
    if family == "qwen3_tts":
        language = _QWEN_LANGUAGES.get(voice.lower())
    gender = next((w.lower() for w in words if w.lower() in ("female", "male")), None)
    if gender is None and (m := re.fullmatch(r"([FM])\d+", voice)):
        gender = "female" if m[1] == "F" else "male"
    if gender is None and (m := re.search(r"-([fm])$", alias)):
        gender = "female" if m[1] == "f" else "male"
    named = voice
    if len(words) > 1 and first in _CODES:
        kept = [language or first, *words[1:]]
        named = words[1] if len(words) == 2 and gender is None else "_".join(kept)
    title = _title(re.sub(r"(?<=[a-z])(?=[A-Z])", " ", named))
    return Voice(
        voice, title or voice, gender or _gender(named), language or _FAMILY_LANGUAGES.get(family)
    )


def _gender(name: str) -> Optional[str]:
    name = name.lower()
    return "female" if name in _WOMEN else "male" if name in _MEN else None


def voice_option(voices: Sequence[Voice], default: Optional[str]) -> dict[str, Any]:
    ids = [voice.id for voice in voices]
    return {
        "name": "voice",
        "type": "enum",
        "description": "Built-in speaker.",
        "required": False,
        "default": default if default in ids else None,
        "min": None,
        "max": None,
        "values": ids,
        "voices": [asdict(voice) for voice in voices],
    }
