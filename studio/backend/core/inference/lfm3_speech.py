# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import re
import unicodedata
from pathlib import Path
from typing import Optional


def has_lfm3_codec(directory, model_type) -> bool:
    """Match mlx-vlm's codec_path order, including an incomplete first directory."""
    if not directory or model_type not in ("lfm3_audio", "lfm3_omni"):
        return False
    try:
        for name in ("audio_tokenizer", "audio_detokenizer"):
            folder = Path(directory) / name
            if (folder / "config.json").is_file():
                return any(f.is_file() and f.stat().st_size for f in folder.glob("*.safetensors"))
    except OSError:
        return False
    return False


_SPEECH_REPLY_SYSTEM_PROMPT = "Respond with interleaved text and audio."
_TTS_LOCALES = {
    "ar": "Arabic",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "American English",
    "en-us": "American English",
    "en-gb": "British English",
    "fi": "Finnish",
    "fr": "French",
    "he": "Hebrew",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "nl": "Dutch",
    "pl": "Polish",
    "pt": "Portuguese",
    "es": "Spanish",
    "sv": "Swedish",
    "tr": "Turkish",
    "zh": "Chinese",
}


def _tts_system_prompt(language: Optional[str], audio_options: Optional[dict]) -> str:
    lang = str(language or "").strip()
    locale = _TTS_LOCALES.get(lang.lower().replace("_", "-")) or next(
        (name for name in _TTS_LOCALES.values() if name.lower() == lang.lower()),
        "American English",
    )
    voice = str((audio_options or {}).get("voice") or "").strip().lower()
    return f"Perform TTS in {locale} using a {'male' if voice == 'male' else 'female'} voice."


# LFM3 skips and repeats sentences in longer text; a wide character takes about as long as three letters.
_SPEECH_PART_LETTERS = 240
_SPEECH_BREAKS = (
    # Not after a title or an initial ("Dr. Lee"), nor before a lowercase word ("etc. and").
    re.compile(
        r"(?:(?<!\b[A-Z])(?<!\b[A-Z][a-z])(?<!\b[A-Z][a-z]{2})\.|[!?\u2026\u061f])"
        r"[\"'\u201d\u2019\u00bb)\]]*\s+(?![a-z])"
        r"|[\u3002\uff01\uff1f][\"'\u201d\u2019\u300d\u300f\uff09]*|\n+"
    ),
    re.compile(r"[,;:\u060c\u2014]\s+|[\u3001\uff0c\uff1b\uff1a]"),
    re.compile(r"\s+"),
)


def _speech_part_end(text: str) -> int:
    room = _SPEECH_PART_LETTERS
    for end, char in enumerate(text):
        room -= 3 if unicodedata.east_asian_width(char) in "WF" else 1
        if room < 0:
            return end
    return len(text)


def split_for_speech(text: str) -> list[str]:
    parts = []
    while (end := _speech_part_end(text)) < len(text):
        breaks = ([m.end() for m in at.finditer(text[: end + 1])] for at in _SPEECH_BREAKS)
        cut = next((found[-1] for found in breaks if found), end)
        parts.append(text[:cut].strip())
        text = text[cut:].lstrip()
    return [part for part in (*parts, text) if part] or [text]
