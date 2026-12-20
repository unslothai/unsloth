# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LFM3 speech prompts and local codec detection. Does not import either inference runtime."""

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


# Audio sampling stays with each checkpoint's generation_config: LFM3-Audio and -Omni differ.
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
    """The model card's TTS prompt; an unknown language falls back to American English."""
    lang = str(language or "").strip()
    locale = _TTS_LOCALES.get(lang.lower().replace("_", "-")) or next(
        (name for name in _TTS_LOCALES.values() if name.lower() == lang.lower()),
        "American English",
    )
    voice = str((audio_options or {}).get("voice") or "").strip().lower()
    return f"Perform TTS in {locale} using a {'male' if voice == 'male' else 'female'} voice."
