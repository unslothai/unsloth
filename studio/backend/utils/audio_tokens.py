# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import os
import stat
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Optional

from utils.scan_listing import is_unlisted, scan_stat

NATIVE_OUTPUT_AUDIO_TYPES = frozenset(
    {
        "higgs_tts2",
        "moss_tts_local",
        "moss_tts_nano",
        "higgs_tts3",
        "minimax_music3",
    }
)

VALID_AUDIO_TYPES = (
    "snac",
    "csm",
    "bicodec",
    "dac",
    *sorted(NATIVE_OUTPUT_AUDIO_TYPES),
    "whisper",
    "audio_vlm",
)

TTS_AUDIO_TYPES = frozenset({"snac", "csm", "bicodec", "dac"})
GGUF_TTS_AUDIO_TYPES = frozenset({"snac", "bicodec", "dac"})
OUTPUT_AUDIO_TYPES = TTS_AUDIO_TYPES | NATIVE_OUTPUT_AUDIO_TYPES


def _count_prefix_exceeds(tokens, prefix: str, threshold: int) -> bool:
    count = 0
    for token in tokens:
        if token.startswith(prefix):
            count += 1
            if count > threshold:
                return True
    return False


# First match wins: codecs precede audio_vlm, since Orpheus has a stray <|audio|>.
AUDIO_TOKEN_PATTERNS = {
    "csm": lambda tokens: "<|AUDIO|>" in tokens and "<|audio_eos|>" in tokens,
    "whisper": lambda tokens: "<|startoftranscript|>" in tokens,
    "bicodec": lambda tokens: any(t.startswith("<|bicodec_") for t in tokens),
    "dac": lambda tokens: (
        "<|audio_start|>" in tokens
        and "<|audio_end|>" in tokens
        and "<|text_start|>" in tokens
        and "<|text_end|>" in tokens
    ),
    "snac": lambda tokens: _count_prefix_exceeds(tokens, "<custom_token_", 10000),
    "audio_vlm": lambda tokens: "<audio_soft_token>" in tokens or "<|audio|>" in tokens,
}

# A codec missing its marker here goes undetected.
AUDIO_TOKEN_MARKERS = (
    "<|AUDIO|>",
    "<|startoftranscript|>",
    "WhisperProcessor",
    "VoxtralProcessor",
    "<|bicodec_",
    "<|audio_start|>",
    "<custom_token_",
    "<audio_soft_token>",
    "<|audio|>",
)

AUDIO_TOKENIZER_CONFIG_PATHS = (
    "tokenizer_config.json",
    "LLM/tokenizer_config.json",
    # transformers 5 may drop added_tokens_decoder; the processor still names audio_token.
    "processor_config.json",
)

_MAX_TOKENIZER_CONFIG_BYTES = 32 * 1024 * 1024


def may_hold_audio_tokens(raw: str) -> bool:
    """A false True only costs a parse; a false False misclassifies."""
    # A JSON-escaped placeholder hides the markers from this raw scan.
    return '"audio_token"' in raw or any(marker in raw for marker in AUDIO_TOKEN_MARKERS)


def declares_audio_token(tok_config: dict) -> bool:
    token = tok_config.get("audio_token")
    return isinstance(token, str) and bool(token)


def _reset_english_only_whisper_prefix(processor):
    """English-only Whisper (eos 50256) must get no language or task token, or transcripts shift."""
    tokenizer = getattr(processor, "tokenizer", None)
    english_only = getattr(tokenizer, "eos_token_id", None) == 50256
    if english_only:
        tokenizer.language = tokenizer.task = None
    if not hasattr(tokenizer, "set_prefix_tokens"):
        return english_only
    # CrisperWhisper's vocab has holes: 4.57 looks up wrong ids, so its loaded prefix is kept.
    loaded = tokenizer("").input_ids[:1]
    if not loaded or loaded == [tokenizer.convert_tokens_to_ids("<|startoftranscript|>")]:
        tokenizer.set_prefix_tokens()
    return english_only


def _whisper_prefix_in_tokenizer_json(tokenizer) -> Optional[dict]:
    """Transformers 4.57 may save the prefix only there, where Transformers 5 does not read it."""
    try:
        from transformers.models.whisper.tokenization_whisper import LANGUAGES, TASK_IDS
        from transformers.utils import cached_file

        path = cached_file(tokenizer.name_or_path, "tokenizer.json", local_files_only = True)
        single = json.loads(Path(path).read_text(encoding = "utf-8"))["post_processor"]["single"]
        names = [part["SpecialToken"]["id"][2:-2] for part in single if "SpecialToken" in part]
    except Exception:
        return None
    language = next((LANGUAGES[name] for name in names if name in LANGUAGES), None)
    task = next((name for name in names if name in TASK_IDS), None)
    if not (language or task):
        return None
    return dict(language = language, task = task, predict_timestamps = "notimestamps" not in names)


def keep_or_default_whisper_prefix(processor):
    """A run keeps the language and task it was saved with; one saved without gets Studio's English / transcribe."""
    tokenizer = getattr(processor, "tokenizer", None)
    if hasattr(tokenizer, "set_prefix_tokens") and tokenizer.eos_token_id != 50256:
        # The tokens, not the attributes: Transformers 4.57 does not set those from tokenizer.json.
        prefix = tokenizer.convert_ids_to_tokens(tokenizer("").input_ids)[1:-1]
        if set(prefix) - {"<|notimestamps|>"}:
            return
        saved = _whisper_prefix_in_tokenizer_json(tokenizer)
        for name, value in (saved or dict(language = "English", task = "transcribe")).items():
            setattr(tokenizer, name, value)
    _reset_english_only_whisper_prefix(processor)


def whisper_language_and_task(processor, generation_config = None):
    """Language and task from the tokenizer, else from generation_config(), a function that loads the config."""
    tokenizer = getattr(processor, "tokenizer", None)
    language = task = None
    if hasattr(tokenizer, "set_prefix_tokens") and tokenizer.eos_token_id != 50256:
        from transformers.models.whisper.tokenization_whisper import (
            LANGUAGES,
            TASK_IDS,
            TO_LANGUAGE_CODE,
        )

        # CrisperWhisper's vocab has holes: 4.57 finds no token at some ids.
        tokens = tokenizer.convert_ids_to_tokens(tokenizer("").input_ids)
        names = [token[2:-2] for token in tokens if token]
        language = next((LANGUAGES[name] for name in names if name in LANGUAGES), None)
        task = next((name for name in names if name in TASK_IDS), None)
        if not (language or task) and (saved := _whisper_prefix_in_tokenizer_json(tokenizer)):
            language, task = saved["language"], saved["task"]
        if not (language or task) and generation_config is not None:
            try:
                saved = generation_config()
            except Exception:  # noqa: BLE001 -- many models have none
                saved = None
            name = str(getattr(saved, "language", None)).strip("<|>").lower()
            language = LANGUAGES.get(name, name if name in TO_LANGUAGE_CODE else None)
            task = getattr(saved, "task", None)
            task = task if task in TASK_IDS else None
    return language or "English", task or "transcribe"


def whisper_language_and_task_of_run(checkpoint):
    """Checkpoints without tokenizer_config.json come from versions that always trained English / transcribe."""
    if not (Path(checkpoint) / "tokenizer_config.json").is_file():
        return "English", "transcribe"
    from transformers import AutoProcessor

    return whisper_language_and_task(AutoProcessor.from_pretrained(checkpoint))


def _whisper_vocab_size(folder: Path) -> Optional[int]:
    try:
        config = json.loads((folder / "config.json").read_text(encoding = "utf-8-sig"))
        return config.get("vocab_size") if config.get("model_type") == "whisper" else None
    except (OSError, ValueError, AttributeError):
        return None


def whisper_tokenizer_folder(checkpoint) -> Optional[Path]:
    """Older full checkpoints have no tokenizer: then their run's folder, or None without one there."""
    folder = Path(checkpoint).expanduser()
    vocab_size = _whisper_vocab_size(folder)
    names = ("tokenizer_config.json", "tokenizer.json", "vocab.json")
    if vocab_size is None or any((folder / name).exists() for name in names):
        return folder
    run = folder.parent
    if (
        folder.name.startswith("checkpoint-")
        and (run / "tokenizer_config.json").is_file()
        and _whisper_vocab_size(run) == vocab_size
    ):
        return run
    return None


def names_whisper_without_tokens(tok_config: dict) -> bool:
    return (
        not tok_config.get("added_tokens_decoder")
        and tok_config.get("processor_class") == "WhisperProcessor"
    )


def whisper_processor_audio_type(model_config: dict) -> Optional[str]:
    """Other models borrow WhisperProcessor; a LoRA folder has no config.json, so no model_type."""
    return "whisper" if model_config.get("model_type", "whisper") == "whisper" else None


def classify_audio_tokens(tok_config: dict) -> Optional[str]:
    added = tok_config.get("added_tokens_decoder") or {}
    token_contents = [value.get("content", "") for value in added.values()]
    # Count audio_token only when the model takes input (image_processor or feature_extractor).
    if isinstance(tok_config.get("audio_token"), str) and (
        tok_config.get("image_processor") or tok_config.get("feature_extractor")
    ):
        token_contents.append(tok_config["audio_token"])
    if not token_contents:
        return None
    for audio_type, check_fn in AUDIO_TOKEN_PATTERNS.items():
        if check_fn(token_contents):
            return audio_type
    return None


# Keep aligned with LlamaCppBackend._detect_audio_type_strict.
SNAC_PROBE_TOKEN_IDS = (128258, 128259)

GGUF_AUDIO_CLASSIFIER_TOKENS = frozenset(
    {
        "<|AUDIO|>",
        "<|audio_eos|>",
        "<|startoftranscript|>",
        "<audio_soft_token>",
        "<|audio|>",
        "<|bicodec_semantic_0|>",
        "<|bicodec_global_0|>",
        "<|c1_0|>",
        "<|c2_0|>",
    }
)


def classify_gguf_vocab_audio_type(tokens: set, snac_probe_is_codes: bool) -> Optional[str]:
    if snac_probe_is_codes:
        return "snac"
    if "<|AUDIO|>" in tokens and "<|audio_eos|>" in tokens:
        return "csm"
    if "<|startoftranscript|>" in tokens:
        return "whisper"
    # Audio-input markers precede codecs, as in the serving detector.
    if "<audio_soft_token>" in tokens or "<|audio|>" in tokens:
        return "audio_vlm"
    if "<|bicodec_semantic_0|>" in tokens and "<|bicodec_global_0|>" in tokens:
        return "bicodec"
    if "<|c1_0|>" in tokens and "<|c2_0|>" in tokens:
        return "dac"
    return None


def is_audio_input_type(audio_type: Optional[str]) -> bool:
    return audio_type in ("whisper", "audio_vlm")


def is_tts_audio_type(audio_type: Optional[str]) -> bool:
    return audio_type in TTS_AUDIO_TYPES


def is_output_audio_type(audio_type: Optional[str]) -> bool:
    return audio_type in OUTPUT_AUDIO_TYPES


def detect_local_tts_audio_type(directory) -> Optional[str]:
    try:
        root = Path(directory)
        if not root.is_dir():
            return None
    except OSError:
        return None
    for tok_path in AUDIO_TOKENIZER_CONFIG_PATHS:
        tok_file = root / tok_path
        try:
            if is_unlisted(tok_file):
                continue
            st = scan_stat(tok_file)
            if not stat.S_ISREG(st.st_mode) or st.st_size > _MAX_TOKENIZER_CONFIG_BYTES:
                continue
        except Exception:
            continue
        audio_type = _tokenizer_config_audio_type(tok_file, st)
        if is_tts_audio_type(audio_type):
            return audio_type
    return None


_TOKENIZER_AUDIO_TYPE_CACHE: "OrderedDict[tuple, Optional[str]]" = OrderedDict()
_TOKENIZER_AUDIO_TYPE_CACHE_MAX = 4096
_TOKENIZER_AUDIO_TYPE_LOCK = threading.Lock()


def _tokenizer_config_audio_type(tok_file: Path, st: os.stat_result) -> Optional[str]:
    key = (
        os.fspath(tok_file),
        st.st_dev,
        st.st_ino,
        st.st_size,
        st.st_mtime_ns,
        st.st_ctime_ns,
    )
    with _TOKENIZER_AUDIO_TYPE_LOCK:
        if key in _TOKENIZER_AUDIO_TYPE_CACHE:
            _TOKENIZER_AUDIO_TYPE_CACHE.move_to_end(key)
            return _TOKENIZER_AUDIO_TYPE_CACHE[key]
    try:
        raw = tok_file.read_text(encoding = "utf-8-sig")
        audio_type = classify_audio_tokens(json.loads(raw)) if may_hold_audio_tokens(raw) else None
    except OSError:
        # Not cached: a failed read can clear with no change to the file's stat.
        return None
    except Exception:
        audio_type = None
    with _TOKENIZER_AUDIO_TYPE_LOCK:
        _TOKENIZER_AUDIO_TYPE_CACHE[key] = audio_type
        while len(_TOKENIZER_AUDIO_TYPE_CACHE) > _TOKENIZER_AUDIO_TYPE_CACHE_MAX:
            _TOKENIZER_AUDIO_TYPE_CACHE.popitem(last = False)
    return audio_type
