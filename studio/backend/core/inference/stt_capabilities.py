# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import re
from typing import Optional
from urllib.parse import unquote

from core.inference.stt_details import speaker_options, timestamp_mode
from loggers import get_logger

logger = get_logger(__name__)

_SPEAKER_FAMILIES = frozenset({"moss_transcribe_diarize", "vibevoice_asr"})
_ALIGNER_SIZE_BYTES = 1_129_966_496

_ENGINE_ALIASES = {
    "": "transformers",
    "transformers": "transformers",
    "whisper": "transformers",
    "gguf": "gguf",
    "ggml": "gguf",
    "whisper_cpp": "gguf",
    "whisper.cpp": "gguf",
    "mtmd": "mtmd",
    "llama_cpp": "mtmd",
    "llama.cpp": "mtmd",
    "audiocpp": "audiocpp",
    "audio_cpp": "audiocpp",
    "audio.cpp": "audiocpp",
    "npu": "npu",
}


def label_speakers(ids) -> list[dict]:
    unique = list(dict.fromkeys(str(i) for i in ids or () if str(i).strip()))
    return [{"id": sid, "label": f"Speaker {n}"} for n, sid in enumerate(unique, start = 1)]


def _is_mtmd(model: str) -> bool:
    from core.inference.stt_mtmd_sidecar import MTMD_STT_MODELS
    low = model.lower()
    return model in MTMD_STT_MODELS or any(m.repo.lower() == low for m in MTMD_STT_MODELS.values())


def _engine_for(model: str, engine: Optional[str]) -> Optional[str]:
    # The llama.cpp Qwen3-ASR repos are not audio.cpp models, whatever engine was named.
    if model and _is_mtmd(model):
        return "mtmd"
    from core.inference.stt_npu_sidecar import is_npu_stt_model

    if is_npu_stt_model(model):
        return "npu"
    if engine is not None and str(engine).strip():
        return _ENGINE_ALIASES.get(str(engine).strip().lower())
    if not model:
        return "transformers"
    from core.inference.audio_cpp_models import looks_like_audio_cpp, resolve_for_stt

    if looks_like_audio_cpp(model):
        return "audiocpp"
    try:
        found = resolve_for_stt(model)
    except Exception:  # noqa: BLE001 - unreadable from the cache: the default engine
        found = None
    return "audiocpp" if found is not None and found.transcribes else "transformers"


def _audio_cpp_family(model: str) -> Optional[str]:
    from core.inference.audio_cpp_models import (
        family_from_names,
        family_policy,
        parse_identifier,
        resolve_for_stt,
        runtime_spec,
        split_variant_ref,
    )

    ref = parse_identifier(split_variant_ref(model)[0])
    if ref is None:
        return None
    try:
        found = resolve_for_stt(model)
    except Exception:  # noqa: BLE001 - the name still says something
        found = None
    if found is None:
        family = family_from_names((ref.id, ref.folder or ""))
        found = family_policy(family, runtime_spec(family)) if family else None
    transcribes = found is not None and "transcribe" in found.workflows
    return found.family if transcribes and not found.unsupported else None


def max_seconds_for(engine: Optional[str]) -> int:
    """None is a connection, which gets one upload."""
    if engine is not None:
        from core.inference import audio_inputs
        return audio_inputs.transcribe_max_seconds()
    from core.inference import stt_sidecar

    return int(stt_sidecar._MAX_AUDIO_SECONDS)


def accent_prompt(accent: Optional[str]) -> Optional[str]:
    accent = " ".join(str(accent or "").split())
    return f"Speaker accent: {accent}." if accent else None


# Special tokens would close the system turn the words are placed in.
_VOCABULARY_STRIP = re.compile(r"<\|.*?\|>|<\||\|>|[\x00-\x1f]")


def vocabulary_words_prompt(words: Optional[str]) -> Optional[str]:
    words = " ".join(_VOCABULARY_STRIP.sub(" ", words or "").split()).rstrip(".")
    return f"Vocabulary: {words}." if words else None


def vocabulary_prompt(header: Optional[str]) -> Optional[str]:
    return vocabulary_words_prompt(unquote(header or ""))


def takes_accent_hint(engine: Optional[str]) -> bool:
    # Qwen3-ASR's context only: Whisper's prompt conditions style, and an accent there raised EdAcc WER.
    return engine in ("mtmd", "npu")


def connection_takes_accent_hint(model: Optional[str]) -> bool:
    # OpenAI: prompt "is not supported" with gpt-4o-transcribe-diarize; whisper-1 has Whisper's prompt.
    model = str(model or "").lower()
    return "diarize" not in model and "whisper" not in model


def hint_prompt(accent: Optional[str], vocabulary: Optional[str]) -> Optional[str]:
    return (
        " ".join(filter(None, (accent_prompt(accent), vocabulary_words_prompt(vocabulary)))) or None
    )


def connection_takes_vocabulary(model: Optional[str]) -> bool:
    return "diarize" not in str(model or "").lower()


def _translates(engine: Optional[str], model: str) -> bool:
    if engine not in ("transformers", "gguf") or not model:
        return False
    from core.inference.stt_sidecar import STT_MODELS, can_translate

    name = model.lower()
    if model not in STT_MODELS and ("whisper" not in name or "distil" in name):
        return False
    return not name.endswith(".en") and can_translate(model)


def capabilities_for(model: Optional[str], engine: Optional[str]) -> dict:
    model = str(model or "").strip()
    result = {
        "engine": None,
        "family": None,
        "timestamps": "unsupported",
        "speakers": False,
        "accent_hint": False,
        "vocabulary": False,
        "translate": False,
        "aligner": None,
        "cpu_only": False,
        "max_seconds": None,
    }
    try:
        resolved_engine = _engine_for(model, engine)
        result["engine"] = resolved_engine
        result["max_seconds"] = max_seconds_for(resolved_engine)
        result["accent_hint"] = takes_accent_hint(resolved_engine)
        result["vocabulary"] = resolved_engine in ("mtmd", "npu")
        result["translate"] = _translates(resolved_engine, model)
        if resolved_engine != "audiocpp" or not model:
            return result
        family = _audio_cpp_family(model)
        if family is None:
            return result
        from core.inference.audio_cpp_models import CPU_ONLY_FAMILIES

        result["family"] = family
        result["cpu_only"] = family in CPU_ONLY_FAMILIES
        result["speakers"] = family in _SPEAKER_FAMILIES or bool(speaker_options(family))
        from core.inference.stt_audiocpp_sidecar import PROMPT_HINT_FAMILIES

        result["vocabulary"] = family in PROMPT_HINT_FAMILIES
        result["timestamps"] = timestamp_mode(family)
        if result["timestamps"] == "on_request":
            from core.inference import audio_cpp_files
            from core.inference.audio_cpp_models import resolve
            from core.inference.stt_audiocpp_sidecar import _ALIGNED_FAMILIES, QWEN3_ALIGNER

            if family not in _ALIGNED_FAMILIES:
                return result

            try:
                aligner = resolve(QWEN3_ALIGNER.id, QWEN3_ALIGNER.variant, network = False)
            except Exception:  # noqa: BLE001 - not in the cache
                aligner = None
            result["aligner"] = {
                "id": QWEN3_ALIGNER.id,
                "variant": QWEN3_ALIGNER.variant,
                "downloaded": aligner is not None and audio_cpp_files.is_downloaded(aligner),
                "size_bytes": (aligner and aligner.size_bytes) or _ALIGNER_SIZE_BYTES,
            }
    except Exception as exc:  # noqa: BLE001 - a capability probe never fails the page
        logger.info("STT capabilities for %r unavailable (%s)", model, type(exc).__name__)
        result.update(
            timestamps = "unsupported",
            speakers = False,
            accent_hint = False,
            vocabulary = False,
            translate = False,
            aligner = None,
        )
    return result
