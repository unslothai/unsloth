# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import functools
import importlib.util
import os
from typing import Optional

SPEECH_GGUF_ARCHS = frozenset({"llama-csm", "csm", "csm-tts", "mimi"})

FOREIGN_ASR_GGUF_ARCHS = frozenset({"parakeet"})

_VOCODER_MARKERS = ("--model-vocoder", "cannot be used as llm")


@functools.lru_cache(maxsize = 1)
def llama_cpp_architectures() -> frozenset[str]:
    try:
        # Only the installed table: the package itself imports mistral_common and more, 1.5 s.
        package = importlib.util.find_spec("gguf")
        table = os.path.join(os.path.dirname(package.origin), "constants.py")
        spec = importlib.util.spec_from_file_location("_gguf_constants", table)
        constants = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(constants)
    except Exception:  # noqa: BLE001 -- another package layout
        from gguf import constants
    return frozenset(name.lower() for name in constants.MODEL_ARCH_NAMES.values())


def is_speech_gguf_architecture(architecture: Optional[str]) -> bool:
    """Callers fail open on an unknown arch."""
    if not architecture:
        return False
    normalized = architecture.strip().lower()
    if normalized in SPEECH_GGUF_ARCHS:
        return True
    return any(marker in normalized for marker in _VOCODER_MARKERS)


def is_foreign_asr_gguf_architecture(architecture: Optional[str]) -> bool:
    return bool(architecture) and architecture.strip().lower() in FOREIGN_ASR_GGUF_ARCHS


DIFFUSION_IMAGE_GGUF_ARCHS = frozenset(
    {
        "flux",
        "flux2",
        "qwen_image",
        "qwenimage",
        "qwen_image21",
        "qwenimage21",
        "z_image",
        "zimage",
        "krea2",
        "moss_image",
    }
)
# flux and qwen_image name no family: several DiTs ship under them (#14474).
FAMILY_NAMING_DIFFUSION_GGUF_ARCHS = frozenset({"krea2", "moss_image"})
UNSUPPORTED_DIFFUSION_GGUF_ARCHS = frozenset(
    {"sd1", "sd3", "sdxl", "aura", "hidream", "cosmos", "hyvid"}
)
# ideogram: 4 and 4.6 both use it, and only 4.6 loads from a GGUF.
AMBIGUOUS_DIFFUSION_GGUF_ARCHS = frozenset({"ideogram", "lumina2"})
PLACEHOLDER_DIFFUSION_GGUF_ARCHS = frozenset({"pig", "cow"})
VIDEO_GGUF_ARCHS = frozenset({"ltxv", "wan"})

# llama.cpp never builds a drafter head without its target model (#20647).
DRAFTER_ONLY_GGUF_ARCHS = frozenset({"dflash", "eagle3", "gemma4-assistant"})


def is_drafter_only_gguf_architecture(architecture: Optional[str]) -> bool:
    return bool(architecture) and architecture.strip().lower() in DRAFTER_ONLY_GGUF_ARCHS


AUDIO_CPP_GGUF_ARCHITECTURE = "audiocpp"


def is_audio_cpp_gguf_architecture(architecture: Optional[str]) -> bool:
    return bool(architecture) and architecture.strip().lower() == AUDIO_CPP_GGUF_ARCHITECTURE
