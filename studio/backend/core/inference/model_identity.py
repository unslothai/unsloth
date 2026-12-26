# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Optional

REF_PREFIX = "ref:"
# audio.cpp ids have three segments but are still Hub ids.
AUDIO_CPP_PREFIX = "audio-cpp/audio.cpp-gguf/"


def _text(name: Optional[str]) -> str:
    return str(name or "").strip()


def looks_like_path(name: Optional[str], *, strict: bool = False) -> bool:
    """strict matches how the OpenAI route reads names."""
    if strict:
        text = str(name)
        return text.startswith(("/", "~")) or "\\" in text
    text = _text(name)
    if text.startswith(("/", "\\", "~", ".")) or "\\" in text:
        return True
    return len(text) >= 2 and text[1] == ":" and text[0].isalpha()


def on_disk(name: Optional[str]) -> bool:
    text = _text(name)
    if not text:
        return False
    try:
        return Path(text).expanduser().exists()
    except (OSError, ValueError):
        return False


def is_local(name: Optional[str], *, probe: bool = False) -> bool:
    text = _text(name)
    if text.startswith(REF_PREFIX) or looks_like_path(text):
        return True
    return probe and on_disk(text)


def is_audio_cpp(name: Optional[str]) -> bool:
    return _text(name).lower().startswith(AUDIO_CPP_PREFIX)


def path_key(name: Optional[str]) -> str:
    # Replace after normcase: on Windows normcase rewrites '/' to a backslash.
    return os.path.normcase(_text(name)).replace("\\", "/").rstrip("/")


def identity_key(name: Optional[str], *, probe: bool = False) -> str:
    """Compare two names with same_model, which keeps a path's case when either is local."""
    text = _text(name)
    return path_key(text) if is_local(text, probe = probe) else text.lower()


def split_variant(name: Optional[str], *, probe: bool = False) -> tuple[str, Optional[str]]:
    text = _text(name)
    if is_local(text, probe = probe):
        return text, None
    head, sep, tail = text.partition(":")
    if sep and head and "/" not in tail:
        return head, tail or None
    return text, None


def same_model(
    left: Optional[str],
    right: Optional[str],
    *,
    probe: bool = False,
) -> bool:
    left, right = _text(left), _text(right)
    if not left or not right:
        return False
    if is_local(left, probe = probe) or is_local(right, probe = probe):
        return path_key(left) == path_key(right)
    return left.lower() == right.lower()


def same_repo(
    left: Optional[str],
    right: Optional[str],
    *,
    probe: bool = False,
) -> bool:
    if same_model(left, right, probe = probe):
        return True
    left_repo, _ = split_variant(left, probe = probe)
    right_repo, _ = split_variant(right, probe = probe)
    return same_model(left_repo, right_repo, probe = probe)


def matches_any(
    requested: Optional[str],
    candidates: Iterable[Optional[str]],
    *,
    probe: bool = False,
) -> bool:
    return any(same_model(requested, candidate, probe = probe) for candidate in candidates)


def same_variant(left: Optional[str], right: Optional[str]) -> bool:
    return _text(left).lower() == _text(right).lower()


def resident_quant_matches(
    resident_variant: Optional[str],
    wanted_filename: str,
    *,
    settled: bool = True,
) -> Optional[bool]:
    """Status drops a bpw suffix, so until the load settles a bpw build is not resident: a sibling matches too."""
    from hub.utils.gguf import extract_quant_token, quant_token_with_bpw

    quant = (
        extract_quant_token(wanted_filename) if wanted_filename.lower().endswith(".gguf") else None
    )
    if not quant:
        return None
    if not same_variant(resident_variant, quant):
        return False
    return settled or quant_token_with_bpw(wanted_filename) == quant
