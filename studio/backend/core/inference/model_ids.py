# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Keeps host paths out of API model ids: public_model_id maps absolute .gguf paths, leaves repo ids."""

from __future__ import annotations

import os
import re
from typing import Iterable, Optional

_GGUF_SUFFIX = ".gguf"

# Instruct-2507 replays think tags in history and shares templates with reasoning models.
QWEN3_INSTRUCT_2507_RE = re.compile(
    r"(?:^|[^a-z0-9])qwen3-(?:4b|30b-a3b|235b-a22b)-instruct-2507(?:$|[-_./\\])", re.IGNORECASE
)


def _looks_like_path(identifier: str) -> bool:
    """A repo id has one slash: .gguf names, ./ or drive prefixes, and 3+ segments count as paths."""
    if identifier.lower().endswith(_GGUF_SUFFIX):
        return True
    # An audio.cpp umbrella id names a model folder of one Hub repo; three segments, not a path.
    if identifier.lower().startswith("audio-cpp/audio.cpp-gguf/"):
        from core.inference.audio_cpp_models import parse_identifier
        if parse_identifier(identifier) is not None:
            return False
    if identifier.startswith(("/", "\\", "./", "../", ".\\", "..\\", "~")):
        return True
    if len(identifier) >= 2 and identifier[1] == ":":
        return True
    if identifier.count("/") >= 2 or "\\" in identifier:
        return True
    return False


def hf_cache_repo_id(path: Optional[str]) -> Optional[str]:
    """Recovers org/name from a snapshot path, since the snapshot basename is only a commit hash."""
    if not path:
        return None
    parts = str(path).replace("\\", "/").split("/")
    for index, part in enumerate(parts):
        # Only inside the real cache layout: a "models--" name alone is not a repo id.
        if part.startswith("models--") and parts[index + 1 : index + 2] == ["snapshots"]:
            return part[len("models--") :].replace("--", "/")
    return None


def public_model_id(identifier: Optional[str]) -> Optional[str]:
    """Returns a path-free public id: the repo id for HF cache paths, the stem for local GGUF files."""
    if not identifier:
        return identifier
    if not _looks_like_path(identifier):
        return identifier
    repo_id = hf_cache_repo_id(identifier)
    if repo_id:
        return repo_id
    name = os.path.basename(identifier.replace("\\", "/").rstrip("/"))
    if name.lower().endswith(_GGUF_SUFFIX):
        name = name[: -len(_GGUF_SUFFIX)]
    return name or identifier


def _is_hub_repo_id(identifier: str) -> bool:
    """org/name with one slash, including repos named org/name.gguf; a file has more slashes."""
    if identifier.count("/") != 1:
        return False
    stem = (
        identifier[: -len(_GGUF_SUFFIX)]
        if identifier.lower().endswith(_GGUF_SUFFIX)
        else identifier
    )
    return not _looks_like_path(stem)


def display_model_name(identifier: Optional[str]) -> Optional[str]:
    """Last segment of the public id; splitting the raw path would leak host layout on Windows."""
    if not identifier:
        return identifier
    if _is_hub_repo_id(identifier):
        return identifier.split("/")[1]
    clean = public_model_id(identifier)
    return clean.rsplit("/", 1)[-1] or clean


def is_qwen3_instruct_2507(identifier: Optional[str]) -> bool:
    """Match the model name, preferring a GGUF filename even inside a Hub snapshot."""
    if identifier and identifier.lower().endswith(_GGUF_SUFFIX):
        name = identifier.replace("\\", "/").rsplit("/", 1)[-1]
    else:
        name = display_model_name(identifier)
    return bool(QWEN3_INSTRUCT_2507_RE.search(name or ""))


def model_id_matches(requested: Optional[str], internal: Optional[str]) -> bool:
    """Accepts the public id, and the raw internal id too for clients that cached a legacy path."""
    if requested is None or internal is None:
        return False
    if requested == internal:
        return True
    return public_model_id(internal) == requested


# Mirror Zoo’s MLX repository substitution without importing the ML stack.
_BNB_SUFFIXES = ("-unsloth-bnb-4bit", "-bnb-4bit")


def mlx_bnb_base_repo(model_name: Optional[str]) -> Optional[str]:
    if not isinstance(model_name, str) or not model_name.startswith("unsloth/"):
        return None
    if os.path.exists(model_name):
        return None
    for suffix in _BNB_SUFFIXES:
        if model_name.endswith(suffix):
            return model_name[: -len(suffix)]
    return None


def mlx_host_bnb_base_repo(model_name: Optional[str]) -> Optional[str]:
    """Return the MLX replacement, excluding diffusion models."""
    import utils.hardware.hardware as hw
    from core.inference.diffusion_families import detect_family

    if hw.get_device() != hw.DeviceType.MLX:
        return None
    if not isinstance(model_name, str) or detect_family(model_name) is not None:
        return None
    return mlx_bnb_base_repo(model_name)


def mlx_bnb_substitutions(repos: Iterable[str]) -> list[tuple[str, str]]:
    swaps = []
    for repo in repos:
        base = mlx_bnb_base_repo(repo)
        if base:
            swaps.append((repo, base))
    return swaps


_DEEPSEEK_OCR_ARCHITECTURES = frozenset({"DeepseekOCRForCausalLM", "DeepseekOCR2ForCausalLM"})
_DEEPSEEK_OCR_MLX_MODEL_TYPES = frozenset({"deepseekocr", "deepseekocr_2"})
# infer() tiles pages itself, so the 800 px chat cap blurs text; still bounded (many images per request).
DEEPSEEK_OCR_MAX_IMAGE_SIDE = 2048


def is_deepseek_ocr(model) -> bool:
    architectures = getattr(getattr(model, "config", None), "architectures", None) or ()
    return hasattr(model, "infer") and not _DEEPSEEK_OCR_ARCHITECTURES.isdisjoint(architectures)


def trains_as_deepseek_ocr(model, model_name: Optional[str] = None) -> bool:
    """Decide from the loaded architecture, so renamed copies match and look-alike names do not.
    mlx-vlm's OCR 2 config drops `architectures`, so its model_type counts too; the name is the last resort."""
    config = getattr(model, "config", None)
    read = config.get if isinstance(config, dict) else lambda key: getattr(config, key, None)
    if read("model_type") in _DEEPSEEK_OCR_MLX_MODEL_TYPES:
        return True
    architectures = read("architectures")
    if architectures:
        return not _DEEPSEEK_OCR_ARCHITECTURES.isdisjoint(architectures)
    name = str(model_name or "").lower()
    return "deepseek" in name and "ocr" in name
