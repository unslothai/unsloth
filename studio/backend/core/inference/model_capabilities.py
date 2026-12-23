# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The ``capabilities`` object ``GET /v1/models`` reports for a chat model."""

from __future__ import annotations

import os
import re
from functools import lru_cache
from typing import Any, Optional

_REASONING_FIELDS = (
    "reasoning_style",
    "reasoning_always_on",
    "reasoning_effort_levels",
    "reasoning_effort_default",
)


def describe_capabilities(flags: dict, *, vision: bool) -> dict[str, Any]:
    """*flags* as ``detect_reasoning_flags`` returns them; the reasoning details only when it reasons."""
    capabilities: dict[str, Any] = {
        "vision": bool(vision),
        "tools": bool(flags.get("supports_tools")),
        "reasoning": bool(flags.get("supports_reasoning")),
    }
    if capabilities["reasoning"]:
        details = {field: flags.get(field) for field in _REASONING_FIELDS}
        if (
            details["reasoning_style"] == "reasoning_effort"
            and not (details["reasoning_effort_levels"])
        ):
            # A template that names no levels takes the standard ones, as the chat page offers.
            details["reasoning_effort_levels"] = ["low", "medium", "high"]
        capabilities.update(
            (field, list(value) if isinstance(value, (list, tuple)) else value)
            for field, value in details.items()
            if value is not None and value != []
        )
    return capabilities


# Listings repeat the same few templates, and the tool check parses each one.
@lru_cache(maxsize = 256)
def _template_flags(template: Optional[str], model_identifier: Optional[str]) -> dict:
    from core.inference.llama_cpp import detect_reasoning_flags
    return detect_reasoning_flags(template, model_identifier, log_level = "debug")


def _name_without_quant(path: str) -> str:
    """Equal for the quants and shards of one model."""
    from utils.gguf_names import GGUF_QUANT_RE

    stem = re.sub(r"-\d{5}-of-\d{5}$", "", os.path.basename(path)[: -len(".gguf")])
    return GGUF_QUANT_RE.sub("", stem).lower()


def unloaded_gguf_capabilities(
    gguf_file: str,
    model_identifier: Optional[str],
    *,
    load_path: str,
    companion_roots: tuple[str, ...] = (),
) -> Optional[dict[str, Any]]:
    """What a default load of this GGUF would report, read from local headers; None when unknown."""
    from core.inference.chat_templates import resolve_effective_chat_template_override
    from utils.models.gguf_metadata import (
        mmproj_accepts_image,
        read_gguf_architecture,
        read_gguf_chat_template,
        read_gguf_general_metadata,
    )
    from utils.models.model_config import local_gguf_projector
    from utils.paths.path_utils import file_contents_available_locally

    if not file_contents_available_locally(gguf_file) or read_gguf_architecture(gguf_file) is None:
        return None
    if (read_gguf_general_metadata(gguf_file) or {}).get("general.type", "").lower() == "adapter":
        # A LoRA runs on its base's template and projector, and finding the base can hash whole files.
        return None
    maybe_cloud_only_projector = False

    def on_this_disk(path: str) -> bool:
        nonlocal maybe_cloud_only_projector
        if file_contents_available_locally(path):
            return True
        # A projector may be named anything (vision.gguf), and only its unread header would tell.
        if _name_without_quant(path) != _name_without_quant(gguf_file):
            maybe_cloud_only_projector = True
        return False

    projector = local_gguf_projector(gguf_file, load_path, companion_roots or None, on_this_disk)
    if maybe_cloud_only_projector:
        # Even with another one here: a load, which reads them all, could pick the unread one.
        return None
    template = resolve_effective_chat_template_override(
        model_identifier = model_identifier, user_override = None
    ) or read_gguf_chat_template(gguf_file)
    return describe_capabilities(
        _template_flags(template, model_identifier),
        vision = projector is not None and mmproj_accepts_image(projector),
    )
