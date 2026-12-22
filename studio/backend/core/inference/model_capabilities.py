# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The ``capabilities`` object ``GET /v1/models`` reports for a chat model."""

from __future__ import annotations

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


def unloaded_gguf_capabilities(
    gguf_file: str,
    model_identifier: Optional[str],
    *,
    load_path: str,
    variant: Optional[str] = None,
    companion_roots: tuple[str, ...] = (),
) -> Optional[dict[str, Any]]:
    """What a default load of this GGUF would report, read from its header; None when unreadable."""
    from core.inference.chat_templates import resolve_effective_chat_template_override
    from utils.models.gguf_metadata import read_gguf_architecture, read_gguf_chat_template
    from utils.models.model_config import is_vision_model

    if read_gguf_architecture(gguf_file) is None:
        return None
    template = resolve_effective_chat_template_override(
        model_identifier = model_identifier, user_override = None
    ) or read_gguf_chat_template(gguf_file)
    vision = is_vision_model(
        load_path,
        gguf_variant = variant,
        gguf_companion_roots = companion_roots or None,
    )
    return describe_capabilities(_template_flags(template, model_identifier), vision = vision)
