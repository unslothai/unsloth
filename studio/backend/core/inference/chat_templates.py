# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Overrides embedded GGUF chat templates at llama-server launch (chat_template_override to --chat-
template-file in LlamaCppBackend.load_model) for known families; currently covers
unsloth/gemma-4-*-GGUF, whose preserve_thinking flag is OFF by default."""

import re
from functools import lru_cache
from pathlib import Path
from typing import Optional

# Keep (position, text) so render can sort by position: with a reserved item, reversed(chosen) would put the oldest turn last and invert supersession
_ASSETS_DIR = Path(__file__).parent.parent.parent / "assets" / "chat_templates"

# unsloth/gemma-4-<variant>-GGUF (case-insensitive). The "-GGUF" suffix is retained on ModelConfig.identifier for HF
# GGUF repos, so this matches E2B / E4B / 31B / 26B-A4B and any future unsloth/gemma-4-*-GGUF, while excluding
# gemma-3, non-Unsloth, and non-GGUF identifiers (e.g. the bf16 "unsloth/gemma-4-E2B-it").
_GEMMA4_GGUF_RE = re.compile(r"^unsloth/gemma-4-.+-gguf$", re.IGNORECASE)

# E2B/E4B (incl. QAT builds) omit the empty thought block on thinking-off; larger models emit it.
_GEMMA4_EDGE_GGUF_RE = re.compile(r"^unsloth/gemma-4-e[24]b-it(?:-qat(?:-mobile)?)?-gguf$", re.IGNORECASE)

_GEMMA4_TEMPLATE_FILE = "gemma-4.jinja"
_GEMMA4_EDGE_TEMPLATE_FILE = "gemma-4-edge.jinja"


def _canonical_repo_id(model_identifier: str) -> str:
    """Applies ModelConfig's unsloth/ default owner, so shorthand repo ids still match the override."""
    from core.inference.model_ids import hf_cache_repo_id

    mid = model_identifier.strip()
    # A snapshot of the repo (scan-folder copy, pinned cache row) is that repo; other paths are not.
    mid = hf_cache_repo_id(mid) or mid
    if mid and "/" not in mid:
        mid = f"unsloth/{mid}"
    return mid


def is_unsloth_gemma4_gguf(model_identifier: Optional[str]) -> bool:
    """True for canonical ``unsloth/gemma-4-*-GGUF`` repo identifiers (and the
    owner-less shorthand that resolves to the same Unsloth repo)."""
    if not model_identifier:
        return False
    return bool(_GEMMA4_GGUF_RE.match(_canonical_repo_id(model_identifier)))


def is_unsloth_gemma4_edge_gguf(model_identifier: Optional[str]) -> bool:
    """True for the E2B / E4B GGUF repos, which use the edge-variant template."""
    if not model_identifier:
        return False
    return bool(_GEMMA4_EDGE_GGUF_RE.match(_canonical_repo_id(model_identifier)))


def _gemma4_template_file(model_identifier: Optional[str]) -> Optional[str]:
    """Return the bundled template filename for a gemma-4 GGUF id, else None."""
    if is_unsloth_gemma4_edge_gguf(model_identifier):
        return _GEMMA4_EDGE_TEMPLATE_FILE
    if is_unsloth_gemma4_gguf(model_identifier):
        return _GEMMA4_TEMPLATE_FILE
    return None


@lru_cache(maxsize = 8)
def load_bundled_chat_template(name: str) -> str:
    """Read a bundled chat-template asset by filename (cached for the process)."""
    return (_ASSETS_DIR / name).read_text(encoding = "utf-8")


def is_bundled_chat_template(template: Optional[str]) -> bool:
    """Studio's own replacement for a GGUF's template, not a text the user chose."""
    return any(
        template == load_bundled_chat_template(name)
        for name in (_GEMMA4_TEMPLATE_FILE, _GEMMA4_EDGE_TEMPLATE_FILE)
    )


def resolve_effective_chat_template_override(
    *,
    model_identifier: Optional[str],
    user_override: Optional[str]
) -> Optional[str]:
    """User override first, then bundled gemma-4 GGUF template, else None; must run before reload dedup."""
    if user_override and user_override.strip():
        return user_override
    template_file = _gemma4_template_file(model_identifier)
    if template_file is not None:
        return load_bundled_chat_template(template_file)
    return None
