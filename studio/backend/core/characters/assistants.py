# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Bundled assistant templates (``assets/assistants/<id>.json``): cards marked with the assistant extension."""

from __future__ import annotations

import functools
import logging
from pathlib import Path
from typing import Optional

from core.characters import cards

logger = logging.getLogger(__name__)

TEMPLATE_DIR = Path(__file__).resolve().parents[2] / "assets" / "assistants"
# The gallery's order.
TEMPLATES = (
    "teacher",
    "language-tutor",
    "study-buddy",
    "financial-advisor",
    "budget-coach",
    "health-tracker",
    "fitness-coach",
    "nutrition-coach",
    "mindfulness-guide",
    "career-coach",
    "email-writer",
    "meeting-summarizer",
    "writing-editor",
    "summarizer",
    "code-reviewer",
    "data-analyst",
    "tech-support",
    "research-assistant",
    "brainstorm-partner",
    "daily-planner",
    "travel-planner",
    "home-chef",
)
# Templates every account also gets in its library, once; seeded in this order, so the last shows first.
SEEDED = ("health-tracker", "financial-advisor", "teacher")


def template_card(template_id: str) -> Optional[cards.ParsedCard]:
    if template_id not in TEMPLATES:
        return None
    return cards.parse_card_file(
        (TEMPLATE_DIR / f"{template_id}.json").read_bytes(), f"{template_id}.json"
    )


@functools.cache
def list_templates() -> list[dict]:
    """What the gallery shows of each template; the full card is read again when one is added."""
    out = []
    for template_id in TEMPLATES:
        try:
            parsed = template_card(template_id)
        except Exception:  # noqa: BLE001
            logger.warning("Could not read the assistant template %s", template_id, exc_info = True)
            continue
        fields = cards.character_fields(parsed)
        assistant = cards.assistant_config(fields["extensions"]) or {"emoji": "", "starters": []}
        out.append(
            {
                "id": template_id,
                "name": fields["name"],
                "category": fields["tags"][0] if fields["tags"] else "",
                "summary": fields["creatorNotes"],
                # The gallery previews these before a template is added.
                "instructions": fields["description"],
                "greeting": fields["firstMes"],
                "emoji": assistant["emoji"],
                "starters": assistant["starters"],
            }
        )
    return out
