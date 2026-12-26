# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Bundled starter cards (``<id>.json`` + ``<id>.webp``): each reaches an account once, even one added in a later release."""

from __future__ import annotations

import functools
import logging
import time
from pathlib import Path

from core.characters import assistants, cards
from storage import characters_db as db
from storage.studio_db import studio_db_path
from utils.image_files import sniff_image_type

logger = logging.getLogger(__name__)

STARTER_DIR = Path(__file__).resolve().parents[2] / "assets" / "characters"
STARTERS = ("leo",)
ASSISTANT_PREFIX = "assistant-"
# No longer bundled: copies an account never edited or chatted with are removed once.
RETIRED_STARTERS = {
    "valentin-ashcombe": "Valentin Ashcombe",
    "vivienne-hart": "Dr. Vivienne Hart",
    "julian-cross": "Julian Cross",
    "ashvin-varendra": "Ashvin Varendra",
    "brannoc-steele": "Brannoc Steele",
    "sloane-mercer": "Sloane Mercer",
    "kael-ardent": "Kael Ardent",
    "elowen": "Elowen",
    "magnus-fairweather": "Magnus Fairweather",
    "kip": "Kip",
    "rin-takeda": "Rin Takeda",
}
# Accounts already holding every starter, so a list GET skips the query.
_fully_seeded_db_paths: set = set()


@functools.cache
def _shipped_cards() -> list[dict]:
    paths = [STARTER_DIR / f"{starter}.json" for starter in STARTERS]
    paths += [assistants.TEMPLATE_DIR / f"{template}.json" for template in assistants.TEMPLATES]
    return [cards.parse_card_file(path.read_bytes(), path.name).card for path in paths]


def is_downloaded(character: dict) -> bool:
    return character["card"] is not None and character["card"] not in _shipped_cards()


def seed_starters() -> None:
    """Adds any starter this account has not received yet. Never raises: the library must still list."""
    db_path = studio_db_path()
    if db_path in _fully_seeded_db_paths:
        return
    try:
        seeded = db.seeded_starters()
    except Exception:  # noqa: BLE001
        logger.warning("Could not read which starter characters were seeded", exc_info = True)
        return
    for starter, name in RETIRED_STARTERS.items():
        if starter in seeded and f"retired:{starter}" not in seeded:
            try:
                db.retire_starter(starter, name)
            except Exception:  # noqa: BLE001
                logger.warning("Could not remove the retired starter %s", starter, exc_info = True)
    queue = [(s, STARTER_DIR / s) for s in STARTERS] + [
        (ASSISTANT_PREFIX + s, assistants.TEMPLATE_DIR / s) for s in assistants.SEEDED
    ]
    if all(starter in seeded for starter, _path in queue):
        _fully_seeded_db_paths.add(db_path)
        return
    for starter, path in ((s, p) for s, p in queue if s not in seeded):
        # A fresh millisecond each, or same-timestamp starters fall back to name order in the library.
        time.sleep(0.002)
        try:
            source = path.with_suffix(".json")
            parsed = cards.parse_card_file(source.read_bytes(), source.name)
            avatar_path = path.with_suffix(".webp")
            avatar = avatar_path.read_bytes() if avatar_path.exists() else None
            db.create_character(
                cards.character_fields(parsed),
                card = parsed.card,
                avatar = avatar,
                avatar_type = sniff_image_type(avatar) if avatar else None,
                starter_id = starter,
            )
        except db.CharacterLimitReached:
            return
        except Exception:  # noqa: BLE001
            logger.warning("Could not add the starter character %s", starter, exc_info = True)
