# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import re

_TRADEMARK_RE = re.compile(r"\((?:tm|r)\)|[\u2122\u00ae]", re.IGNORECASE)
_DRIVER_TAG_RE = re.compile(r"\s*\([^()]*\)\s*$")


def normalized_card_name(text: str) -> str:
    text = _TRADEMARK_RE.sub(" ", text)
    return "".join(character for character in text.lower() if character.isalnum())


def without_driver_tag(text: str) -> str:
    """Compare by equality: "RX 7600" is inside "RX 7600 XT"."""
    return _DRIVER_TAG_RE.sub("", text).strip()


def card_name_key(text: str) -> str:
    return normalized_card_name(without_driver_tag(text or ""))
