# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""One card, named by two APIs: HIP or CUDA torch beside a Vulkan ICD."""

import re

_TRADEMARK_RE = re.compile(r"\((?:tm|r)\)|[\u2122\u00ae]", re.IGNORECASE)
_DRIVER_TAG_RE = re.compile(r"\s*\([^()]*\)\s*$")


def normalized_card_name(text: str) -> str:
    """Letters and digits only, lowercased, trademark marks dropped (HIP's `AMD Radeon(TM) Graphics` is RADV's
    `AMD Radeon Graphics`): `AMD Radeon RX 7900 XTX (RADV NAVI31)` then contains `AMD Radeon RX 7900 XTX`."""
    text = _TRADEMARK_RE.sub(" ", text)
    return "".join(character for character in text.lower() if character.isalnum())


def without_driver_tag(text: str) -> str:
    """The ICD's trailing driver tag removed, so the rest can be compared for EQUALITY: containment cannot, `RX 7600` is inside `RX 7600 XT`."""
    return _DRIVER_TAG_RE.sub("", text).strip()


def card_name_key(text: str) -> str:
    """Equality key for one card's name across APIs; empty when there is no name to compare."""
    return normalized_card_name(without_driver_tag(text or ""))
