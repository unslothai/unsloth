# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from typing import Any


# An address must be refused, not turned into another one; inline media is ASCII.
_MEDIA_KEYS = frozenset(
    {"image_url", "video_url", "file_url", "file_data", "input_audio", "source"}
)


def valid_unicode(value: Any) -> Any:
    """Joins split surrogate pairs and replaces lone ones, which JSON parsing lets in but UTF-8 cannot carry."""
    if isinstance(value, str):
        if value.isascii():
            return value
        try:
            value.encode("utf-8")
            return value
        except UnicodeEncodeError:
            return value.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")
    if isinstance(value, dict):
        return {
            valid_unicode(key): item if key in _MEDIA_KEYS else valid_unicode(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [valid_unicode(item) for item in value]
    return value
