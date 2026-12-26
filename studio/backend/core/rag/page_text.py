# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import re
import unicodedata

UNSPACED_OR_SELECTOR = re.compile(
    "[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u1980-\u19df\u1a00-\u1aaf\u1b00-\u1b7f\ua980-\ua9ff"
    "\uaa60-\uaadf\ufe00-\ufe0f]"
)

# rag_db.CJK also includes Hangul, which uses word spaces.
_KANA_OR_HAN = re.compile(
    "[\u3005-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff66-\uff9f\U00020000-\U0003347f]"
)


def _in_spaced_word(char: str) -> bool:
    return unicodedata.category(char)[0] in "LMN" and not (
        _KANA_OR_HAN.match(char) or UNSPACED_OR_SELECTOR.match(char)
    )


def merge_page_text(original: str, scanned: str) -> str:
    if not original or not scanned:
        return original or scanned
    at = scanned.find(original)
    while at >= 0:
        end = at + len(original)
        cut = (at > 0 and _in_spaced_word(scanned[at - 1]) and _in_spaced_word(original[0])) or (
            end < len(scanned) and _in_spaced_word(original[-1]) and _in_spaced_word(scanned[end])
        )
        if not cut:
            return scanned
        at = scanned.find(original, at + 1)
    return f"{original}\n\n{scanned}"
