# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Prompt lengths of transformers and MLX models without reading the whole prompt for every count."""

from __future__ import annotations

import re
from collections import OrderedDict, defaultdict
from hashlib import blake2b
from typing import Any, Callable, Optional

_PARTS_KEPT = 4096
# A shorter prompt is counted whole in about a millisecond.
_SHORT_CHARS = 4000


def _cut_marks(tokenizer: Any) -> Optional[re.Pattern]:
    """The special tokens a fast tokenizer takes out of the raw text before it reads the rest."""
    if not getattr(tokenizer, "is_fast", False) or getattr(
        tokenizer, "split_special_tokens", False
    ):
        return None
    added = [t for t in tokenizer.added_tokens_decoder.values() if t.content]
    marks = [
        token.content
        for token in added
        if token.special
        and not (token.normalized or token.lstrip or token.rstrip or token.single_word)
        and not re.match(r"[\w\s]", token.content)
    ]
    begins = defaultdict(set)
    for mark in marks:
        for n in range(1, len(mark) + 1):
            begins[mark[:n]].add(mark)
    # Not one that another token holds, or can end in.
    unsafe = set()
    for text in {token.content for token in added}:
        unsafe.update(mark for mark in marks if mark in text and mark != text)
        for n in range(1, len(text)):
            unsafe |= begins.get(text[-n:], set()) - {text}
    marks = [mark for mark in marks if mark not in unsafe]
    return re.compile(f"({'|'.join(map(re.escape, marks))})") if marks else None


class PromptCounter:
    """Counts of one tokenizer. What stands behind a special token is read apart from the text before it."""

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        self._parts: OrderedDict = OrderedDict()
        self._checked = False
        self._marks: Optional[re.Pattern] = None
        self._looked = False

    def _read(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens = False)["input_ids"])

    def _part(
        self,
        text: str,
        read: Callable[[str], int],
        first: bool = False,
    ) -> int:
        key = first, blake2b(text.encode("utf-8", "surrogatepass"), digest_size = 16).digest()
        count = self._parts.pop(key, None)
        if count is None:
            count = read(text)
        self._parts[key] = count
        if len(self._parts) > _PARTS_KEPT:
            self._parts.popitem(last = False)
        return count

    def count(self, prompt: str, whole: Callable[[str], int]) -> int:
        """``whole`` counts a text as the model gets it, with the tokens the tokenizer adds."""
        if len(prompt) < _SHORT_CHARS:
            return whole(prompt)
        if not self._looked:
            self._looked = True
            try:
                self._marks = _cut_marks(self.tokenizer)
            except Exception:
                pass
        marks = self._marks
        if marks is None:
            return whole(prompt)
        lead, *cut = marks.split(prompt)
        if not cut:
            return whole(prompt)
        count = self._part(lead + cut[0] + cut[1], whole, first = True)
        count += sum(self._part(m + t, self._read) for m, t in zip(cut[2::2], cut[3::2]))
        # Another thread may have failed the comparison meanwhile.
        if self._checked and self._marks is not None:
            return count
        real = whole(prompt)
        if real != count:
            self._marks = None
        self._checked = True
        return real
