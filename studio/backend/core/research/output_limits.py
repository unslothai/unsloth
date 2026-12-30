# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from dataclasses import dataclass

import regex
from markdown_it import MarkdownIt


def _visible(markdown: str, *, instructions: bool = False):
    """Ignore destinations and markup. Quoted examples cannot set limits."""
    parser = MarkdownIt("commonmark").enable("table")
    words, bullets, quote_depth = [], 0, 0
    for block in parser.parse(markdown):
        if block.type.startswith("blockquote_"):
            quote_depth += block.nesting
        if instructions and quote_depth:
            continue
        if block.type == "list_item_open":
            bullets += 1
        if block.type == "inline":
            for child in block.children or []:
                if child.type == "text" or (child.type == "code_inline" and not instructions):
                    words.append(child.content)
        if not instructions and block.type in ("code_block", "fence"):
            words.append(block.content)
    text = " ".join(words)
    if instructions:
        text = regex.sub(r'"[^"\n]*"|“[^”]*”|«[^»]*»', " ", text)
    return text, bullets


def word_count(text: str) -> int:
    # Unicode word boundaries also work without whitespace between ideographs.
    return sum(bool(regex.search(r"[\p{Letter}\p{Number}]", part))
               for part in regex.split(r"\b", text, flags = regex.WORD))


@dataclass(frozen = True)
class OutputLimit:
    unit: str
    count: int
    maximum: bool

    def difference(self, words: int, bullets: int) -> int:
        value = words if self.unit == "words" else bullets
        return max(0, value - self.count) if self.maximum else abs(value - self.count)

    def label(self) -> str:
        return f"{'at most' if self.maximum else 'exactly'} {self.count} {self.unit}"


def requested_limits(request: str) -> tuple[OutputLimit, ...]:
    if not any(c.isdecimal() for c in request):
        return ()
    text, _ = _visible(request, instructions = True)
    tokens = regex.findall(r"[\p{L}\p{M}\p{N}]+|[.!?]", text.casefold())
    units = {
        "words": "words", "word": "words", "palabras": "words", "mots": "words",
        "wörter": "words", "palavras": "words", "शब्द": "words",
        "bullets": "bullets", "bullet": "bullets", "viñetas": "bullets",
    }
    limits: dict[str, set[OutputLimit]] = {}
    for i, token in enumerate(tokens[:-1]):
        if not token.isdecimal() or len(token) > 5 or not int(token):
            continue
        unit = units.get(tokens[i + 1])
        if not unit:
            continue
        def preceded_by(phrases):
            return any(tokens[max(0, i - len(p.split())):i] == p.split() for p in phrases)
        right = tokens[i + 2:i + 4]
        maximum = preceded_by(("at most", "up to", "no more than", "maximum of", "max",
                                 "maximum", "hasta", "máximo de", "au plus", "höchstens"))
        maximum |= bool(right and right[0] in ("max", "maximum")) or right == ["or", "less"]
        under = preceded_by(("under", "fewer than", "less than"))
        exact = preceded_by(("exactly", "exactamente", "genau", "exactement"))
        if unit == "bullets" and (tokens[i+1] == "bullets" or right[:1] == ["points"]):
            exact |= preceded_by(("in", "give", "give me", "write", "use", "as", "return"))
        if maximum or under or exact:
            limits.setdefault(unit, set()).add(OutputLimit(unit, int(token) - int(under), maximum or under))
    return tuple(next(iter(group)) for group in limits.values() if len(group) == 1)


def violations(markdown: str, limits: tuple[OutputLimit, ...]) -> tuple[int, str]:
    if not limits:
        return 0, ""
    visible, bullets = _visible(markdown)
    words = word_count(visible)
    failed = [limit for limit in limits if limit.difference(words, bullets)]
    return sum(limit.difference(words, bullets) for limit in failed), ", ".join(l.label() for l in failed)
