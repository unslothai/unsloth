# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import re


_DOCUMENT_OVERVIEW = re.compile(
    r"^\s*(?:(?:can|could|would) you\s+)?(?:please\s+)?"
    r"(?:summari[sz]e|compare|contrast|review|analy[sz]e)\s+"
    r"(?:(?P<quantifier>all|both|each)(?: of)?(?: the| these| my)? |"
    r"(?:these |the |my )?(?P<two>two) |"
    # A bare "the documents" may mean knowledge-base or project files.
    r"these |my |the (?=attached |attachments\b|project ))(?:attached )?(?P<project>project )?"
    r"(?P<noun>files?|docs?|documents?|attachments?|pdfs?|reports?|(?P<sources>sources?))\b"
    r"(?=\s*(?:[.!?]?\s*$|(?:on|about|regarding|in|with respect to|and)\b))"
    r"|^\s*what\s+are\s+(?:these|my|the attached)\s+"
    r"(?:files|docs|documents|attachments|pdfs|reports)\s+about\s*\??\s*$",
    re.IGNORECASE,
)
_DOCUMENT_OVERVIEW_EXCLUSION = re.compile(
    r"(?:[.!?;]\s*|\n[^\S\n]*|\band\s+)(?:please\s+)?"
    r"(?:ignore|exclude|omit|skip|leave out|do not (?:include|cover))\b"
    r"|\b(?:except|excluding|other than)\b",
    re.IGNORECASE,
)
_KNOWLEDGE_BASE_TARGET = re.compile(
    r"\s*in\s+(?:the |my |this )?knowledge[- ]?base\b", re.IGNORECASE
)


_MAX_PICKED_KBS = 50


def picked_kb_ids(rag_scope: dict) -> list[str]:
    more = rag_scope.get("kb_ids")
    ids = [rag_scope.get("kb_id"), *(more if isinstance(more, list) else [])]
    return list(dict.fromkeys(i for i in ids if isinstance(i, str) and i))[:_MAX_PICKED_KBS]


def searched_threads(rag_scope: dict) -> str | list[str] | None:
    given = (rag_scope.get("thread_id"), rag_scope.get("main_thread_id"))
    ids = list(dict.fromkeys(str(i) for i in given if i))
    return ids if len(ids) > 1 else next(iter(ids), None)


def requested_document_set_size(query: str, *, project: bool = False) -> int | None:
    """Number of files requested, 0 for an unspecified group, or None for ordinary search."""
    request = _DOCUMENT_OVERVIEW.match(query)
    if not request or _DOCUMENT_OVERVIEW_EXCLUSION.search(query):
        return None
    noun, quantifier = request.group("noun"), (request.group("quantifier") or "").lower()
    if noun and not noun.lower().endswith("s") and quantifier != "each":
        return None
    if not project and (request.group("project") or request.group("sources")):
        return None
    if (
        project
        and not request.group("project")
        and (
            re.search(r"\battach", request.group(0), re.IGNORECASE)
            or _KNOWLEDGE_BASE_TARGET.match(query, request.end())
        )
    ):
        return None
    if request.group("two") or quantifier == "both":
        return 2
    return 0
