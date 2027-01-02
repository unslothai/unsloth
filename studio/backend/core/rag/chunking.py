# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Page-aware recursive-separator chunking with token overlap; chunks record
page_char_start/page_char_end and source_page_index for locator highlights."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable

from .parsers import Page

TokenCounter = Callable[[str], int]
SEPARATORS = ("\n# ", "\n## ", "\n### ", "\n\n", "\n", ". ", "。", "！", "？", "।", "۔", " ", "")


@dataclass(frozen = True)
class Chunk:
    text: str
    token_count: int
    page_number: int | None
    source_page_index: int
    chunk_index: int
    page_char_start: int
    page_char_end: int
    whole_document_token_count: int | None = None
    # "image" / "video": embedded from pixels, so reembed reloads the file.
    kind: str = "text"


@dataclass(frozen = True, slots = True)
class _Piece:
    text: str
    token_count: int


def _restore_separator(parts: list[str], sep: str) -> list[str]:
    # The newline ends the previous passage, but comment and heading markers start the next.
    if sep.startswith("\n#"):
        return [
            (sep[1:] if i else "") + part + ("\n" if i < len(parts) - 1 else "")
            for i, part in enumerate(parts)
        ]
    return [part + sep for part in parts[:-1]] + parts[-1:]


def _split(
    text: str,
    seps: tuple[str, ...],
    max_tokens: int,
    count: TokenCounter,
    token_count: int | None = None,
) -> list[_Piece]:
    """Pieces rejoin to ``text`` exactly, so offsets are a running length."""
    if token_count is None:
        token_count = count(text)
    if token_count <= max_tokens:
        return [_Piece(text, token_count)]
    for i, sep in enumerate(seps):
        parts = list(text) if sep == "" else text.split(sep)
        if len(parts) <= 1:
            continue
        if sep:
            parts = _restore_separator(parts, sep)
        out: list[_Piece] = []
        for p in parts:
            if not p:
                continue
            tokens = count(p)
            out.extend(
                [_Piece(p, tokens)]
                if tokens <= max_tokens
                else _split(p, seps[i + 1 :], max_tokens, count, tokens)
            )
        return out
    n = max(1, max_tokens * 4)
    return [_Piece(part, count(part)) for j in range(0, len(text), n) if (part := text[j : j + n])]


def _count_all(count: TokenCounter, texts: list[str]) -> list[int] | None:
    many = getattr(count, "many", None)
    if many is None:
        return None
    counts = list(many(texts))
    if len(counts) != len(texts):
        raise ValueError(f"token counter returned {len(counts)} counts for {len(texts)} texts")
    return counts


def _split_all(
    texts: list[str],
    token_counts: list[int],
    seps: tuple[str, ...],
    max_tokens: int,
    count: TokenCounter,
) -> list[list[_Piece]]:
    out: list[list[_Piece] | None] = [None] * len(texts)
    levels: dict[int, list[tuple[int, list[str]]]] = {}
    sliced: list[tuple[int, list[str]]] = []
    for idx, (text, token_count) in enumerate(zip(texts, token_counts)):
        if token_count <= max_tokens:
            out[idx] = [_Piece(text, token_count)]
            continue
        for i, sep in enumerate(seps):
            parts = list(text) if sep == "" else text.split(sep)
            if len(parts) <= 1:
                continue
            if sep:
                parts = _restore_separator(parts, sep)
            levels.setdefault(i, []).append((idx, [p for p in parts if p]))
            break
        else:
            n = max(1, max_tokens * 4)
            sliced.append(
                (idx, [part for j in range(0, len(text), n) if (part := text[j : j + n])])
            )
    if sliced:
        counts = _count_all(count, [part for _, parts in sliced for part in parts])
        k = 0
        for idx, parts in sliced:
            out[idx] = [_Piece(part, counts[k + j]) for j, part in enumerate(parts)]
            k += len(parts)
    for i, members in levels.items():
        flat = [part for _, parts in members for part in parts]
        children = _split_all(flat, _count_all(count, flat), seps[i + 1 :], max_tokens, count)
        k = 0
        for idx, parts in members:
            pieces: list[_Piece] = []
            for child in children[k : k + len(parts)]:
                pieces.extend(child)
            out[idx] = pieces
            k += len(parts)
    return out


_LINE_BREAKS = frozenset("\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029")


def _merge(
    pieces: list[_Piece],
    starts: list[int],
    max_tokens: int,
    overlap: int,
    page_text: str | None = None,
) -> list[tuple[str, int, int]]:
    """Returns (chunk_text, char_start, char_end); starts[i] is pieces[i]'s page offset."""
    chunks: list[tuple[str, int, int]] = []
    buf: list[_Piece] = []
    buf_starts: list[int] = []
    buf_tok = 0

    def _flush() -> None:
        nonlocal page_text
        raw = "".join(piece.text for piece in buf)
        trimmed = raw.rstrip()
        if not trimmed:
            return
        start = buf_starts[0]
        end = start + len(trimmed)
        if not trimmed[0].isspace():
            chunks.append((trimmed, start, end))
            return
        body = trimmed.lstrip(" \t")
        if not body[0].isspace():
            at_line_start = start == 0
            if not at_line_start and start > 0:
                if page_text is None:
                    page_text = "".join(piece.text for piece in pieces)
                at_line_start = start <= len(page_text) and page_text[start - 1] in _LINE_BREAKS
            # Keep horizontal indent only at a line boundary, never mid-line spacing.
            if at_line_start:
                chunks.append((trimmed, start, end))
            else:
                chunks.append((body, end - len(body), end))
            return
        first = len(trimmed) - len(body.lstrip())
        lines = trimmed[:first].splitlines(keepends = True)
        indent = lines[-1]
        lead = first - len(indent) if len(lines) > 1 and not indent.strip(" \t") else first
        chunks.append((trimmed[lead:], start + lead, end))

    for piece, start in zip(pieces, starts):
        # Reuse counts after the GGUF tokenizer's cache evicts earlier pieces.
        pt = piece.token_count
        if buf and buf_tok + pt > max_tokens:
            _flush()
            # Bound carry so carry + piece fits max_tokens, or the embedder overflows.
            carry_budget = min(overlap, max(0, max_tokens - pt))
            keep, run = 0, 0
            for prev in reversed(buf):
                if run + prev.token_count > carry_budget:
                    break
                keep += 1
                run += prev.token_count
            buf = buf[-keep:] if keep else []
            buf_starts = buf_starts[-keep:] if keep else []
            buf_tok = run
        buf.append(piece)
        buf_starts.append(start)
        buf_tok += pt
    if buf:
        _flush()
    return chunks


def chunk_pages(
    pages: list[Page], *, max_tokens: int, overlap: int, count: TokenCounter
) -> list[Chunk]:
    page_counts = _count_all(count, [page.text for page in pages])
    batched = page_counts is not None
    split = (
        _split_all([page.text for page in pages], page_counts, SEPARATORS, max_tokens, count)
        if batched
        else None
    )
    out: list[Chunk] = []
    owed: list[tuple[int, str]] = []
    for page_index, page in enumerate(pages):
        pieces = split[page_index] if batched else _split(page.text, SEPARATORS, max_tokens, count)
        starts: list[int] = []
        cursor = 0
        for piece in pieces:
            starts.append(cursor)
            cursor += len(piece.text)
        previous_end = 0
        for text, char_start, char_end in _merge(pieces, starts, max_tokens, overlap, page.text):
            token_count = -1 if batched else count(text)
            overlap_chars = min(len(text), max(0, previous_end - char_start))
            unique_text = text[overlap_chars:].lstrip("\r\n")
            if unique_text == text:
                whole = token_count
            elif batched:
                whole = -1
                owed.append((len(out), unique_text))
            else:
                whole = count(unique_text)
            out.append(
                Chunk(
                    text = text,
                    token_count = token_count,
                    page_number = page.page_number,
                    source_page_index = page_index,
                    chunk_index = len(out),
                    page_char_start = char_start,
                    page_char_end = char_end,
                    whole_document_token_count = whole,
                )
            )
            previous_end = max(previous_end, char_end)
    if not batched or not out:
        return out
    token_counts = _count_all(count, [chunk.text for chunk in out])
    whole_counts = dict(zip((k for k, _ in owed), _count_all(count, [t for _, t in owed]) or ()))
    return [
        replace(
            chunk,
            token_count = token_counts[k],
            whole_document_token_count = whole_counts.get(k, token_counts[k]),
        )
        for k, chunk in enumerate(out)
    ]
