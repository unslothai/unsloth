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


def _merge(
    pieces: list[_Piece], starts: list[int], max_tokens: int, overlap: int
) -> list[tuple[str, int, int]]:
    """Returns (chunk_text, char_start, char_end); starts[i] is pieces[i]'s page offset."""
    chunks: list[tuple[str, int, int]] = []
    buf: list[_Piece] = []
    buf_starts: list[int] = []
    buf_tok = 0

    def _flush() -> None:
        raw = "".join(piece.text for piece in buf)
        stripped = raw.strip()
        if not stripped:
            return
        lead = len(raw) - len(raw.lstrip())
        trail = len(raw) - len(raw.rstrip())
        start = buf_starts[0] + lead
        end = buf_starts[0] + len(raw) - trail
        chunks.append((stripped, start, end))

    for piece, start in zip(pieces, starts):
        # Reuse counts after the GGUF tokenizer's cache evicts earlier pieces.
        pt = piece.token_count
        if buf and buf_tok + pt > max_tokens:
            _flush()
            # Bound carry so carry + piece fits max_tokens, or the embedder overflows.
            carry_budget = min(overlap, max(0, max_tokens - pt))
            carry, carry_starts, run = [], [], 0
            for prev, prev_start in zip(reversed(buf), reversed(buf_starts)):
                if run + prev.token_count > carry_budget:
                    break
                carry.insert(0, prev)
                carry_starts.insert(0, prev_start)
                run += prev.token_count
            buf, buf_starts, buf_tok = carry, carry_starts, run
        buf.append(piece)
        buf_starts.append(start)
        buf_tok += pt
    if buf:
        _flush()
    return chunks


def _count_texts(count: TokenCounter, texts: list[str]) -> list[int]:
    return _count_all(count, texts) or [count(text) for text in texts]


def _fit_oversized_chunks(chunks: list[Chunk], max_tokens: int, count: TokenCounter) -> list[Chunk]:
    # A tokenizer can count the whole chunk above the sum of its pieces.
    pending = {chunk.chunk_index: chunk for chunk in chunks if chunk.token_count > max_tokens}
    if not pending:
        return chunks
    if max_tokens <= 0:
        raise ValueError("The chunk token limit must be positive.")

    from .embeddings import clip_many_to_limit

    def count_prefix(text: str) -> int:
        return count(text.rstrip())

    many = getattr(count, "many", None)
    if many is not None:
        count_prefix.many = lambda texts: many([text.rstrip() for text in texts])

    splits: dict[int, list[Chunk]] = {index: [] for index in pending}
    while pending:
        prefixes = clip_many_to_limit(
            [chunk.text for chunk in pending.values()], count_prefix, max_tokens
        )
        suffixes: dict[int, Chunk] = {}
        for (index, chunk), (prefix, clipped) in zip(pending.items(), prefixes):
            if not prefix:
                raise ValueError(f"Cannot fit text within the {max_tokens}-token chunk limit.")
            part = prefix.rstrip()
            splits[index].append(
                replace(
                    chunk,
                    text = part,
                    page_char_end = chunk.page_char_start + len(part),
                )
            )
            if clipped:
                remainder = chunk.text[len(prefix) :]
                suffix = remainder.lstrip()
                if suffix:
                    suffixes[index] = replace(
                        chunk,
                        text = suffix,
                        page_char_start = chunk.page_char_end - len(suffix),
                    )
        pending = suffixes

    counts = iter(_count_texts(count, [chunk.text for parts in splits.values() for chunk in parts]))
    for index, parts in splits.items():
        splits[index] = [replace(chunk, token_count = next(counts)) for chunk in parts]
    return [part for chunk in chunks for part in splits.get(chunk.chunk_index, (chunk,))]


def chunk_pages(
    pages: list[Page],
    *,
    max_tokens: int,
    overlap: int,
    count: TokenCounter,
    hard_token_limit: int | None = None,
) -> list[Chunk]:
    """Assemble around a token target, then repair chunks above a supplied input limit."""
    page_counts = _count_all(count, [page.text for page in pages])
    batched = page_counts is not None
    split = (
        _split_all([page.text for page in pages], page_counts, SEPARATORS, max_tokens, count)
        if batched
        else None
    )
    out: list[Chunk] = []
    for page_index, page in enumerate(pages):
        pieces = split[page_index] if batched else _split(page.text, SEPARATORS, max_tokens, count)
        starts: list[int] = []
        cursor = 0
        for piece in pieces:
            starts.append(cursor)
            cursor += len(piece.text)
        for text, char_start, char_end in _merge(pieces, starts, max_tokens, overlap):
            out.append(
                Chunk(
                    text = text,
                    token_count = 0,
                    page_number = page.page_number,
                    source_page_index = page_index,
                    chunk_index = len(out),
                    page_char_start = char_start,
                    page_char_end = char_end,
                )
            )

    counts = _count_texts(count, [chunk.text for chunk in out])
    out = [replace(chunk, token_count = tokens) for chunk, tokens in zip(out, counts)]
    if hard_token_limit is not None:
        out = _fit_oversized_chunks(out, hard_token_limit, count)
    owed: dict[int, str] = {}
    previous_page, previous_end = None, 0
    for index, chunk in enumerate(out):
        if chunk.source_page_index != previous_page:
            previous_page, previous_end = chunk.source_page_index, 0
        overlap = max(0, previous_end - chunk.page_char_start)
        unique = chunk.text[overlap:].lstrip("\r\n")
        if unique != chunk.text:
            owed[index] = unique
        previous_end = max(previous_end, chunk.page_char_end)

    whole_counts = dict(zip(owed, _count_texts(count, list(owed.values()))))
    return [
        replace(
            chunk,
            chunk_index = index,
            whole_document_token_count = whole_counts.get(index, chunk.token_count),
        )
        for index, chunk in enumerate(out)
    ]
