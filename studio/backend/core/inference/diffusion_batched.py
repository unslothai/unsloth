# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Explicit per-image (prompt, seed) jobs for batched generation; OOM backoff splits a chunk in half."""

from __future__ import annotations

import contextvars
import errno
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional

# Upper bound per call, mirroring the route cap; longer lists are a client error, not an OOM.
MAX_BATCH_IMAGES = 32

# JS safe-integer range so seeds round-trip through JSON recipes.
SEED_MASK = (1 << 53) - 1


def resolve_batch_jobs(
    *,
    prompt: str,
    prompts: Optional[list[str]],
    seed: Optional[int],
    seeds: Optional[list[int]],
    batch_size: int,
    draw_seed: Callable[[], int],
) -> tuple[list[tuple[str, int]], int]:
    """Builds (prompt, seed) jobs; seeds derive from the base unless given; bad input raises ValueError."""
    if prompts is not None:
        if not prompts or not all(isinstance(p, str) and p.strip() for p in prompts):
            raise ValueError("prompts must be a non-empty list of non-empty strings")
        if len(prompts) > MAX_BATCH_IMAGES:
            raise ValueError(f"prompts supports at most {MAX_BATCH_IMAGES} entries per call")
    if seeds is not None:
        if not seeds:
            raise ValueError("seeds must be a non-empty list of integers")
        if len(seeds) > MAX_BATCH_IMAGES:
            raise ValueError(f"seeds supports at most {MAX_BATCH_IMAGES} entries per call")
        seeds = [int(s) for s in seeds]
        if any(s < 0 or s > SEED_MASK for s in seeds):
            raise ValueError("every seed must be between 0 and 2**53 - 1 (JSON-safe)")
        if prompts is not None and len(seeds) != len(prompts):
            raise ValueError(
                f"prompts and seeds must have the same length "
                f"(got {len(prompts)} prompts, {len(seeds)} seeds)"
            )

    if prompts is not None:
        count = len(prompts)
    elif seeds is not None:
        count = len(seeds)
    else:
        count = max(1, int(batch_size))

    if seeds is not None:
        job_seeds = seeds
        base_seed = seeds[0]
    else:
        base_seed = int(seed) if seed is not None else int(draw_seed()) & SEED_MASK
        job_seeds = [(base_seed + i) & SEED_MASK for i in range(count)]

    job_prompts = prompts if prompts is not None else [prompt] * count
    return list(zip(job_prompts, job_seeds)), base_seed


def chunk_jobs(jobs: list[tuple[str, int]], batch_size: int) -> list[list[tuple[str, int]]]:
    if not jobs:
        return []
    per_forward = len(jobs) if batch_size <= 1 else min(int(batch_size), len(jobs))
    return [jobs[i : i + per_forward] for i in range(0, len(jobs), per_forward)]


# Set where a batch is valid only at its admitted size: an OOM raises instead of halving inside generate().
_OOM_SPLIT_BLOCKED: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "unsloth_diffusion_oom_split_blocked", default = False
)


@contextmanager
def no_oom_split() -> Iterator[None]:
    """Within this scope generate() raises a batch's OOM rather than retrying it as smaller chunks."""
    token = _OOM_SPLIT_BLOCKED.set(True)
    try:
        yield
    finally:
        _OOM_SPLIT_BLOCKED.reset(token)


def oom_split_blocked() -> bool:
    return _OOM_SPLIT_BLOCKED.get()


def split_chunk(
    chunk: list[tuple[str, int]],
) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    """Halve a chunk for OOM backoff (first half never smaller, down to singletons); raises under 2 jobs"""
    if len(chunk) < 2:
        raise ValueError("cannot split a chunk of fewer than 2 jobs")
    mid = (len(chunk) + 1) // 2
    return chunk[:mid], chunk[mid:]


def uniform_prompt(chunk: list[tuple[str, int]]) -> Optional[str]:
    """Returns the shared prompt when every job in the chunk uses it, so it encodes once; else None."""
    first = chunk[0][0]
    return first if all(p == first for p, _ in chunk) else None


def is_oom_error(exc: BaseException) -> bool:
    """Matches OOM by class name and message, walking the cause chain, since torch.compile wraps OOMs."""
    seen = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if any(klass.__name__.startswith("OutOfMemory") for klass in type(cur).__mro__):
            return True
        if "out of memory" in str(cur).lower():
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def is_host_memory_error(exc: BaseException) -> bool:
    """System RAM or the Windows page file ran out, never a GPU OOM. Match 1455 by number; Windows translates the text."""
    seen = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, MemoryError) or getattr(cur, "winerror", None) == 1455:
            return True
        if isinstance(cur, OSError) and cur.errno == errno.ENOMEM:
            return True
        text = str(cur).lower()
        # An ImportError "cannot allocate memory in static TLS block" is the loader, not RAM.
        if not isinstance(cur, ImportError) and any(
            mark in text
            for mark in (
                "os error 1455",
                "error code: <1455>",
                "paging file is too small",
                "defaultcpuallocator",
                "cannot allocate memory",
            )
        ):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


class HostMemoryLoadError(RuntimeError):
    """A quantised part ran out of system memory: raised instead of a miss, since the full-size fallback needs more."""


def host_memory_load_error(
    model: Any,
    part: str,
    exc: BaseException,
    dense_gb: Optional[float] = None,
) -> HostMemoryLoadError:
    """``model``: a name or a family."""
    from utils.native_path_leases import redact_native_paths

    name = getattr(model, "label", None) or getattr(model, "name", None) or model
    size = f" ({dense_gb:.0f} GB)" if dense_gb else ""
    return HostMemoryLoadError(
        f"{name} was not loaded because system memory (RAM plus page file) ran out while reading the quantized {part} "
        f"({redact_native_paths(str(exc)) or type(exc).__name__}): close other programs, enlarge the page file on "
        f"Windows, or pick a smaller model, then load it again. The full-size {part}{size} needs even more memory, so it "
        "was not downloaded or loaded instead."
    )


def card_memory_load_error(model: Any, part: str) -> RuntimeError:
    """For a user who chose Fast (no offloading): neither offloaded nor swapped for the full-size download."""
    name = getattr(model, "label", None) or getattr(model, "name", None) or model
    return RuntimeError(
        f"{name} was not loaded because the graphics card ran out of memory while reading the quantized {part}, and "
        "Memory is set to Fast, which keeps the whole model on the card: close other programs that use the card, or set "
        f"Memory to Auto, then load it again. The full-size {part} is even larger, so it was not downloaded."
    )


def raise_if_host_memory_error(exc: BaseException, model: Any, part: str) -> None:
    if isinstance(exc, HostMemoryLoadError):
        raise exc
    if is_host_memory_error(exc):
        raise host_memory_load_error(model, part, exc) from exc
