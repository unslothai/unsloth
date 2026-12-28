# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Explicit per-image (prompt, seed) jobs for batched generation; OOM backoff splits a chunk in half."""

from __future__ import annotations

import contextvars
import errno
import sys
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional

# Mirrors the route cap; longer lists are a client error, not an OOM.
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


# For batches valid only at admitted size: OOM raises instead of halving in generate().
_OOM_SPLIT_BLOCKED: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "unsloth_diffusion_oom_split_blocked", default = False
)


@contextmanager
def no_oom_split() -> Iterator[None]:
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
    if len(chunk) < 2:
        raise ValueError("cannot split a chunk of fewer than 2 jobs")
    mid = (len(chunk) + 1) // 2
    return chunk[:mid], chunk[mid:]


def uniform_prompt(chunk: list[tuple[str, int]]) -> Optional[str]:
    first = chunk[0][0]
    return first if all(p == first for p, _ in chunk) else None


def is_oom_error(exc: BaseException) -> bool:
    """Walks the cause chain since torch.compile wraps OOMs."""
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
    """RAM or page file exhaustion, not GPU OOM; match 1455 by number as Windows translates text."""
    seen = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, MemoryError) or getattr(cur, "winerror", None) == 1455:
            return True
        if isinstance(cur, OSError) and cur.errno == errno.ENOMEM:
            return True
        text = str(cur).lower()
        # "cannot allocate memory in static TLS block" ImportError is the loader, not RAM.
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


HOST_MEMORY_DETAIL = (
    "The computer ran out of memory (RAM plus page file), not the graphics card. Close other programs, or enlarge the "
    "page file on Windows, then try again."
)
# Below this Windows refuses memory to the card's driver too, which answers with any of these.
_COMMIT_EXHAUSTED_MIB = 2048
_COMMIT_EXHAUSTED_MARKS = ("out of memory", "resource already mapped", "cuda error: unknown error")


def ran_out_of_host_memory(exc: BaseException) -> bool:
    """For the text of a failed render: Windows can run out of memory to promise while the card has room."""
    if is_host_memory_error(exc):
        return True
    text = str(exc).lower()
    if "cumemhostalloc" in text:
        return True
    if sys.platform != "win32" or not any(mark in text for mark in _COMMIT_EXHAUSTED_MARKS):
        return False
    try:
        from .diffusion_fast_load import _commit_room_mib
        room = _commit_room_mib()
    except Exception:  # noqa: BLE001 - unreadable: the usual text
        return False
    return room is not None and room < _COMMIT_EXHAUSTED_MIB


class HostMemoryLoadError(RuntimeError):
    """A quantised part ran out of RAM: not treated as a miss, as the full-size fallback needs more RAM."""


def host_memory_load_error(
    model: Any,
    part: str,
    exc: BaseException,
    dense_gb: Optional[float] = None,
) -> HostMemoryLoadError:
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
