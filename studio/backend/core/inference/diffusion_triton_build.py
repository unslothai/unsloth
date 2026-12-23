# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Compile Triton kernels ahead of their first launch, on several threads (Triton compiles outside the GIL)."""

from __future__ import annotations

import contextlib
import threading
from functools import partial
from typing import Any, Callable, Iterator

_ONLY = threading.local()


def launcher(kernel: Any, grid: tuple) -> Callable:
    """``kernel[grid]``, or inside ``compile_only`` a call that builds the same binary and runs nothing."""
    return partial(kernel.warmup, grid = grid) if getattr(_ONLY, "on", False) else kernel[grid]


@contextlib.contextmanager
def compile_only() -> Iterator[None]:
    """This thread's kernel launches only compile. Their outputs hold no data."""
    was = getattr(_ONLY, "on", False)
    _ONLY.on = True
    try:
        yield
    finally:
        _ONLY.on = was
