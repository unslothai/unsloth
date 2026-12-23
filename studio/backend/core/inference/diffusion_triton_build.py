# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Compile Triton kernels ahead of their first launch, on several threads (Triton compiles outside the GIL)."""

from __future__ import annotations

import types
from functools import partial
from typing import Any, Callable


class _BuildOnly:
    def __init__(self, kernel: Any) -> None:
        self._kernel = kernel

    def __getitem__(self, grid: tuple) -> Callable:
        return partial(self._kernel.warmup, grid = grid)


def compile_only(launch: Callable, kernels: Any) -> Callable:
    """A copy of ``launch`` whose ``_kernels()`` only compile: it builds the same binary, runs nothing and returns no
    data. A copy, because the source of ``launch`` is hashed into the keys of stored and shipped race results."""
    built = types.SimpleNamespace(
        **{k: _BuildOnly(v) if hasattr(v, "warmup") else v for k, v in vars(kernels).items()}
    )
    names = {**launch.__globals__, "_kernels": lambda: built}
    return types.FunctionType(launch.__code__, names, launch.__name__, launch.__defaults__)
