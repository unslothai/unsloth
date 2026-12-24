# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Radeon: training may run its matmuls on hipBLASLt (unsloth_zoo.rocm_blas), a quantized model generates faster on rocBLAS."""

import functools

try:
    from unsloth_zoo.rocm_blas import generation_blas
except ImportError:  # older unsloth_zoo: nothing to switch
    generation_blas = None


def with_generation_blas(generate):
    """Wrap an Unsloth generate (keeps its name)."""
    if generation_blas is None:
        return generate

    @functools.wraps(generate)
    def wrapped(self, *args, **kwargs):
        with generation_blas():
            return generate(self, *args, **kwargs)

    return wrapped


if generation_blas is not None:
    generation_blas.wired = True  # unsloth_zoo then moves 4-bit training to hipBLASLt too
