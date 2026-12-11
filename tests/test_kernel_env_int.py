# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import subprocess
import sys

import pytest

CASES = [
    ("unsloth.kernels.int8_lora", "_MIN_ROWS", "UNSLOTH_INT8_LORA_MIN_ROWS", 2048, False),
    ("unsloth.kernels.int8_lora", "MIN_HIDDEN", "UNSLOTH_INT8_LORA_MIN_HIDDEN", 2048, False),
    (
        "unsloth.kernels.int8_lora",
        "ROCM_MIN_HIDDEN",
        "UNSLOTH_INT8_LORA_ROCM_MIN_HIDDEN",
        2560,
        False,
    ),
    ("unsloth.kernels.fp8_lora", "_MIN_ROWS", "UNSLOTH_FP8_LORA_MIN_ROWS", 16, False),
    (
        "unsloth.kernels.fp8",
        "_FP8_CUBLAS_BLOCKWISE_MIN_M",
        "UNSLOTH_FP8_CUBLAS_BLOCKWISE_MIN_M",
        1024,
        True,
    ),
    ("unsloth.kernels.nf4_gemv", "GEMV_MAX_ROWS", "UNSLOTH_GEMV_MAX_ROWS", 4, True),
]


def _read(module, attr, var, value):
    env = dict(os.environ)
    # conftest sets this process-wide; a fresh interpreter must take the CPU
    # fallback route instead of inheriting the refusal.
    env.pop("UNSLOTH_DISABLE_CPU_FALLBACK", None)
    env[var] = value
    code = f"import importlib; print(getattr(importlib.import_module({module!r}), {attr!r}))"
    p = subprocess.run(
        [sys.executable, "-c", code], capture_output = True, text = True, env = env, timeout = 600
    )
    assert p.returncode == 0, p.stderr[-4000:]
    return int(p.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("module,attr,var,default,needs_triton", CASES, ids = [c[2] for c in CASES])
def test_empty_or_bad_env_falls_back(module, attr, var, default, needs_triton):
    if needs_triton:
        pytest.importorskip("triton")
    assert _read(module, attr, var, "") == default
    assert _read(module, attr, var, " nope ") == default
    assert _read(module, attr, var, " 7 ") == 7
