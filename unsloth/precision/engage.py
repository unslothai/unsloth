# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Proof that a requested low-precision path really ran (strict mode: UNSLOTH_STRICT_ENGAGE=1)."""

from __future__ import annotations

import contextlib
import os
import threading
import warnings
from typing import Dict

__all__ = [
    "EngagementError",
    "strict_engage",
    "record",
    "engaged",
    "require",
    "LOWP_GEMM_OPS",
    "LOWP_GEMM_CUSTOM_OPS",
    "count_lowp_gemms",
]

_ENV = "UNSLOTH_STRICT_ENGAGE"


class EngagementError(RuntimeError):
    """A requested feature silently fell back (strict mode)."""


def strict_engage() -> bool:
    return os.environ.get(_ENV, "0").strip().lower() in ("1", "true", "yes", "on")


def record(
    model,
    recipe: str,
    count: int,
    detail = None,
) -> None:
    try:
        table = getattr(model, "_unsloth_precision_engaged", None)
        if not isinstance(table, dict):
            table = {}
        table[recipe] = {
            "modules": int(count),
            **({"detail": detail} if detail is not None else {}),
        }
        model._unsloth_precision_engaged = table
    except Exception:
        pass


def engaged(model) -> Dict[str, dict]:
    return dict(getattr(model, "_unsloth_precision_engaged", None) or {})


def require(
    recipe: str,
    count: int,
    why: str = "",
) -> bool:
    """Count 0 raises under strict mode, otherwise returns False."""
    if count > 0:
        return True
    if strict_engage():
        raise EngagementError(
            f"Unsloth: {recipe} was requested but engaged on 0 modules"
            + (f" ({why})" if why else "")
            + f". {_ENV}=1 refuses silent fallbacks; unset it to train in the original precision."
        )
    return False


# Resolved lazily: absent aten ops are skipped.
LOWP_GEMM_OPS = ("_scaled_mm", "_scaled_mm_v2", "_scaled_grouped_mm", "_scaled_grouped_mm_v2")

# Dequantize-then-matmul ops are left out: they are not low-precision GEMMs.
LOWP_GEMM_CUSTOM_OPS = (
    "unsloth::nvfp4_qat_linear",
    "unsloth::fp8_block_matmul_triton",
    "unsloth::fp8_block_matmul_torchao",
    "unsloth::fp8_block_small_m_linear",
    "unsloth::fp8_lora_fwd",
    "unsloth::fp8_lora_dgrad",
    "unsloth::fp8_lora_first",
    "unsloth::fp8_lora_accum",
    "unsloth::int8_lora_mm",
    "unsloth::int8_lora_mm_lora",
    "unsloth::int8_lora_dgrad",
    "unsloth::int8_lora_dgrad_lora",
    "unsloth_zoo::mxfp4_ogs_moe",
    "fbgemm::f8f8bf16",
    "fbgemm::f8f8bf16_tensorwise",
    "fbgemm::f8f8bf16_rowwise",
    "fbgemm::f8f8bf16_blockwise",
    "fbgemm::f8f8bf16_cublas",
)

# Versioned dispatch names are counted under their public key, which stays stable across schema bumps.
_LOWP_GEMM_DISPATCH_ALIASES = {"unsloth::nvfp4_qat_linear_v2": "unsloth::nvfp4_qat_linear"}


# Per thread, like torch's dispatch-mode stack; a GEMM delegating to another counts once, at the outer one.
_STATE = threading.local()


def _active():
    active = getattr(_STATE, "active", None)
    if active is None:
        active = _STATE.active = []
    return active


def _inside():
    ids = getattr(_STATE, "inside", None)
    if ids is None:
        ids = _STATE.inside = set()
    return ids


_EAGER_UNDER_COUNTER_WARNED = False


def _warn_eager_under_counter(torch):
    # Before torch 2.9, Dynamo skips compiled code while any user dispatch mode is active.
    global _EAGER_UNDER_COUNTER_WARNED
    if _EAGER_UNDER_COUNTER_WARNED:
        return
    _EAGER_UNDER_COUNTER_WARNED = True
    warnings.warn(
        f"Unsloth: count_lowp_gemms() on torch {torch.__version__} runs torch.compile'd callables eagerly "
        "while counting (needs torch >= 2.9 to count compiled calls in place). Counts are exact for the "
        "eager path, not for the compiled kernels.",
        stacklevel = 3,
    )


def note_lowp_gemm(name):
    """Pass the returned ids to release_lowp_gemm after the call."""
    inside = _inside()
    entered = [id(counts) for counts in _active() if id(counts) not in inside]
    for counts in _active():
        if id(counts) in entered:
            counts[name] = counts.get(name, 0) + 1
    inside.update(entered)
    return entered


def release_lowp_gemm(entered):
    _inside().difference_update(entered)


@contextlib.contextmanager
def count_lowp_gemms():
    """On torch < 2.9, compiled callables run eagerly inside the counter."""
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    if not hasattr(TorchDispatchMode, "ignore_compile_internals"):
        _warn_eager_under_counter(torch)

    names = {}
    for name in LOWP_GEMM_OPS:
        if getattr(torch.ops.aten, name, None) is not None:
            names[f"aten::{name}"] = name
    for name in LOWP_GEMM_CUSTOM_OPS:
        names[name] = name
    for name, key in _LOWP_GEMM_DISPATCH_ALIASES.items():
        if key in LOWP_GEMM_CUSTOM_OPS:
            names[name] = key
    counts = {key: 0 for key in names.values()}

    class _Counter(TorchDispatchMode):
        # A plain mode breaks fullgraph; torch < 2.9 ignores this hook.
        @classmethod
        def ignore_compile_internals(cls):
            return True

        def __torch_dispatch__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            key = names.get(getattr(getattr(func, "_schema", None), "name", None))
            inside = _inside()
            if key is None or id(counts) in inside:
                return func(*args, **(kwargs or {}))
            counts[key] += 1
            inside.add(id(counts))
            try:
                return func(*args, **(kwargs or {}))
            finally:
                inside.discard(id(counts))

    _active().append(counts)
    try:
        with _Counter():
            yield counts
    finally:
        # By identity: nested counters start as equal dicts, and list.remove compares by value.
        active = _active()
        for i, entry in enumerate(active):
            if entry is counts:
                del active[i]
                break
        _inside().discard(id(counts))
