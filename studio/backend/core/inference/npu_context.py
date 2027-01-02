# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

from core.inference import npu_memory
from utils import host_memory

if TYPE_CHECKING:
    from core.inference.flm_files import FlmModelFiles
    from core.inference.npu_backend import NpuModel

logger = logging.getLogger(__name__)

_MIB = 1024 * 1024
_GIB = 1024 * _MIB
# Matches GGUF's _FIT_MIN_CTX.
DEFAULT_CONTEXT_LENGTH = 8192
# Matches GGUF's _APPLE_AUTO_CTX.
AUTO_CONTEXT_CEILING = 65536
# GGUF's _HOST_RAM_HEADROOM_MIB.
HOST_RAM_HEADROOM_MIB = 2048
CONTEXT_STEP = 1024
# FastFlowLM keeps K and V in bf16, for full-attention layers only.
_KV_BYTES = 2
# flm serve's prefix cache defaults (FastFlowLM 1.0.12), in host RAM.
_PREFIX_SLOTS = 8
_PREFIX_CACHE_MIB = 4096
# RAM besides the weights, measured on Strix Halo with FastFlowLM 1.0.17 after several unrelated long
# prompts: (fixed MiB, KiB per token). The mtp tag needs far more per token than its KV cache.
_MEASURED_RAM = {
    "qwen3.8-mtp:27b": (3660, 495),
    "qwen3.8-dflash2:27b": (3950, 64),
}
# Recurrent layers in hybrid models keep no KV.
_NO_KV_LAYER_TYPES = frozenset({"linear_attention", "conv", "mamba", "recurrent"})


@dataclass(frozen = True)
class ContextPlan:
    context_length: int
    # Largest token window that fits the budget (may be 0); None when it could not be priced.
    fits: Optional[int]


def _available_mib() -> Optional[int]:
    return host_memory.usable_host_ram_mib()


def _npu_window_gb() -> Optional[float]:
    return npu_memory.npu_memory_window_gb(npu_memory.system_ram_gb())


def _npu_window_bytes(weights: int) -> Optional[int]:
    window = _npu_window_gb()
    needed = npu_memory.npu_memory_needed_gb(weights / _GIB)
    if window is None or needed is None:
        return None
    return int((window - needed) * _GIB)


def _positive(config: dict, key: str) -> Optional[int]:
    value = config.get(key)
    return value if isinstance(value, int) and value > 0 else None


@dataclass(frozen = True)
class KvLayout:
    full_row_bytes: int
    sliding_row_bytes: int
    sliding_window: int
    minimum_capacity: int = 512

    def bytes_for(self, tokens: int) -> int:
        return (
            tokens * self.full_row_bytes + min(tokens, self.sliding_window) * self.sliding_row_bytes
        )


def _kv_layout(config_path: Optional[Path]) -> Optional[KvLayout]:
    if config_path is None:
        return None
    try:
        config: Any = json.loads(config_path.read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(config, dict):
        return None
    if isinstance(config.get("text_config"), dict):
        config = config["text_config"]
    layers = _positive(config, "num_hidden_layers")
    heads = _positive(config, "num_attention_heads")
    kv_heads = _positive(config, "num_key_value_heads") or heads
    head_dim = _positive(config, "head_dim")
    hidden = _positive(config, "hidden_size")
    if head_dim is None and hidden and heads:
        head_dim = hidden // heads
    if not (layers and kv_heads and head_dim):
        return None
    types = config.get("layer_types")
    interval = _positive(config, "full_attention_interval")
    window = _positive(config, "sliding_window") or 0
    pattern = _positive(config, "sliding_window_pattern")
    indices = config.get("full_attn_idxs")
    sliding = 0
    if isinstance(types, list) and len(types) == layers:
        # Gemma 4's trailing shared layers reuse buffers from the preceding layers.
        shared = _positive(config, "num_kv_shared_layers") or 0
        cached_types = types[: layers - shared] if shared < layers else types
        sliding = cached_types.count("sliding_attention") if window else 0
        layers = sum(kind not in _NO_KV_LAYER_TYPES for kind in cached_types) - sliding
    elif window and pattern:
        full = layers // pattern
        sliding, layers = layers - full, full
    elif isinstance(indices, list) and all(type(i) is int and 0 <= i < layers for i in indices):
        # LFM2 lists its attention layers; the others are convolutions.
        layers = len(set(indices))
    elif interval:
        layers //= interval
    if not (layers or sliding):
        return None
    global_heads = _positive(config, "num_global_key_value_heads") or kv_heads
    global_dim = _positive(config, "global_head_dim") or head_dim
    return KvLayout(
        full_row_bytes = layers * 2 * global_heads * global_dim * _KV_BYTES,
        sliding_row_bytes = sliding * 2 * kv_heads * head_dim * _KV_BYTES,
        sliding_window = window,
        minimum_capacity = 4096 if config.get("model_type") == "gemma4_text" else 512,
    )


def _cost(ctx: int, kv: KvLayout) -> int:
    # FLM 1.0.12 rounds the active allocation up; a saved prefix only holds the rows used.
    capacity = max(kv.minimum_capacity, 1 << (ctx - 1).bit_length())
    active = kv.bytes_for(capacity)
    prefix = min(_PREFIX_CACHE_MIB * _MIB, _PREFIX_SLOTS * kv.bytes_for(ctx))
    return active + prefix


def _measured_cost(checkpoint: str) -> Optional[Callable[[int], int]]:
    if checkpoint not in _MEASURED_RAM:
        return None
    fixed_mib, kib_per_token = _MEASURED_RAM[checkpoint]
    return lambda ctx: fixed_mib * _MIB + ctx * kib_per_token * 1024


def _largest_fitting(budget: int, cost: Callable[[int], int], ceiling: int) -> int:
    lo, hi = 0, ceiling
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if cost(mid) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return lo


def plan_context(
    model: NpuModel,
    files: Optional[FlmModelFiles],
    requested: Optional[int],
    speech_gb: float = 0.0,
) -> ContextPlan:
    """Call after releasing the previous model: this samples free RAM. ``speech_gb`` loads beside it."""
    limit = model.max_context_length
    requested = requested if requested and requested > 0 else None
    floor = min(DEFAULT_CONTEXT_LENGTH, limit or DEFAULT_CONTEXT_LENGTH)
    fits = None
    kv = _kv_layout(files.folder / "config.json" if files is not None else None)
    weights = max(files.total if files is not None else 0, int((model.size_gb or 0) * _GIB))
    available = _available_mib() if kv and weights else None
    weights += int(speech_gb * _GIB)
    if available is not None:
        budget = (available - HOST_RAM_HEADROOM_MIB) * _MIB - weights
        ceiling = limit or max(AUTO_CONTEXT_CEILING, requested or 0)

        def kv_cost(ctx: int) -> int:
            return _cost(ctx, kv)

        fits = _largest_fitting(budget, _measured_cost(model.checkpoint) or kv_cost, ceiling)
        window = _npu_window_bytes(weights)
        if window is not None:
            fits = _largest_fitting(window, kv_cost, fits)
    if requested is not None:
        ctx = min(requested, limit) if limit else requested
        if fits is not None and ctx > fits:
            logger.warning(
                "Context %d for %s is above the %d tokens free RAM is estimated to hold; "
                "FastFlowLM may fail to load it",
                ctx,
                model.id,
                fits,
            )
        return ContextPlan(ctx, fits)
    if fits is None:
        return ContextPlan(floor, None)
    # Round a RAM estimate down; an engine limit is exact (FastFlowLM's 16377).
    auto = fits if limit and fits >= limit else fits // CONTEXT_STEP * CONTEXT_STEP
    auto = min(auto, AUTO_CONTEXT_CEILING)
    return ContextPlan(max(floor, auto), fits)
