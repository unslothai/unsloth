from __future__ import annotations

import json
import logging
import math
import mmap
import os
import re
import struct
import time
import weakref
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor, wait
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from threading import Lock, RLock
from types import SimpleNamespace
from typing import Any, Callable, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ._omlx.shims import qwen4_gathered_prefill_route
from ._omlx.shims import (
    qwen4_text_mrope_broadcast as _broadcast_text_mrope_position_ids,
)

from ._omlx.ple_load_resources import register_ple_resource
from ._omlx.kv_roll import _roll_logical_prefix
from ._omlx.shims import _ladder_capacity
from ._omlx import row_exact_gemv, row_exact_qmv
from ._omlx.module_cache import stacked_weights
from ._omlx.shims import is_row_exact_armed, row_exact_verify

from ._omlx.shims import install_capacity_methods

from .cache import BatchKVCache, KVCache, QuantizedKVCache, dynamic_roll
from mlx_vlm.models.cache import ArraysCache
from mlx_vlm.speculative.cache_state import start_speculative_cache
from mlx_vlm.speculative.ops.linear import _target_verify_linear, _target_verify_linears
from mlx_vlm.models.qwen3_5.speculative_verifier import Qwen3_5BatchInvariantForward
from ..qwen3_5.language import LanguageModel as Qwen3_5LanguageModel
from ..qwen3_5.language import (
    Qwen3_5Attention,
    Qwen3_5GatedDeltaNet,
    _create_qwen3_5_attention_mask,
)
from ..qwen3_5 import language as q35_language
from ..qwen3_5_moe.language import Qwen3_5MoeSparseMoeBlock
from .config import ModelConfig, TextConfig
from .qsa_fast import (
    batched_causal_block_selection,
    contiguous_causal_gathered_qsa,
    contiguous_causal_gathered_qsa_decode,
    decode_block_selection_mask,
    masked_decode_sdpa,
    pool_completed_index_keys,
)
from . import attn_fused, hc_fused

logger = logging.getLogger(__name__)

# This package carries its own BatchKVCache class, which the stock-class
# capacity patch (#4312) does not reach.
install_capacity_methods(BatchKVCache)

_PLE_RUNTIME_MODEL_PATH: Path | None = None
_PLE_RUNTIME_MODE = "resident"
_HYPER_SPLIT_INDICES: dict[tuple[int, int], tuple[mx.array, mx.array]] = {}


def _rank_two_text_position_ids(
    position_ids: Optional[mx.array],
    length: int,
) -> bool:
    """True for missing or ``(1, length)`` text ids only; no plane comparison."""
    if position_ids is None:
        return True
    return (
        isinstance(position_ids, mx.array)
        and position_ids.ndim == 2
        and tuple(position_ids.shape) == (1, length)
    )


# Unsloth: Studio's speculative loops arm the row-exact verify (LanguageModel.__call__).
_ROW_EXACT_VERIFY = os.environ.get("UNSLOTH_MLX_QWEN4_ROW_EXACT", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)


def _row_exact_verify_armed() -> bool:
    """Inside an armed MTP verify whose rows must equal serial decode steps."""
    return is_row_exact_armed()


def _split_text_mrope_positions(
    position_ids: Optional[mx.array],
    batch: int,
    length: int,
    past_len: int,
) -> tuple[mx.array, mx.array]:
    """Indexer text ids vs rotary ids for the gathered QSA arms."""
    if position_ids is None:
        text_position_ids = mx.arange(
            past_len, past_len + length, dtype=mx.int32
        )[None]
        rotary_position_ids = mx.broadcast_to(
            text_position_ids,
            (3, batch, length),
        )
        return text_position_ids, rotary_position_ids
    if position_ids.ndim == 3:
        return position_ids[0], position_ids
    return position_ids, position_ids


@dataclass(frozen=True)
class Qwen4ExpMTPRuntime:
    """Lightning MTP construction decision for the next model load."""

    enabled: bool = False
    checkpoint_prefix: str | None = None


_MTP_RUNTIME = Qwen4ExpMTPRuntime()


@dataclass(frozen=True)
class _PLESpeculativeState:
    """PLE inputs needed to restore a partially accepted verify window."""

    history: mx.array
    input_ids: mx.array
    conv_state: mx.array
    conv_inputs: mx.array


def configure_mtp_runtime(
    model_path: str | Path,
    *,
    enabled: bool,
) -> Qwen4ExpMTPRuntime:
    """Detect and bind an embedded Qwen4 Lightning MTP checkpoint head."""
    global _MTP_RUNTIME

    checkpoint_prefix = None
    if enabled:
        from ._omlx.shims import _checkpoint_qwen4_mtp_weight_prefix

        checkpoint_prefix = _checkpoint_qwen4_mtp_weight_prefix(model_path)

    _MTP_RUNTIME = Qwen4ExpMTPRuntime(
        enabled=bool(enabled and checkpoint_prefix),
        checkpoint_prefix=checkpoint_prefix,
    )
    return _MTP_RUNTIME


def get_mtp_runtime() -> Qwen4ExpMTPRuntime:
    return _MTP_RUNTIME


def resolve_ple_runtime_mode(
    requested: str, *, checkpoint_bytes: int, physical_memory: int
) -> str:
    requested = requested.strip().lower()
    if requested == "ssd_mmap":
        requested = "mmap"
    if requested not in {"auto", "resident", "mmap"}:
        raise ValueError("Qwen4 PLE mode must be auto, resident, or mmap")
    if requested != "auto":
        return requested
    return "mmap" if checkpoint_bytes > physical_memory * 0.70 else "resident"


def configure_ple_runtime(model_path: str | Path, mode: str | None = None) -> str:
    """Bind same-directory PLE storage before Qwen4 model construction."""
    global _PLE_RUNTIME_MODEL_PATH, _PLE_RUNTIME_MODE

    compute_path = Path(model_path).expanduser().resolve()
    requested = mode or "auto"
    checkpoint_bytes = sum(
        path.stat().st_size
        for path in compute_path.glob("*.safetensors")
    )
    physical_memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    _PLE_RUNTIME_MODE = resolve_ple_runtime_mode(
        requested,
        checkpoint_bytes=checkpoint_bytes,
        physical_memory=physical_memory,
    )
    _PLE_RUNTIME_MODEL_PATH = compute_path
    return _PLE_RUNTIME_MODE


def get_ple_runtime_mode() -> str:
    return _PLE_RUNTIME_MODE


def _append_indexer_positions(
    cached: Optional[mx.array], position_ids: mx.array
) -> mx.array:
    if cached is None:
        return position_ids
    cached, position_ids = _promote_indexer_positions(cached, position_ids)
    return mx.concatenate([cached, position_ids], axis=-1)


def _promote_indexer_positions(
    cached: mx.array, position_ids: mx.array
) -> tuple[mx.array, mx.array]:
    """Broadcast 2-D text positions up to the other side's 3-D MRoPE rank."""
    if cached.ndim == 3 and position_ids.ndim == 2:
        position_ids = mx.broadcast_to(
            position_ids[None],
            (cached.shape[0], *position_ids.shape),
        )
    elif cached.ndim == 2 and position_ids.ndim == 3:
        cached = mx.broadcast_to(cached[None], (position_ids.shape[0], *cached.shape))
    elif cached.ndim != position_ids.ndim:
        raise ValueError(
            "QSA position IDs must be 2-D text positions or 3-D MRoPE positions, "
            f"got cached={cached.shape} and current={position_ids.shape}."
        )
    return cached, position_ids


class _QSAIndexerCache:
    """Capacity-backed raw and completed-block state shared by QSA caches.

    Raw keys and positions remain part of the public/persisted cache state.
    The normalized, RoPE-rotated block bank is deliberately ephemeral: state
    restore, row extraction/filtering, and rollback can rebuild it exactly from
    those raw tensors without changing the serialized cache schema.
    """

    index_step = 8192

    def _init_indexer_cache(self):
        self._index_keys = None
        self._index_position_ids = None
        self._index_offset = 0
        self._index_capacity_managed = True
        self._index_reserved_tokens = 0
        self._invalidate_pooled_indexer()

    def reserve_index_capacity(self, tokens: int) -> None:
        """Reserve a stepped prefill horizon; later growth uses plain steps."""

        self._index_reserved_tokens = max(0, int(tokens))

    @property
    def index_keys(self):
        if self._index_keys is None:
            return None
        return self._index_keys[:, : self._index_offset]

    @index_keys.setter
    def index_keys(self, value):
        self._index_keys = value
        self._index_offset = 0 if value is None else int(value.shape[1])
        self._index_capacity_managed = False
        self._invalidate_pooled_indexer()

    @property
    def index_position_ids(self):
        if self._index_position_ids is None:
            return None
        return self._index_position_ids[..., : self._index_offset]

    @index_position_ids.setter
    def index_position_ids(self, value):
        self._index_position_ids = value
        self._invalidate_pooled_indexer()

    def _restore_indexer_state(self, keys, position_ids):
        if (keys is None) != (position_ids is None):
            raise ValueError("QSA raw keys and positions must be restored together")
        if keys is not None and (
            keys.ndim != 3
            or position_ids.ndim not in {2, 3}
            or keys.shape[1] != position_ids.shape[-1]
        ):
            raise ValueError("Restored QSA raw keys and positions are misaligned")
        self._index_keys = keys
        self._index_position_ids = position_ids
        self._index_offset = 0 if keys is None else int(keys.shape[1])
        self._index_capacity_managed = False
        self._invalidate_pooled_indexer()

    @staticmethod
    def _growth_capacity(current: int, needed: int, step: int) -> int:
        stepped = ((needed + step - 1) // step) * step
        return max(stepped, 2 * current if current else step)

    def _next_capacity(
        self, current: int, needed: int, step: int, reserve: Optional[int] = None
    ) -> int:
        """Use reserved capacity when known, otherwise amortize growth."""
        if reserve is None:
            reserve = getattr(self, "_index_reserved_tokens", 0)
        if not reserve:
            return self._growth_capacity(current, needed, step)
        target = needed if current >= reserve else max(needed, reserve)
        return ((target + step - 1) // step) * step

    def _ensure_indexer_capacity(
        self,
        sample_keys: mx.array,
        sample_positions: mx.array,
        needed: int,
    ) -> None:
        if self._index_keys is None:
            current = 0
        else:
            current = min(
                int(self._index_keys.shape[1]),
                int(self._index_position_ids.shape[-1]),
            )
        if needed <= current:
            return
        if self._index_capacity_managed or self._index_reserved_tokens:
            capacity = self._next_capacity(current, needed, self.index_step)
        else:
            # The backing buffers belong to a restore/reconstruction caller, so
            # only round up to the step; never second-guess its sizing.
            capacity = (
                (needed + self.index_step - 1) // self.index_step
            ) * self.index_step
        new_keys = mx.zeros(
            (sample_keys.shape[0], capacity, sample_keys.shape[-1]),
            dtype=sample_keys.dtype,
        )
        if sample_positions.ndim == 3:
            position_shape = (
                sample_positions.shape[0],
                sample_positions.shape[1],
                capacity,
            )
        else:
            position_shape = (sample_positions.shape[0], capacity)
        new_positions = mx.zeros(position_shape, dtype=sample_positions.dtype)
        if self._index_keys is not None and self._index_offset:
            new_keys[:, : self._index_offset] = self._index_keys[
                :, : self._index_offset
            ]
            new_positions[..., : self._index_offset] = self._index_position_ids[
                ..., : self._index_offset
            ]
        self._index_keys = new_keys
        self._index_position_ids = new_positions
        self._index_capacity_managed = True

    def update_indexer(self, keys: mx.array, position_ids: mx.array):
        if keys.ndim != 3 or position_ids.ndim not in {2, 3}:
            raise ValueError("QSA index updates require [B,S,D] keys and positions")
        length = int(keys.shape[1])
        if position_ids.shape[-1] != length:
            raise ValueError("QSA index update keys and positions are misaligned")

        if self._index_position_ids is not None:
            if self._index_position_ids.ndim == 3 and position_ids.ndim == 2:
                position_ids = mx.broadcast_to(
                    position_ids[None],
                    (self._index_position_ids.shape[0], *position_ids.shape),
                )
            elif self._index_position_ids.ndim == 2 and position_ids.ndim == 3:
                # MRoPE promotion is rare. Collapse the old position backing to
                # its logical prefix so the capacity grow below creates a
                # writable three-coordinate allocation.
                old_positions = self._index_position_ids[
                    ..., : self._index_offset
                ]
                self._index_position_ids = mx.broadcast_to(
                    old_positions[None],
                    (position_ids.shape[0], *old_positions.shape),
                )
                self._index_capacity_managed = False
            elif self._index_position_ids.ndim != position_ids.ndim:
                raise ValueError("QSA position rank changed incompatibly")

        end = self._index_offset + length
        self._ensure_indexer_capacity(keys, position_ids, end)
        self._index_keys[:, self._index_offset : end] = keys
        self._index_position_ids[..., self._index_offset : end] = position_ids
        self._index_offset = end
        return self.index_keys, self.index_position_ids

    def _invalidate_pooled_indexer(self):
        self._pooled_index_keys = None
        self._pooled_index_offset = 0
        self._pooled_index_ratio = None
        self._pooled_index_tag = None

    def pooled_indexer_keys(
        self,
        compress_ratio: int,
        index_key_norm,
        apply_index_rope,
        *,
        cache_tag=None,
    ) -> mx.array:
        """Return the completed block bank, computing only its new suffix."""

        if self._index_keys is None or self._index_position_ids is None:
            raise ValueError("QSA pooled keys require raw indexer state")
        complete_blocks = self._index_offset // compress_ratio
        if (
            self._pooled_index_ratio != compress_ratio
            or self._pooled_index_tag is not cache_tag
            or self._pooled_index_offset > complete_blocks
        ):
            self._invalidate_pooled_indexer()
            self._pooled_index_ratio = compress_ratio
            self._pooled_index_tag = cache_tag

        start_block = self._pooled_index_offset
        if start_block < complete_blocks:
            new_pooled = pool_completed_index_keys(
                self.index_keys,
                self.index_position_ids,
                compress_ratio=compress_ratio,
                index_key_norm=index_key_norm,
                apply_index_rope=apply_index_rope,
                start_block=start_block,
                stop_block=complete_blocks,
            )
            current_capacity = (
                0
                if self._pooled_index_keys is None
                else int(self._pooled_index_keys.shape[1])
            )
            if complete_blocks > current_capacity:
                block_step = max(1, self.index_step // compress_ratio)
                reserved = getattr(self, "_index_reserved_tokens", 0)
                capacity = self._next_capacity(
                    current_capacity,
                    complete_blocks,
                    block_step,
                    reserve=(reserved // compress_ratio if reserved else 0),
                )
                new_buffer = mx.zeros(
                    (new_pooled.shape[0], capacity, new_pooled.shape[-1]),
                    dtype=new_pooled.dtype,
                )
                if self._pooled_index_keys is not None and start_block:
                    new_buffer[:, :start_block] = self._pooled_index_keys[
                        :, :start_block
                    ]
                self._pooled_index_keys = new_buffer
            self._pooled_index_keys[:, start_block:complete_blocks] = new_pooled
            self._pooled_index_offset = complete_blocks

        if self._pooled_index_keys is None:
            return mx.zeros(
                (self._index_keys.shape[0], 0, self._index_keys.shape[-1]),
                dtype=self._index_keys.dtype,
            )
        return self._pooled_index_keys[:, : self._pooled_index_offset]

    def _trim_indexer(self, length: int):
        self._index_offset = min(self._index_offset, max(0, int(length)))
        # Trim leaves completed prefix blocks intact; only re-pool the new tail.
        if self._pooled_index_keys is not None and self._pooled_index_ratio:
            self._pooled_index_offset = min(
                self._pooled_index_offset,
                self._index_offset // self._pooled_index_ratio,
            )
        else:
            self._invalidate_pooled_indexer()

    @property
    def indexer_nbytes(self):
        size = 0
        for array in (
            self._index_keys,
            self._index_position_ids,
            self._pooled_index_keys,
        ):
            if array is not None:
                size += array.nbytes
        return size


class QSAKVCache(_QSAIndexerCache, KVCache):
    """KV cache with the raw indexer keys and multimodal positions used by QSA."""

    _omlx_mtp_verify_attention_cache = True
    _omlx_mtp_batched_head_cache = True

    # Hybrid/TurboQuant caches do not currently expose a way to carry the
    # indexer's unprojected keys. Uniform quantization uses the specialized
    # QSAQuantizedKVCache below; other schemes leave this cache in float.
    preserve_auxiliary_kv_state = True
    step = 8192
    geometric_growth = True

    def __init__(self):
        super().__init__()
        self._init_indexer_cache()

    @property
    def state(self):
        if self.keys is None:
            return None, None, self.index_keys, self.index_position_ids
        return (
            self.keys[..., : self.offset, :],
            self.values[..., : self.offset, :],
            self.index_keys,
            self.index_position_ids,
        )

    @state.setter
    def state(self, value):
        self.keys, self.values, index_keys, index_position_ids = value
        self.offset = 0 if self.keys is None else self.keys.shape[2]
        self._geometric_capacity_managed = False
        self._restore_indexer_state(index_keys, index_position_ids)

    def trim(self, n):
        n = min(self.offset, n)
        super().trim(n)
        self._trim_indexer(self.offset)
        return n

    def extract(self, idx):
        cache = QSAKVCache()
        if self.keys is not None:
            cache.keys = mx.contiguous(
                self.keys[idx : idx + 1, :, : self.offset, :]
            )
            cache.values = mx.contiguous(
                self.values[idx : idx + 1, :, : self.offset, :]
            )
            cache.offset = self.offset
            cache._geometric_capacity_managed = False
        if self.index_keys is not None:
            index_keys = mx.contiguous(self.index_keys[idx : idx + 1])
            if self.index_position_ids.ndim == 3:
                index_position_ids = mx.contiguous(
                    self.index_position_ids[:, idx : idx + 1]
                )
            else:
                index_position_ids = mx.contiguous(
                    self.index_position_ids[idx : idx + 1]
                )
            cache._restore_indexer_state(index_keys, index_position_ids)
        return cache

    def filter(self, batch_indices):
        if self.keys is not None:
            self.keys = self.keys[batch_indices]
            self.values = self.values[batch_indices]
        if self.index_keys is not None:
            self.index_keys = self.index_keys[batch_indices]
            if self.index_position_ids.ndim == 3:
                self.index_position_ids = self.index_position_ids[:, batch_indices]
            else:
                self.index_position_ids = self.index_position_ids[batch_indices]

    def to_batch(self, left_padding):
        """Convert a singleton QSA cache without dropping indexer state."""

        batch = BatchQSAKVCache(left_padding)
        padding = mx.array(left_padding)
        if self.empty() and self.index_keys is None:
            return batch
        if padding.size != 1:
            raise ValueError(
                "A warm QSA cache can only seed one batch row, got "
                f"left_padding={padding.tolist()}"
            )
        pad = int(padding.item())
        if not self.empty():
            keys, values = self.state[:2]
            if pad:
                keys = mx.pad(keys, [(0, 0), (0, 0), (pad, 0), (0, 0)])
                values = mx.pad(values, [(0, 0), (0, 0), (pad, 0), (0, 0)])
            batch.kv_cache.state = (
                keys,
                values,
                mx.array([self.offset], dtype=mx.int32),
                padding.astype(mx.int32),
            )
        if self.index_keys is not None:
            index_keys = self.index_keys[:, : self.offset]
            positions = self.index_position_ids[..., : self.offset]
            if pad:
                index_keys = mx.pad(index_keys, [(0, 0), (pad, 0), (0, 0)])
                positions = mx.pad(
                    positions,
                    (
                        [(0, 0), (0, 0), (pad, 0)]
                        if positions.ndim == 3
                        else [(0, 0), (pad, 0)]
                    ),
                )
            batch.index_keys = index_keys
            batch.index_position_ids = positions
            batch.index_offset = index_keys.shape[1]
        return batch

    @classmethod
    def merge(cls, caches):
        return BatchQSAKVCache.merge(caches)

    def _kv_bytes_per_token(self) -> int:
        return (self.keys.nbytes + self.values.nbytes) // max(1, self.keys.shape[2])

    def _reserved_capacity(self, tokens: int) -> int:
        # One spare step keeps a short reply from copying the K/V buffers
        # right after prefill.
        return (-(-int(tokens) // self.step) + 1) * self.step

    def prefill_capacity_bytes(self, tokens: int) -> int:
        """Bytes ``reserve_prefill_capacity(tokens)`` would add."""
        if self.keys is None:
            return 0
        added = self._reserved_capacity(tokens) - self.keys.shape[2]
        return added * self._kv_bytes_per_token() if added > 0 else 0

    def prefill_spare_bytes(self) -> int:
        """Bytes of K/V capacity beyond the tokens written so far."""
        if self.keys is None:
            return 0
        return (self.keys.shape[2] - self.offset) * self._kv_bytes_per_token()

    def reserve_prefill_capacity(self, tokens: int) -> list:
        """Size K/V for a known prompt length in one allocation.

        Geometric regrowth leaves up to half the buffer unused and the old
        copy in the MLX pool. After a reservation the cache grows in plain
        steps, like the indexer. Returns the arrays to evaluate.
        """
        if not self.prefill_capacity_bytes(tokens):
            return []
        capacity = self._reserved_capacity(tokens)
        for name in ("keys", "values"):
            old = getattr(self, name)
            new = mx.zeros((*old.shape[:2], capacity, old.shape[3]), dtype=old.dtype)
            new[..., : self.offset, :] = old[..., : self.offset, :]
            setattr(self, name, new)
        self.geometric_growth = False
        return [self.keys, self.values]

    def to_quantized(self, group_size: int = 64, bits: int = 4):
        base = super().to_quantized(group_size=group_size, bits=bits)
        cache = QSAQuantizedKVCache(group_size=group_size, bits=bits)
        cache.keys = base.keys
        cache.values = base.values
        cache.offset = base.offset
        cache.index_keys = self.index_keys
        cache.index_position_ids = self.index_position_ids
        return cache

    @property
    def nbytes(self):
        return super().nbytes + self.indexer_nbytes


class _BatchPooledBank:
    """Completed QSA blocks of every row of a batch, each row anchored at its
    first real token: ``keys[i, j]`` pools row ``i``'s tokens ``ratio * j`` to
    ``ratio * j + ratio - 1`` counted from that token, exactly what a fresh
    singleton cache over the row pools.

    ``blocks[i]`` is row ``i``'s pooled watermark and ``tokens[i]`` a lower
    bound on its length, kept so a rollback can clamp the watermark on the
    host, as ``_QSAIndexerCache._trim_indexer`` does for a singleton. The
    owning indexer is held weakly (it also keeps deepcopy of the cache cheap).
    """

    __slots__ = ("keys", "blocks", "tokens", "ratio", "tag")

    def __init__(self, rows: int, ratio: int, tag: Any):
        self.keys = None
        self.blocks = [0] * rows
        self.tokens = [0] * rows
        self.ratio = ratio
        self.tag = None if tag is None else weakref.ref(tag)

    def owned_by(self, rows: int, ratio: int, tag: Any) -> bool:
        return (
            len(self.blocks) == rows
            and self.ratio == ratio
            and (self.tag is None if tag is None else self.tag is not None and self.tag() is tag)
        )

    def drop_tail(self, row: int, tokens: int) -> None:
        """Row ``row`` lost its last ``tokens`` tokens; keep only intact blocks."""
        self.tokens[row] = max(0, self.tokens[row] - int(tokens))
        self.blocks[row] = min(self.blocks[row], self.tokens[row] // self.ratio)

    def select(self, rows: list[int]) -> "_BatchPooledBank":
        kept = _BatchPooledBank(len(rows), self.ratio, None)
        kept.tag = self.tag
        kept.blocks = [self.blocks[row] for row in rows]
        kept.tokens = [self.tokens[row] for row in rows]
        if self.keys is not None and rows:
            kept.keys = self.keys[mx.array(rows, dtype=mx.int32)]
        return kept

    def join(self, other: Optional["_BatchPooledBank"], other_rows: int) -> "_BatchPooledBank":
        """This bank's rows followed by ``other``'s (or ``other_rows`` empty rows)."""
        if other is not None and not (
            other.ratio == self.ratio and other.tag is not None and self.tag is not None
            and other.tag() is self.tag()
        ):
            other = None
        joined = _BatchPooledBank(len(self.blocks) + other_rows, self.ratio, None)
        joined.tag = self.tag
        joined.blocks = self.blocks + (other.blocks if other else [0] * other_rows)
        joined.tokens = self.tokens + (other.tokens if other else [0] * other_rows)
        parts = [self.keys, None if other is None else other.keys]
        if any(part is not None for part in parts):
            width = max(int(part.shape[1]) for part in parts if part is not None)
            sample = next(part for part in parts if part is not None)
            padded = []
            for part, rows in zip(parts, (len(self.blocks), other_rows)):
                if part is None:
                    part = mx.zeros((rows, width, sample.shape[-1]), dtype=sample.dtype)
                elif part.shape[1] < width:
                    part = mx.pad(part, [(0, 0), (0, width - part.shape[1]), (0, 0)])
                padded.append(part)
            joined.keys = mx.concatenate(padded, axis=0)
        return joined


class BatchQSAKVCache:
    """Batch KV cache that keeps QSA raw keys and text/MRoPE positions aligned."""

    _omlx_mtp_batch_rollback_cache = True
    _omlx_mtp_verify_attention_cache = True

    # Completed-block bank of every row (_BatchPooledBank). The batched indexer
    # pools each row anchored at its first real token; the bank keeps those
    # blocks across steps so a step pools only the blocks it completes. It is
    # derived state, never serialized: every path that reassigns the raw bank
    # through the public setters drops it, and the paths that keep row content
    # in place (append, rollback, filter, extend, trim) carry or clamp it.
    _pooled_bank = None

    # The bank grows by this many blocks at a time.
    pooled_bank_step = 256

    # Raw keys and positions live in a buffer that grows on the batch KV
    # capacity ladder with this minimum grain, so an append writes in place.
    index_step = 1024

    # True while the backing buffers are wider than ``index_offset``.
    _index_capacity_managed = False

    def __init__(self, left_padding):
        self.kv_cache = BatchKVCache(left_padding)
        self.index_keys = None
        self.index_position_ids = None
        self.index_offset = 0

    # ``index_keys`` / ``index_position_ids`` behave as plain exact-width
    # attributes. Assigning either from outside (merge, state, cache restore,
    # tests) adopts the array as is and drops the bank; the methods below that
    # keep each row's content in place relative to its first real token write
    # the backing fields instead.
    @property
    def index_keys(self):
        keys = self._index_keys
        if keys is None or not self._index_capacity_managed:
            return keys
        return keys[:, : self.index_offset]

    @index_keys.setter
    def index_keys(self, value):
        self._release_index_capacity()
        self._index_keys = value
        self._pooled_bank = None

    @property
    def index_position_ids(self):
        positions = self._index_position_ids
        if positions is None or not self._index_capacity_managed:
            return positions
        return positions[..., : self.index_offset]

    @index_position_ids.setter
    def index_position_ids(self, value):
        self._release_index_capacity()
        self._index_position_ids = value
        self._pooled_bank = None

    def _release_index_capacity(self):
        """Cut a capacity buffer to its logical prefix before a plain set.

        Keys and positions are assigned one at a time, so the partner that is
        not assigned yet must already be exact-width.
        """
        if not self._index_capacity_managed:
            return
        self._index_capacity_managed = False
        self._index_keys = self._index_keys[:, : self.index_offset]
        self._index_position_ids = self._index_position_ids[..., : self.index_offset]

    def _adopt_index_capacity(self, keys, positions, length: int) -> None:
        """Take capacity buffers whose first ``length`` columns are the bank."""
        self._index_keys = keys
        self._index_position_ids = positions
        self._index_capacity_managed = True
        self.index_offset = length

    @property
    def keys(self):
        # Parent vector rollback uses this to select prepare/finalize, which
        # restore both the KV rows and their raw QSA indexer positions.
        return self.kv_cache.keys

    @property
    def values(self):
        return self.kv_cache.values

    @property
    def offset(self):
        return self.kv_cache.offset

    @property
    def _idx(self):
        # Parent attention/position code needs the physical padded cache width.
        return self.kv_cache._idx

    @property
    def left_padding(self):
        return self.kv_cache.left_padding

    def update_and_fetch(self, keys, values):
        return self.kv_cache.update_and_fetch(keys, values)

    def update_indexer(self, keys: mx.array, position_ids: mx.array):
        cached_keys = self.index_keys
        cached_positions = self.index_position_ids
        if cached_keys is None:
            self.index_keys = keys
            self.index_position_ids = position_ids
            self.index_offset = self.index_keys.shape[1]
            return self.index_keys, self.index_position_ids
        cached_positions, position_ids = _promote_indexer_positions(
            cached_positions, position_ids
        )
        if (
            cached_keys.dtype != keys.dtype
            or cached_positions.dtype != position_ids.dtype
        ):
            # concatenate promotes; blocks pooled at the old key dtype differ.
            bank = self._pooled_bank if cached_keys.dtype == keys.dtype else None
            self.index_keys = mx.concatenate([cached_keys, keys], axis=1)
            self.index_position_ids = mx.concatenate(
                [cached_positions, position_ids], axis=-1
            )
            self._pooled_bank = bank
            self.index_offset = self.index_keys.shape[1]
            return self.index_keys, self.index_position_ids

        # An append keeps every row's content in place: the bank stays.
        start = int(cached_keys.shape[1])
        end = start + int(keys.shape[1])
        if (
            not self._index_capacity_managed
            or cached_positions.shape[:-1] != self._index_position_ids.shape[:-1]
            or end > int(self._index_keys.shape[1])
        ):
            capacity = _ladder_capacity(end, self.index_step)
            new_keys = mx.zeros(
                (cached_keys.shape[0], capacity, cached_keys.shape[-1]),
                dtype=cached_keys.dtype,
            )
            new_positions = mx.zeros(
                (*cached_positions.shape[:-1], capacity),
                dtype=cached_positions.dtype,
            )
            if start:
                new_keys[:, :start] = cached_keys
                new_positions[..., :start] = cached_positions
            self._adopt_index_capacity(new_keys, new_positions, start)
        self._index_keys[:, start:end] = keys
        self._index_position_ids[..., start:end] = position_ids
        self.index_offset = end
        return self.index_keys, self.index_position_ids

    def prepare(self, **kwargs):
        right_padding = kwargs.get("right_padding")
        if right_padding is not None:
            # Rows whose last right_padding[i] columns finalize() will roll into
            # their left padding: speculative tokens a vector rollback rejects,
            # or the padding of a right-padded prompt that is appended in
            # between. Kept on the host for the bank.
            self._pending_right_padding = [int(value) for value in right_padding]
        self.kv_cache.prepare(**kwargs)

    def pooled_indexer_rows(
        self,
        paddings: list[int],
        compress_ratio: int,
        index_key_norm,
        apply_index_rope,
        *,
        cache_tag=None,
        rows: Optional[list[int]] = None,
    ) -> mx.array:
        """Completed-block bank ``[B, blocks, D]`` of every row (or ``rows``),
        row ``i``'s real tokens starting at column ``paddings[i]``: the blocks
        a fresh singleton cache over ``index_keys[i, paddings[i]:]`` would
        pool, left-aligned per row and zero past each row's own count. Only
        blocks completed since the previous call are pooled."""

        batch = int(self._index_keys.shape[0])
        bank = self._pooled_bank
        if bank is None or not bank.owned_by(batch, compress_ratio, cache_tag):
            bank = self._pooled_bank = _BatchPooledBank(batch, compress_ratio, cache_tag)
        positions = self.index_position_ids
        needed = 0
        for row in range(batch) if rows is None else rows:
            padding = paddings[row]
            tokens = self.index_offset - padding
            complete = tokens // compress_ratio
            needed = max(needed, complete)
            # The row only grew since the watermark was set, or a rollback
            # already clamped it; either way blocks below it are intact.
            start = min(bank.blocks[row], complete)
            bank.tokens[row] = tokens
            bank.blocks[row] = complete
            if start == complete:
                continue
            begin = padding + start * compress_ratio
            end = padding + complete * compress_ratio
            pooled = pool_completed_index_keys(
                self.index_keys[row : row + 1, begin:end],
                (
                    positions[:, row : row + 1, begin:end]
                    if positions.ndim == 3
                    else positions[row : row + 1, begin:end]
                ),
                compress_ratio=compress_ratio,
                index_key_norm=index_key_norm,
                apply_index_rope=apply_index_rope,
            )
            capacity = 0 if bank.keys is None else int(bank.keys.shape[1])
            if complete > capacity:
                step = self.pooled_bank_step
                grown = mx.zeros(
                    (batch, -(-complete // step) * step, pooled.shape[-1]),
                    dtype=pooled.dtype,
                )
                if capacity:
                    grown[:, :capacity] = bank.keys
                bank.keys = grown
            bank.keys[row : row + 1, start:complete] = pooled
        if bank.keys is None:
            return mx.zeros(
                (batch, 0, self._index_keys.shape[-1]), dtype=self._index_keys.dtype
            )
        return bank.keys[:, :needed]

    def row_pooled_indexer_keys(
        self,
        row: int,
        paddings: list[int],
        compress_ratio: int,
        index_key_norm,
        apply_index_rope,
        *,
        cache_tag=None,
    ) -> mx.array:
        """Row ``row``'s completed-block bank ``[1, blocks, D]`` (see
        :meth:`pooled_indexer_rows`)."""

        self.pooled_indexer_rows(
            paddings,
            compress_ratio,
            index_key_norm,
            apply_index_rope,
            cache_tag=cache_tag,
            rows=[row],
        )
        return self._pooled_bank.keys[row : row + 1, : self._pooled_bank.blocks[row]]

    def finalize(self):
        dropped = getattr(self, "_pending_right_padding", None)
        self._pending_right_padding = None
        if dropped is not None and self._pooled_bank is not None:
            # Each row's last dropped[i] columns leave it. Content before them
            # keeps its place relative to the row's first real token, so only
            # blocks reaching into them are pooled again.
            for row, tokens in enumerate(dropped):
                if tokens:
                    self._pooled_bank.drop_tail(row, tokens)
        right_padding = getattr(self.kv_cache, "_right_padding", None)
        self.kv_cache.finalize()
        if right_padding is None or self.index_keys is None:
            return
        # Rolling the right padding into the left keeps each row's content in
        # place relative to its first real token, so the bank stays. Only the
        # logical prefix rolls; a capacity buffer keeps its width.
        length = int(self.index_keys.shape[1])
        max_shift = max(right_padding.tolist())
        self._index_keys = _roll_logical_prefix(
            self._index_keys, right_padding, length, axis=1, max_shift=max_shift
        )
        if self._index_position_ids.ndim == 3:
            self._index_position_ids = _roll_logical_prefix(
                self._index_position_ids,
                right_padding[None],
                length,
                axis=2,
                max_shift=max_shift,
            )
        else:
            self._index_position_ids = _roll_logical_prefix(
                self._index_position_ids,
                right_padding,
                length,
                axis=1,
                max_shift=max_shift,
            )

    def make_mask(self, *args, **kwargs):
        return self.kv_cache.make_mask(*args, **kwargs)

    def filter(self, batch_indices):
        width_before = self.kv_cache._idx
        self.kv_cache.filter(batch_indices)
        # The KV bank drops the common left padding in place or by compacting.
        min_left = width_before - self.kv_cache._idx
        if self.index_keys is None:
            return
        kept = (
            batch_indices.tolist()
            if isinstance(batch_indices, mx.array)
            else list(batch_indices)
        )
        keys, positions = self.index_keys, self.index_position_ids
        width = self.index_offset
        length = width - min_left
        # Survivors are copied once, straight onto the ladder the next append
        # would regrow to.
        capacity = _ladder_capacity(length + 1, self.index_step)
        new_keys = mx.zeros((len(kept), capacity, keys.shape[-1]), keys.dtype)
        shape = list(positions.shape)
        shape[-2], shape[-1] = len(kept), capacity
        new_positions = mx.zeros(shape, dtype=positions.dtype)
        for row, old in enumerate(kept):
            new_keys[row : row + 1, :length] = keys[old : old + 1, min_left:width]
            new_positions[..., row : row + 1, :length] = positions[
                ..., old : old + 1, min_left:width
            ]
        self._adopt_index_capacity(new_keys, new_positions, length)
        # Banks are anchored at each row's first real token, so the min_left
        # shift leaves them valid; they follow their rows.
        if self._pooled_bank is not None:
            self._pooled_bank = self._pooled_bank.select(kept)

    @staticmethod
    def _pad_index(cache, target, sample_keys, sample_positions):
        length = (
            0
            if cache.index_keys is None
            else getattr(cache, "index_offset", cache.index_keys.shape[1])
        )
        if isinstance(length, mx.array):
            if length.size != 1:
                raise ValueError(
                    "QSA index length must be scalar after row normalization"
                )
            length = int(length.item())
        else:
            length = int(length)
        left = target - length
        if cache.index_keys is None:
            offset = cache.offset
            batch_size = offset.shape[0] if isinstance(offset, mx.array) else 1
            keys = mx.zeros(
                (batch_size, 0, sample_keys.shape[-1]),
                dtype=sample_keys.dtype,
            )
            if sample_positions.ndim == 3:
                positions = mx.zeros(
                    (sample_positions.shape[0], batch_size, 0),
                    dtype=sample_positions.dtype,
                )
            else:
                positions = mx.zeros(
                    (batch_size, 0), dtype=sample_positions.dtype
                )
        else:
            keys = cache.index_keys[:, :length]
            positions = cache.index_position_ids[..., :length]
            # Widen 2-D text positions to the join's widest rank before
            # padding (#3294 item 2): the runtime update path already
            # broadcasts text up to MRoPE in _append_indexer_positions; joins
            # must apply the same rule or the concatenate below sees ranks 2
            # and 3. Replicating across MRoPE channels matches runtime.
            if sample_positions.ndim == 3 and positions.ndim == 2:
                positions = mx.broadcast_to(
                    positions[None],
                    (sample_positions.shape[0], *positions.shape),
                )
        if left:
            keys = mx.pad(keys, [(0, 0), (left, 0), (0, 0)])
            positions = mx.pad(
                positions,
                (
                    [(0, 0), (0, 0), (left, 0)]
                    if positions.ndim == 3
                    else [(0, 0), (left, 0)]
                ),
            )
        return keys, positions

    def extend(self, other):
        if not isinstance(other, BatchQSAKVCache):
            raise TypeError(f"Cannot extend BatchQSAKVCache with {type(other)}")

        for cache in (self, other):
            if (cache.index_keys is None) != (cache.index_position_ids is None):
                raise ValueError("QSA raw keys and positions must be extended together")
            if cache.index_keys is None:
                if cache.kv_cache.size():
                    raise ValueError("Cannot extend QSA KV state without indexer state")
            elif cache.index_offset != cache.kv_cache.size():
                raise ValueError(
                    "QSA extend requires aligned KV and indexer widths, got "
                    f"kv={cache.kv_cache.size()} and indexer={cache.index_offset}"
                )

        sample_keys = (
            self.index_keys if self.index_keys is not None else other.index_keys
        )
        # Prefer the WIDEST position rank over "first non-None" (#3294 item
        # 2): promotion only widens, so a 2-D sample would strand a 3-D row
        # with nothing to promote to, and position_axis would be picked from
        # the wrong rank. Order-sensitive defect, so pick from both sides.
        self_positions = self.index_position_ids
        other_positions = other.index_position_ids
        if (
            self_positions is not None
            and other_positions is not None
            and self_positions.ndim != other_positions.ndim
        ):
            sample_positions = (
                other_positions if self_positions.ndim == 2 else self_positions
            )
        elif self_positions is not None:
            sample_positions = self_positions
        else:
            sample_positions = other_positions
        if sample_keys is None or sample_positions is None:
            self.kv_cache.extend(other.kv_cache)
            return
        target = max(self.index_offset, other.index_offset)
        left = self._pad_index(self, target, sample_keys, sample_positions)
        right = self._pad_index(other, target, sample_keys, sample_positions)
        position_axis = 1 if sample_positions.ndim == 3 else 0
        self.kv_cache.extend(other.kv_cache)
        if left[0].dtype == right[0].dtype and left[1].dtype == right[1].dtype:
            # Join straight onto the capacity ladder the next append would
            # regrow to, instead of an exact-width bank it copies again.
            rows = int(left[0].shape[0])
            capacity = _ladder_capacity(target + 1, self.index_step)
            index_keys = mx.zeros(
                (rows + int(right[0].shape[0]), capacity, left[0].shape[-1]),
                dtype=left[0].dtype,
            )
            shape = list(left[1].shape)
            shape[position_axis] += int(right[1].shape[position_axis])
            shape[-1] = capacity
            index_position_ids = mx.zeros(shape, dtype=left[1].dtype)
            index_keys[:rows, :target] = left[0]
            index_keys[rows:, :target] = right[0]
            index_position_ids[..., :rows, :target] = left[1]
            index_position_ids[..., rows:, :target] = right[1]
            self._adopt_index_capacity(index_keys, index_position_ids, target)
        else:
            # concatenate promotes; pooled blocks keep their own dtype.
            self._index_capacity_managed = False
            self._index_keys = mx.concatenate([left[0], right[0]], axis=0)
            self._index_position_ids = mx.concatenate(
                [left[1], right[1]], axis=position_axis
            )
            self.index_offset = target
        # Left-padding to the join width keeps every row's content in place
        # relative to its first real token, so both sides' banks stay valid.
        if self._pooled_bank is not None:
            self._pooled_bank = self._pooled_bank.join(
                other._pooled_bank, int(right[0].shape[0])
            )

    def extract(self, idx):
        cache = QSAKVCache()
        base = self.kv_cache.extract(idx)
        cache.keys, cache.values, cache.offset = base.keys, base.values, base.offset
        # Caller-sized copy, as in QSAKVCache.extract: its first append rounds
        # to one step instead of doubling the row.
        cache._geometric_capacity_managed = False
        if self.index_keys is not None:
            padding = int(self.left_padding[idx].item())
            cache.index_keys = mx.contiguous(
                self.index_keys[idx : idx + 1, padding : self.index_offset]
            )
            if self.index_position_ids.ndim == 3:
                cache.index_position_ids = mx.contiguous(
                    self.index_position_ids[
                        :, idx : idx + 1, padding : self.index_offset
                    ]
                )
            else:
                cache.index_position_ids = mx.contiguous(
                    self.index_position_ids[idx : idx + 1, padding : self.index_offset]
                )
        return cache

    @classmethod
    def merge(cls, caches):
        rows = []
        for cache in caches:
            if isinstance(cache, cls):
                batch_size = int(cache.offset.shape[0])
                if cache.kv_cache.keys is None:
                    if cache.index_keys is not None:
                        raise ValueError(
                            "Cannot merge a QSA batch with indexer state but no KV state"
                        )
                    rows.extend(QSAKVCache() for _ in range(batch_size))
                else:
                    rows.extend(cache.extract(idx) for idx in range(batch_size))
            elif isinstance(cache, QSAKVCache):
                rows.append(cache)
            else:
                raise TypeError(f"Cannot merge QSA cache with {type(cache)}")

        out = cls([0] * len(rows))
        if not rows:
            return out

        lengths = []
        for row in rows:
            kv_length = int(row.offset)
            if row.keys is None:
                if kv_length:
                    raise ValueError("QSA cache has a non-zero offset without KV state")
            elif kv_length > row.keys.shape[2]:
                raise ValueError("QSA cache offset exceeds its KV storage")

            if (row.index_keys is None) != (row.index_position_ids is None):
                raise ValueError("QSA raw keys and positions must be merged together")
            index_length = 0 if row.index_keys is None else row.index_keys.shape[1]
            if row.index_position_ids is not None and (
                row.index_position_ids.ndim not in {2, 3}
                or row.index_position_ids.shape[-1] != index_length
            ):
                raise ValueError("QSA raw keys and positions are misaligned")
            if index_length != kv_length:
                raise ValueError(
                    "QSA merge requires aligned KV and indexer lengths, got "
                    f"kv={kv_length} and indexer={index_length}"
                )
            lengths.append(index_length)

        out.kv_cache = BatchKVCache.merge(rows)
        sample = next((row for row in rows if row.index_keys is not None), None)
        if sample is None:
            return out
        # Pick the widest position rank across every cache, not the first
        # non-None sample (#3294 item 2): promotion only widens, so a 2-D
        # first sample would strand a 3-D row at concatenate time.
        widest_positions = sample.index_position_ids
        for row in rows:
            pos = row.index_position_ids
            if pos is not None and pos.ndim > widest_positions.ndim:
                widest_positions = pos
        target = out.kv_cache.size()
        if target != max(lengths):
            raise ValueError(
                "QSA merge produced different KV and indexer widths, got "
                f"kv={target} and indexer={max(lengths)}"
            )
        padded_rows = [
            cls._pad_index(
                row,
                target,
                sample.index_keys,
                widest_positions,
            )
            for row in rows
        ]
        out.index_keys = mx.concatenate([row[0] for row in padded_rows], axis=0)
        position_axis = 1 if widest_positions.ndim == 3 else 0
        out.index_position_ids = mx.concatenate(
            [row[1] for row in padded_rows], axis=position_axis
        )
        out.index_offset = target
        return out

    def size(self):
        return self.kv_cache.size()

    def empty(self):
        return self.kv_cache.empty()

    def is_trimmable(self):
        return self.kv_cache.is_trimmable()

    def trim(self, n):
        trimmed = self.kv_cache.trim(n)
        self.index_offset = max(0, self.index_offset - trimmed)
        if trimmed and self._pooled_bank is not None:
            for row in range(len(self._pooled_bank.blocks)):
                self._pooled_bank.drop_tail(row, trimmed)
        # Cut an exact-width bank like the singleton trim, or stale draft columns
        # desync the indexer from the KV. A capacity buffer is read via index_offset.
        if (
            trimmed
            and self._index_keys is not None
            and not self._index_capacity_managed
        ):
            self._index_keys = self._index_keys[:, : self.index_offset]
            self._index_position_ids = self._index_position_ids[
                ..., : self.index_offset
            ]
        return trimmed

    @property
    def state(self):
        return (
            self.kv_cache.state,
            (
                None
                if self.index_keys is None
                else self.index_keys[:, : self.index_offset]
            ),
            (
                None
                if self.index_position_ids is None
                else self.index_position_ids[..., : self.index_offset]
            ),
        )

    @state.setter
    def state(self, value):
        kv_state, self.index_keys, self.index_position_ids = value
        self.kv_cache.state = kv_state
        self.index_offset = 0 if self.index_keys is None else self.index_keys.shape[1]

    @property
    def nbytes(self):
        extra = 0
        if self._index_keys is not None:
            extra = self._index_keys.nbytes + self._index_position_ids.nbytes
        if self._pooled_bank is not None and self._pooled_bank.keys is not None:
            extra += self._pooled_bank.keys.nbytes
        return self.kv_cache.nbytes + extra


class QSAQuantizedKVCache(_QSAIndexerCache, QuantizedKVCache):
    """Uniformly quantized QSA cache that retains float indexer state."""

    preserve_auxiliary_kv_state = True
    step = 8192
    geometric_growth = True

    def __init__(self, group_size: int = 64, bits: int = 8):
        super().__init__(group_size=group_size, bits=bits)
        self._init_indexer_cache()

    @property
    def state(self):
        if self.keys is None:
            keys, values = None, None
        else:
            keys, values = super().state
        return keys, values, self.index_keys, self.index_position_ids

    @state.setter
    def state(self, value):
        self.keys, self.values, index_keys, index_position_ids = value
        self.offset = 0 if self.keys is None else self.keys[0].shape[2]
        self._geometric_capacity_managed = False
        self._restore_indexer_state(index_keys, index_position_ids)

    def trim(self, n):
        n = min(self.offset, n)
        super().trim(n)
        self._trim_indexer(self.offset)
        return n

    def extract(self, idx):
        cache = QSAQuantizedKVCache(self.group_size, self.bits)
        if self.keys is not None:
            cache.keys = tuple(
                mx.contiguous(x[idx : idx + 1, :, : self.offset, :])
                for x in self.keys
            )
            cache.values = tuple(
                mx.contiguous(x[idx : idx + 1, :, : self.offset, :])
                for x in self.values
            )
            cache.offset = self.offset
            cache._geometric_capacity_managed = False
        if self.index_keys is not None:
            index_keys = mx.contiguous(self.index_keys[idx : idx + 1])
            if self.index_position_ids.ndim == 3:
                index_position_ids = mx.contiguous(
                    self.index_position_ids[:, idx : idx + 1]
                )
            else:
                index_position_ids = mx.contiguous(
                    self.index_position_ids[idx : idx + 1]
                )
            cache._restore_indexer_state(index_keys, index_position_ids)
        return cache

    def filter(self, batch_indices):
        if self.keys is not None:
            self.keys = tuple(x[batch_indices] for x in self.keys)
            self.values = tuple(x[batch_indices] for x in self.values)
        if self.index_keys is not None:
            self.index_keys = self.index_keys[batch_indices]
            if self.index_position_ids.ndim == 3:
                self.index_position_ids = self.index_position_ids[:, batch_indices]
            else:
                self.index_position_ids = self.index_position_ids[batch_indices]

    @property
    def nbytes(self):
        size = 0 if self.keys is None else super().nbytes
        return size + self.indexer_nbytes


# Dispatch decoder layers' graphs to the GPU as they are built (decode and verify
# rows only) so the GPU executes earlier layers while the host builds later ones.
# The first _EAGER_DISPATCH_WARMUP layers commit one by one (the GPU starts as
# early as before and its queue fills), then every _EAGER_DISPATCH_EVERY-th
# layer: each commit costs ~20 us of host CPU, and the queued GPU work covers
# the host's build of the next group.
# Scheduling only: outputs are bit-identical.
_EAGER_DISPATCH = True
_EAGER_DISPATCH_MAX_ROWS = 64
_EAGER_DISPATCH_EVERY = 3
_EAGER_DISPATCH_WARMUP = 6
# The batched indexer keeps each row's completed-block bank across steps and
# pools only new blocks. Tests clear this to compare with fresh per-row caches.
_BATCH_ROW_BANKS_ENABLED = True
# Batched decode steps and Lightning MTP verify windows attend only each row's
# QSA-selected K/V with one gather and one SDPA. Tests set this to compare with
# the dense masked path.
_GATHERED_BATCH_DISABLED = False
# Decode is one query row and a verify window depth + 1; wider batched windows
# are prefill and keep the dense masked path.
_GATHERED_BATCH_MAX_QUERY = 16
# Set while a Lightning MTP one-row window runs the serial decode step: a verify
# forward never feeds prompt priming.
_MTP_ONE_ROW_STEP: ContextVar[bool] = ContextVar(
    "omlx_qwen4_mtp_one_row_step", default=False
)


def _fused_tile(rows: int) -> tuple[int, int, bool]:
    """(rows per threadgroup, columns per simdgroup, unrolled tile) of the
    grouped projection and ``o_proj`` launches; every tile gives each row its
    one-row bits. One row keeps stock ``qmv_fast``'s rolled loop with half its
    columns per simdgroup (more threadgroups stream the weights); verify rows
    take the unrolled tile inside ``unrolled_tile_ok``."""
    if rows == 1:
        return 1, 2, False
    return (2, 4, True) if rows % 2 == 0 else (1, 4, True)


class Qwen4ExpRMSNorm(nn.Module):
    """Qwen4 RMSNorm, whose checkpoint weights are centered at zero.

    ``cache_scale`` keeps the FP32 ``1 + weight`` built from the current weight
    array instead of two launches per call. Only for norms that ``mx.compile``
    never traces: a scale cached inside a trace would outlive it.
    """

    def __init__(
        self,
        dim: int,
        group_size: int | None = None,
        eps: float = 1e-6,
        cache_scale: bool = False,
    ):
        super().__init__()
        self.eps = eps
        self.group_size = group_size
        if group_size is not None and dim % group_size:
            raise ValueError(f"{dim=} must be divisible by {group_size=}")
        self.weight = mx.zeros(dim)
        # Plain attributes, not parameters: (weight the scale was built from, scale).
        self._cache_scale = cache_scale
        self._cached_scale = None

    def _scale(self) -> mx.array:
        weight = self.weight
        if not self._cache_scale:
            return 1.0 + weight.astype(mx.float32)
        cached = self._cached_scale
        if cached is None or cached[0] is not weight:
            # A reloaded weight is a new array; the old scale is dropped.
            cached = (weight, 1.0 + weight.astype(mx.float32))
            object.__setattr__(self, "_cached_scale", cached)
        return cached[1]

    def __call__(self, x: mx.array) -> mx.array:
        dtype = x.dtype
        scale = self._scale()
        if self.group_size is None:
            return mx.fast.rms_norm(x, scale, self.eps).astype(dtype)
        # rms_norm takes a 1-D weight, so a grouped norm cannot hand it the
        # per-group scale; normalise over the group axis and scale afterwards.
        # The scale stays fp32 -- rounding (1 + w) to bf16 costs half a ULP.
        y = x.astype(mx.float32).reshape(*x.shape[:-1], -1, self.group_size)
        y = mx.fast.rms_norm(y, None, self.eps) * scale.reshape(-1, self.group_size)
        return y.reshape(x.shape).astype(dtype)


class Qwen4ExpRMSNormGated(nn.Module):
    def __init__(self, dim: int, eps: float, activation: str):
        super().__init__()
        self.eps = eps
        self.activation = activation
        self.weight = mx.ones(dim)

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        dtype = x.dtype
        y = mx.fast.rms_norm(x, self.weight, self.eps).astype(mx.float32)
        gate = gate.astype(mx.float32)
        if self.activation == "sigmoid":
            gate = mx.sigmoid(gate)
        else:
            gate = nn.silu(gate)
        return (y * gate).astype(dtype)


class _Qwen4Verifier(Qwen3_5BatchInvariantForward):
    @staticmethod
    def _normalize_gated_delta_qk(layer, q, k):
        return layer._normalize_qk(q, k)


_VERIFIER = _Qwen4Verifier()


class Qwen4ExpGatedDeltaNet(Qwen3_5GatedDeltaNet):
    def __init__(self, config: TextConfig):
        super().__init__(config)
        self.norm = Qwen4ExpRMSNormGated(
            self.head_v_dim,
            eps=config.rms_norm_eps,
            activation=config.output_gate_type or config.hidden_act,
        )

    def _normalize_qk(self, q: mx.array, k: mx.array):
        # Transformers/FLA uses L2 normalization (epsilon after the sum),
        # followed by the usual 1/sqrt(head_dim) query scaling.
        scale = q.shape[-1] ** -0.5
        q = q * mx.rsqrt(mx.sum(mx.square(q), axis=-1, keepdims=True) + 1e-6)
        k = k * mx.rsqrt(mx.sum(mx.square(k), axis=-1, keepdims=True) + 1e-6)
        return q * scale, k


class Qwen4ExpQSAIndexer(nn.Module):
    """Select compressed key blocks using Qwen Sparse Attention scores."""

    def __init__(self, config: TextConfig, rotary_emb):
        super().__init__()
        self.n_heads = config.indexer_n_heads
        self.kv_heads = config.indexer_kv_heads
        self.head_dim = config.indexer_head_dim
        self.token_budget = config.indexer_budget
        self.compress_ratio = config.indexer_compress_ratio
        self.block_topk = self.token_budget // self.compress_ratio
        self.rotary_emb = rotary_emb
        self.index_qk_proj = nn.Linear(
            config.hidden_size,
            (self.n_heads + self.kv_heads) * self.head_dim,
            bias=False,
        )
        self.q_layernorm = Qwen4ExpRMSNorm(
            self.head_dim, eps=config.rms_norm_eps, cache_scale=True
        )
        self.k_layernorm = Qwen4ExpRMSNorm(
            self.head_dim, eps=config.rms_norm_eps, cache_scale=True
        )

    @staticmethod
    def _default_position_ids(batch: int, start: int, length: int):
        if isinstance(start, mx.array) and start.ndim == 1:
            return mx.maximum(start[:batch], 0)[:, None] + mx.arange(
                length, dtype=mx.int32
            )[None, :]
        positions = mx.arange(start, start + length, dtype=mx.int32)
        return mx.broadcast_to(positions[None], (batch, length))

    def _apply_rope(self, x: mx.array, position_ids: mx.array) -> mx.array:
        # MRoPE's helper applies the same partial rotary transform to both
        # operands, so use a throwaway second operand for indexer-only states.
        rotated, _ = self.rotary_emb.apply_rotary(x, x, position_ids, unsqueeze_dim=1)
        return rotated

    def __call__(
        self,
        hidden_states: mx.array,
        cache: Optional[QSAKVCache],
        position_ids: Optional[mx.array],
        target_verify: bool = False,
    ) -> Optional[mx.array]:
        projected = (
            _target_verify_linear(self.index_qk_proj, hidden_states)
            if target_verify
            else self.index_qk_proj(hidden_states)
        )
        return self.from_projected(projected, cache, position_ids)

    def from_projected(
        self,
        qk: mx.array,
        cache: Optional[QSAKVCache],
        position_ids: Optional[mx.array],
    ) -> Optional[mx.array]:
        batch, seq_len, _ = qk.shape
        past_len = cache.offset if cache is not None else 0
        if position_ids is None:
            position_ids = self._default_position_ids(batch, past_len, seq_len)

        if (
            isinstance(cache, BatchQSAKVCache)
            and (cache.index_offset + seq_len) // self.compress_ratio > self.block_topk
        ):
            # Block pooling is anchored at each request's first real token,
            # not at column zero of the left-padded batch.
            paddings = cache.left_padding.tolist()
            if (
                _BATCH_ROW_BANKS_ENABLED
                and cache.index_keys is not None
                and cache.index_keys.dtype == qk.dtype
                and cache.index_offset == cache._idx
                and max(paddings) <= cache.index_offset
            ):
                # Every row already has its first real token in the bank.
                return self._batch_row_masks(qk, cache, position_ids, paddings)
            row_masks = []
            key_length = cache.index_offset + seq_len
            for i, padding in enumerate(paddings):
                input_padding = min(seq_len, max(0, padding - cache.index_offset))
                width = max(0, key_length - padding)
                if input_padding == seq_len:
                    row_masks.append(
                        mx.zeros((1, 1, seq_len, key_length), dtype=mx.bool_)
                    )
                    continue
                row_cache = QSAKVCache()
                row_cache.offset = max(0, cache.index_offset - padding)
                if cache.index_keys is not None:
                    row_cache.index_keys = cache.index_keys[
                        i : i + 1, padding : cache.index_offset
                    ]
                    positions = cache.index_position_ids
                    row_cache.index_position_ids = (
                        positions[:, i : i + 1, padding : cache.index_offset]
                        if positions.ndim == 3
                        else positions[i : i + 1, padding : cache.index_offset]
                    )
                row_positions = (
                    position_ids[:, i : i + 1, input_padding:]
                    if position_ids.ndim == 3
                    else position_ids[i : i + 1, input_padding:]
                )
                row_mask = self.from_projected(
                    qk[i : i + 1, input_padding:], row_cache, row_positions
                )
                if row_mask is None:
                    ends = (
                        width
                        - (seq_len - input_padding)
                        + mx.arange(seq_len - input_padding)
                        + 1
                    )
                    row_mask = (mx.arange(width)[None, :] < ends[:, None])[None, None]
                row_masks.append(
                    mx.pad(row_mask, [(0, 0), (0, 0), (input_padding, 0), (padding, 0)])
                )
            raw_keys = qk.reshape(
                batch, seq_len, self.n_heads + self.kv_heads, self.head_dim
            )
            cache.update_indexer(
                raw_keys[:, :, self.n_heads :].squeeze(2), position_ids
            )
            return mx.concatenate(row_masks, axis=0)

        qk = qk.reshape(batch, seq_len, self.n_heads + self.kv_heads, self.head_dim)
        query = qk[:, :, : self.n_heads]
        raw_keys = qk[:, :, self.n_heads :].squeeze(2)
        query = self.q_layernorm(query).transpose(0, 2, 1, 3)

        if cache is not None:
            raw_keys, full_position_ids = cache.update_indexer(raw_keys, position_ids)
        else:
            full_position_ids = position_ids

        key_len = raw_keys.shape[1]
        if isinstance(past_len, mx.array):
            # Batched rows carry per-row KV offsets, but the indexer cache is
            # left-padded to one width; the masks below need aligned-column
            # scalars or the (batch,) offsets broadcast into the seq axis.
            past_len = key_len - seq_len
        max_complete_blocks = key_len // self.compress_ratio
        if max_complete_blocks <= self.block_topk:
            return None

        query = self._apply_rope(query, position_ids)
        if cache is not None and hasattr(cache, "pooled_indexer_keys"):
            pooled_keys = cache.pooled_indexer_keys(
                self.compress_ratio,
                self.k_layernorm,
                self._apply_rope,
                cache_tag=self,
            )
        else:
            pooled_keys = pool_completed_index_keys(
                raw_keys,
                full_position_ids,
                compress_ratio=self.compress_ratio,
                index_key_norm=self.k_layernorm,
                apply_index_rope=self._apply_rope,
            )
        return self._pooled_selection_mask(query, pooled_keys, past_len, key_len)

    def _pooled_selection_mask(
        self,
        query: mx.array,
        pooled_keys: mx.array,
        past_len: int,
        key_len: int,
    ) -> mx.array:
        """Selection mask of normalized, rotated ``query`` ``[B, heads, L, D]``
        against the completed-block bank ``[B, blocks, D]`` of ``key_len`` keys."""

        batch, _, seq_len, _ = query.shape
        pooled_keys = mx.expand_dims(pooled_keys, axis=1)
        # Score in float32, as the reference does: which blocks win is a discrete
        # choice, and rounding the products flips the ones near the cut-off.
        scores = query.astype(mx.float32) @ pooled_keys.astype(mx.float32).transpose(
            0, 1, 3, 2
        )
        if batch == 1 and seq_len == 1 and past_len == key_len - 1:
            return self.aligned_row_mask(scores, key_len)
        return self._selection_mask(
            scores, past_len, key_len, key_len // self.compress_ratio
        )

    def _batch_row_masks(
        self,
        qk: mx.array,
        cache: "BatchQSAKVCache",
        position_ids: mx.array,
        paddings: list[int],
    ) -> mx.array:
        """The per-row masks of the batched branch below, from each row's
        persistent completed-block bank instead of a fresh singleton cache.

        Appending first and then reading row ``i`` at ``padding:`` sees exactly
        the keys and positions the fresh row cache held after its own append,
        and the bank pools the same blocks, so each mask is the same.
        """

        batch, seq_len, _ = qk.shape
        qk = qk.reshape(batch, seq_len, self.n_heads + self.kv_heads, self.head_dim)
        cache.update_indexer(qk[:, :, self.n_heads :].squeeze(2), position_ids)
        key_length = cache.index_offset
        row_masks = []
        for i, padding in enumerate(paddings):
            width = key_length - padding
            if width // self.compress_ratio <= self.block_topk:
                ends = width - seq_len + mx.arange(seq_len) + 1
                row_mask = (mx.arange(width)[None, :] < ends[:, None])[None, None]
            else:
                query = self.q_layernorm(qk[i : i + 1, :, : self.n_heads]).transpose(
                    0, 2, 1, 3
                )
                query = self._apply_rope(
                    query,
                    (
                        position_ids[:, i : i + 1]
                        if position_ids.ndim == 3
                        else position_ids[i : i + 1]
                    ),
                )
                pooled_keys = cache.row_pooled_indexer_keys(
                    i,
                    paddings,
                    self.compress_ratio,
                    self.k_layernorm,
                    self._apply_rope,
                    cache_tag=self,
                )
                row_mask = self._pooled_selection_mask(
                    query, pooled_keys, width - seq_len, width
                )
            row_masks.append(mx.pad(row_mask, [(0, 0), (0, 0), (0, 0), (padding, 0)]))
        return mx.concatenate(row_masks, axis=0)

    def aligned_row_mask(self, scores: mx.array, key_len: int) -> mx.array:
        """Token mask of one batch-one row whose query is the last of its
        ``key_len`` keys, from its FP32 head scores ``[1, heads, 1, blocks]``."""
        # Every complete block is causal and the sparse arm is active, so the
        # mask is the winning blocks plus the incomplete tail -- one launch
        # for the ops of _selection_mask.
        decode_mask = decode_block_selection_mask(
            scores,
            head_dim=self.head_dim,
            key_tokens=key_len,
            compress_ratio=self.compress_ratio,
            block_topk=self.block_topk,
        )
        if decode_mask is not None:
            return decode_mask
        return self._selection_mask(
            scores, key_len - 1, key_len, key_len // self.compress_ratio
        )

    def _selection_mask(
        self,
        scores: mx.array,
        past_len: int,
        key_len: int,
        max_complete_blocks: int,
    ) -> mx.array:
        batch, _, seq_len, _ = scores.shape
        complete_key_len = max_complete_blocks * self.compress_ratio
        scores = mx.sum(mx.maximum(scores, 0), axis=1)
        scores = scores / math.sqrt(self.head_dim)

        query_ends = past_len + mx.arange(seq_len) + 1
        complete_counts = query_ends // self.compress_ratio
        valid_blocks = (
            mx.arange(max_complete_blocks)[None, None, :]
            < complete_counts[None, :, None]
        )
        scores = mx.where(valid_blocks, scores, -mx.inf)
        selected_blocks = mx.argpartition(scores, kth=-self.block_topk, axis=-1)[
            ..., -self.block_topk :
        ]

        # Mark the winners on the block axis and widen that to tokens. Comparing
        # every token against every pick costs seq_len * key_len * block_topk
        # bytes per prefill step -- 12 GB per sparse layer at a 12k prompt --
        # against seq_len * key_len here.
        block_hits = mx.put_along_axis(
            mx.zeros((batch, seq_len, max_complete_blocks), dtype=mx.bool_),
            selected_blocks,
            mx.array(True),
            axis=-1,
        )
        selected_tokens = mx.repeat(block_hits, self.compress_ratio, axis=-1)
        if complete_key_len < key_len:
            selected_tokens = mx.concatenate(
                [
                    selected_tokens,
                    mx.zeros(
                        (batch, seq_len, key_len - complete_key_len), dtype=mx.bool_
                    ),
                ],
                axis=-1,
            )

        token_indices = mx.arange(key_len)
        tail_starts = complete_counts * self.compress_ratio
        tail = (token_indices[None, None, :] >= tail_starts[None, :, None]) & (
            token_indices[None, None, :] < query_ends[None, :, None]
        )
        causal = token_indices[None, None, :] < query_ends[None, :, None]
        use_sparse = complete_counts > self.block_topk
        selected_tokens = mx.where(
            use_sparse[None, :, None], selected_tokens | tail, causal
        )
        return selected_tokens[:, None]


class Qwen4ExpAttention(Qwen3_5Attention):
    def __init__(self, config: TextConfig):
        super().__init__(config)
        self.q_norm = Qwen4ExpRMSNorm(
            self.head_dim, eps=config.rms_norm_eps, cache_scale=True
        )
        self.k_norm = Qwen4ExpRMSNorm(
            self.head_dim, eps=config.rms_norm_eps, cache_scale=True
        )
        self.indexer = Qwen4ExpQSAIndexer(config, self.rotary_emb)

    @staticmethod
    def _batch_one_text_position_ids(
        position_ids: Optional[mx.array],
        length: int,
    ) -> bool:
        """Accept absent, 2-D text, or broadcast-identical 3-D text mRoPE."""

        return _broadcast_text_mrope_position_ids(position_ids, length)

    def _gathered_text_prefill_eligible(
        self,
        x: mx.array,
        mask: Optional[mx.array],
        cache: Optional[Any],
        position_ids: Optional[mx.array],
        position_embeddings: Optional[tuple[mx.array, mx.array]],
        target_verify: bool,
    ) -> bool:
        """Fail closed outside the proven contiguous batch-one text shape."""

        causal_mask = mask is None or (isinstance(mask, str) and mask == "causal")
        if not (
            x.ndim == 3
            and x.shape[0] == 1
            and causal_mask
            and type(cache) is QSAKVCache
            and isinstance(cache.offset, int)
            and position_embeddings is None
            and not target_verify
            and qwen4_gathered_prefill_route(
                x.shape[1], cache.offset, self.indexer.token_budget
            )
        ):
            return False
        # Last: rank-three positions are compared on the host (a GPU sync),
        # which one-row decode steps, never routed here, must not pay.
        return self._batch_one_text_position_ids(position_ids, x.shape[1])

    def _gathered_text_decode_eligible(
        self,
        x: mx.array,
        mask: Optional[mx.array],
        cache: Optional[Any],
        position_ids: Optional[mx.array],
        position_embeddings: Optional[tuple[mx.array, mx.array]],
        target_verify: bool,
    ) -> bool:
        """Fail closed outside scalar-offset batch-one text decode.

        Prefill may accept broadcast-identical 3-D text mRoPE. Decode keeps
        the 2-D / absent predicate until that arm has its own numerical
        parity coverage.
        """

        causal_mask = mask is None or (isinstance(mask, str) and mask == "causal")
        if not (
            x.ndim == 3
            and x.shape[:2] == (1, 1)
            and causal_mask
            and type(cache) is QSAKVCache
            and isinstance(cache.offset, int)
            and position_embeddings is None
            and not target_verify
            and (
                position_ids is None
                or (
                    position_ids.ndim == 2
                    and tuple(position_ids.shape) == (1, 1)
                )
            )
        ):
            return False

        # A restored/foreign cache without aligned auxiliary indexer state must
        # stay on the official path.  The gathered arm cannot safely discover
        # that mismatch after it has appended the new main K/V row.
        if cache.offset:
            if cache.index_keys is None or cache.index_position_ids is None:
                return False
            if (
                cache.index_keys.shape[1] != cache.offset
                or cache.index_position_ids.shape[-1] != cache.offset
            ):
                return False

        prospective_blocks = (cache.offset + 1) // self.indexer.compress_ratio
        return prospective_blocks > self.indexer.block_topk

    def _gathered_text_verify_eligible(
        self,
        x: mx.array,
        mask: Optional[mx.array],
        cache: Optional[Any],
        position_ids: Optional[mx.array],
        position_embeddings: Optional[tuple[mx.array, mx.array]],
        target_verify: bool,
    ) -> bool:
        """Lightning MTP verify rows (batch-one text, rank-two positions, aligned
        indexer) attend only the selected blocks; rollback is unaffected."""

        if not target_verify:
            return False
        causal_mask = mask is None or (isinstance(mask, str) and mask == "causal")
        if not (
            x.ndim == 3
            and x.shape[0] == 1
            and x.shape[1] > 1
            and causal_mask
            and type(cache) is QSAKVCache
            and isinstance(cache.offset, int)
            and position_embeddings is None
            and _rank_two_text_position_ids(position_ids, x.shape[1])
        ):
            return False
        if cache.offset:
            if cache.index_keys is None or cache.index_position_ids is None:
                return False
            if (
                cache.index_keys.shape[1] != cache.offset
                or cache.index_position_ids.shape[-1] != cache.offset
            ):
                return False
        return cache.offset + x.shape[1] > self.indexer.token_budget

    def _gathered_text_prefill(
        self,
        x: mx.array,
        cache: QSAKVCache,
        position_ids: Optional[mx.array] = None,
        target_verify: bool = False,
    ) -> mx.array:
        """Project once, append both caches, and attend only to selected K/V."""

        batch, length, _ = x.shape
        q_proj_output, keys, values = (
            _target_verify_linears((self.q_proj, self.k_proj, self.v_proj), x)
            if target_verify
            else tuple(
                projection(x) for projection in (self.q_proj, self.k_proj, self.v_proj)
            )
        )
        past_len = cache.offset
        text_position_ids, rotary_position_ids = _split_text_mrope_positions(
            position_ids, batch, length, past_len
        )
        queries, keys, values, gate, _ = self._prepare_projected_qkv(
            q_proj_output, keys, values, cache, rotary_position_ids, None, None
        )

        projected = (
            _target_verify_linear(self.indexer.index_qk_proj, x)
            if target_verify
            else self.indexer.index_qk_proj(x)
        ).reshape(
            batch,
            length,
            self.indexer.n_heads + self.indexer.kv_heads,
            self.indexer.head_dim,
        )
        index_queries = self.indexer.q_layernorm(
            projected[:, :, : self.indexer.n_heads]
        ).transpose(0, 2, 1, 3)
        raw_index_keys = projected[:, :, self.indexer.n_heads :].squeeze(2)
        raw_index_keys, full_position_ids = cache.update_indexer(
            raw_index_keys,
            text_position_ids,
        )
        pooled_index_keys = cache.pooled_indexer_keys(
            self.indexer.compress_ratio,
            self.indexer.k_layernorm,
            self.indexer._apply_rope,
            cache_tag=self.indexer,
        )
        index_queries = self.indexer._apply_rope(
            index_queries,
            text_position_ids,
        ).transpose(0, 2, 1, 3)

        # Rows that see at most the QSA block budget select every visible
        # block, so they are plain causal attention over the cached prefix.
        dense_rows = self.indexer.token_budget + self.indexer.compress_ratio - 1
        dense_rows = min(length, max(0, dense_rows - past_len))
        if length - dense_rows == 1:
            dense_rows -= 1  # Gathered QSA needs at least two query rows.
        outputs = []
        if dense_rows:
            outputs.append(
                mx.fast.scaled_dot_product_attention(
                    queries[:, :, :dense_rows],
                    keys[:, :, : past_len + dense_rows],
                    values[:, :, : past_len + dense_rows],
                    scale=self.scale,
                    mask="causal",
                ).transpose(0, 2, 1, 3)
            )
        if dense_rows < length:
            outputs.append(
                contiguous_causal_gathered_qsa(
                    queries[:, :, dense_rows:],
                    keys,
                    values,
                    index_queries[:, dense_rows:],
                    raw_index_keys,
                    full_position_ids,
                    num_query_heads=self.num_attention_heads,
                    num_key_value_heads=self.num_key_value_heads,
                    head_dim=self.head_dim,
                    indexer_head_dim=self.indexer.head_dim,
                    compress_ratio=self.indexer.compress_ratio,
                    token_budget=self.indexer.token_budget,
                    index_key_norm=self.indexer.k_layernorm,
                    apply_index_rope=self.indexer._apply_rope,
                    pooled_index_keys=pooled_index_keys,
                )
            )
        output = outputs[0] if len(outputs) == 1 else mx.concatenate(outputs, axis=1)
        output = output.reshape(batch, length, -1)
        return (
            _target_verify_linear(self.o_proj, output * mx.sigmoid(gate))
            if target_verify
            else self.o_proj(output * mx.sigmoid(gate))
        )

    def _gathered_text_decode(
        self,
        x: mx.array,
        cache: QSAKVCache,
        position_ids: Optional[mx.array] = None,
    ) -> mx.array:
        """Append one token and attend only to QSA-selected cached K/V rows."""

        batch, length, _ = x.shape
        q_proj_output, new_keys, new_values = (
            self.q_proj(x),
            self.k_proj(x),
            self.v_proj(x),
        )
        past_len = cache.offset
        text_position_ids, rotary_position_ids = _split_text_mrope_positions(
            position_ids, batch, length, past_len
        )
        queries, keys, values, gate, _ = self._prepare_projected_qkv(
            q_proj_output, new_keys, new_values, cache, rotary_position_ids, None, None
        )

        projected = self.indexer.index_qk_proj(x).reshape(
            batch,
            length,
            self.indexer.n_heads + self.indexer.kv_heads,
            self.indexer.head_dim,
        )
        index_queries = self.indexer.q_layernorm(
            projected[:, :, : self.indexer.n_heads]
        ).transpose(0, 2, 1, 3)
        raw_index_keys = projected[:, :, self.indexer.n_heads :].squeeze(2)
        cache.update_indexer(raw_index_keys, text_position_ids)
        pooled_index_keys = cache.pooled_indexer_keys(
            self.indexer.compress_ratio,
            self.indexer.k_layernorm,
            self.indexer._apply_rope,
            cache_tag=self.indexer,
        )
        index_queries = self.indexer._apply_rope(
            index_queries,
            text_position_ids,
        ).transpose(0, 2, 1, 3)

        output = contiguous_causal_gathered_qsa_decode(
            queries,
            keys,
            values,
            index_queries,
            pooled_index_keys,
            num_query_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            head_dim=self.head_dim,
            indexer_head_dim=self.indexer.head_dim,
            compress_ratio=self.indexer.compress_ratio,
            token_budget=self.indexer.token_budget,
        )
        output = output.reshape(batch, length, -1)
        return self.o_proj(output * mx.sigmoid(gate))

    def _row_exact_gathered_verify_eligible(
        self,
        x: mx.array,
        mask: Optional[mx.array],
        cache: Optional[Any],
        position_ids: Optional[mx.array],
        position_embeddings: Optional[tuple[mx.array, mx.array]],
        target_verify: bool,
    ) -> bool:
        """Row-exact Lightning MTP verify windows reaching past the QSA budget
        with text positions: the arms whose rows a serial decode step would
        attend through gathered QSA, or densely just below the crossover."""

        if not (target_verify and _row_exact_verify_armed()):
            return False
        causal_mask = mask is None or (isinstance(mask, str) and mask == "causal")
        if not (
            x.ndim == 3
            and x.shape[0] == 1
            and causal_mask
            and type(cache) is QSAKVCache
            and isinstance(cache.offset, int)
            and position_embeddings is None
            and _rank_two_text_position_ids(position_ids, x.shape[1])
        ):
            return False
        if cache.offset:
            if cache.index_keys is None or cache.index_position_ids is None:
                return False
            if (
                cache.index_keys.shape[1] != cache.offset
                or cache.index_position_ids.shape[-1] != cache.offset
            ):
                return False
        return cache.offset + x.shape[1] > self.indexer.token_budget

    def _row_exact_gathered_verify(
        self,
        x: mx.array,
        cache: QSAKVCache,
        position_ids: Optional[mx.array] = None,
    ) -> mx.array:
        """Attend every verify row exactly as its serial decode step would.

        Projections, norms and RoPE are per-row arithmetic already. Each row
        then appends its own indexer key, pools blocks on the serial schedule
        and runs the serial arm for its prefix: gathered QSA decode past the
        block budget, otherwise plain one-row SDPA over the whole prefix
        (what the official path computes when the indexer selects every block).
        """

        batch, length, _ = x.shape
        q_proj_output, new_keys, new_values = _target_verify_linears(
            (self.q_proj, self.k_proj, self.v_proj), x
        )
        past_len = cache.offset
        text_position_ids, rotary_position_ids = _split_text_mrope_positions(
            position_ids, batch, length, past_len
        )
        queries, keys, values, gate, _ = self._prepare_projected_qkv(
            q_proj_output, new_keys, new_values, cache, rotary_position_ids, None, None
        )

        projected = _target_verify_linear(self.indexer.index_qk_proj, x).reshape(
            batch,
            length,
            self.indexer.n_heads + self.indexer.kv_heads,
            self.indexer.head_dim,
        )
        index_queries = self.indexer.q_layernorm(
            projected[:, :, : self.indexer.n_heads]
        ).transpose(0, 2, 1, 3)
        raw_index_keys = projected[:, :, self.indexer.n_heads :].squeeze(2)
        index_queries = self.indexer._apply_rope(
            index_queries,
            text_position_ids,
        ).transpose(0, 2, 1, 3)

        outputs = []
        for row in range(length):
            key_tokens = past_len + row + 1
            # A decode step's query is a contiguous [1, H, 1, D] array; the
            # native decode SDPA accepts only that layout.
            row_queries = mx.contiguous(queries[:, :, row : row + 1])
            cache.update_indexer(
                raw_index_keys[:, row : row + 1],
                text_position_ids[..., row : row + 1],
            )
            row_keys = keys[..., :key_tokens, :]
            row_values = values[..., :key_tokens, :]
            if key_tokens // self.indexer.compress_ratio > self.indexer.block_topk:
                pooled_index_keys = cache.pooled_indexer_keys(
                    self.indexer.compress_ratio,
                    self.indexer.k_layernorm,
                    self.indexer._apply_rope,
                    cache_tag=self.indexer,
                )
                output = contiguous_causal_gathered_qsa_decode(
                    row_queries,
                    row_keys,
                    row_values,
                    index_queries[:, row : row + 1],
                    pooled_index_keys,
                    num_query_heads=self.num_attention_heads,
                    num_key_value_heads=self.num_key_value_heads,
                    head_dim=self.head_dim,
                    indexer_head_dim=self.indexer.head_dim,
                    compress_ratio=self.indexer.compress_ratio,
                    token_budget=self.indexer.token_budget,
                )
            else:
                output = q35_language.scaled_dot_product_attention(
                    row_queries,
                    row_keys,
                    row_values,
                    cache=cache,
                    scale=self.scale,
                    mask=None,
                ).transpose(0, 2, 1, 3)
            outputs.append(output)
        output = outputs[0] if length == 1 else mx.concatenate(outputs, axis=1)
        output = output.reshape(batch, length, -1)
        return _target_verify_linear(self.o_proj, output * mx.sigmoid(gate))

    def _row_exact_masked_verify_eligible(
        self,
        x: mx.array,
        mask: Optional[mx.array],
        cache: Optional[Any],
        position_embeddings: Optional[tuple[mx.array, mx.array]],
        target_verify: bool,
    ) -> bool:
        """Multi-row row-exact verify windows whose serial decode steps all take
        the masked QSA arm (``_masked_decode``): past the block budget from the
        first row on, positions the gathered arms above do not take. One-row
        windows keep the path below, which already selects with the decode
        kernel and runs MLX's SDPA (same bits, faster below ~16K keys)."""

        if not (target_verify and _row_exact_verify_armed()):
            return False
        causal_mask = mask is None or (isinstance(mask, str) and mask == "causal")
        if not (
            x.ndim == 3
            and x.shape[0] == 1
            and x.shape[1] > 1
            and causal_mask
            and type(cache) is QSAKVCache
            and isinstance(cache.offset, int)
            and position_embeddings is None
        ):
            return False
        index_keys = cache.index_keys
        index_positions = cache.index_position_ids
        if (
            index_keys is None
            or index_positions is None
            or index_keys.shape[1] != cache.offset
            or index_positions.shape[-1] != cache.offset
        ):
            return False
        indexer = self.indexer
        return (cache.offset + 1) // indexer.compress_ratio > indexer.block_topk

    def _row_exact_masked_verify(
        self,
        x: mx.array,
        cache: QSAKVCache,
        position_ids: Optional[mx.array],
    ) -> mx.array:
        """Attend every verify row exactly as its serial ``_masked_decode`` step.

        Projections, norms, RoPE and the cache appends cover all rows at once
        (per-row arithmetic already). Each row then scores its own completed
        blocks as a one-row product -- the multi-row product is a GEMM whose
        FP32 sums round differently -- selects them with the decode kernel and
        runs the selected-keys decode SDPA over its causal prefix.
        """

        batch, length, _ = x.shape
        indexer = self.indexer
        past_len = cache.offset
        # One launch for the four projections and one for the q/k norms and
        # MRoPE when attn_fused serves the layout (same bits).
        fused = length <= attn_fused.MAX_ROWS and self._fused_projections_ready(
            x, position_ids
        )
        if fused:
            q_out, projected, v_out, queries, new_keys, index_positions = (
                self._fused_prologue(x, past_len, position_ids)
            )
        else:
            projected = _target_verify_linear(indexer.index_qk_proj, x)
            index_positions = (
                position_ids
                if position_ids is not None
                else indexer._default_position_ids(batch, past_len, length)
            )
        # The indexer half of ``indexer.from_projected`` for all rows.
        projected = projected.reshape(
            batch, length, indexer.n_heads + indexer.kv_heads, indexer.head_dim
        )
        index_queries = indexer.q_layernorm(projected[:, :, : indexer.n_heads]).transpose(
            0, 2, 1, 3
        )
        cache.update_indexer(projected[:, :, indexer.n_heads :].squeeze(2), index_positions)
        index_queries = indexer._apply_rope(index_queries, index_positions)
        pooled_keys = mx.expand_dims(
            cache.pooled_indexer_keys(
                indexer.compress_ratio,
                indexer.k_layernorm,
                indexer._apply_rope,
                cache_tag=indexer,
            ),
            axis=1,
        ).astype(mx.float32)

        if fused:
            values = v_out.reshape(batch, length, self.num_key_value_heads, -1).transpose(
                0, 2, 1, 3
            )
            keys, values = cache.update_and_fetch(new_keys, values)
            gate = mx.sigmoid(
                q_out.reshape(length, self.num_attention_heads, 2, -1)[:, :, 1]
            ).reshape(batch, length, -1)
        else:
            q_proj_output, keys, values = _VERIFIER._linears(
                (self.q_proj, self.k_proj, self.v_proj), x
            )
            queries, keys, values, gate, _ = self._prepare_projected_qkv(
                q_proj_output, keys, values, cache, position_ids, None, None
            )
            gate = mx.sigmoid(gate)

        outputs = []
        for row in range(length):
            key_tokens = past_len + row + 1
            blocks = key_tokens // indexer.compress_ratio
            # A contiguous one-row FP32 query, as the serial step builds it: a
            # strided row view takes another matmul kernel (other FP32 sums).
            scores = index_queries[:, :, row : row + 1].astype(mx.float32) @ pooled_keys[
                :, :, :blocks
            ].transpose(0, 1, 3, 2)
            row_mask = indexer.aligned_row_mask(scores, key_tokens)
            row_queries = queries[:, :, row : row + 1]
            row_keys = keys[..., :key_tokens, :]
            row_values = values[..., :key_tokens, :]
            output = masked_decode_sdpa(
                row_queries, row_keys, row_values, row_mask, self.scale
            )
            if output is None:
                output = q35_language.scaled_dot_product_attention(
                    row_queries,
                    row_keys,
                    row_values,
                    cache=cache,
                    scale=self.scale,
                    mask=row_mask,
                )
            outputs.append(output)
        output = mx.concatenate(outputs, axis=2).transpose(0, 2, 1, 3)
        output = output.reshape(batch, length, -1) * gate
        if fused:
            return self._fused_output(output, length)
        return _VERIFIER._linear(self.o_proj, output)

    def _gathered_batch_paddings(
        self,
        x: mx.array,
        mask: Optional[mx.array],
        cache: Optional[Any],
        position_ids: Optional[mx.array],
        position_embeddings: Optional[tuple[mx.array, mx.array]],
        target_verify: bool,
    ) -> Optional[list[int]]:
        """Per-row left padding of a batched text decode step or Lightning MTP
        verify window that can attend each row's QSA-selected K/V, else None.

        Only the masks the batch builds for itself qualify (the decode marker,
        or the left-padded causal mask of the verify window), since this arm
        applies padding and causality itself. Row-exact verify stays on its
        own arms. Fails closed unless the indexer bank is aligned with the K/V
        bank and every row's first real token is already cached.
        """

        if _GATHERED_BATCH_DISABLED or not _BATCH_ROW_BANKS_ENABLED:
            return None
        if not (
            x.ndim == 3
            and type(cache) is BatchQSAKVCache
            and position_embeddings is None
        ):
            return None
        batch, length = x.shape[:2]
        if batch < 2 or not 1 <= length <= _GATHERED_BATCH_MAX_QUERY:
            return None
        if target_verify:
            if length < 2 or _row_exact_verify_armed():
                return None
            if not (
                mask is None
                or (isinstance(mask, str) and mask == "causal")
                or (
                    isinstance(mask, mx.array)
                    and mask.dtype == mx.bool_
                    and tuple(mask.shape) == (batch, 1, length, cache._idx + length)
                )
            ):
                return None
        elif length != 1 or not (
            mask is None or (isinstance(mask, str) and mask == "left_padded_decode")
        ):
            return None
        if position_ids is not None and not (
            position_ids.ndim in (2, 3)
            and tuple(position_ids.shape[-2:]) == (batch, length)
        ):
            return None
        index_keys = cache.index_keys
        index_positions = cache.index_position_ids
        width = cache.index_offset
        if (
            index_keys is None
            or index_positions is None
            or width != cache._idx
            or index_keys.shape[0] != batch
            or index_positions.shape[-1] != width
        ):
            return None
        paddings = cache.left_padding.tolist()
        if len(paddings) != batch or not all(0 <= pad <= width for pad in paddings):
            return None
        # Below the crossover every row is plain causal attention, which the
        # dense path already runs without a sparse mask.
        ratio, topk = self.indexer.compress_ratio, self.indexer.block_topk
        if not any((width - pad + length) // ratio > topk for pad in paddings):
            return None
        return paddings

    def _gathered_batch(
        self,
        x: mx.array,
        cache: BatchQSAKVCache,
        position_ids: Optional[mx.array],
        target_verify: bool,
        paddings: list[int],
    ) -> mx.array:
        """Attend every query row of a left-padded batch to its selected K/V.

        Projections, norms, RoPE and both cache appends run batched exactly as
        on the dense path. The indexer then scores every row's persistent
        completed-block bank at once (FP32, as the batched indexer does),
        keeps each query's top ``block_topk`` causal blocks -- all of them
        below the crossover -- plus its incomplete tail, and one gather pulls
        those at most ``token_budget + ratio - 1`` K/V rows per query out of
        the padded bank for one masked SDPA. The keys a query attends are the
        keys the dense path's sparse mask leaves visible, so the work per step
        no longer grows with the rows' contexts.
        """

        batch, length, _ = x.shape
        indexer = self.indexer
        ratio = indexer.compress_ratio
        projected = (
            _target_verify_linear(indexer.index_qk_proj, x)
            if target_verify
            else indexer.index_qk_proj(x)
        ).reshape(batch, length, indexer.n_heads + indexer.kv_heads, indexer.head_dim)
        index_positions = (
            position_ids
            if position_ids is not None
            else indexer._default_position_ids(batch, cache.offset, length)
        )
        cache.update_indexer(projected[:, :, indexer.n_heads :].squeeze(2), index_positions)
        index_queries = indexer._apply_rope(
            indexer.q_layernorm(projected[:, :, : indexer.n_heads]).transpose(0, 2, 1, 3),
            index_positions,
        )
        pooled = cache.pooled_indexer_rows(
            paddings,
            ratio,
            indexer.k_layernorm,
            indexer._apply_rope,
            cache_tag=indexer,
        )

        q_proj_output, keys, values = (
            _target_verify_linears((self.q_proj, self.k_proj, self.v_proj), x)
            if target_verify
            else (self.q_proj(x), self.k_proj(x), self.v_proj(x))
        )
        queries, keys, values, gate, _ = self._prepare_projected_qkv(
            q_proj_output, keys, values, cache, position_ids, None, None
        )

        # Each query sees its row's tokens up to itself.
        width = cache.index_offset
        visible = mx.array(
            [width - pad - length + 1 for pad in paddings], dtype=mx.int32
        )[:, None] + mx.arange(length, dtype=mx.int32)[None]
        tokens, valid = batched_causal_block_selection(
            index_queries,
            pooled,
            visible,
            compress_ratio=ratio,
            block_topk=indexer.block_topk,
            indexer_head_dim=indexer.head_dim,
        )
        # Row-relative tokens -> columns of the left-padded bank.
        tokens = tokens + mx.array(paddings, dtype=mx.int32)[:, None, None]
        selected = tokens.shape[-1]
        gather = tokens.reshape(batch, 1, length * selected, 1)
        selected_keys = mx.take_along_axis(keys, gather, axis=2)
        selected_values = mx.take_along_axis(values, gather, axis=2)
        kv_heads, head_dim = selected_keys.shape[1], selected_keys.shape[-1]
        if length == 1:
            output = mx.fast.scaled_dot_product_attention(
                queries,
                selected_keys,
                selected_values,
                scale=self.scale,
                mask=valid[:, None],
            ).transpose(0, 2, 1, 3)
        else:
            # One query per SDPA batch entry, each over its own selected rows.
            def per_query(rows):
                return (
                    rows.reshape(batch, kv_heads, length, selected, head_dim)
                    .transpose(0, 2, 1, 3, 4)
                    .reshape(batch * length, kv_heads, selected, head_dim)
                )

            output = mx.fast.scaled_dot_product_attention(
                queries.transpose(0, 2, 1, 3).reshape(batch * length, -1, 1, head_dim),
                per_query(selected_keys),
                per_query(selected_values),
                scale=self.scale,
                mask=valid.reshape(batch * length, 1, 1, selected),
            ).reshape(batch, length, -1, head_dim)
        output = output.reshape(batch, length, -1)
        return (
            _target_verify_linear(self.o_proj, output * mx.sigmoid(gate))
            if target_verify
            else self.o_proj(output * mx.sigmoid(gate))
        )

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        position_ids: Optional[mx.array] = None,
        position_embeddings: Optional[tuple[mx.array, mx.array]] = None,
        target_verify: bool = False,
    ) -> mx.array:
        if self._gathered_text_decode_eligible(
            x,
            mask,
            cache,
            position_ids,
            position_embeddings,
            target_verify,
        ):
            return self._gathered_text_decode(x, cache, position_ids)

        if self._gathered_text_prefill_eligible(
            x,
            mask,
            cache,
            position_ids,
            position_embeddings,
            target_verify,
        ):
            cache._omlx_last_prefill_gathered = True
            return self._gathered_text_prefill(x, cache, position_ids)

        if self._row_exact_gathered_verify_eligible(
            x,
            mask,
            cache,
            position_ids,
            position_embeddings,
            target_verify,
        ):
            if x.shape[1] > 1:
                cache._omlx_last_prefill_gathered = True
            return self._row_exact_gathered_verify(x, cache, position_ids)

        if self._gathered_text_verify_eligible(
            x,
            mask,
            cache,
            position_ids,
            position_embeddings,
            target_verify,
        ):
            cache._omlx_last_prefill_gathered = True
            return self._gathered_text_prefill(
                x, cache, position_ids, target_verify=True
            )

        if self._row_exact_masked_verify_eligible(
            x, mask, cache, position_embeddings, target_verify
        ):
            cache._omlx_last_prefill_gathered = False
            return self._row_exact_masked_verify(x, cache, position_ids)

        paddings = self._gathered_batch_paddings(
            x, mask, cache, position_ids, position_embeddings, target_verify
        )
        if paddings is not None:
            if x.shape[1] > 1:
                cache._omlx_last_prefill_gathered = True
            return self._gathered_batch(x, cache, position_ids, target_verify, paddings)

        if rows := self._fused_rows(
            x, mask, cache, position_ids, position_embeddings, target_verify
        ):
            if rows > 1:
                cache._omlx_last_prefill_gathered = False
            return self._fused_forward(x, cache, position_ids)

        if cache is not None and x.ndim == 3 and x.shape[1] > 1:
            cache._omlx_last_prefill_gathered = False
        qsa_mask = self.indexer(
            x,
            cache,
            position_ids,
            target_verify=target_verify,
        )
        if qsa_mask is not None:
            if mask is None or (isinstance(mask, str) and mask == "causal"):
                mask = qsa_mask
            elif isinstance(mask, mx.array):
                if mask.dtype == mx.bool_:
                    mask = mask & qsa_mask
                else:
                    sparse_bias = mx.where(qsa_mask, 0.0, -mx.inf).astype(mask.dtype)
                    mask = mask + sparse_bias
            elif isinstance(mask, str) and mask == "left_padded_decode":
                # The indexer mask already includes each row's left padding.
                mask = qsa_mask
        if target_verify:
            return _VERIFIER._attention(
                self, x, mask, cache, position_ids, position_embeddings
            )
        if (
            qsa_mask is not None
            and mask is qsa_mask
            and x.shape[:2] == (1, 1)
            and type(cache) is QSAKVCache
            and position_embeddings is None
        ):
            return self._masked_decode(x, mask, cache, position_ids)
        return super().__call__(
            x,
            mask=mask,
            cache=cache,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
        )

    def _fused_rows(
        self,
        x: mx.array,
        mask: Optional[mx.array],
        cache: Optional[Any],
        position_ids: Optional[mx.array],
        position_embeddings: Optional[tuple[mx.array, mx.array]],
        target_verify: bool,
    ) -> int:
        """Rows of a call the generic path below runs as ``_fused_forward``
        reproduces it -- one decode row (dense or ``_masked_decode``), or a
        row-exact verify window whose indexer selects every block; 0 otherwise."""

        causal_mask = mask is None or (isinstance(mask, str) and mask == "causal")
        if not (
            causal_mask
            and x.ndim == 3
            and x.shape[0] == 1
            and x.dtype in (mx.bfloat16, mx.float16)
            and type(cache) is QSAKVCache
            and isinstance(cache.offset, int)
            and position_embeddings is None
        ):
            return 0
        rows = x.shape[1]
        if target_verify:
            if not (2 <= rows <= attn_fused.MAX_ROWS and _row_exact_verify_armed()):
                return 0
        elif rows != 1:
            return 0
        if position_ids is not None and tuple(position_ids.shape) not in (
            (1, rows),
            (3, 1, rows),
        ):
            return 0
        indexer = self.indexer
        past = cache.offset
        # The indexer returns no mask while its blocks fit the budget; past it
        # only a decode row gets here (_masked_decode).
        dense = (cache._index_offset + rows) // indexer.compress_ratio <= indexer.block_topk
        if not (dense or rows == 1):
            return 0
        if (
            dense
            and attn_fused.row_plan(past + 1, past + rows) is None
            or not self._fused_projections_ready(x, position_ids)
        ):
            return 0
        return rows

    def _prep_ready(self, x: mx.array, pos_ndim: int) -> bool:
        """Whether ``attn_fused.prep_qk`` computes these q/k norms and MRoPE."""
        rotary = self.rotary_emb
        return (
            rotary.position_selector is not None
            and rotary.pairing == "half_split"
            and self.q_norm.group_size is None
            and self.k_norm.group_size is None
            and self.q_norm.eps == self.k_norm.eps
            and attn_fused.prep_ready(
                x.dtype,
                self.num_attention_heads,
                self.num_key_value_heads,
                self.head_dim,
                rotary.dim,
                pos_ndim,
            )
        )

    def _prepare_projected_qkv(
        self,
        q_proj_output,
        keys,
        values,
        cache,
        position_ids,
        position_embeddings,
        mask,
    ):
        """``Qwen3_5Attention._prepare_projected_qkv`` with the q/k norms and
        MRoPE of a batch-one call in one ``attn_fused.prep_qk`` launch (same
        bits); other calls take the base."""
        batch, length, _ = q_proj_output.shape
        offset = getattr(cache, "offset", None)
        rope_positions = position_ids
        if rope_positions is None and isinstance(offset, int):
            # The base's positions for an integer cache offset.
            rope_positions = mx.tile(
                mx.expand_dims(mx.arange(offset, offset + length), axis=0), (3, 1, 1)
            )
        if not (
            batch == 1
            and position_embeddings is None
            and isinstance(offset, int)
            and rope_positions is not None
            and self._prep_ready(q_proj_output, rope_positions.ndim)
        ):
            return super()._prepare_projected_qkv(
                q_proj_output,
                keys,
                values,
                cache,
                position_ids,
                position_embeddings,
                mask,
            )
        _, gate = mx.split(
            q_proj_output.reshape(batch, length, self.num_attention_heads, -1),
            2,
            axis=-1,
        )
        gate = gate.reshape(batch, length, -1)
        values = values.reshape(batch, length, self.num_key_value_heads, -1).transpose(
            0, 2, 1, 3
        )
        queries, keys = self._prep_qk(
            q_proj_output.reshape(length, -1), keys.reshape(length, -1), rope_positions
        )
        if isinstance(mask, mx.array):
            # The base trims an array mask to the keys this call sees.
            if hasattr(cache, "_idx") and hasattr(cache, "left_padding"):
                kv_seq_len = int(cache._idx) + length
            else:
                kv_seq_len = length + offset + 1
            mask = mask[..., :kv_seq_len]
        keys, values = cache.update_and_fetch(keys, values)
        return queries, keys, values, gate, mask

    def _prep_qk(self, q_out: mx.array, k_out: mx.array, rope_positions: mx.array):
        """``attn_fused.prep_qk`` of projected rows [R, ...]: (queries, keys)."""
        rotary = self.rotary_emb
        return attn_fused.prep_qk(
            q_out,
            k_out,
            self.q_norm._scale(),
            self.k_norm._scale(),
            self.q_norm.eps,
            rope_positions,
            rotary.inv_freq,
            rotary.position_selector,
            heads=self.num_attention_heads,
            kv_heads=self.num_key_value_heads,
            rotary_dim=rotary.dim,
            rope_scale=rotary.attention_scaling,
        )

    def _fused_projections_ready(self, x: mx.array, position_ids: Optional[mx.array]) -> bool:
        """Whether ``_fused_prologue`` runs these rows: the grouped projection
        launch takes the four projections and the kernels this layout."""
        rotary = self.rotary_emb
        projs = (self.q_proj, self.k_proj, self.v_proj, self.indexer.index_qk_proj)
        if not (
            self._prep_ready(x, 3 if position_ids is None else position_ids.ndim)
            and attn_fused.ready(
                x.dtype,
                self.num_attention_heads,
                self.num_key_value_heads,
                self.head_dim,
                rotary.dim,
                3 if position_ids is None else position_ids.ndim,
            )
        ):
            return False
        if all(isinstance(proj, nn.QuantizedLinear) for proj in projs):
            return (
                row_exact_qmv._group_plan(
                    projs,
                    x,
                    x.shape[0] * x.shape[1],
                    _fused_tile(x.shape[0] * x.shape[1]),
                )
                is not None
            )
        return all(
            type(proj) is nn.Linear
            and proj.weight.dtype == x.dtype
            and "bias" not in proj
            for proj in projs
        )

    def _fused_prologue(self, x: mx.array, past: int, position_ids: Optional[mx.array]):
        """The four projections in one launch, then the q/k norms and MRoPE in
        one: ``(q_out [R, heads * 2 * D], index_out, v_out, queries, keys,
        index_positions)``, each value as the MLX ops compute it."""
        rows = x.shape[1]
        indexer = self.indexer
        projs = (self.q_proj, self.k_proj, self.v_proj, indexer.index_qk_proj)
        if isinstance(self.q_proj, nn.QuantizedLinear):
            q_out, k_out, v_out, index_out = row_exact_qmv.quantized_linears_tiled(
                projs,
                x,
                *_fused_tile(rows),
            )
        else:
            weights, splits = stacked_weights(projs, "_omlx_fused_dense_qkv_index")
            projected = row_exact_gemv.linear(weights, x) if rows > 1 else None
            if projected is None:
                projected = mx.matmul(x, weights.swapaxes(-1, -2))
            q_out, k_out, v_out, index_out = mx.split(projected, splits, axis=-1)
        if position_ids is None:
            # What the indexer and _prepare_projected_qkv build.
            index_positions = indexer._default_position_ids(1, past, rows)
            rope_positions = mx.tile(
                mx.expand_dims(mx.arange(past, past + rows), axis=0), (3, 1, 1)
            )
        else:
            index_positions = rope_positions = position_ids
        q_out = q_out.reshape(rows, -1)
        queries, keys = self._prep_qk(q_out, k_out.reshape(rows, -1), rope_positions)
        return q_out, index_out, v_out, queries, keys, index_positions

    def _fused_output(self, output: mx.array, rows: int) -> mx.array:
        """``o_proj`` of the gated rows in one launch (each row's one-row bits)."""
        if isinstance(self.o_proj, nn.QuantizedLinear):
            projected = row_exact_qmv.quantized_linears_tiled(
                (self.o_proj,), output, *_fused_tile(rows)
            )
            if projected is not None:
                return projected[0]
        return self.o_proj(output) if rows == 1 else _VERIFIER._linear(self.o_proj, output)

    def _fused_forward(
        self,
        x: mx.array,
        cache: QSAKVCache,
        position_ids: Optional[mx.array],
    ) -> mx.array:
        """The generic path's result for ``_fused_rows``' calls in five
        launches (the four projections; q/k norms and MRoPE; SDPA with the
        gate in two; o_proj) plus the four cache appends and the gate's
        sigmoid; a masked decode row keeps the indexer's selection and the
        selected-keys SDPA. Every value takes the float operations of the MLX
        ops it replaces, in their order."""

        rows = x.shape[1]
        indexer = self.indexer
        past = cache.offset
        dense = (cache._index_offset + rows) // indexer.compress_ratio <= indexer.block_topk
        q_out, index_out, v_out, queries, keys, index_positions = self._fused_prologue(
            x, past, position_ids
        )
        if dense:
            # indexer.from_projected's append; it then selects every block.
            index_out = index_out.reshape(
                1, rows, indexer.n_heads + indexer.kv_heads, indexer.head_dim
            )
            cache.update_indexer(index_out[:, :, indexer.n_heads :].squeeze(2), index_positions)
            qsa_mask = None
        else:
            qsa_mask = indexer.from_projected(index_out, cache, index_positions)
        values = v_out.reshape(1, rows, self.num_key_value_heads, -1).transpose(0, 2, 1, 3)
        keys, values = cache.update_and_fetch(keys, values)
        # MLX's own sigmoid of each head's gate half.
        gate = mx.sigmoid(q_out.reshape(rows, self.num_attention_heads, 2, -1)[:, :, 1])
        if qsa_mask is None:
            output = attn_fused.dense_sdpa_gate(
                queries,
                keys,
                values,
                gate,
                self.scale,
                attn_fused.row_plan(past + 1, past + rows),
            )
        else:
            output = masked_decode_sdpa(queries, keys, values, qsa_mask, self.scale)
            if output is None:
                output = q35_language.scaled_dot_product_attention(
                    queries, keys, values, cache=cache, scale=self.scale, mask=qsa_mask
                )
            output = output.transpose(0, 2, 1, 3).reshape(1, rows, -1) * gate.reshape(
                1, rows, -1
            )
        return self._fused_output(output.reshape(1, rows, -1), rows)

    def _masked_decode(
        self,
        x: mx.array,
        mask: mx.array,
        cache: QSAKVCache,
        position_ids: Optional[mx.array],
    ) -> mx.array:
        """``Qwen3_5Attention.__call__`` for one QSA-masked decode row, with an
        SDPA that visits only the selected keys (same bits as MLX's)."""

        batch, length, _ = x.shape
        queries, keys, values, gate, mask = self._prepare_projected_qkv(
            self.q_proj(x),
            self.k_proj(x),
            self.v_proj(x),
            cache,
            position_ids,
            None,
            mask,
        )
        output = masked_decode_sdpa(queries, keys, values, mask, self.scale)
        if output is None:
            output = q35_language.scaled_dot_product_attention(
                queries, keys, values, cache=cache, scale=self.scale, mask=mask
            )
        output = output.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        return self.o_proj(output * mx.sigmoid(gate))


class Qwen4ExpGatedResidual(nn.Module):
    def __init__(self, config: TextConfig, use_combine: bool = True):
        super().__init__()
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.hc_lowrank = config.hc_lowrank
        hc_hidden_size = self.hc_count * self.hidden_size
        self.hc_norm = Qwen4ExpRMSNorm(
            hc_hidden_size,
            group_size=self.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.input_mix_weight_down = nn.Linear(
            hc_hidden_size, config.hc_lowrank, bias=False
        )
        self.input_mix_weight_up = nn.Linear(
            config.hc_lowrank, hc_hidden_size, bias=False
        )
        if use_combine:
            self.block_inject_weight = nn.Linear(
                hc_hidden_size, self.hc_count, bias=False
            )

    def __call__(
        self, hyper_input: mx.array, target_verify: bool = False, write=None
    ):
        # ``write`` is a pending (branch, gate) residual write onto hyper_input.
        # The written residual comes back as the passthrough; the mixer (no
        # block_inject_weight) then returns (mixed, written).
        if write is not None:
            fused = None
            if hc_fused.write_enabled() and hc_fused.compatible(self, hyper_input):
                fused = hc_fused.fused_forward(self, hyper_input, write)
            elif not target_verify and hc_fused.prefill_compatible(self, hyper_input):
                fused = hc_fused.prefill_forward(self, hyper_input, write)
            elif hc_fused.write_enabled() and hc_fused.dense_compatible(
                self, hyper_input
            ):
                fused = hc_fused.dense_forward(
                    self, hyper_input, write, target_verify=target_verify
                )
            if fused is not None:
                return fused
            hyper_input = _hc_write(hyper_input, *write)
            out = self(hyper_input, target_verify=target_verify)
            return out if "block_inject_weight" in self else (out, hyper_input)
        if hc_fused.compatible(self, hyper_input):
            fused = hc_fused.fused_forward(self, hyper_input)
            if fused is not None:
                return fused
        if not target_verify and hc_fused.prefill_compatible(self, hyper_input):
            fused = hc_fused.prefill_forward(self, hyper_input)
            if fused is not None:
                return fused
        if hc_fused.dense_compatible(self, hyper_input):
            fused = hc_fused.dense_forward(
                self, hyper_input, target_verify=target_verify
            )
            if fused is not None:
                return fused
        compiled_forward = getattr(self, "_compiled_forward", None)
        if (
            compiled_forward is not None
            and not target_verify
            and hyper_input.ndim == 3
            and hyper_input.shape[:2] == (1, 1)
            and hyper_input.dtype == self.hc_norm.weight.dtype
            and not get_mtp_runtime().enabled
        ):
            return compiled_forward(hyper_input)
        return self._forward(hyper_input, target_verify=target_verify)

    def _forward(self, hyper_input: mx.array, target_verify: bool = False):
        normed = self.hc_norm(hyper_input)
        hybrid = None
        if (
            getattr(self, "_omlx_exact_hybrid_projection", False)
            and not target_verify
            and hyper_input.shape == (1, 1, self.hc_count * self.hidden_size)
            and hyper_input.dtype == self.hc_norm.weight.dtype
            and not get_mtp_runtime().enabled
        ):
            from .hc_projection import hybrid_projection

            hybrid = hybrid_projection(
                normed,
                self.input_mix_weight_down,
                self.block_inject_weight,
            )
        input_inject_weight = getattr(self, "input_inject_weight", None)
        if hybrid is not None:
            mix = hybrid[..., : self.hc_lowrank]
            block_injection = hybrid[
                ..., self.hc_lowrank : self.hc_lowrank + self.hc_count
            ]
        elif input_inject_weight is None:
            mix = (
                _target_verify_linear(self.input_mix_weight_down, normed)
                if target_verify
                else self.input_mix_weight_down(normed)
            )
            block_injection = (
                (
                    _target_verify_linear(self.block_inject_weight, normed)
                    if target_verify
                    else self.block_inject_weight(normed)
                )
                if "block_inject_weight" in self
                else None
            )
        else:
            combined = (
                _target_verify_linear(input_inject_weight, normed)
                if target_verify
                else input_inject_weight(normed)
            )
            indices = _HYPER_SPLIT_INDICES.get((self.hc_lowrank, self.hc_count))
            if indices is None:
                indices = (
                    mx.arange(self.hc_lowrank, dtype=mx.int32),
                    mx.arange(
                        self.hc_lowrank,
                        self.hc_lowrank + self.hc_count,
                        dtype=mx.int32,
                    ),
                )
                _HYPER_SPLIT_INDICES[(self.hc_lowrank, self.hc_count)] = indices
            mix = mx.take(combined, indices[0], axis=-1)
            block_injection = mx.take(combined, indices[1], axis=-1)

        mix = nn.silu(mix / self.hc_count)
        mix = mx.sigmoid(
            (
                _target_verify_linear(self.input_mix_weight_up, mix)
                if target_verify
                else self.input_mix_weight_up(mix)
            )
        )
        mix = mix.reshape(*mix.shape[:-1], self.hc_count, self.hidden_size)
        streams = normed.reshape(*normed.shape[:-1], self.hc_count, self.hidden_size)
        mixed_input = mx.mean(mix * streams, axis=-2)
        if block_injection is None:
            return mixed_input
        injection_weights = 2 * mx.sigmoid(
            block_injection / self.hc_count
        )
        return mixed_input, hyper_input, injection_weights


def _matching_projection_tensor(left: nn.Module, right: nn.Module, name: str) -> bool:
    left_has = hasattr(left, name)
    right_has = hasattr(right, name)
    if left_has != right_has:
        return False
    if not left_has:
        return True

    left_value = getattr(left, name)
    right_value = getattr(right, name)
    if left_value is None or right_value is None:
        return left_value is None and right_value is None
    return (
        isinstance(left_value, mx.array)
        and isinstance(right_value, mx.array)
        and left_value.ndim > 0
        and left_value.ndim == right_value.ndim
        and left_value.shape[1:] == right_value.shape[1:]
        and left_value.dtype == right_value.dtype
    )


def _can_fuse_hyper_connection(module: Qwen4ExpGatedResidual) -> bool:
    """Fail closed unless both projections have identical MLX semantics."""
    if type(module) is not Qwen4ExpGatedResidual:
        return False
    if (
        hasattr(module, "input_inject_weight")
        or hasattr(module, "_compiled_forward")
        or getattr(module, "_omlx_exact_hybrid_projection", False)
    ):
        return False

    down = getattr(module, "input_mix_weight_down", None)
    injection = getattr(module, "block_inject_weight", None)
    if down is None or injection is None or type(down) is not type(injection):
        return False
    if type(down) not in (nn.Linear, nn.QuantizedLinear):
        return False
    if not _matching_projection_tensor(down, injection, "weight"):
        return False
    if (
        down.weight.shape[0] != module.hc_lowrank
        or injection.weight.shape[0] != module.hc_count
    ):
        return False
    for attribute in ("group_size", "bits", "mode"):
        if getattr(down, attribute, None) != getattr(injection, attribute, None):
            return False
    return all(
        _matching_projection_tensor(down, injection, name)
        for name in ("scales", "biases", "bias")
    )


def _can_prepare_exact_hybrid(module: Qwen4ExpGatedResidual) -> bool:
    if module.hc_count != 4:
        return False
    from .hc_projection import compatible_projections

    return compatible_projections(
        module.input_mix_weight_down,
        module.block_inject_weight,
    )


def _unique_hyper_connections(model: nn.Module):
    modules = [model]
    modules.extend(module for _, module in model.named_modules() if module is not model)
    seen = set()
    for module in modules:
        if id(module) in seen:
            continue
        seen.add(id(module))
        if type(module) is Qwen4ExpGatedResidual:
            yield module


def fuse_hyper_connection_projections(model: nn.Module) -> int:
    """Prepare the lossless one-dispatch Qwen4 decode projection.

    The tempting 324-row concatenation was rejected because MLX changes its
    QMV traversal at that width and can change raw BF16 outputs.  The raw
    320-row low-rank and four-row injection banks deliberately remain separate
    so every fallback retains the checkpoint's canonical two projections.
    """
    targets = [
        module
        for module in _unique_hyper_connections(model)
        if _can_fuse_hyper_connection(module)
        and _can_prepare_exact_hybrid(module)
    ]
    for module in targets:
        module._omlx_exact_hybrid_projection = True
    return len(targets)


def compile_hyper_connections(model: nn.Module) -> int:
    """Compile each hyper-connection's strict single-token decode path once."""
    compiled = 0
    for module in _unique_hyper_connections(model):
        if hasattr(module, "_compiled_forward"):
            continue
        module._compiled_forward = mx.compile(module._forward)
        compiled += 1
    return compiled


_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _build_layer_multipliers(
    unigram_vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int
):
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return mx.array(multipliers, dtype=mx.int64)


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def _find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


# Prefetch unseen pages concurrently to overlap SSD reads; keep mmap as the
# data path. Remembering pages avoids repeating thread-pool work on warm reads.
# os.pread releases the GIL and does not change the shared file position.
_PLE_OWNER_PID = os.getpid()
# Serialize descriptor publication/cleanup across fork, not row reads. These
# module callbacks retain no readers; child cleanup never takes inherited locks.
_PLE_RESOURCE_LOCK = RLock()


def _ple_before_fork():
    _PLE_RESOURCE_LOCK.acquire()


def _ple_after_fork_parent():
    _PLE_RESOURCE_LOCK.release()


def _ple_after_fork_child():
    global _PLE_RESOURCE_LOCK
    _PLE_RESOURCE_LOCK = RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_ple_before_fork,
        after_in_parent=_ple_after_fork_parent,
        after_in_child=_ple_after_fork_child,
    )


def _ple_require_owner(owner_pid=None):
    if os.getpid() != _PLE_OWNER_PID or (
        owner_pid is not None and os.getpid() != owner_pid
    ):
        raise RuntimeError(
            "SSD-backed Qwen4 PLE cannot be used after fork; "
            "start a fresh process (spawn) and load the model there"
        )


_PLE_IO_WORKERS = 48
_PLE_IO_POOL = ThreadPoolExecutor(
    max_workers=_PLE_IO_WORKERS, thread_name_prefix="ple-io"
)
_PLE_PAGE_SIZE = os.sysconf("SC_PAGE_SIZE")
# Gathers of more rows read their missing pages on the I/O pool first; smaller
# ones (a decode token's rows in each shard) are advised to the kernel instead.
_PLE_POOL_PREFETCH_ROWS = 8
# Slow gathers may indicate page eviction. Allow normal gather overhead and
# rate-limit retries; elapsed time is a heuristic, not a residency check.
_PLE_REARM_FLOOR_SECONDS = 0.0005
_PLE_REARM_PER_ROW_SECONDS = 2e-6
_PLE_REARM_MIN_INTERVAL_SECONDS = 60.0


class _SafeTensorMMap:
    """Read selected dense or affine-packed rows without resident weights."""

    def __init__(self, path: Path):
        _ple_require_owner()
        self._owner_pid = os.getpid()
        self._resource_lock = Lock()
        self.path = path
        self._file = None
        self._mapping = None
        with _PLE_RESOURCE_LOCK:
            try:
                # FileIO has no buffered-reader mutex inherited from another thread.
                self._file = path.open("rb", buffering=0)
                header_size = struct.unpack("<Q", self._file.read(8))[0]
                self._header = json.loads(self._file.read(header_size))
                self._data_start = 8 + header_size
                self._mapping = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
                self._seen_pages = bytearray(
                    1 + (max(path.stat().st_size, 1) - 1) // _PLE_PAGE_SIZE
                )
                self._last_rearm = 0.0
                self._rearm_count = 0
                try:
                    self._mapping.madvise(mmap.MADV_RANDOM)
                except (AttributeError, OSError):
                    pass
            except BaseException:
                self._close_resources()
                raise
        register_ple_resource(self)

    def _require_owner(self):
        _ple_require_owner(self._owner_pid)

    def tensor_shape(self, key: str) -> tuple[int, ...]:
        self._require_owner()
        return tuple(self._header[key]["shape"])

    def tensor_dtype(self, key: str) -> str:
        self._require_owner()
        return str(self._header[key]["dtype"])

    def rows_np(self, key: str, rows) -> tuple[np.ndarray, str]:
        """Copy the requested rows out of the mapping; returns the raw array and the safetensors dtype."""
        self._require_owner()
        with self._resource_lock:
            if self._mapping is None or self._file is None:
                raise RuntimeError("SSD-backed Qwen4 PLE reader is closed")
            return self._rows_np_owned(key, rows)

    def _rows_np_owned(self, key, rows):
        entry = self._header[key]
        shape = tuple(entry["shape"])
        start, end = entry["data_offsets"]
        dtype = entry["dtype"]
        dtype_info = {
            "BF16": (np.dtype("<u2"), 2),
            "F16": (np.dtype("<f2"), 2),
            "F32": (np.dtype("<f4"), 4),
            "U32": (np.dtype("<u4"), 4),
            "F8_E4M3": (np.dtype("u1"), 1),
        }.get(dtype)
        if dtype_info is None:
            raise TypeError(f"SSD-backed Qwen4 PLE does not support {dtype}")
        np_dtype, item_size = dtype_info
        if len(shape) != 2 or end - start != math.prod(shape) * item_size:
            raise ValueError(f"Invalid sparse PLE tensor layout for {key}")
        row_indices = np.asarray(rows, dtype=np.intp)
        if row_indices.size == 0:
            return np.empty((0, shape[1]), dtype=np_dtype), dtype
        gather_start = None
        if row_indices.size > _PLE_POOL_PREFETCH_ROWS:
            fully_seen = self._prefetch_missing_pages(
                row_indices,
                self._data_start + start,
                shape[1] * item_size,
            )
            gather_start = time.perf_counter() if fully_seen else None
        view = np.ndarray(
            shape,
            dtype=np_dtype,
            buffer=self._mapping,
            offset=self._data_start + start,
        )
        # Integer-array indexing already copies the selected rows out of mmap.
        copied = view[row_indices]
        if gather_start is not None:
            self._rearm_if_slow(time.perf_counter() - gather_start, row_indices.size)
        return copied, dtype

    @staticmethod
    def to_mx(copied: np.ndarray, dtype: str) -> mx.array:
        if dtype == "BF16":
            values = (copied.astype(np.uint32) << np.uint32(16)).view(np.float32)
            return mx.array(values).astype(mx.bfloat16)
        if dtype == "F8_E4M3":
            return mx.from_fp8(mx.array(copied), dtype=mx.bfloat16)
        return mx.array(copied)

    def rows(self, key: str, rows: list[int]) -> mx.array:
        return self.to_mx(*self.rows_np(key, rows))

    def advise_rows(self, key: str, rows: np.ndarray) -> None:
        """Ask the kernel to start reading these rows' pages now.

        Copying the rows faults their missing pages in one at a time. Advised
        first, the kernel reads all of them concurrently; resident pages cost
        one system call.
        """
        self._require_owner()
        with self._resource_lock:
            if self._mapping is None or self._file is None:
                raise RuntimeError("SSD-backed Qwen4 PLE reader is closed")
            entry = self._header[key]
            start, end = entry["data_offsets"]
            row_bytes = (end - start) // entry["shape"][0]
            offsets = self._data_start + start + np.asarray(rows, np.int64) * row_bytes
            pages = offsets // _PLE_PAGE_SIZE * _PLE_PAGE_SIZE
            for page, row_end in zip(pages.tolist(), (offsets + row_bytes).tolist()):
                self._mapping.madvise(mmap.MADV_WILLNEED, page, row_end - page)

    def _prefetch_missing_pages(self, row_indices, base_offset, row_bytes) -> bool:
        """Prefetch unmarked pages; return whether all were already marked."""
        self._require_owner()
        offsets = base_offset + row_indices * row_bytes
        needed_pages = np.unique(
            np.concatenate(
                (offsets // _PLE_PAGE_SIZE, (offsets + row_bytes - 1) // _PLE_PAGE_SIZE)
            )
        )
        seen = np.frombuffer(self._seen_pages, dtype=np.uint8)
        fresh = needed_pages[seen[needed_pages] == 0]
        if fresh.size == 0:
            return True
        fd = self._file.fileno()

        def touch(pages) -> None:
            for page in pages:
                offset = int(page) * _PLE_PAGE_SIZE
                remaining = _PLE_PAGE_SIZE
                while remaining > 0:
                    chunk = os.pread(
                        fd, remaining, offset + (_PLE_PAGE_SIZE - remaining)
                    )
                    if not chunk:
                        break
                    remaining -= len(chunk)

        # #3602 (Matt Barnson) uses submit/wait to drain failed page batches.
        # Also drain partial submission here before releasing the reader mutex;
        # otherwise close could recycle an FD still used by another page read.
        futures = []
        try:
            # Preserve page-read parallelism without one Future per page.
            task_count = min(fresh.size, _PLE_IO_WORKERS)
            for index in range(task_count):
                futures.append(_PLE_IO_POOL.submit(touch, fresh[index::task_count]))
            for future in futures:
                future.result()
        finally:
            wait(futures)
        seen[fresh] = 1
        return False

    def _rearm_if_slow(self, elapsed: float, row_count: int) -> None:
        """Allow another prefetch after a slow gather, at most once per interval."""
        budget = _PLE_REARM_FLOOR_SECONDS + row_count * _PLE_REARM_PER_ROW_SECONDS
        if elapsed < budget:
            return
        now = time.monotonic()
        if now - self._last_rearm < _PLE_REARM_MIN_INTERVAL_SECONDS:
            return
        self._last_rearm = now
        self._seen_pages = bytearray(len(self._seen_pages))
        self._rearm_count += 1
        logger.info(
            "PLE: warm gather of %d rows took %.1f ms (memcpy budget %.1f ms); "
            "eviction suspected, re-armed seen-page bitmap for %s (#%d)",
            row_count,
            elapsed * 1e3,
            budget * 1e3,
            self.path.name,
            self._rearm_count,
        )

    def _close_resources(self):
        # Caller owns the module resource lock. On exported views leave the mmap
        # attached for a later retry, but release the file descriptor exactly once.
        try:
            if self._mapping is not None:
                self._mapping.close()
                self._mapping = None
        finally:
            if self._file is not None:
                self._file.close()
                self._file = None

    def close(self):
        if os.getpid() != self._owner_pid:
            with _PLE_RESOURCE_LOCK:
                self._close_resources()
            return
        with self._resource_lock:
            with _PLE_RESOURCE_LOCK:
                self._close_resources()


class DiskBackedShardedEmbedding(nn.Module):
    """The 128-way dense or oQ-affine PLE table, gathered from SSD mmap."""

    def __init__(
        self,
        model_path: str | Path,
        prefix: str,
        shard_sizes: tuple[int, ...],
        dims: int,
    ):
        _ple_require_owner()
        super().__init__()
        self._owner_pid = os.getpid()
        self.shard_sizes = shard_sizes
        offsets = [0]
        for size in self.shard_sizes:
            offsets.append(offsets[-1] + size)
        self.shard_offsets = tuple(offsets)
        self.dims = dims
        self.weight_scale = mx.ones((1,), dtype=mx.bfloat16)
        self._prefix = prefix
        self.rows_read = 0
        self.last_uploads = 0
        self.last_prefetch_hit = False
        self._pending: dict[bytes, tuple] = {}
        self._prefetch_lock = Lock()
        self._prefetch_closed = False
        self._prefetch_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="ple-prefetch"
        )
        self.last_touched_shards: tuple[int, ...] = ()
        self._readers: dict[str, _SafeTensorMMap] = {}
        self._tensor_readers: dict[str, _SafeTensorMMap] = {}
        self._shard_specs: dict[
            int, tuple[str, str | None, str | None, int | None, int | None]
        ] = {}

        register_ple_resource(self, priority=1)
        model_path = Path(model_path)
        weight_map = _ple_weight_map(model_path)

        def register_reader(key: str) -> _SafeTensorMMap:
            filename = weight_map[key]
            reader = self._readers.get(filename)
            if reader is None:
                reader = _SafeTensorMMap(model_path / filename)
                self._readers[filename] = reader
            self._tensor_readers[key] = reader
            return reader

        runtime_prefix = prefix
        if runtime_prefix.startswith("model.language_model."):
            runtime_prefix = (
                "language_model.model." + runtime_prefix[len("model.language_model.") :]
            )
        mlx_lm_prefix = prefix.replace("model.language_model.", "model.", 1)
        for shard_index, shard_size in enumerate(self.shard_sizes):
            bases = (
                f"{prefix}.shard_{shard_index}",
                f"{prefix}.shards.{shard_index}",
                f"{runtime_prefix}.shard_{shard_index}",
                f"{runtime_prefix}.shards.{shard_index}",
                f"{mlx_lm_prefix}.{shard_index}",
            )
            base = next(
                (
                    candidate
                    for candidate in bases
                    if f"{candidate}.weight" in weight_map
                ),
                None,
            )
            if base is None:
                raise KeyError(
                    f"SSD-backed PLE shard {shard_index} is absent; "
                    f"checked {', '.join(bases)}"
                )

            weight_key = f"{base}.weight"
            scales_key = f"{base}.scales"
            biases_key = f"{base}.biases"
            weight_reader = register_reader(weight_key)
            weight_shape = weight_reader.tensor_shape(weight_key)
            weight_dtype = weight_reader.tensor_dtype(weight_key)
            if len(weight_shape) != 2 or weight_shape[0] != shard_size:
                raise ValueError(f"Unexpected shape for {weight_key}: {weight_shape}")

            if scales_key not in weight_map and biases_key not in weight_map:
                if weight_shape[1] != dims:
                    raise ValueError(
                        f"Unexpected dense PLE width for {weight_key}: "
                        f"expected {dims}, got {weight_shape[1]}"
                    )
                if weight_dtype not in {"BF16", "F16", "F32", "F8_E4M3"}:
                    raise TypeError(
                        f"SSD-backed dense Qwen4 PLE does not support {weight_dtype}"
                    )
                self._shard_specs[shard_index] = (
                    weight_key,
                    None,
                    None,
                    None,
                    None,
                )
                continue

            if scales_key not in weight_map or biases_key not in weight_map:
                raise ValueError(
                    f"Incomplete affine PLE tensors for {base}: both scales and "
                    "biases are required"
                )
            if weight_dtype != "U32":
                raise TypeError(
                    f"Affine Qwen4 PLE weight must be U32, got {weight_dtype} "
                    f"for {weight_key}"
                )

            scales_reader = register_reader(scales_key)
            biases_reader = register_reader(biases_key)
            scales_shape = scales_reader.tensor_shape(scales_key)
            biases_shape = biases_reader.tensor_shape(biases_key)
            if scales_shape != biases_shape or len(scales_shape) != 2:
                raise ValueError(
                    f"Invalid affine PLE parameter shapes for {base}: "
                    f"scales={scales_shape}, biases={biases_shape}"
                )
            if scales_shape[0] != shard_size or scales_shape[1] <= 0:
                raise ValueError(
                    f"Unexpected affine PLE scale shape for {base}: {scales_shape}"
                )
            if dims % scales_shape[1] != 0:
                raise ValueError(
                    f"Cannot infer affine PLE group size for {base}: "
                    f"dims={dims}, scales={scales_shape}"
                )
            group_size = dims // scales_shape[1]
            packed_bits = weight_shape[1] * 32
            if packed_bits % dims != 0:
                raise ValueError(
                    f"Cannot infer affine PLE bits for {base}: "
                    f"dims={dims}, packed_shape={weight_shape}"
                )
            bits = packed_bits // dims
            if bits not in {2, 3, 4, 5, 6, 8} or group_size not in {32, 64, 128}:
                raise ValueError(
                    f"Unsupported affine PLE layout for {base}: "
                    f"bits={bits}, group_size={group_size}"
                )
            if dims % group_size or weight_shape[1] != dims * bits // 32:
                raise ValueError(
                    f"Inconsistent affine PLE layout for {base}: "
                    f"weight={weight_shape}, scales={scales_shape}, dims={dims}"
                )
            self._shard_specs[shard_index] = (
                weight_key,
                scales_key,
                biases_key,
                bits,
                group_size,
            )

    def _plan(self, host: np.ndarray):
        """Shards, local rows and tensor families for a chunk; None when the touched shards differ."""
        offsets = np.asarray(self.shard_offsets, dtype=np.int64)
        shard = np.searchsorted(offsets, host, side="right") - 1
        local = host - offsets[shard]
        touched = [int(index) for index in np.unique(shard)]
        specs = [self._shard_specs[index] for index in touched]
        bits, group_size = specs[0][3], specs[0][4]
        families = [0] if bits is None else [0, 1, 2]
        dtypes = {
            family: self._tensor_readers[specs[0][family]].tensor_dtype(specs[0][family])
            for family in families
        }
        if any(spec[3:] != (bits, group_size) for spec in specs) or any(
            self._tensor_readers[spec[family]].tensor_dtype(spec[family]) != dtypes[family]
            for spec in specs
            for family in families
        ):
            return None
        return shard, local, touched, specs, families, dtypes, bits, group_size

    def _assemble(self, host: np.ndarray, plan) -> dict[int, np.ndarray]:
        """Copy every family's rows into one host buffer in index order (runs off the main thread on prefetch)."""
        shard, local, touched, specs, families, _, _, _ = plan
        slices = []
        for shard_index, spec in zip(touched, specs):
            positions = np.flatnonzero(shard == shard_index)
            slices.append((positions, local[positions], spec))
        # Advise every small slice before copying any: a decode token's missing
        # pages are then read together, and the copies wait for one drive
        # latency instead of one per row.
        for _, rows, spec in slices:
            if rows.size <= _PLE_POOL_PREFETCH_ROWS:
                for family in families:
                    key = spec[family]
                    self._tensor_readers[key].advise_rows(key, rows)
        buffers: dict[int, np.ndarray] = {}
        for positions, rows, spec in slices:
            for family in families:
                key = spec[family]
                copied, _ = self._tensor_readers[key].rows_np(key, rows)
                buffer = buffers.get(family)
                if buffer is None:
                    buffer = np.empty((host.size, copied.shape[1]), dtype=copied.dtype)
                    buffers[family] = buffer
                buffer[positions] = copied
        return buffers

    def _require_owner(self):
        _ple_require_owner(self._owner_pid)

    def _host_indices(self, indices: mx.array) -> np.ndarray:
        self._require_owner()
        flat = indices.reshape(-1)
        mx.eval(flat)
        host = np.asarray(flat.astype(mx.int64)).reshape(-1)
        if host.size and (int(host.min()) < 0 or int(host.max()) >= self.shard_offsets[-1]):
            raise IndexError("embedding index is outside the sharded vocabulary")
        return host

    def prefetch(self, indices: mx.array) -> None:
        """Assemble a chunk's rows on the prefetch worker; a later call with the same indices consumes them."""
        host = self._host_indices(indices)
        if host.size == 0:
            return
        with self._prefetch_lock:
            if self._prefetch_closed:
                return
            plan = self._plan(host)
            if plan is None:
                return
            key = host.tobytes()
            if key in self._pending:
                return
            # Keep two upcoming chunks; obsolete queued reads need not run.
            while len(self._pending) >= 2:
                _, future = self._pending.pop(next(iter(self._pending)))
                future.cancel()
            self._pending[key] = (
                plan,
                self._prefetch_executor.submit(self._assemble, host, plan),
            )

    def __call__(self, indices: mx.array) -> mx.array:
        self._require_owner()
        with self._prefetch_lock:
            if self._prefetch_closed:
                raise RuntimeError("SSD-backed Qwen4 PLE embedding is closed")
            return self._call_owned(indices)

    def _call_owned(self, indices):
        shape = indices.shape
        host = self._host_indices(indices)
        if host.size == 0:
            return mx.zeros((*shape, self.dims), dtype=self.weight_scale.dtype)
        pending = self._pending.pop(host.tobytes(), None)
        if pending is not None:
            plan, buffers = pending[0], pending[1].result()
            self.last_prefetch_hit = True
        else:
            self.last_prefetch_hit = False
            plan = self._plan(host)
            if plan is None:
                return self._gather_per_shard([int(index) for index in host], shape)
            buffers = self._assemble(host, plan)
        _, _, touched, _, families, dtypes, bits, group_size = plan
        self.last_touched_shards = tuple(touched)
        self.rows_read = int(host.size)
        arrays = [_SafeTensorMMap.to_mx(buffers[family], dtypes[family]) for family in families]
        self.last_uploads = len(arrays)
        values = arrays[0]
        if bits is not None:
            values = mx.dequantize(
                values,
                arrays[1],
                arrays[2],
                group_size=group_size,
                bits=bits,
                mode="affine",
            )
        # Decode in the checkpoint's scale dtype. bf16 rows times an fp16
        # scale promote to fp32.
        values = values.astype(self.weight_scale.dtype) * self.weight_scale
        return values.reshape(*shape, self.dims)

    def _gather_per_shard(self, host_indices: list[int], shape) -> mx.array:
        """Fallback for tables whose touched shards differ in dtype or quantization."""
        self._require_owner()
        shard_indices = [
            bisect_right(self.shard_offsets, index) - 1 for index in host_indices
        ]
        touched = tuple(sorted(set(shard_indices)))
        self.last_touched_shards = touched
        self.rows_read = 0
        result = mx.zeros((len(host_indices), self.dims), dtype=self.weight_scale.dtype)
        for shard_index in touched:
            positions = [
                i
                for i, current_shard in enumerate(shard_indices)
                if current_shard == shard_index
            ]
            local = [
                host_indices[i] - self.shard_offsets[shard_index] for i in positions
            ]
            weight_key, scales_key, biases_key, bits, group_size = self._shard_specs[
                shard_index
            ]
            values = self._tensor_readers[weight_key].rows(weight_key, local)
            if bits is not None:
                assert scales_key is not None
                assert biases_key is not None
                assert group_size is not None
                scales = self._tensor_readers[scales_key].rows(scales_key, local)
                biases = self._tensor_readers[biases_key].rows(biases_key, local)
                values = mx.dequantize(
                    values,
                    scales,
                    biases,
                    group_size=group_size,
                    bits=bits,
                    mode="affine",
                )
            values = values.astype(self.weight_scale.dtype) * self.weight_scale
            self.rows_read += len(local)
            result = result.at[mx.array(positions, dtype=mx.int32)].add(values)
        return result.reshape(*shape, self.dims)

    def close(self):
        if os.getpid() != self._owner_pid:
            # No inherited Future.cancel/result, executor shutdown, or instance
            # lock. The module lock was replaced in the child at fork.
            with _PLE_RESOURCE_LOCK:
                self._prefetch_closed = True
                self._pending.clear()
                for reader in self._readers.values():
                    reader._close_resources()
                self._readers.clear()
                self._tensor_readers.clear()
                self._shard_specs.clear()
            return
        with self._prefetch_lock:
            if not self._prefetch_closed:
                self._prefetch_closed = True
                # Drain workers before closing their mmap views. Never hold the
                # module resource lock while waiting for a worker or row read.
                self._prefetch_executor.shutdown(wait=True, cancel_futures=True)
                self._pending.clear()
            for reader in self._readers.values():
                reader.close()
            self._readers.clear()
            self._tensor_readers.clear()
            self._shard_specs.clear()

    @property
    def _prefix(self):
        return self.__prefix

    @_prefix.setter
    def _prefix(self, value):
        self.__prefix = value


# Shards one windowed-gather launch may read: 3 buffers each (packed weight,
# scales, biases) plus the indices, the window's row offsets and 2 outputs
# stay within Metal's 31 buffer arguments.
_SHARD_WINDOW_MAX = 9

_SHARD_GATHER_KERNELS: dict[int, Any] = {}


def _shard_gather_kernel(window: int):
    """Copy each index's packed row, scales and biases from the one of
    ``window`` consecutive shards that holds it (row offsets in ``offsets``)."""

    kernel = _SHARD_GATHER_KERNELS.get(window)
    if kernel is None:
        select = "\n".join(
            f"        {'if' if k == 0 else 'else if'} "
            f"({f'row < offsets[{k + 1}]' if k < window - 1 else 'true'}) "
            f"{{ w = w{k}; sc = s{k}; bi = b{k}; local = row - offsets[{k}]; }}"
            for k in range(window)
        )
        source = f"""
        uint n = thread_position_in_grid.x;
        uint rows = threads_per_grid.x;
        int64_t row = idx[n];
        const device uint32_t* w;
        const device T* sc;
        const device T* bi;
        int64_t local;
{select}
        for (int j = 0; j < WORDS; ++j) {{
            packed[n * WORDS + j] = w[local * WORDS + j];
        }}
        for (int g = 0; g < GROUPS; ++g) {{
            sb[n * GROUPS + g] = sc[local * GROUPS + g];
            sb[(rows + n) * GROUPS + g] = bi[local * GROUPS + g];
        }}
"""
        names = [f"{kind}{k}" for kind in ("w", "s", "b") for k in range(window)]
        kernel = mx.fast.metal_kernel(
            name=f"omlx_qwen4_ple_shard_gather_{window}",
            input_names=["idx", "offsets", *names],
            output_names=["packed", "sb"],
            source=source,
        )
        _SHARD_GATHER_KERNELS[window] = kernel
    return kernel


_DENSE_SHARD_GATHER_KERNELS: dict[int, Any] = {}


def _dense_shard_gather_kernel(window: int):
    kernel = _DENSE_SHARD_GATHER_KERNELS.get(window)
    if kernel is None:
        select = "\n".join(
            f"        {'if' if k == 0 else 'else if'} "
            f"({f'row < offsets[{k + 1}]' if k < window - 1 else 'true'}) "
            f"{{ w = w{k}; local = row - offsets[{k}]; }}"
            for k in range(window)
        )
        source = f"""
        uint n = thread_position_in_grid.x;
        int64_t row = idx[n];
        const device T* w;
        int64_t local;
{select}
        for (int j = 0; j < DIMS; ++j) {{
            out[n * DIMS + j] = w[local * DIMS + j];
        }}
"""
        names = [f"w{k}" for k in range(window)]
        kernel = mx.fast.metal_kernel(
            name=f"omlx_qwen4_ple_dense_shard_gather_{window}",
            input_names=["idx", "offsets", *names],
            output_names=["out"],
            source=source,
        )
        _DENSE_SHARD_GATHER_KERNELS[window] = kernel
    return kernel


def _buffer_address(a: mx.array) -> int:
    return np.frombuffer(memoryview(a), dtype=np.uint8).ctypes.data


def _bound_rows(a: mx.array) -> mx.array:
    """The leading rows of ``a`` for a launch that indexes all of ``a`` from
    the bound pointer, or ``a`` itself when that view would not alias it.

    MLX adds each newly bound array's whole data size to a per-command-buffer
    count and commits the buffer past its cap (50 Mi elements on Max and Ultra
    GPUs), so a gather over whole PLE shards (50M elements each) ends a command
    buffer. A view of the first rows at the same address reads the same bytes
    and counts only itself; eight or more elements keep it a device buffer
    (MLX passes smaller inputs by value).
    """
    view = a[: max(1, -(-8 // a.shape[-1]))]
    mx.eval(view)
    if memoryview(view).c_contiguous and _buffer_address(view) == _buffer_address(a):
        return view
    return a


def even_shard_sizes(num_embeddings: int, num_shards: int) -> tuple[int, ...]:
    if num_shards <= 0 or num_shards > num_embeddings:
        raise ValueError("num_shards must be in [1, num_embeddings]")
    base, remainder = divmod(num_embeddings, num_shards)
    return tuple(base + (1 if index < remainder else 0) for index in range(num_shards))


def _ple_weight_map(model_path: Path) -> dict[str, str]:
    index_path = model_path / "model.safetensors.index.json"
    if index_path.is_file():
        return json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
    weight_map = {}
    for path in sorted(model_path.glob("*.safetensors")):
        with path.open("rb") as handle:
            header_size = struct.unpack("<Q", handle.read(8))[0]
            weight_map.update(dict.fromkeys(json.loads(handle.read(header_size)), path.name))
    return weight_map


def _ngram_tables_per_head(layer_idx: int, heads: int | None = None) -> bool:
    """Whether the bound checkpoint stores one n-gram table per head, as
    mlx-lm's Qwen4 conversion does, instead of the padded 128-way split."""
    if _PLE_RUNTIME_MODEL_PATH is None:
        return False
    weight_map = _ple_weight_map(_PLE_RUNTIME_MODEL_PATH)
    key = f"model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding.0.weight"
    if key in weight_map:
        return True
    # Unsloth: such a model saved again keeps its per-head tables as shards.
    if heads is None:
        return False
    shards = f"language_model.model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding.shards."
    return f"{shards}0.weight" in weight_map and f"{shards}{heads}.weight" not in weight_map


class ShardedEmbedding(nn.Module):
    """Embedding kept in checkpoint-sized row shards to avoid a 100 GB join."""

    def __init__(self, shard_sizes: tuple[int, ...], dims: int):
        super().__init__()
        self.shard_sizes = shard_sizes
        self.shards = [nn.Embedding(size, dims) for size in self.shard_sizes]
        # Official FP8 checkpoints keep one shared scale for every PLE shard.
        # Decode only the selected rows so the 100 GB table stays compact.
        self.weight_scale = mx.ones((1,), dtype=mx.bfloat16)
        offsets = [0]
        for size in self.shard_sizes:
            offsets.append(offsets[-1] + size)
        self.shard_offsets = tuple(offsets)
        self.dims = dims

    def __call__(
        self, indices: mx.array, column_ranges: tuple | None = None
    ) -> mx.array:
        fused = getattr(self, "fused", None)
        if fused is not None:
            return fused(indices) * self.weight_scale
        if column_ranges is not None:
            values = self._windowed_lookup(indices, column_ranges)
            if values is not None:
                return values * self.weight_scale

        flat = indices.reshape(-1)
        # One tiny host sync avoids scheduling gathers against all 128 giant
        # PLE shards for every token.
        mx.eval(flat)
        host = np.array(flat).astype(np.int64, copy=False)
        if not host.size:
            return self.shards[0](flat).reshape(*indices.shape, self.dims)
        offsets = np.asarray(self.shard_offsets, dtype=np.int64)
        if int(host.min()) < 0 or int(host.max()) >= int(offsets[-1]):
            raise IndexError("embedding index is outside the sharded vocabulary")

        # Group rows by shard on the host, gather each touched shard once, and
        # restore token order with one inverse permutation.
        shard = np.searchsorted(offsets, host, side="right") - 1
        order = np.argsort(shard, kind="stable")
        touched, starts = np.unique(shard[order], return_index=True)
        ends = np.append(starts[1:], order.size)
        parts = []
        for shard_index, start, end in zip(touched, starts, ends):
            local = host[order[start:end]] - offsets[shard_index]
            values = self.shards[int(shard_index)](mx.array(local.astype(np.int32)))
            if values.dtype == mx.uint8:
                values = mx.from_fp8(values, dtype=mx.bfloat16)
            parts.append(values)
        values = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)
        inverse = np.empty_like(order)
        inverse[order] = np.arange(order.size)
        values = mx.take(values, mx.array(inverse.astype(np.int32)), axis=0)
        return (values * self.weight_scale).reshape(*indices.shape, self.dims)

    def _windowed_lookup(
        self, indices: mx.array, column_ranges: tuple
    ) -> mx.array | None:
        """The rows of ``indices`` without a host sync, or None.

        Column ``c`` of ``indices`` holds rows in ``column_ranges[c]``, which
        spans a few consecutive shards, so one launch per column picks each
        row's shard on the device and copies its packed row, scales and
        biases. One ``mx.dequantize`` of the gathered rows then gives the
        values each shard's lookup gives.
        """

        layout = getattr(self, "_window_layout", None)
        if layout is None:
            layout = self._uniform_affine_layout()
            if not layout:
                layout = self._uniform_dense_layout()
            self._window_layout = layout
            self._window_offsets = {}
            self._bound_shards = {}
        if (
            not layout
            or not indices.size
            or indices.shape[-1] != len(column_ranges)
            or mx.default_device() != mx.gpu
        ):
            return None
        windows = []
        for low, high in column_ranges:
            start = bisect_right(self.shard_offsets, low) - 1
            stop = bisect_right(self.shard_offsets, high - 1)
            if stop - start > _SHARD_WINDOW_MAX:
                return None
            windows.append((start, stop))

        rows = indices.size // len(column_ranges)
        columns = mx.contiguous(
            indices.reshape(rows, len(column_ranges)).astype(mx.int64).T
        )
        if layout[0] == "dense":
            weight_dtype = layout[1]
            gathered_cols = []
            for column, (start, stop) in enumerate(windows):
                views, offsets = self._window_operands(start, stop, ("weight",))
                gathered = _dense_shard_gather_kernel(stop - start)(
                    inputs=[columns[column], offsets, *(view[0] for view in views)],
                    template=[("T", weight_dtype), ("DIMS", self.dims)],
                    grid=(rows, 1, 1),
                    threadgroup=(min(rows, 64), 1, 1),
                    output_shapes=[(rows, self.dims)],
                    output_dtypes=[weight_dtype],
                )[0]
                gathered_cols.append(gathered)
            values = mx.stack(gathered_cols, axis=1)
            if weight_dtype == mx.uint8:
                values = mx.from_fp8(values, dtype=mx.bfloat16)
            return values.reshape(*indices.shape, self.dims)

        words, groups = layout
        first = self.shards[0]
        packed, scales, biases = [], [], []
        for column, (start, stop) in enumerate(windows):
            views, offsets = self._window_operands(
                start, stop, ("weight", "scales", "biases")
            )
            gathered = _shard_gather_kernel(stop - start)(
                inputs=[
                    columns[column],
                    offsets,
                    *(view[0] for view in views),
                    *(view[1] for view in views),
                    *(view[2] for view in views),
                ],
                template=[
                    ("T", first.scales.dtype),
                    ("WORDS", words),
                    ("GROUPS", groups),
                ],
                grid=(rows, 1, 1),
                threadgroup=(min(rows, 64), 1, 1),
                output_shapes=[(rows, words), (2, rows, groups)],
                output_dtypes=[first.weight.dtype, first.scales.dtype],
            )
            packed.append(gathered[0])
            scales.append(gathered[1][0])
            biases.append(gathered[1][1])
        values = mx.dequantize(
            mx.stack(packed, axis=1).reshape(-1, words),
            scales=mx.stack(scales, axis=1).reshape(-1, groups),
            biases=mx.stack(biases, axis=1).reshape(-1, groups),
            group_size=first.group_size,
            bits=first.bits,
            mode=first.mode,
        )
        return values.reshape(*indices.shape, self.dims)

    def _window_operands(self, start: int, stop: int, names: tuple[str, ...]):
        bound = self._bound_shards
        views = []
        for index in range(start, stop):
            shard = self.shards[index]
            entry = bound.get(index)
            if entry is None or entry[0] is not shard.weight:
                entry = bound[index] = (
                    shard.weight,
                    *(_bound_rows(getattr(shard, name)) for name in names),
                )
            views.append(entry[1:])
        offsets = self._window_offsets.get((start, stop))
        if offsets is None:
            offsets = self._window_offsets[start, stop] = mx.array(
                self.shard_offsets[start : stop + 1], dtype=mx.int64
            )
        return views, offsets

    def _uniform_affine_layout(self) -> tuple[int, int] | bool:
        """(packed words, groups) per row when every shard is an affine
        QuantizedEmbedding of one layout, else False."""

        shards = self.shards
        if not shards or not all(
            type(shard) is nn.QuantizedEmbedding for shard in shards
        ):
            return False
        first = shards[0]
        if first.mode != "affine" or getattr(first, "biases", None) is None:
            return False
        words, groups = first.weight.shape[1], first.scales.shape[1]
        for shard in shards:
            if (
                shard.weight.ndim != 2
                or shard.weight.shape[1] != words
                or shard.scales.shape[1:] != (groups,)
                or shard.biases is None
                or shard.biases.shape != shard.scales.shape
                or (shard.group_size, shard.bits, shard.mode)
                != (first.group_size, first.bits, first.mode)
                or (shard.weight.dtype, shard.scales.dtype, shard.biases.dtype)
                != (first.weight.dtype, first.scales.dtype, first.biases.dtype)
            ):
                return False
        return words, groups

    def _uniform_dense_layout(self) -> tuple[str, mx.Dtype] | bool:
        shards = self.shards
        if not shards or not all(type(shard) is nn.Embedding for shard in shards):
            return False
        first = shards[0]
        dtype = first.weight.dtype
        if dtype not in (mx.bfloat16, mx.float16, mx.float32, mx.uint8):
            return False
        for shard in shards:
            if (
                shard.weight.ndim != 2
                or shard.weight.shape[1] != self.dims
                or shard.weight.dtype != dtype
            ):
                return False
        return ("dense", dtype)

    def fuse_quantized_shards(
        self, load_sources: Callable[[], list | None] | None = None
    ) -> bool:
        """Join compatible packed shards without dequantizing the PLE table.

        Resident Qwen4 PLE otherwise synchronizes token IDs to the host before
        every lookup so it can choose among 128 enormous shard buffers.  A
        single packed embedding keeps exactly the same affine rows while making
        the lookup a normal device-side gather.  The caller owns the temporary
        peak-memory admission check required while old and joined buffers
        coexist.  ``load_sources`` runs only once the shards can be joined, and
        its copies are used only when every packed array matches in shape and
        dtype.
        """

        if getattr(self, "fused", None) is not None:
            return False
        shards = list(self.shards)
        if not shards or not all(
            type(shard) is nn.QuantizedEmbedding for shard in shards
        ):
            return False
        first = shards[0]
        if not all(
            shard.dims == first.dims
            and shard.group_size == first.group_size
            and shard.bits == first.bits
            and shard.mode == first.mode
            and shard.weight.dtype == first.weight.dtype
            and shard.scales.dtype == first.scales.dtype
            and (shard.biases is None) == (first.biases is None)
            and (shard.biases is None or shard.biases.dtype == first.biases.dtype)
            for shard in shards
        ):
            return False

        total_rows = sum(int(shard.weight.shape[0]) for shard in shards)
        if total_rows != self.shard_offsets[-1] or first.dims != self.dims:
            return False

        sources = load_sources() if load_sources is not None else None
        if not sources or [_packed_layout(s) for s in sources] != [
            _packed_layout(s) for s in shards
        ]:
            sources = shards
        fused = nn.QuantizedEmbedding(
            1,
            self.dims,
            group_size=first.group_size,
            bits=first.bits,
            mode=first.mode,
        )
        fused.weight = mx.concatenate([shard.weight for shard in sources], axis=0)
        fused.scales = mx.concatenate([shard.scales for shard in sources], axis=0)
        if first.biases is None:
            fused.biases = None
        else:
            fused.biases = mx.concatenate([shard.biases for shard in sources], axis=0)
        fused.num_embeddings = total_rows
        arrays = [fused.weight, fused.scales]
        if fused.biases is not None:
            arrays.append(fused.biases)
        mx.eval(*arrays)
        self.fused = fused
        self.shards = []
        return True


def _packed_layout(shard) -> tuple:
    return tuple(
        None if array is None else (array.shape, array.dtype)
        for array in (
            getattr(shard, name, None) for name in ("weight", "scales", "biases")
        )
    )


def _droppable_ple_shards(layer_idx: int) -> list | None:
    """Read PLE shards lazily from a single layer.

    The loader continues to reference installed shards until loading completes.
    Joining the shards keeps them all in memory in addition to the joined table,
    doubling the table's memory consumption. Create a separate, uniquely droppable
    reference for the join, so the memory can be immediately freed.
    """
    if _PLE_RUNTIME_MODEL_PATH is None:
        return None
    index = _PLE_RUNTIME_MODEL_PATH / "model.safetensors.index.json"
    if not index.exists():
        return None
    key_re = re.compile(
        rf"layers\.{layer_idx}\.ple\.ple_embedding\.ngram_embedding"
        r"\.(?:shards?[._])?(\d+)\.(weight|scales|biases)$"
    )
    files, shards = {}, {}
    for key, filename in json.loads(index.read_text(encoding="utf-8"))["weight_map"].items():
        if match := key_re.search(key):
            if filename not in files:
                files[filename] = mx.load(str(index.parent / filename))
            shard = shards.setdefault(int(match[1]), {"biases": None})
            shard[match[2]] = files[filename][key]
    return [SimpleNamespace(**shards[i]) for i in sorted(shards)]


def fuse_resident_ple_embeddings(
    model: nn.Module,
    *,
    minimum_physical_memory: int = 192 * 1024**3,
) -> int:
    """Fuse resident affine PLE shards only where the temporary peak is safe."""

    if get_ple_runtime_mode() != "resident":
        return 0
    physical_memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    if physical_memory < minimum_physical_memory:
        return 0

    fused = 0
    language_model = getattr(model, "language_model", None)
    layers = getattr(getattr(language_model, "model", None), "layers", ())
    for layer in layers:
        ple = getattr(layer, "ple", None)
        embedding = getattr(
            getattr(ple, "ple_embedding", None),
            "ngram_embedding",
            None,
        )
        if type(embedding) is ShardedEmbedding and embedding.fuse_quantized_shards(
            partial(_droppable_ple_shards, ple.ple_embedding.layer_idx)
        ):
            fused += 1
    if fused:
        # Drop any unused cache items, such as PLE shards, to prevent OOM. Make sure the
        # GPU is not referencing them first
        mx.synchronize()
        mx.clear_cache()
    return fused


class Qwen4ExpNGramEmbedding(nn.Module):
    def __init__(
        self,
        config: TextConfig,
        embedding_dim: int,
        layer_idx: int,
        ple_layer_index: int,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.ngram_size = config.ngram_size
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = config.heads_per_ngram
        self.ngram_heads = self.context_len * self.heads_per_ngram
        self.ple_layer_index = ple_layer_index
        self.unigram_vocab_size = config.vocab_size
        self.seed = config.seed
        eos = config.eos_token_id
        self.eos_token_id = eos[0] if isinstance(eos, list) else eos

        head_vocab_sizes = []
        head_offsets = []
        total_vocab_size = 0
        for head_idx in range(self.ngram_heads):
            global_head_idx = ple_layer_index * self.ngram_heads + head_idx
            size = _find_nth_prime_after(
                config.ngram_vocab_size_base - 1, global_head_idx + 1
            )
            head_vocab_sizes.append(size)
            head_offsets.append(total_vocab_size)
            total_vocab_size += size

        self.layer_multipliers = _build_layer_multipliers(
            self.unigram_vocab_size,
            self.ngram_size,
            ple_layer_index,
            self.seed,
        )
        self.ngram_heads_vocab_sizes = mx.array(head_vocab_sizes, dtype=mx.int64)
        self.ngram_heads_offsets = mx.array(head_offsets, dtype=mx.int64)
        # Rows each head's indices fall in (the sharded lookup picks shards
        # per head on the device).
        self._head_row_ranges = tuple(
            (offset, offset + size)
            for offset, size in zip(head_offsets, head_vocab_sizes)
        )
        if _ngram_tables_per_head(layer_idx, len(head_vocab_sizes)):
            shard_sizes = tuple(head_vocab_sizes)
        else:
            divisor = config.make_ngram_vocab_size_divisible_by
            padded_vocab_size = math.ceil(total_vocab_size / divisor) * divisor
            shard_sizes = even_shard_sizes(padded_vocab_size, config.split_ngram_parts)
        embedding_args = (shard_sizes, embedding_dim // self.ngram_heads)
        if _PLE_RUNTIME_MODE == "mmap":
            if _PLE_RUNTIME_MODEL_PATH is None:
                raise RuntimeError("SSD-backed PLE has no configured model path")
            prefix = (
                f"model.language_model.layers.{layer_idx}.ple.ple_embedding."
                "ngram_embedding"
            )
            self.ngram_embedding = DiskBackedShardedEmbedding(
                _PLE_RUNTIME_MODEL_PATH,
                prefix,
                *embedding_args,
            )
        else:
            self.ngram_embedding = ShardedEmbedding(*embedding_args)

    def _shift_right_ignore_eos(self, token_ids: mx.array, shift: int):
        if shift == 0:
            return token_ids
        batch, seq_len = token_ids.shape
        positions = mx.arange(seq_len, dtype=mx.int64)
        eos_positions = mx.where(token_ids == self.eos_token_id, positions, -1)
        previous_eos_inclusive = mx.cummax(eos_positions, axis=1)
        previous_eos = mx.concatenate(
            [mx.full((batch, 1), -1, dtype=mx.int64), previous_eos_inclusive[:, :-1]],
            axis=1,
        )
        segment_start = previous_eos + 1
        position_in_segment = positions[None] - segment_start
        source_positions = positions - shift
        gather_positions = mx.broadcast_to(
            mx.maximum(source_positions, 0)[None], (batch, seq_len)
        )
        shifted = mx.take_along_axis(token_ids, gather_positions, axis=1)
        valid = (position_in_segment >= shift) & (source_positions[None] >= 0)
        return mx.where(valid, shifted, self.eos_token_id)

    def _previous_context(
        self, input_ids: mx.array, cache: ArraysCache | None
    ) -> mx.array:
        batch = input_ids.shape[0]
        if cache is not None and cache[3] is not None:
            return cache[3]
        return mx.full(
            (batch, self.context_len), self.eos_token_id, dtype=mx.int64
        )

    def _ngram_indices(self, token_history: mx.array, length: int) -> mx.array:
        """Hashed table rows for the last ``length`` tokens of ``token_history``."""
        shifted_tokens = [
            self._shift_right_ignore_eos(token_history, shift)
            for shift in range(self.ngram_size)
        ]
        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start = (ngram - 2) * self.heads_per_ngram
            end = start + self.heads_per_ngram
            mixed_ids = shifted_tokens[0] * self.layer_multipliers[0]
            for position in range(1, ngram):
                mixed_ids = mx.bitwise_xor(
                    mixed_ids,
                    shifted_tokens[position] * self.layer_multipliers[position],
                )
            sizes = self.ngram_heads_vocab_sizes[start:end]
            offsets = self.ngram_heads_offsets[start:end]
            ngram_ids = mixed_ids[..., None] % sizes[None, None]
            blocks.append(ngram_ids + offsets[None, None])

        return mx.concatenate(blocks, axis=-1)[:, -length:]

    def prefetch(self, next_ids: mx.array, previous_context: mx.array) -> None:
        """Gather the rows of an upcoming chunk ahead of time (SSD-backed tables only)."""
        prefetch = getattr(self.ngram_embedding, "prefetch", None)
        if prefetch is None:
            return
        next_ids = next_ids.astype(mx.int64)
        history = mx.concatenate([previous_context.astype(mx.int64), next_ids], axis=-1)
        prefetch(self._ngram_indices(history, next_ids.shape[1]))

    def __call__(self, input_ids: mx.array, cache: Optional[ArraysCache]):
        input_ids = input_ids.astype(mx.int64)
        previous_context = self._previous_context(input_ids, cache)

        token_history = mx.concatenate([previous_context, input_ids], axis=-1)
        if cache is not None:
            cache.update_window(3, token_history, self.context_len)

        ngram_ids = self._ngram_indices(token_history, input_ids.shape[1])
        if type(self.ngram_embedding) is ShardedEmbedding:
            embeddings = self.ngram_embedding(ngram_ids, self._head_row_ranges)
        else:
            embeddings = self.ngram_embedding(ngram_ids)
        return embeddings.reshape(*embeddings.shape[:-2], -1)


# MLX sends dilated depthwise convolutions through its grouped implicit GEMM
# (one GEMM group per channel: ~8.7 ms for the 6k-row, 10240-channel PLE short
# conv). This kernel is MLX's own depthwise_conv_1d arithmetic (sequential fp32
# sum of bf16 products, one rounding) with a dilation; it is checked bit-equal
# against mx.conv1d on first use.
_DEPTHWISE_CONV_SOURCE = r"""
    const uint c = thread_position_in_grid.x;
    const uint t = thread_position_in_grid.y;
    const uint b = thread_position_in_grid.z;
    if (c >= C) return;
    // Row counts come from the grid so one pipeline serves every length.
    const size_t t_out = threads_per_grid.y;
    const size_t t_in = t_out + (K - 1) * DIL;
    const device T* src = x + ((size_t)b * t_in + t) * C + c;
    float acc = 0.0f;
    for (int i = 0; i < K; ++i) {
        acc += static_cast<float>(src[(size_t)i * DIL * C]) *
            static_cast<float>(w[c * K + i]);
    }
    y[((size_t)b * t_out + t) * C + c] = static_cast<T>(acc);
"""
_DEPTHWISE_CONV_STATE = {
    "enabled": True,
    "kernel": None,
    "validated": False,
}


def _depthwise_conv1d(conv: nn.Conv1d, x: mx.array) -> mx.array:
    """``conv(x)`` for a bias-free depthwise (groups == channels) Conv1d."""

    weight = getattr(conv, "weight", None)
    state = _DEPTHWISE_CONV_STATE
    if not (
        state["enabled"]
        and isinstance(weight, mx.array)
        and x.ndim == 3
        and weight.ndim == 3
        and weight.shape[-1] == 1
        and weight.shape[0] == x.shape[-1] == getattr(conv, "groups", None)
        and getattr(conv, "stride", None) == 1
        and getattr(conv, "padding", None) == 0
        and isinstance(getattr(conv, "dilation", None), int)
        and "bias" not in conv
        and x.dtype == weight.dtype
        and x.dtype in (mx.bfloat16, mx.float16, mx.float32)
        and mx.default_device() == mx.gpu
    ):
        return conv(x)
    batch, rows, channels = x.shape
    taps = weight.shape[1]
    out_rows = rows - (taps - 1) * conv.dilation
    if out_rows <= 0:
        return conv(x)
    try:
        if state["kernel"] is None:
            state["kernel"] = mx.fast.metal_kernel(
                name="omlx_qwen4_depthwise_conv1d",
                input_names=["x", "w"],
                output_names=["y"],
                source=_DEPTHWISE_CONV_SOURCE,
            )
        output = state["kernel"](
            inputs=[x, weight],
            template=[
                ("T", x.dtype),
                ("C", channels),
                ("K", taps),
                ("DIL", conv.dilation),
            ],
            grid=(channels, out_rows, batch),
            threadgroup=(min(256, channels), 1, 1),
            output_shapes=[(batch, out_rows, channels)],
            output_dtypes=[x.dtype],
        )[0]
        if not state["validated"]:
            reference = conv(x)
            mx.eval(output, reference)
            if not mx.array_equal(output, reference).item():
                raise RuntimeError("depthwise conv kernel differs from mx.conv1d")
            state["validated"] = True
            return reference
        return output
    except Exception as exc:  # noqa: BLE001 - optional fast path
        state["enabled"] = False
        logger.warning("Qwen4 PLE depthwise conv kernel disabled: %s", exc)
        return conv(x)


class Qwen4ExpPLELayer(nn.Module):
    def __init__(self, config: TextConfig, layer_idx: int, ple_layer_index: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        hc_hidden_size = self.hidden_size * self.hc_count
        self.ple_embedding = Qwen4ExpNGramEmbedding(
            config, config.ple_embed_dim, layer_idx, ple_layer_index
        )
        self.key_proj = nn.Linear(config.ple_embed_dim, hc_hidden_size, bias=False)
        self.value_proj = nn.Linear(config.ple_embed_dim, self.hidden_size, bias=False)
        self.norm_key = Qwen4ExpRMSNorm(
            hc_hidden_size,
            group_size=self.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.norm_query = Qwen4ExpRMSNorm(
            hc_hidden_size,
            group_size=self.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.norm_conv = Qwen4ExpRMSNorm(
            hc_hidden_size,
            group_size=self.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.conv_dilation = config.ngram_size
        self.short_conv_state_len = (
            config.ple_conv_kernel_size - 1
        ) * self.conv_dilation
        self.conv1d = nn.Conv1d(
            hc_hidden_size,
            hc_hidden_size,
            kernel_size=config.ple_conv_kernel_size,
            dilation=self.conv_dilation,
            groups=hc_hidden_size,
            bias=False,
        )

    def _short_conv(self, x: mx.array, cache: Optional[ArraysCache]):
        batch = x.shape[0]
        if cache is not None and cache[2] is not None:
            state = cache[2]
        else:
            state = mx.zeros(
                (batch, self.short_conv_state_len, x.shape[-1]), dtype=x.dtype
            )
        conv_input = mx.concatenate([state, x], axis=1)
        if cache is not None:
            cache.update_window(2, conv_input, self.short_conv_state_len)
        return nn.silu(_depthwise_conv1d(self.conv1d, conv_input)), state

    def __call__(
        self,
        hidden_states: mx.array,
        input_ids: mx.array,
        cache: Optional[ArraysCache],
        mask: Optional[mx.array],
        target_verify: bool = False,
    ):
        capture_speculative_state = target_verify and input_ids.shape[1] > 1
        if cache is not None:
            cache._qwen4_exp_ple_speculative_state = None
        history = None
        if capture_speculative_state and cache is not None:
            history = self.ple_embedding._previous_context(
                input_ids.astype(mx.int64), cache
            )
        # Any other table dtype would promote the residual stream to fp32.
        embeddings = self.ple_embedding(input_ids, cache).astype(hidden_states.dtype)
        keys = self.norm_key(
            (
                _target_verify_linear(self.key_proj, embeddings)
                if target_verify
                else self.key_proj(embeddings)
            )
        ).reshape(*hidden_states.shape[:-1], self.hc_count, self.hidden_size)
        values = (
            _target_verify_linear(self.value_proj, embeddings)
            if target_verify
            else self.value_proj(embeddings)
        )
        queries = self.norm_query(hidden_states).reshape(
            *hidden_states.shape[:-1], self.hc_count, self.hidden_size
        )
        gate = mx.sum(keys * queries, axis=-1, keepdims=True) / math.sqrt(
            self.hidden_size
        )
        gate = mx.sign(gate) * mx.sqrt(mx.maximum(mx.abs(gate), 1e-6))
        gated_values = mx.sigmoid(gate) * values[..., None, :]
        gated_values = gated_values.reshape(*hidden_states.shape)
        normed = self.norm_conv(gated_values)
        if mask is not None and isinstance(mask, mx.array) and mask.ndim == 2:
            gated_values = mx.where(mask[..., None], gated_values, 0)
            normed = mx.where(mask[..., None], normed, 0)
        conv_output, conv_state = self._short_conv(normed, cache)
        if history is not None and cache is not None:
            cache._qwen4_exp_ple_speculative_state = _PLESpeculativeState(
                history=history,
                input_ids=input_ids.astype(mx.int64),
                conv_state=conv_state,
                conv_inputs=normed,
            )
        return gated_values + conv_output


def _hc_write(hyper_input, branch, weights):
    injection = branch[..., None, :] * weights[..., None]
    return hyper_input + injection.reshape(*hyper_input.shape)


class Qwen4ExpDecoderLayer(nn.Module):
    def __init__(self, config: TextConfig, layer_idx: int):
        super().__init__()
        self.is_linear = config.layer_types[layer_idx] == "linear_attention"
        if self.is_linear:
            self.linear_attn = Qwen4ExpGatedDeltaNet(config)
        else:
            self.self_attn = Qwen4ExpAttention(config)
        self.mlp = Qwen3_5MoeSparseMoeBlock(config)
        ple_index = (
            config.ple_layer_ids.index(layer_idx + 1)
            if layer_idx + 1 in config.ple_layer_ids
            else None
        )
        if ple_index is not None:
            self.ple = Qwen4ExpPLELayer(config, layer_idx, ple_index)
        self.attn_hyper_connection = Qwen4ExpGatedResidual(config)
        self.mlp_hyper_connection = Qwen4ExpGatedResidual(config)

    def __call__(
        self,
        hidden_states: mx.array,
        input_ids: mx.array,
        mask: Optional[mx.array],
        cache: Optional[Any],
        position_ids: Optional[mx.array],
        gdn_sink=None,
        target_verify: bool = False,
        write=None,
        defer_write: bool = False,
    ):
        """``write`` is the previous layer's pending (branch, gate) residual
        write onto ``hidden_states``. ``defer_write`` returns this layer's own
        pending write as ``(residual, branch, gate)`` instead of applying it."""
        # Children by item (one dict lookup, not nn.Module.__getattr__):
        # this runs for every layer of every decode step.
        if "ple" in self:
            if write is not None:
                # The PLE block reads the full residual.
                hidden_states = _hc_write(hidden_states, *write)
                write = None
            hidden_states = hidden_states + self["ple"](
                hidden_states,
                input_ids,
                cache,
                mask,
                target_verify=target_verify,
            )

        mixed, hyper_input, injection_weights = self["attn_hyper_connection"](
            hidden_states,
            target_verify=target_verify,
            write=write,
        )
        if self.is_linear:
            linear_attn = self["linear_attn"]
            branch = (
                _VERIFIER._gated_delta(linear_attn, mixed, mask, cache)
                if target_verify
                else linear_attn(mixed, mask=mask, cache=cache)
            )
        else:
            branch = self["self_attn"](
                mixed,
                mask=mask,
                cache=cache,
                position_ids=position_ids,
                target_verify=target_verify,
            )
        mixed, hyper_input, injection_weights = self["mlp_hyper_connection"](
            hyper_input,
            target_verify=target_verify,
            write=(branch, injection_weights),
        )
        mlp = self["mlp"]
        branch = _VERIFIER._feed_forward(mlp, mixed) if target_verify else mlp(mixed)
        if defer_write:
            return hyper_input, branch, injection_weights
        return _hc_write(hyper_input, branch, injection_weights)


class Qwen4ExpModel(nn.Module):
    def __init__(self, config: TextConfig):
        super().__init__()
        self.args = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [
            Qwen4ExpDecoderLayer(config, layer_idx)
            for layer_idx in range(config.num_hidden_layers)
        ]
        self.hyper_connection_mixer = Qwen4ExpGatedResidual(config, use_combine=False)
        self.ssm_idx = next(
            (i for i, layer in enumerate(self.layers) if layer.is_linear), 0
        )
        self.fa_idx = next(
            (i for i, layer in enumerate(self.layers) if not layer.is_linear), 0
        )

    def __call__(
        self,
        inputs: mx.array,
        inputs_embeds: Optional[mx.array] = None,
        mask: Optional[mx.array] = None,
        cache=None,
        position_ids: Optional[mx.array] = None,
        capture_layer_ids=None,
        hidden_sink=None,
        gdn_sink=None,
        **kwargs,
    ):
        del kwargs
        if cache is not None and any(
            getattr(c, "_speculation", None) is not None for c in cache
        ):
            gdn_sink = []
        hidden_states = (
            self.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds
        )
        hidden_states = mx.tile(hidden_states, (1, 1, self.args.hc_count))
        if cache is None:
            cache = [None] * len(self.layers)

        fa_mask = _create_qwen3_5_attention_mask(hidden_states, cache[self.fa_idx])
        ssm_mask = q35_language._create_qwen3_5_ssm_mask(
            hidden_states, cache[self.ssm_idx]
        )
        if mask is not None and isinstance(mask, mx.array) and mask.ndim == 2:
            ssm_mask = mask

        capture = set(capture_layer_ids or [])
        # Unsloth: a batch-one, one-row call under speculation (a verify round
        # trimmed to its pending token) runs the serial decode step, as oMLX's
        # host runs its one-row windows: the verify arithmetic is not the decode
        # step's below two rows. mlx-vlm's ordinary forward records its cache
        # transitions in the open transaction, which keeps the whole row.
        target_verify = gdn_sink is not None and not (
            _ROW_EXACT_VERIFY
            and inputs_embeds is None
            and tuple(inputs.shape) == (1, 1)
        )
        # Each layer's tail residual write stays pending and is applied inside
        # the next hyper-connection norm; ``hidden_states`` is the residual
        # before it.
        defer_write = hc_fused.write_enabled()
        # Every layer keeps the residual's leading (batch, rows) dims.
        eager = (
            _EAGER_DISPATCH
            and hidden_states.shape[0] * hidden_states.shape[1]
            <= _EAGER_DISPATCH_MAX_ROWS
        )
        write = None
        for index, (layer, layer_cache) in enumerate(zip(self.layers, cache)):
            layer_mask = ssm_mask if layer.is_linear else fa_mask
            hidden_states = layer(
                hidden_states,
                inputs,
                mask=layer_mask,
                cache=layer_cache,
                position_ids=position_ids,
                gdn_sink=gdn_sink,
                target_verify=target_verify,
                write=write,
                defer_write=defer_write,
            )
            if defer_write:
                hidden_states, write = hidden_states[0], hidden_states[1:]
            if eager and (
                index < _EAGER_DISPATCH_WARMUP or index % _EAGER_DISPATCH_EVERY == 0
            ):
                mx.async_eval(hidden_states, *(write or ()))
            if hidden_sink is not None and index in capture:
                if write is None:
                    mixed = self.hyper_connection_mixer(
                        hidden_states, target_verify=target_verify
                    )
                else:
                    mixed, hidden_states = self.hyper_connection_mixer(
                        hidden_states, target_verify=target_verify, write=write
                    )
                    write = None
                hidden_sink.append(mixed)

        mixed = None
        if write is not None:
            # The final mixer applies the last write and returns the residual.
            mixed, hidden_states = self.hyper_connection_mixer(
                hidden_states, target_verify=target_verify, write=write
            )

        if inputs_embeds is None and gdn_sink is None and not _MTP_ONE_ROW_STEP.get():
            host_ref = getattr(self, "_omlx_mtp_prime_host", None)
            host = host_ref() if host_ref is not None else None
            if host is not None:
                from ._omlx.shims import prompt_priming

                if prompt_priming.capture_eligible(host, cache):
                    prompt_priming.maybe_capture(
                        host,
                        inputs,
                        hidden_states,
                        cache,
                    )

        if hidden_sink is not None and capture_layer_ids == []:
            # Lightning MTP consumes all residual streams before the final
            # mixer. Ordinary layer captures retain their mixed representation.
            hidden_sink.append(hidden_states)

        if mixed is None:
            mixed = self.hyper_connection_mixer(
                hidden_states, target_verify=target_verify
            )
        return mixed


class Qwen4ExpMTPModule(nn.Module):
    """Embedded one-layer draft head for Qwen4 Lightning MTP."""

    def __init__(self, args: TextConfig):
        super().__init__()
        self.hidden_size = args.hidden_size
        self.hc_count = args.hc_count
        hc_hidden_size = self.hc_count * self.hidden_size
        self.pre_fc_norm_embedding = Qwen4ExpRMSNorm(
            self.hidden_size,
            eps=args.rms_norm_eps,
        )
        self.pre_fc_norm_hidden = Qwen4ExpRMSNorm(
            hc_hidden_size,
            eps=args.rms_norm_eps,
        )
        self.fc_embedding = nn.Linear(
            self.hidden_size,
            self.hidden_size,
            bias=False,
        )
        self.fc_hidden = nn.Linear(
            self.hidden_size,
            self.hidden_size,
            bias=False,
        )

        layer_config = replace(
            args,
            num_hidden_layers=1,
            num_experts=(
                args.mtp_num_experts
                if args.mtp_num_experts is not None
                else args.num_experts
            ),
            num_experts_per_tok=(
                args.mtp_num_experts_per_tok
                if args.mtp_num_experts_per_tok is not None
                else args.num_experts_per_tok
            ),
            layer_types=["qwen_sparse_attention"],
            full_attention_interval=1,
            ple_layer_ids=[],
        )
        self.layers = [Qwen4ExpDecoderLayer(layer_config, layer_idx=0)]
        self.hyper_connection_mixer = Qwen4ExpGatedResidual(
            layer_config,
            use_combine=False,
        )

    def fuse_inputs(
        self,
        token_embeddings: mx.array,
        hidden_states: mx.array,
    ) -> mx.array:
        expected_width = self.hc_count * self.hidden_size
        if hidden_states.ndim == 4:
            hidden_states = hidden_states.reshape(
                *hidden_states.shape[:-2],
                expected_width,
            )
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != expected_width:
            raise ValueError(
                "Qwen4 Lightning MTP expects hidden shape "
                "[batch, tokens, hc_count * hidden_size]."
            )

        projected_embedding = self.fc_embedding(
            self.pre_fc_norm_embedding(token_embeddings)
        )
        hidden_streams = self.pre_fc_norm_hidden(hidden_states).reshape(
            *hidden_states.shape[:-1],
            self.hc_count,
            self.hidden_size,
        )
        projected_hidden = self.fc_hidden(hidden_streams)
        return (projected_embedding[..., None, :] + projected_hidden).reshape(
            hidden_states.shape
        )

    def __call__(
        self,
        hidden_states: mx.array,
        next_token_ids: mx.array,
        embed_tokens,
        cache=None,
    ) -> tuple[mx.array, mx.array]:
        hidden_states = self.fuse_inputs(
            embed_tokens(next_token_ids),
            hidden_states,
        )
        if cache is None:
            cache = [None] * len(self.layers)
        if cache and isinstance(cache[0], BatchQSAKVCache):
            # Head history can have different left padding after every fold.
            # Keep the full mask through sparse selection and chained decode.
            mask = cache[0].make_mask(hidden_states.shape[1], return_array=True)
        else:
            mask = _create_qwen3_5_attention_mask(
                hidden_states,
                cache[0] if cache else None,
            )
        # Fused mRoPE indexes position IDs per batch row.
        offset = cache[0].offset if cache and cache[0] is not None else 0
        positions = mx.maximum(mx.array(offset), 0).reshape(-1, 1)
        positions = positions + mx.arange(hidden_states.shape[1])[None]
        position_ids = mx.broadcast_to(positions, hidden_states.shape[:2])
        defer_write = hc_fused.write_enabled()
        write = None
        for layer, layer_cache in zip(self.layers, cache):
            hidden_states = layer(
                hidden_states,
                next_token_ids,
                mask=mask,
                cache=layer_cache,
                position_ids=position_ids,
                write=write,
                defer_write=defer_write,
            )
            if defer_write:
                hidden_states, write = hidden_states[0], hidden_states[1:]
        if write is not None:
            # The mixer applies the last write and returns (mixed, residual).
            return self.hyper_connection_mixer(hidden_states, write=write)
        return self.hyper_connection_mixer(hidden_states), hidden_states


class LanguageModel(Qwen3_5LanguageModel):
    _omlx_mtp_multi_request = True
    _omlx_mtp_batch_rollback = True
    # Lightning MTP verify rows reproduce one-row decode arithmetic, so
    # greedy MTP output equals MTP-off output (batch_generator._row_exact_verify).
    _omlx_mtp_row_exact_verify = True

    def __init__(self, args: TextConfig, config: ModelConfig = None):
        nn.Module.__init__(self)
        self.args = args
        self.config = config
        self.model_type = args.model_type
        self.model = Qwen4ExpModel(args)
        self.model._omlx_mtp_prime_host = weakref.ref(self)
        self._position_ids = None
        self._rope_deltas = None
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def get_rope_index(
        self, input_ids, image_grid_thw=None, video_grid_thw=None, attention_mask=None
    ):
        # mlx-vlm: reads vision_config.spatial_merge_size before checking for media.
        if self.config.vision_config is not None:
            return super().get_rope_index(
                input_ids, image_grid_thw, video_grid_thw, attention_mask
            )
        batch, length = input_ids.shape
        if attention_mask is None:
            positions = mx.broadcast_to(mx.arange(length)[None], (batch, length))
            return positions, mx.zeros((batch, 1), dtype=input_ids.dtype)
        positions = mx.cumsum(attention_mask.astype(mx.int64), axis=-1) - 1
        deltas = (
            positions.max(axis=-1, keepdims=True)
            + 1
            - attention_mask.sum(axis=-1, keepdims=True)
        )
        return mx.where(attention_mask == 0, mx.ones_like(positions), positions), deltas

    def bind_mtp_owner(self, owner) -> None:
        """Reference a root-level Lightning MTP head without double registration."""
        self._omlx_qwen4_mtp_owner = weakref.ref(owner)
        self._enable_mtp_decode_markers()

    def _enable_mtp_decode_markers(self) -> None:
        from ._omlx.shims import get_mtp_depth, is_mtp_depth_fixed

        self._omlx_mtp_decode_enabled = True
        self._omlx_mtp_chain = True
        self._omlx_mtp_depth = get_mtp_depth()
        self._omlx_mtp_depth_fixed = is_mtp_depth_fixed()
        self._omlx_mtp_head_prenorm = True

    def get_mtp_module(self):
        module = getattr(self, "mtp", None)
        if module is not None:
            return module
        owner_ref = getattr(self, "_omlx_qwen4_mtp_owner", None)
        owner = owner_ref() if owner_ref is not None else None
        return getattr(owner, "mtp", None) if owner is not None else None

    def __call__(self, inputs, inputs_embeds=None, mask=None, cache=None, **kwargs):
        return_hidden = bool(kwargs.get("return_hidden", False))
        mtp_capture = return_hidden and kwargs.get("capture_layer_ids") is None
        if mtp_capture:
            kwargs["capture_layer_ids"] = []
        # Unsloth: the verify transaction below belongs to oMLX's Lightning MTP
        # host, so only with its runtime on. Another speculative loop (mlx-vlm's
        # verify_forward, unsloth-zoo's engine) opens its own around this call,
        # which a second one here would leave stale.
        lightning = mtp_capture and get_mtp_runtime().enabled
        # One-row windows (the activation step, depth-0 cycles) have no draft to
        # reject, so they run the serial decode step rather than a verify forward.
        one_row_step = (
            lightning
            and inputs_embeds is None
            and tuple(inputs.shape) == (1, 1)
            and cache is not None
            and not any(getattr(c, "_speculation", None) is not None for c in cache)
        )
        transaction = (
            start_speculative_cache(cache or [], inputs.shape[1])
            if lightning and not one_row_step
            else None
        )
        step = _MTP_ONE_ROW_STEP.set(True) if one_row_step else None
        # Unsloth: a batch-one verify block (its cache under speculation, by
        # this call's transaction or the loop's own) runs row-exact, as oMLX's
        # host arms it, so greedy speculative output equals greedy decode.
        # UNSLOTH_MLX_QWEN4_ROW_EXACT=0 keeps the multi-row arithmetic.
        exact = row_exact_verify(
            _ROW_EXACT_VERIFY
            and inputs_embeds is None
            and inputs.ndim == 2
            and inputs.shape[0] == 1
            and inputs.shape[1] > 1
            and cache is not None
            and (
                transaction is not None
                or any(getattr(c, "_speculation", None) is not None for c in cache)
            )
        )
        try:
            with exact:
                output = super().__call__(inputs, inputs_embeds, mask, cache, **kwargs)
            if mtp_capture and output.hidden_states:
                output.hidden_states = [output.hidden_states[0]]
            if lightning:
                output.gdn_states = transaction
            return output
        except BaseException:
            if transaction is not None:
                transaction.abort()
            raise
        finally:
            if step is not None:
                _MTP_ONE_ROW_STEP.reset(step)

    def ple_gathers_ahead(self) -> bool:
        """True when an SSD-backed PLE table gathers rows one prefill chunk ahead."""
        for layer in self.model.layers:
            ple = getattr(layer, "ple", None)
            if ple is not None and getattr(ple.ple_embedding.ngram_embedding, "prefetch", None) is not None:
                return True
        return False

    def prefetch_ple(self, next_ids: mx.array, current_ids: mx.array) -> None:
        """Start gathering the next prefill chunk's PLE rows while ``current_ids`` runs."""
        for layer in self.model.layers:
            ple = getattr(layer, "ple", None)
            if ple is None:
                continue
            embedding = ple.ple_embedding
            if getattr(embedding.ngram_embedding, "prefetch", None) is None:
                continue
            fill = mx.full(
                (current_ids.shape[0], embedding.context_len),
                embedding.eos_token_id,
                dtype=mx.int64,
            )
            history = mx.concatenate([fill, current_ids.astype(mx.int64)], axis=-1)
            embedding.prefetch(next_ids, history[:, -embedding.context_len :])
            if not getattr(self, "_ple_lookahead_logged", False):
                self._ple_lookahead_logged = True
                logger.info("PLE gather-ahead active: next prefill chunk rows are gathered during the current chunk")

    def mtp_forward(
        self,
        hidden_states,
        next_token_ids,
        mtp_cache,
        return_hidden: bool = False,
        logits_keep: int = 0,
    ):
        mtp = self.get_mtp_module()
        if mtp is None:
            raise RuntimeError(
                "Qwen4 Lightning MTP forward called without an attached head."
            )
        mtp_output, hc_hidden = mtp(
            hidden_states,
            next_token_ids,
            self.model.embed_tokens,
            mtp_cache,
        )
        logits_source = mtp_output
        if logits_keep and logits_source.shape[1] > logits_keep:
            logits_source = logits_source[:, -logits_keep:, :]
        if self.args.tie_word_embeddings:
            logits = self.model.embed_tokens.as_linear(logits_source)
        else:
            logits = self.lm_head(logits_source)
        if return_hidden:
            return logits, hc_hidden
        return logits

    # Logits are lm_head(mixer output); draft chains may score candidates themselves.
    mtp_forward._omlx_lm_head_logits = True
    # The head reads only its own cache, so it can draft before the backbone commit.
    mtp_forward._omlx_head_cache_only = True

    def make_mtp_cache(self):
        mtp = self.get_mtp_module()
        return [QSAKVCache() for _ in mtp.layers] if mtp is not None else []

    def make_cache(self):
        caches = []
        for layer in self.layers:
            if layer.is_linear:
                caches.append(ArraysCache(size=4 if "ple" in layer else 2))
            else:
                caches.append(QSAKVCache())
        return caches

    @staticmethod
    def _normalize_accepted_counts(accepted):
        if isinstance(accepted, int):
            return [accepted]
        if isinstance(accepted, mx.array):
            return [int(value) for value in accepted.reshape(-1).tolist()]
        return [int(value) for value in accepted]

    @staticmethod
    def _discard_ple_snapshots(caches):
        for cache in caches:
            if getattr(cache, "_qwen4_exp_ple_speculative_state", None) is not None:
                cache._qwen4_exp_ple_speculative_state = None

    @staticmethod
    def _validate_ple_snapshot(snapshot, accepted_values):
        batch, window = snapshot.input_ids.shape
        if len(accepted_values) not in (1, batch):
            raise ValueError(
                "PLE speculative rollback accepted count does not match batch size"
            )
        if any(value < 0 or value >= window for value in accepted_values):
            raise ValueError(
                "PLE speculative rollback accepted count is outside the verify window"
            )

    @staticmethod
    def _restore_ple_state(cache, snapshot, accepted_values):
        batch = snapshot.input_ids.shape[0]
        values = accepted_values * batch if len(accepted_values) == 1 else accepted_values
        accepted_array = mx.array(values, dtype=mx.int32)
        retained = accepted_array + 1

        history_len = snapshot.history.shape[1]
        history = mx.concatenate([snapshot.history, snapshot.input_ids], axis=1)
        history_positions = retained[:, None] + mx.arange(
            history_len, dtype=mx.int32
        )[None, :]
        cache[3] = mx.contiguous(
            mx.take_along_axis(history, history_positions, axis=1)
        )

        state_len = snapshot.conv_state.shape[1]
        if state_len:
            conv_input = mx.concatenate(
                [snapshot.conv_state, snapshot.conv_inputs], axis=1
            )
            conv_positions = retained[:, None] + mx.arange(
                state_len, dtype=mx.int32
            )[None, :]
            conv_positions = mx.broadcast_to(
                conv_positions[..., None],
                (batch, state_len, snapshot.conv_state.shape[-1]),
            )
            cache[2] = mx.contiguous(
                mx.take_along_axis(conv_input, conv_positions, axis=1)
            )

    def rollback_speculative_cache(self, caches, gdn_states, accepted, block_size):
        """Restore PLE state to the accepted prefix after inherited rollback."""
        accepted_values = self._normalize_accepted_counts(accepted)

        pending = []
        try:
            for cache in caches:
                snapshot = getattr(cache, "_qwen4_exp_ple_speculative_state", None)
                if snapshot is None:
                    continue
                self._validate_ple_snapshot(snapshot, accepted_values)
                pending.append((cache, snapshot))
            result = super().rollback_speculative_cache(
                caches, gdn_states, accepted, block_size
            )
            for cache, snapshot in pending:
                self._restore_ple_state(cache, snapshot, accepted_values)
            return result
        finally:
            self._discard_ple_snapshots(caches)
