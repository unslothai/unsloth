# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

GIB = float(1024**3)

REFERENCE_CONTIGUOUS_MS_PER_GIB = 5.544

REFERENCE_HOST_THREADS = 192

# ms/GiB = a / threads + b, fit on one host.
_THREAD_PARALLEL_MS_PER_GIB = 138.4
_THREAD_SERIAL_MS_PER_GIB = 5.57

# Cross-machine fit; the costlier fit is used, since optimism picks spills that run far slower.
_CROSS_HOST_PARALLEL_MS_PER_GIB = 278.2
_CROSS_HOST_SERIAL_MS_PER_GIB = 1.03


class Access(str, Enum):
    CONTIGUOUS = "contiguous"
    SINGLE_MATVEC = "single_matvec"
    SCATTERED = "scattered"
    KV_CACHE = "kv_cache"


# Cost per activated byte relative to CONTIGUOUS, from measured ms/GiB ratios.
_RATE_RATIOS: dict[Access, float] = {
    Access.CONTIGUOUS: 1.00,
    Access.SINGLE_MATVEC: 1.77,
    Access.SCATTERED: 2.49,
    Access.KV_CACHE: 20.1,
}

PREFILL_STREAM_GIB_S = 55.0

MULTI_GROUP_CONTENTION = 0.06


@dataclass(frozen = True)
class TensorGroup:
    name: str
    bytes_total: int
    access: Access
    activation_fraction: float = 1.0

    @property
    def activated_bytes(self) -> int:
        return int(self.bytes_total * self.activation_fraction)


@dataclass(frozen = True)
class HostProfile:
    threads: int = REFERENCE_HOST_THREADS
    unified_memory: bool = False

    @property
    def generation_slowdown(self) -> float:
        if self.threads <= 0:
            return 1.0

        def rate(threads: float) -> float:
            return max(
                _THREAD_PARALLEL_MS_PER_GIB / threads + _THREAD_SERIAL_MS_PER_GIB,
                _CROSS_HOST_PARALLEL_MS_PER_GIB / threads + _CROSS_HOST_SERIAL_MS_PER_GIB,
            )

        return rate(float(self.threads)) / rate(float(REFERENCE_HOST_THREADS))


@dataclass
class Placement:
    host_groups: list[TensorGroup] = field(default_factory = list)
    kv_host_bytes: int = 0


def generation_penalty_ms(placement: Placement, host: HostProfile | None = None) -> float:
    host = host or HostProfile()
    if host.unified_memory:
        return 0.0

    groups = list(placement.host_groups)
    per_group = [
        (g.activated_bytes / GIB) * REFERENCE_CONTIGUOUS_MS_PER_GIB * _RATE_RATIOS[g.access]
        for g in groups
    ]
    if placement.kv_host_bytes > 0:
        per_group.append(
            (placement.kv_host_bytes / GIB)
            * REFERENCE_CONTIGUOUS_MS_PER_GIB
            * _RATE_RATIOS[Access.KV_CACHE]
        )

    total = sum(per_group)
    if len([c for c in per_group if c > 0.0]) > 1:
        total *= 1.0 + MULTI_GROUP_CONTENTION
    return total * host.generation_slowdown


def prefill_penalty_ms_per_token(
    placement: Placement,
    n_ubatch: int = 512,
    host: HostProfile | None = None,
) -> float:
    """Uses full host bytes, not just activated ones: a 512-token ubatch selects nearly every expert."""
    host = host or HostProfile()
    if host.unified_memory:
        return 0.0
    # Uncalibrated lower bound, so rank() never calls a cache spill free
    host_bytes = sum(g.bytes_total for g in placement.host_groups) + placement.kv_host_bytes
    if host_bytes <= 0 or n_ubatch <= 0:
        return 0.0
    per_ubatch_ms = (host_bytes / GIB) / PREFILL_STREAM_GIB_S * 1000.0
    return per_ubatch_ms / float(n_ubatch)


def rank(
    candidates: list[Placement],
    host: HostProfile | None = None,
    n_generated: int = 1,
    n_prompt: int = 0,
    n_ubatch: int = 512,
) -> list[tuple[Placement, float]]:
    scored = [
        (
            c,
            n_generated * generation_penalty_ms(c, host)
            + n_prompt * prefill_penalty_ms_per_token(c, n_ubatch, host),
        )
        for c in candidates
    ]
    return sorted(scored, key = lambda pair: pair[1])
