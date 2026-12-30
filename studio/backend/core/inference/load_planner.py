# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""GGUF load decisions as pure functions: hardware and model facts in, a plan out.

LlamaCppBackend.load_model reads the hardware, prices the model and applies each plan.
Nothing here may probe the host, read the environment, log, or import llama_cpp.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Callable, Iterable, Optional, Sequence

from core.inference.load_tuning import SpillTuning

MIB = 1024 * 1024
CTX_STEP = 256
FIT_MIN_CTX = 8192

# (index, free MiB)
Gpu = tuple[int, int]
# (GPU count, cards)
Subset = tuple[int, list[Gpu]]


# ---- Context size and GPU placement ----


def every_gpu_holds_reserve(usable_mib: Iterable[float], reserve_bytes: int) -> bool:
    """Each card must hold its own reserve: a pooled sum lets a roomy card mask a small card's OOM."""
    reserve_mib = reserve_bytes / MIB
    values = list(usable_mib)
    return bool(values) and all(usable >= reserve_mib for usable in values)


def largest_fitting_ctx(
    lo: int,
    hi: int,
    fits: Callable[[int], bool],
    drops: Iterable[int] = (),
) -> Optional[int]:
    """Largest c in [lo, hi] with fits(c), else None; bisects between drops, where the price is monotone."""
    top = hi
    for start in reversed([lo] + sorted({d for d in drops if lo < d <= hi})):
        if fits(start):
            while start < top:
                mid = (start + top + 1) // 2
                if fits(mid):
                    start = mid
                else:
                    top = mid - 1
            return start
        top = start - 1
    return None


def cap_ctx_to_per_device_reserve(
    ctx: int,
    usable_mib: Iterable[float],
    reserve_bytes_fn: Callable[[int], int],
    min_ctx: int = FIT_MIN_CTX,
    drops: Iterable[int] = (),
) -> int:
    """Largest context in [min_ctx, ctx] whose reserve fits every selected GPU; 0 if min_ctx fails."""
    values = list(usable_mib)
    if not values or ctx < min_ctx:
        return 0
    smallest = min(values)
    drops = tuple(drops)

    def fits(c: int) -> bool:
        return reserve_bytes_fn(c) / MIB <= smallest

    if drops:
        best = largest_fitting_ctx(min_ctx, ctx, fits, drops) or 0
    else:
        lo, hi, best = min_ctx, ctx, 0
        while lo <= hi:
            mid = (lo + hi) // 2
            if fits(mid):
                best, lo = mid, mid + 1
            else:
                hi = mid - 1
    best = (best // CTX_STEP) * CTX_STEP
    return best if best >= min_ctx else 0


@dataclass(frozen = True)
class SubsetFacts:
    """What one GPU subset offers and what a context costs on it."""

    usable_mib: tuple[float, ...]
    # Weights and buffers that do not grow with the context.
    fixed_bytes: int
    # K/V cache, drafter and compute buffers at a context.
    ctx_bytes: Callable[[int], int]
    # What every card must hold by itself at a context.
    device_reserve_bytes: Callable[[int], int]
    # Contexts where the price can fall as the context grows.
    price_drops: Callable[[], Iterable[int]] = tuple

    @property
    def budget_mib(self) -> float:
        # Per-GPU sum, so an unknown-total GPU cannot add free with no cushion.
        return sum(max(0.0, usable) for usable in self.usable_mib)

    def fits_pool(self, ctx: int) -> bool:
        return (self.fixed_bytes + self.ctx_bytes(ctx)) / MIB <= self.budget_mib

    def cards_hold(self, ctx: int) -> bool:
        return every_gpu_holds_reserve(self.usable_mib, self.device_reserve_bytes(ctx))

    def holds(self, ctx: int) -> bool:
        return self.fits_pool(ctx) and self.cards_hold(ctx)

    def cap_to_reserve(self, ctx: int) -> int:
        """``ctx``, or the longest shorter one every card holds; 0 if none."""
        if self.cards_hold(ctx):
            return ctx
        return cap_ctx_to_per_device_reserve(
            ctx, self.usable_mib, self.device_reserve_bytes, drops = self.price_drops()
        )


def fit_subset(
    facts: SubsetFacts,
    ctx: int,
    *,
    fixed_ctx: bool = False,
) -> Optional[int]:
    """Context up to ``ctx`` that keeps the whole model on the subset, or None. A fixed context never shrinks."""
    if facts.holds(ctx):
        return ctx
    if fixed_ctx or not facts.fits_pool(ctx):
        return None
    # Pooling can admit a subset whose smallest card misses its per-device reserve and OOMs at launch.
    capped = facts.cap_to_reserve(ctx)
    return capped if capped > 0 and facts.fits_pool(capped) else None


def tiered_subsets(
    ranked: Sequence[Gpu],
    floor: int,
    discrete_tier: Optional[Sequence[Gpu]],
    score_of: Optional[Callable[[int, list[Gpu]], Optional[tuple]]] = None,
) -> list[Subset]:
    """Prefixes of ``ranked`` from ``floor`` cards up, after the discrete-only ones that give up nothing."""
    base = [(n, list(ranked[:n])) for n in range(floor, len(ranked) + 1)]
    if discrete_tier is None or floor > len(discrete_tier):
        return base
    first = [(n, list(discrete_tier[:n])) for n in range(floor, len(discrete_tier) + 1)]
    if score_of is None:
        return first + base
    base_score = next((sc for n, sub in base for sc in (score_of(n, sub),) if sc), None)
    if base_score is None:
        return first + base
    kept = []
    for n, sub in first:
        score = score_of(n, sub)
        if score and all(t >= b for t, b in zip(score, base_score)):
            kept.append((n, sub))
    return kept + base


@dataclass(frozen = True)
class ResidentPlan:
    """``subset`` is None when no subset keeps the whole model, or spilling experts buys enough context."""

    subset: Optional[list[Gpu]]
    ctx: int
    # (resident context, context reached by spilling) of each subset given up for its longer context.
    spilled_for_ctx: tuple[tuple[int, int], ...] = ()


def plan_resident(
    subsets: Iterable[Subset],
    fit: Callable[[int, list[Gpu]], Optional[int]],
    spill_reach: Callable[[int], int],
    *,
    min_ctx: int = 0,
) -> ResidentPlan:
    """First subset that keeps every weight on the GPU without costing the context a spill would reach."""
    spilled = []
    for n_gpus, subset in subsets:
        ctx = fit(n_gpus, subset)
        if ctx is None or ctx < min_ctx:
            continue
        reach = spill_reach(ctx)
        if reach:
            spilled.append((ctx, reach))
            continue
        return ResidentPlan(subset, ctx, tuple(spilled))
    return ResidentPlan(None, 0, tuple(spilled))


def pick_kv_type(
    reach_at: Callable[[Optional[str]], int],
    target_ctx: int,
    types: Iterable[str],
    *,
    spills_at: Optional[Callable[[Optional[str]], bool]] = None,
    resident_floor: int = 0,
    f16_enough: int = 0,
    f16_enough_resident: int = 0,
    f16_resident_ok: Optional[Callable[[], bool]] = None,
    spill_mib_at: Optional[Callable[[Optional[str]], Optional[float]]] = None,
) -> tuple[Optional[str], list[tuple[str, int]]]:
    """First type (None = f16, then types) reaching target_ctx, else most; a spill yields to a resident one."""
    order = (None, *types)
    planned: dict[Optional[str], int] = {}
    reaches: list[tuple[str, int]] = []

    def ctx_at(kv_type: Optional[str]) -> int:
        if kv_type not in planned:
            planned[kv_type] = int(reach_at(kv_type) or 0)
            reaches.append((kv_type or "f16", planned[kv_type]))
        return planned[kv_type]

    picked: Optional[str] = None
    best_ctx = -1
    for kv_type in order:
        ctx = ctx_at(kv_type)
        if kv_type is None and f16_enough > 0 and ctx >= f16_enough:
            return None, reaches
        if (
            kv_type is None
            and 0 < f16_enough_resident <= ctx
            and not (spills_at is not None and spills_at(None))
            and (f16_resident_ok is None or f16_resident_ok())
        ):
            return None, reaches
        if ctx >= target_ctx:
            picked = kv_type
            break
        if ctx > best_ctx:
            picked, best_ctx = kv_type, ctx
    if spills_at is None or not spills_at(picked):
        return picked, reaches
    need = min(resident_floor, planned[picked]) if resident_floor > 0 else planned[picked]
    for kv_type in order[order.index(picked) + 1 :]:
        if ctx_at(kv_type) >= need and not spills_at(kv_type):
            return kv_type, reaches
    base_spill = spill_mib_at(picked) if spill_mib_at is not None else None
    if base_spill is not None:
        for kv_type in order[order.index(picked) + 1 :]:
            if ctx_at(kv_type) < planned[picked]:
                continue
            spill = spill_mib_at(kv_type)
            if spill is not None and spill < base_spill:
                return kv_type, reaches
    return picked, reaches


# ---- Drafter ----


def slots_for_ctx(
    cands: Sequence[tuple[int, int]],
    goal: int,
    share: float = 0.0,
) -> int:
    """``cands`` are (slots, ctx) pairs, most slots first."""
    if not cands:
        return 0
    best = max(c for _s, c in cands)
    for s, c in cands:
        if goal <= 0 or c >= best * (1 - share) or c >= goal:
            return s
    return cands[-1][0]


@dataclass(frozen = True)
class SlotChoice:
    """One slot count at which the drafter fits beside the model."""

    slots: int
    ctx: int
    # Context of the model alone at every asked slot.
    target_ctx: int
    # Longest context these slots reach at the lightest K/V type.
    reach: int


def admit_near_slots(
    cands: Sequence[SlotChoice], near: Sequence[SlotChoice], share: float
) -> list[SlotChoice]:
    """Adds counts above one whose context is within ``share`` of what one slot keeps."""
    one = max((c.ctx for c in cands if c.slots == 1), default = 0)
    if one <= 0:
        return list(cands)
    have = {c.slots for c in cands}
    extra = [c for c in near if c.slots > 1 and c.slots not in have and c.ctx >= one * (1 - share)]
    return sorted([*cands, *extra], key = lambda c: -c.slots)


@dataclass(frozen = True)
class DrafterSlotFacts:
    """Per subset the model fits on: (GPU count, its context, MiB budget beside a drafter, checkpoints)."""

    placements: Sequence[tuple[int, int, float, int]]
    slots: int
    min_slots: int
    fixed_ctx: bool
    # (GPU count, context, budget, slots, checkpoints) -> context with the drafter, 0 if it does not fit.
    ctx_with_drafter: Callable[[int, int, float, int, int], int]
    # (GPU count, budget, slots, checkpoints) -> longest context at the lightest K/V type.
    reach: Callable[[int, float, int, int], int]
    # Context share one slot may give up for the drafter.
    one_slot_trim: float
    # More slots may give up this share against one slot; 0 turns that off.
    near_share: float = 0.0
    # (placement, context, share kept) -> False if one slot only keeps its share by rounding.
    one_slot_keeps: Optional[Callable[[tuple[int, int, float, int], int, float], bool]] = None
    # Best context reached at all slots by shrinking it; fewer slots may beat it.
    shrunk_ctx: Optional[int] = None
    # Context past which more buys nothing, and the most this load may launch; 0 for none.
    goal_ctx: int = 0
    max_ctx: int = 0


@dataclass(frozen = True)
class DrafterSlotPlan:
    choice: Optional[SlotChoice] = None
    # What the pick would be without ``near_share``.
    strict_slots: int = 0
    # One slot kept its share only by rounding, so the caller should try the longer plan.
    close_call: bool = False


def plan_drafter_slots(facts: DrafterSlotFacts) -> DrafterSlotPlan:
    """Fewest slots to give up so the drafter fits without costing the model its context."""
    strict: list[SlotChoice] = []
    near: list[SlotChoice] = []
    close_call = False
    steps = range(facts.slots - 1, facts.min_slots - 1, -1)

    def choice(slots: int, ctx: int, placement: tuple[int, int, float, int]) -> SlotChoice:
        n_gpus, target_ctx, budget, checkpoints = placement
        return SlotChoice(slots, ctx, target_ctx, facts.reach(n_gpus, budget, slots, checkpoints))

    for slots in steps:
        keep = 1 - (facts.one_slot_trim if slots == 1 and not facts.fixed_ctx else 0)
        for placement in facts.placements:
            n_gpus, target_ctx, budget, checkpoints = placement
            ctx = facts.ctx_with_drafter(n_gpus, target_ctx, budget, slots, checkpoints)
            if ctx <= 0:
                continue
            if ctx >= target_ctx * keep:
                if (
                    keep < 1
                    and facts.one_slot_keeps is not None
                    and not facts.one_slot_keeps(placement, ctx, keep)
                ):
                    close_call = True
                else:
                    strict.append(choice(slots, ctx, placement))
            elif facts.near_share and ctx >= target_ctx * (1 - facts.one_slot_trim):
                near.append(choice(slots, ctx, placement))
            break
    if not strict and facts.shrunk_ctx is not None and facts.placements:
        placement = facts.placements[0]
        n_gpus, target_ctx, budget, checkpoints = placement
        ctx, slots = max(
            (
                (facts.ctx_with_drafter(n_gpus, target_ctx, budget, s, checkpoints), s)
                for s in steps
            ),
            default = (0, 0),
        )
        if ctx > facts.shrunk_ctx:
            strict = [choice(slots, ctx, placement)]
    cands = admit_near_slots(strict, near, facts.near_share) if facts.near_share else strict
    if not cands:
        return DrafterSlotPlan(close_call = close_call)

    goal = min(facts.goal_ctx, facts.max_ctx) if facts.max_ctx else facts.goal_ctx

    def pick(choices: Sequence[SlotChoice], share: float) -> int:
        # An out-of-memory reload launches at most max_ctx: reach past it buys nothing.
        reaches = [
            (c.slots, min(c.reach, facts.max_ctx) if facts.max_ctx else c.reach) for c in choices
        ]
        return slots_for_ctx(reaches, goal, share)

    slots = pick(cands, facts.near_share)
    return DrafterSlotPlan(
        next((c for c in cands if c.slots == slots), None), pick(strict, 0.0), close_call
    )


class DrafterFit(enum.Enum):
    KEEP = "keep"
    SHRINK_CTX = "shrink_ctx"
    DROP = "drop"


def plan_drafter(*, model_fits: bool, both_fit: bool, may_shrink_ctx: bool) -> DrafterFit:
    """A spilled model has no resident context to lose, so its drafter stays here."""
    if both_fit or not model_fits:
        return DrafterFit.KEEP
    return DrafterFit.SHRINK_CTX if may_shrink_ctx else DrafterFit.DROP


# ---- MoE micro-batch ----


@dataclass(frozen = True)
class UbatchLimits:
    """The raised micro-batch, its smaller steps, and the resident-expert share each must keep."""

    full: int
    steps: tuple[int, ...]
    full_min_kept: float
    smallest_min_kept: float

    def min_kept(self, ubatch: int, tuning: Callable[[], Iterable[SpillTuning]]) -> float:
        """``tuning`` may probe the card, so it runs only for the full step, the one a row changes."""
        if ubatch == min(self.steps, default = 0):
            return self.smallest_min_kept
        if ubatch == self.full:
            for row in tuning():
                if row.min_kept is not None:
                    return row.min_kept
        return self.full_min_kept


def spill_ubatch_steps(
    widths: Iterable[int], tuning: Sequence[SpillTuning]
) -> tuple[list[int], list[SpillTuning]]:
    """(micro-batches to try, rows that ruled one out by name)."""
    steps, ruled_out = [], []
    for ubatch in widths:
        if any(row.divides % ubatch for row in tuning):
            continue
        row = next((row for row in tuning if ubatch in row.skip_ubatches), None)
        if row is None:
            steps.append(ubatch)
        else:
            ruled_out.append(row)
    return steps, ruled_out


# ---- MoE expert cache ----


class CacheHost(enum.Enum):
    """Where the routed experts live for the expert cache, or why it is left out."""

    PINNED = "pinned"
    # The cache pays for the pin, with a smaller prompt cache.
    PINNED_FOR_CACHE = "pinned_for_cache"
    # RAM holds every mapped expert.
    MAPPED = "mapped"
    # RAM is short of the mapped experts: a fixed cache avoids paging all of them.
    MAPPED_SHORT = "mapped_short"
    # Read from the mapped file without a copy in RAM.
    MAPPED_UNCOPIED = "mapped_uncopied"

    NO_LENT_UPLOADS = "no_lent_uploads"
    NO_PAGEABLE = "no_pageable"
    NO_RAM = "no_ram"
    NO_PIN = "no_pin"

    @property
    def cached(self) -> bool:
        return self in _CACHED_HOSTS

    @property
    def mapped(self) -> bool:
        return self in _MAPPED_HOSTS


_MAPPED_HOSTS = frozenset({CacheHost.MAPPED, CacheHost.MAPPED_SHORT, CacheHost.MAPPED_UNCOPIED})
_CACHED_HOSTS = _MAPPED_HOSTS | {CacheHost.PINNED, CacheHost.PINNED_FOR_CACHE}


@dataclass(frozen = True)
class CacheHostFacts:
    """Prices are callables: each runs a host fit, and most loads need one or two of them."""

    # The pinned load holds the experts, with the lookup table read lazily if ``lazy_table``.
    pinned_fits: bool
    lazy_table: bool
    # The load stays memory-mapped, which drops a pinned cache.
    stays_mapped: bool
    pin_refused: bool
    # A pin that only fits together with a smaller, automatically sized prompt cache.
    may_size_prompt_cache: bool
    may_pin: Callable[[], bool]
    pin_with_cache_fits: Callable[[], bool]
    has_table: bool
    # KV cells are lent to the experts on a small card.
    lent: bool
    maps_experts: bool
    has_experts: bool
    prompt_cache_priced: bool
    prompt_cache_named: bool
    mapped_cache_allowed: bool
    lowram_cache_allowed: bool
    # A ROCm load whose pinned plan survives if no mapped one fits.
    keeps_rocm_pin: bool
    # None if RAM cannot hold the mapped experts, else whether the table must be read lazily.
    mapped_fits: Callable[[], Optional[bool]]
    # The build may use the cache with experts in pageable memory.
    pageable_ok: Callable[[], bool]
    mapped_short_fits: Callable[[], bool]
    uncopied_fits: Callable[[], bool]


@dataclass(frozen = True)
class CacheHostPlan:
    host: CacheHost
    lazy_table: bool = False


def plan_cache_host(facts: CacheHostFacts) -> CacheHostPlan:
    refused_pin = facts.stays_mapped and facts.pin_refused
    if (
        refused_pin
        and (facts.pinned_fits or facts.may_size_prompt_cache)
        and facts.may_pin()
        and facts.pin_with_cache_fits()
    ):
        return CacheHostPlan(CacheHost.PINNED_FOR_CACHE, facts.has_table)
    if facts.lent and facts.stays_mapped:
        # Pageable experts upload far slower than pinned ones: on 8 GB the CPU writes faster.
        return CacheHostPlan(CacheHost.NO_LENT_UPLOADS)
    mappable = facts.stays_mapped and facts.mapped_cache_allowed and facts.maps_experts
    priced = mappable and facts.pin_refused and facts.prompt_cache_priced
    if priced and (facts.has_experts or not facts.lowram_cache_allowed):
        lazy_table = facts.mapped_fits()
        if lazy_table is not None:
            if not facts.pageable_ok():
                return CacheHostPlan(CacheHost.NO_PAGEABLE)
            return CacheHostPlan(CacheHost.MAPPED, lazy_table)
    if mappable and facts.lowram_cache_allowed and not facts.keeps_rocm_pin:
        if priced and facts.has_experts and facts.mapped_short_fits() and facts.pageable_ok():
            return CacheHostPlan(CacheHost.MAPPED_SHORT)
        if not facts.pinned_fits and not facts.prompt_cache_named and facts.uncopied_fits():
            return CacheHostPlan(CacheHost.MAPPED_UNCOPIED)
    if not facts.pinned_fits:
        return CacheHostPlan(CacheHost.NO_RAM)
    if facts.stays_mapped:
        return CacheHostPlan(CacheHost.NO_PIN)
    return CacheHostPlan(CacheHost.PINNED, facts.lazy_table)


@dataclass(frozen = True)
class LowRamCacheLimits:
    floor_mib: int
    step_mib: int
    # RAM left free beside the experts.
    headroom_mib: int
    # CUDA: at most this share of the experts short of RAM, paging lightly beats a fixed cache.
    auto_short_share: float


@dataclass(frozen = True)
class LowRamCachePlan:
    # None keeps --moe-cache-mib auto.
    fixed_mib: Optional[int]
    # Host RAM taken above the floor-sized cache.
    extra_host_bytes: int = 0
    ram_short_share: Optional[float] = None


def fixed_cache_mib(
    expert_bytes: int,
    host_short_bytes: Optional[float],
    holds: Callable[[int], bool],
    *,
    floor_mib: int,
    step_mib: int,
) -> int:
    """Largest fixed --moe-cache-mib above floor_mib that holds() accepts; floor_mib if unpriced."""
    if not expert_bytes or expert_bytes <= 0 or host_short_bytes is None:
        return floor_mib
    host0 = int(min(expert_bytes, max(0.0, float(host_short_bytes))))
    ceiling_mib = (expert_bytes - host0) // MIB // step_mib * step_mib
    if ceiling_mib <= floor_mib:
        return floor_mib

    def fits(mib: int) -> bool:
        return holds(min(expert_bytes, host0 + mib * MIB))

    if not fits(floor_mib + step_mib):
        return floor_mib
    lo, hi = (floor_mib + step_mib) // step_mib, ceiling_mib // step_mib
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(mid * step_mib):
            lo = mid
        else:
            hi = mid - 1
    return lo * step_mib


def plan_lowram_cache(
    limits: LowRamCacheLimits,
    *,
    expert_bytes: int,
    card_short_bytes: Optional[float],
    host_only_bytes: int,
    ram_mib: Optional[int],
    holds: Callable[[int], bool],
    rocm: bool,
) -> LowRamCachePlan:
    """Fixed cache size for mapped experts that RAM cannot all hold."""
    sizes = {"floor_mib": limits.floor_mib, "step_mib": limits.step_mib}
    fixed_mib = fixed_cache_mib(expert_bytes, card_short_bytes, holds, **sizes)
    if ram_mib is None:
        short_share = None
    else:
        ram_bytes = int(ram_mib) * MIB
        short_share = (expert_bytes + host_only_bytes - ram_bytes) / expert_bytes
        if not rocm:
            # CUDA reads only the experts it misses, so RAM need not hold all of them.
            taken = host_only_bytes + limits.headroom_mib * MIB
            fixed_mib = max(
                fixed_mib,
                fixed_cache_mib(
                    expert_bytes, card_short_bytes, lambda b: b + taken <= ram_bytes, **sizes
                ),
            )
            if short_share <= limits.auto_short_share:
                return LowRamCachePlan(None, 0, short_share)
    extra = max(0, fixed_mib - limits.floor_mib) * MIB
    return LowRamCachePlan(fixed_mib, extra, short_share)
