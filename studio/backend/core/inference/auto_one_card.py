# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Which NVIDIA card Auto plans alone when the PC has more and one of them holds the whole model: the faster one."""

from __future__ import annotations

from typing import Iterable, Mapping, NamedTuple, Optional, Sequence

from core.inference.auto_tensor_split import _USER_PLACEMENT_ENV, _extras_place
from core.inference.llama_server_args import _flag_name

AUTO_ONE_CARD_ENV = "UNSLOTH_AUTO_ONE_CARD"
_OFF = frozenset({"0", "off", "false", "no", "disable", "disabled"})
# A card has to beat the roomier one by this much on one measure, and lose on neither, to be called faster.
_FASTER = 1.25
# Below this share of free memory another program holds the card (as in auto_tensor_split).
_IDLE_FREE_SHARE = 0.8
# A faster card is tried when it has this share of the other one's memory free.
_KEEP_ROOM = 0.8
# These name a card for the drafter or the projector.
_COMPANION_FLAGS = frozenset(
    "--mmproj-device -mmdev --spec-draft-device --device-draft -devd "
    "--spec-draft-override-tensor --override-tensor-draft -otd".split()
)
_PLACEMENT_ENV = (*_USER_PLACEMENT_ENV, "MTMD_BACKEND_DEVICE")


class Plan(NamedTuple):
    ctx: int
    slots: int
    drafter: bool
    full_kv: bool  # f16 / bf16, not a quantized KV cache
    gpu_projector: bool

    def keeps(self, today: Plan) -> bool:
        """Nothing a user would miss is smaller, slower or gone."""
        return all(a >= b for a, b in zip(self, today))


def enabled(env: Mapping[str, str]) -> bool:
    return str(env.get(AUTO_ONE_CARD_ENV) or "").strip().lower() not in _OFF


def auto_places_cards(
    *,
    backends: Iterable[str],
    gpu_memory_mode: Optional[str],
    tensor_parallel: bool,
    tensor_split: Optional[Sequence[float]],
    gpu_ids: Optional[Sequence[int]],
    extra_args: Optional[Sequence[str]],
    env: Mapping[str, str],
    gpus: Sequence[tuple[int, int]],
    total_by_idx: Mapping[int, int],
    busy: Iterable[int],
) -> bool:
    """Whether the cards are Auto's to choose: a CUDA build, two or more sized cards, no placement by the user."""
    backends = frozenset(backends)
    if "cuda" not in backends or "hip" in backends:
        return False
    if len(gpus) < 2 or any(int(total_by_idx.get(i) or 0) <= 0 for i, _free in gpus):
        return False
    if gpu_memory_mode == "manual" or tensor_parallel or tensor_split or gpu_ids:
        return False
    if _extras_place(extra_args) or any(env.get(name) for name in _PLACEMENT_ENV):
        return False
    if any(_flag_name(str(arg)) in _COMPANION_FLAGS for arg in extra_args or ()):
        return False
    # Another loaded model holds a card: the shared-card rules decide.
    return not set(busy or ())


def is_faster(a: Optional[tuple[float, float]], b: Optional[tuple[float, float]]) -> bool:
    """``(memory bandwidth, compute)`` of a card against another; unknown is never faster."""
    if not a or not b or min(*a, *b) <= 0:
        return False
    return a[0] >= b[0] and a[1] >= b[1] and (a[0] >= _FASTER * b[0] or a[1] >= _FASTER * b[1])


def lead_card(
    gpus: Sequence[tuple[int, int]],
    total_by_idx: Mapping[int, int],
    room: Mapping[int, float],
    speeds: Mapping[int, tuple[float, float]],
    chosen: int,
) -> int:
    """The card a one-card plan runs on: Auto's ``chosen`` one, or an idle faster one with nearly as much ``room``."""
    free = dict(gpus)
    for i in sorted(free, key = lambda i: speeds.get(i) or (0.0, 0.0), reverse = True):
        if (
            is_faster(speeds.get(i), speeds.get(chosen))
            and room[i] >= _KEEP_ROOM * room[chosen]
            and free[i] >= _IDLE_FREE_SHARE * int(total_by_idx.get(i) or 0)
        ):
            return i
    return chosen
