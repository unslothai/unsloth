# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows backs RAM and the card's memory with RAM plus page file. A picture model that needs more, even with every block streamed, ends the server."""

from __future__ import annotations

import math
import sys
from typing import Any, NamedTuple, Optional

# MiB of Studio with its picture model, less the weights: driver, compiled code and a picture of 1024x1024 pixels.
# FLUX.2 klein 4B INT8 on an RTX 5090 as a 12 GB card: with 11,644 the server ended, with 13,744 it drew.
_ENDS_BELOW_MIB = 11_600
_DRAWS_FROM_MIB = 13_750
# Read whole into memory, and measured. Qwen-Image and FLUX.1 leave most of their INT8 file on the disk.
_FAMILIES = frozenset({"flux.2-klein"})
# What Windows and its services hold on a PC without other programs.
_WINDOWS_MIB = 3_072


class _Limit(NamedTuple):
    total_mib: int
    pagefile_mib: int
    others_mib: int


def _limit(now: bool) -> Optional[_Limit]:
    """RAM plus the largest page file, and with ``now`` what other programs hold. None where a part is not known."""
    from .diffusion_memory import _windows_commit_room_for_blocks_mib
    from .llama_cpp import _windows_pagefile_state, _windows_total_ram_mib
    from utils.host_memory import windows_commit_mib

    room = _windows_commit_room_for_blocks_mib()
    commit, pagefile = windows_commit_mib(), _windows_pagefile_state()
    if room is None or commit is None or pagefile is None or pagefile.partly_unread:
        return None
    total = commit[1] + max(0, pagefile.growth_mib)
    others = max(0, total - room - _own_mib()) if now else 0
    return _Limit(total, max(0, total - (_windows_total_ram_mib() or total)), others)


def limit_is_known() -> bool:
    if sys.platform != "win32":
        return False
    try:
        return _limit(now = False) is not None
    except Exception:  # noqa: BLE001 - a limit that cannot be read refuses nothing
        return False


def _own_mib() -> int:
    import psutil

    me, mib = psutil.Process(), 0
    for process in (me, *me.children(recursive = True)):
        try:
            held = process.memory_info()
        except psutil.Error:
            continue
        mib += int(getattr(held, "private", held.rss)) >> 20
    return mib


def weights_mib(fam: Any, plan: Any) -> Optional[int]:
    """The weights of a plan, without the encoder layers that a load never reads. None for a model that was not measured."""
    from .diffusion_te_preload import family_read_depth

    estimates = getattr(plan, "estimates", None) or {}
    dense = estimates.get("model_dense_mib")
    if not dense or getattr(fam, "name", None) not in _FAMILIES:
        return None
    layers, read = family_read_depth(fam.name) or (1, 1)
    return (
        int(dense) - int(estimates.get("text_encoder_dense_mib") or 0) * (layers - read) // layers
    )


def _gb(mib: float) -> str:
    return f"{mib / 1024:.1f} GB"


def _says(fam: Any, weights: Optional[int], *, now: bool, below: int) -> Optional[str]:
    limit = _limit(now) if weights else None
    if limit is None or limit.total_mib - limit.others_mib >= weights + below:
        return None
    need = weights + _DRAWS_FROM_MIB
    lacks = need + (limit.others_mib if now else _WINDOWS_MIB) - limit.total_mib
    has = f"{_gb(limit.total_mib - limit.pagefile_mib)} of RAM and a page file of at most {_gb(limit.pagefile_mib)}"
    if limit.pagefile_mib < 64:
        has = f"{_gb(limit.total_mib)} of RAM and no page file"
    held = f", of which other programs hold {_gb(limit.others_mib)}" if now else ""
    close = "Close other programs, or enlarge" if now else "Enlarge"
    return (
        f"needs about {_gb(need)} of RAM plus page file, which on Windows also back the memory of the graphics card. "
        f"This computer has {has}{held}. {close} the page file by at least {math.ceil(lacks / 1024)} GB "
        f"(Windows: Advanced system settings, Performance, Advanced, Virtual memory), or pick a smaller model."
    )


def refusal(
    fam: Any,
    plan: Any,
    *,
    now: bool = False,
) -> Optional[str]:
    """Why this model would end the server here. ``now``: with the programs that are open, else with all of them closed."""
    why = _says(fam, weights_mib(fam, plan), now = now, below = _ENDS_BELOW_MIB)
    return (
        why and f"{fam.label or fam.name} does not fit into the memory of this computer: it {why}"
    )


def notice(fam: Any, plan: Any) -> Optional[str]:
    """For the span between the limit that ended the server and the one that drew."""
    why = _says(fam, weights_mib(fam, plan), now = False, below = _DRAWS_FROM_MIB)
    return why and f"{fam.label or fam.name} may not fit: it {why}"


def refuse_below_windows_limit(fam: Any, plan: Any) -> None:
    """Raises before the weights are read: the last model is unloaded, other programs may hold more than at the download."""
    try:
        why = refusal(fam, plan, now = True) if limit_is_known() else None
    except Exception:  # noqa: BLE001 - a need that cannot be read refuses nothing
        return
    if why is not None:
        raise RuntimeError(why)
