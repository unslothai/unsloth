# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows backs RAM and the card's memory with RAM plus page file. A picture model that needs more ends the whole server."""

from __future__ import annotations

import math
import re
import sys
import time
from typing import Any, NamedTuple, Optional

_CARD_12_GB = 12_800
_CARD_16_GB = 16_400


class _Measured(NamedTuple):
    """MiB of RAM plus page file for all of Studio: at ``ends`` the server ended, at ``draws`` it drew."""

    build: str
    card_mib: int
    ends: int
    draws: int


# RTX 5090, 1024x1024, Studio held to a limit and shown a card of 12 or 24 GB. Only what was seen is refused.
_MODELS: dict[str, tuple[str, tuple[_Measured, ...]]] = {
    "flux.2-klein-4b": (
        "FLUX.2 klein 4B",
        (
            _Measured("int8", _CARD_12_GB, 21_648, 23_367),
            _Measured("int8", 24_576, 18_951, 20_951),
            _Measured("bf16", _CARD_12_GB, 24_355, 28_355),
            _Measured("gguf", _CARD_12_GB, 18_914, 22_914),
        ),
    ),
    "z-image-turbo": (
        "Z-Image-Turbo",
        (
            _Measured("int8", _CARD_12_GB, 18_780, 21_280),
            _Measured("gguf", _CARD_12_GB, 17_591, 21_578),
        ),
    ),
}
_BUILDS = {"int8": "INT8", "bf16": "16 bits", "gguf": "Q4_K_M"}
# (model, refused build): (a smaller choice, the least MiB that it was seen to draw with)
_SMALLER = {
    ("flux.2-klein-4b", "bf16"): ("set Precision to INT8", 23_367),
    ("flux.2-klein-4b", "int8"): (
        "pick the GGUF build Q4_K_M and set Speed to Off",
        20_914,
    ),
}
# Windows itself, for the size of the page file that is asked for.
_WINDOWS_MIB = 3_072


# Q4_K_M in PyTorch: (card up to, highest limit without a picture).
_NO_PICTURE = {
    "flux.2-klein-4b": ((_CARD_16_GB, 18_914),),
    "z-image-turbo": ((11_264, 17_600), (_CARD_16_GB, 19_091)),
}
# Studio loads the INT8 file for a Q4_K_M pick once it is on disk: the most that a start at a tight limit took.
_INT8_TAKES_MIB = {"flux.2-klein-4b": 22_626, "z-image-turbo": 21_134}
_ENGINE_DRAWS_MIB = 8_900


def _leaf(repo: Any) -> str:
    from .media_offers import _leaf as leaf
    return leaf(str(repo or ""))


def asked_about(kind: str, asked: dict) -> bool:
    """A measured model on Windows with the settings of the measurement."""
    if sys.platform != "win32" or _leaf(asked.get("repo_id")) not in _MODELS:
        return False
    if kind == "gguf" and not _is_q4_k_m(asked.get("gguf_filename")):
        return False
    from .diffusion_memory import MEMORY_MODE_AUTO, normalize_memory_mode
    from .diffusion_precision import normalize_te_quant

    return (
        kind in ("pipeline", "gguf")
        and normalize_memory_mode(asked.get("memory_mode")) in (None, MEMORY_MODE_AUTO)
        and not asked.get("cpu_offload")
        and not asked.get("loras")
        and not asked.get("transformer_prequant_path")
        and not asked.get("text_encoder_files")
        and normalize_te_quant(asked.get("text_encoder_quant")) is None
        and (kind == "pipeline" or _is_auto(asked.get("transformer_quant")))
    )


def _is_q4_k_m(filename: Any) -> bool:
    return re.search(r"q4_k_m\.gguf$", str(filename), re.I) is not None


def _engine_is_there() -> bool:
    from .mac_native_route import windows_engine_allowed
    return windows_engine_allowed()


def _gguf_fails(leaf: str, card_mib: Optional[int]) -> int:
    rows = _NO_PICTURE.get(leaf, ()) if card_mib else ()
    return next((mib for card, mib in rows if card_mib <= card), 0)


def int8_is_too_big(repo_id: str, gguf_filename: Any, card_mib: Optional[int]) -> bool:
    """The INT8 file in place of a Q4_K_M pick would end the server."""
    leaf = _leaf(repo_id)
    if not _gguf_fails(leaf, card_mib) or not _is_q4_k_m(gguf_filename):
        return False
    try:
        limit = _limit_mib()
        return limit is not None and limit[2] + _own_mib() <= _INT8_TAKES_MIB[leaf]
    except Exception:  # noqa: BLE001 - a need that cannot be read changes nothing
        return False


def engine_instead(
    repo_id: str,
    gguf_filename: str,
    card_mib: Optional[int],
    int8_here: bool = False,
) -> bool:
    """PyTorch was seen to draw nothing with the memory that is free now."""
    leaf = _leaf(repo_id)
    fails = _gguf_fails(leaf, card_mib)
    if not fails or not _is_q4_k_m(gguf_filename):
        return False
    # Z-Image draws from its GGUF there, klein was only seen to end.
    if int8_here and leaf == "flux.2-klein-4b":
        fails = _INT8_TAKES_MIB[leaf]
    if (limit := _limit_mib()) is None:
        return False
    return _ENGINE_DRAWS_MIB <= limit[2] + _own_mib() <= fails


def _is_auto(quant: Any) -> bool:
    return str(quant or "").strip().lower() in ("", "auto", "off", "none")


def _limit_mib() -> Optional[tuple[int, int, int]]:
    """(RAM plus the largest page file, that page file, what is still free of both). None where a part is not known."""
    from .diffusion_memory import _windows_commit_room_for_blocks_mib
    from .llama_cpp import _windows_pagefile_state, _windows_total_ram_mib
    from utils.host_memory import windows_commit_mib

    room = _windows_commit_room_for_blocks_mib()
    commit, pagefile = windows_commit_mib(), _windows_pagefile_state()
    if room is None or commit is None or pagefile is None or pagefile.partly_unread:
        return None
    total = commit[1] + max(0, pagefile.growth_mib)
    return total, max(0, total - (_windows_total_ram_mib() or total)), room


def _own_mib() -> int:
    """Private bytes: on Windows they include the card's memory and page-locked RAM. An unreadable child raises."""
    import psutil

    me, mib = psutil.Process(), 0
    for process in (me, *me.children(recursive = True)):
        try:
            held = process.memory_info()
        except psutil.NoSuchProcess:
            continue
        mib += int(held.private) >> 20
    return mib


def _others_mib(total: int, free: int, ends: int) -> int:
    """What other programs hold. Read again before a refusal: Windows gives back a model that just left with a delay."""
    others = max(0, total - free - _own_mib())
    for _ in range(6):
        if total - others > ends or total <= ends:
            break
        time.sleep(0.5)
        if (limit := _limit_mib()) is None:
            return 0
        others = min(others, max(0, limit[0] - limit[2] - _own_mib()))
    return others


def _gb(mib: float) -> str:
    return f"{mib / 1024:.1f} GB"


def answer(
    repo_id: str,
    build: Optional[str],
    card_mib: Optional[int],
    *,
    now: bool = False,
) -> tuple[Optional[str], Optional[str]]:
    """(refusal, notice). ``now``: with the programs that are open, else as if all of them were closed."""
    leaf, build = _leaf(repo_id), build or "bf16"
    name, rows = _MODELS[leaf]
    row = next((r for r in rows if r.build == build and (card_mib or 0) <= r.card_mib), None)
    limit = _limit_mib() if row is not None and card_mib else None
    if limit is None:
        return None, None
    total, pagefile, free = limit
    others = _others_mib(total, free, row.ends) if now else 0
    room = total - others
    if room >= row.draws:
        return None, None
    has = f"{_gb(total - pagefile)} of RAM and a page file of at most {_gb(pagefile)}"
    if pagefile < 64:
        has = f"{_gb(total)} of RAM and no page file"
    held = f", of which other programs hold {_gb(others)}" if now else ""
    lacks = row.draws + (others if now else _WINDOWS_MIB) - total
    close = "Close other programs, or enlarge" if now else "Enlarge"
    smaller, needs = _SMALLER.get((leaf, build), ("", 0))
    if build == "int8" and room <= _gguf_fails(leaf, card_mib) and _engine_is_there():
        smaller, needs = "pick the GGUF build Q4_K_M", _ENGINE_DRAWS_MIB
    smaller = f", or {smaller}" if smaller and needs <= room < total else ""
    why = (
        f"it needs about {_gb(row.draws)} of RAM plus page file, which on Windows also back the memory of the graphics "
        f"card. This computer has {has}{held}. {close} the page file by at least {math.ceil(lacks / 1024)} GB "
        f"(Windows: Advanced system settings, Performance, Advanced, Virtual memory){smaller}."
    )
    what = f"{name} in {_BUILDS[build]}"
    if room <= row.ends:
        return f"{what} does not fit into the memory of this computer: {why}", None
    return None, f"{what} may not fit into the memory of this computer: {why}"
