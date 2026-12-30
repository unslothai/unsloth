# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import sys
from typing import Iterable

_H3_IMAGE = "minimaxai/minimax-h3-image"
_QWEN_TURBO = "qwen/qwen-image-2.1-turbo"
_LTX25 = "lightricks/ltx-2.5-diffusers"
_H3_VIDEO = "minimaxai/minimax-h3"

# lowercase repo id -> (card GiB, free RAM GiB), all with int8 DiT.
_NVIDIA = {
    _H3_IMAGE: ((11.5, 28.0), (15.5, 24.0)),
    _QWEN_TURBO: ((11.5, 10.0),),
    _LTX25: ((22.0, 50.0),),
}
_RADEON = {
    "gfx1200": {_H3_IMAGE: ((15.5, 27.0),), _QWEN_TURBO: ((15.5, 27.0),)},
    "gfx1201": {_H3_IMAGE: ((31.0, 29.0),), _LTX25: ((31.0, 110.0),)},
}
# Shared GiB the driver gives the GPU.
_RADEON_SHARED = {"gfx1151": {_H3_VIDEO: 72.0, _H3_IMAGE: 72.0, _LTX25: 72.0}}
# Max shared GiB off Linux: above it Auto loads untested bf16.
_INT8_POOL_MAX = {_LTX25: 78.5}
# bf16 on Windows was run with 96 of 128 GB set aside for the GPU (a pool of 107.9 GiB).
_WINDOWS_BF16_POOL = {"gfx1151": {_LTX25: 100.0}}
_INTEGRATED = frozenset("gfx90c gfx1035 gfx1036 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153".split())


# 16 GB cards only: a 32 GB R9700 is refused in a 32 GB PC.
_RADEON_H3_VIDEO = frozenset({"gfx1200", "gfx1201"})
_RADEON_H3_VIDEO_MAX_GIB = 17.0


def _radeon_rows(card_gib: float = 0.0) -> dict:
    """Empty with mixed cards: a load may use one not run."""
    from utils.hardware import hardware
    from utils.hardware.amd import amd_kfd_gpu_gfx_targets

    if not hardware.IS_ROCM:
        return {}
    chips = set(amd_kfd_gpu_gfx_targets() or ()) - _INTEGRATED
    if len(chips) != 1:
        return {}
    chip = chips.pop()
    rows = _RADEON.get(chip, {})
    if chip in _RADEON_H3_VIDEO and card_gib <= _RADEON_H3_VIDEO_MAX_GIB:
        from .video_minimax_h3 import h3_small_pc_ram_gib
        ram = h3_small_pc_ram_gib()
        if ram is not None:
            rows = {**rows, _H3_VIDEO: ((15.5, ram),)}
    return rows


def shared_memory_fit_tiers(
    names: Iterable[str] = (), pool_gib: float = 0.0
) -> dict[str, list[dict]]:
    from utils.hardware import hardware
    from utils.hardware.amd import amd_kfd_gpu_gfx_targets
    from utils.paths.path_utils import _is_wsl

    from .video_minimax_h3 import (
        H3_DIFFUSERS_FIT_TIERS_ENV,
        h3_host_total_bytes,
        h3_shared_memory_host_floor_gb,
    )

    flag = os.environ.get(H3_DIFFUSERS_FIT_TIERS_ENV, "1").strip().lower()
    if not hardware.IS_ROCM or flag in ("0", "false", "no", "off") or _is_wsl():
        return {}
    chips = set(amd_kfd_gpu_gfx_targets() or map(hardware._rocm_supported_gfx_from_gpu_name, names))
    chip = chips.pop() if len(chips) == 1 else ""
    rows = _RADEON_SHARED.get(chip, {})
    if rows and h3_host_total_bytes() / 1e9 + 0.5 < h3_shared_memory_host_floor_gb():
        rows = {}
    linux = sys.platform.startswith("linux")
    offered = {
        repo: pool
        for repo, pool in rows.items()
        if linux or pool_gib <= _INT8_POOL_MAX.get(repo, pool_gib)
    }
    if sys.platform == "win32":
        bf16 = _WINDOWS_BF16_POOL.get(chip, {})
        offered.update({repo: pool for repo, pool in bf16.items() if pool_gib >= pool})
    return {
        repo: [
            {
                "gpu_gb": pool,
                "system_ram_gb": 0.0,
                "requires_quantised_streaming": False,
                "shared_memory": True,
            }
        ]
        for repo, pool in offered.items()
    }


def measured_fit_tiers(nvidia: bool = False, card_gib: float = 0.0) -> dict[str, list[dict]]:
    """Linux only, not WSL2: Windows counts mapped files as used. ``card_gib``: the largest card, 0 = unknown."""
    if not sys.platform.startswith("linux"):
        return {}
    from utils.paths.path_utils import _is_wsl

    from .video_minimax_h3 import H3_DIFFUSERS_FIT_TIERS_ENV

    flag = os.environ.get(H3_DIFFUSERS_FIT_TIERS_ENV, "1").strip().lower()
    if flag in ("0", "false", "no", "off") or _is_wsl():
        return {}
    return {
        repo: [
            {
                "gpu_gb": card,
                "system_ram_gb": ram,
                "requires_quantised_streaming": nvidia and repo == _LTX25,
                # Radeon's int8 scheme list stays empty.
                "requires_dense_quant": nvidia,
            }
            for card, ram in rows
        ]
        for repo, rows in (_NVIDIA if nvidia else _radeon_rows(card_gib)).items()
    }
