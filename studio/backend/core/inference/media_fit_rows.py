# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Cards and free RAM on which an image or video model was run, where the picker's own rule says it does not fit.

Torch-free: ``/api/system`` polls it."""

from __future__ import annotations

import os
import sys
from typing import Iterable

_H3_IMAGE = "minimaxai/minimax-h3-image"
_QWEN_TURBO = "qwen/qwen-image-2.1-turbo"
_LTX25 = "lightricks/ltx-2.5-diffusers"
_H3_VIDEO = "minimaxai/minimax-h3"

# repo id (lower case) -> (card GiB, free system RAM GiB). All with an int8 DiT.
_NVIDIA = {
    # Measured draw on system RAM: 20 GiB on an RTX 4060 Ti 16 GB (29 GiB free, 3 pictures edited), 4 GiB more on a
    # 12 GB card, which streams 47 of 50 blocks instead of 36. The rows leave about 3.5 GiB.
    _H3_IMAGE: ((11.5, 28.0), (15.5, 24.0)),
    # RTX 5070 and RTX 3060 12 GB with 9.8 GiB free: at least 2.8 GiB stayed free (#25001).
    _QWEN_TURBO: ((11.5, 10.0),),
    # L4 (22.5 GiB) in a 53 GB machine: 22.0 GiB of the card.
    _LTX25: ((22.0, 50.0),),
}
# By chip, since other Radeon generations were not run.
_RADEON = {
    # RX 9060 XT 16 GB in a PC with 31 GB, 26.5 GiB of it free (#25151).
    "gfx1200": {_H3_IMAGE: ((15.5, 27.0),), _QWEN_TURBO: ((15.5, 27.0),)},
    # R9700 32 GB: H3-Image in a PC with 30 GB (#25309), LTX-2.5 only in one with 121 GB (#25273).
    "gfx1201": {_H3_IMAGE: ((31.0, 29.0),), _LTX25: ((31.0, 110.0),)},
}
# Radeon chips on the PC's own memory: GiB the driver gives the GPU. Ryzen AI Max, INT8 on Auto: the video load asks for
# 62.9 GiB free and the image load for 52.0; the rest is for the driver, the desktop and other programs. Windows gives
# 76.8 on a 128 GB PC and more once the firmware sets memory aside. H3-Image and LTX-2.5 need less, but only such PCs
# were run.
_RADEON_SHARED = {"gfx1151": {_H3_VIDEO: 72.0, _H3_IMAGE: 72.0, _LTX25: 72.0}}
# Off Linux, the most such memory in GiB: above it Auto loads bf16, which fits there but was not run. Linux always takes
# INT8 (``VIDEO_UNIFIED_INT8_FIRST``).
_INT8_POOL_MAX = {_LTX25: 78.5}
# Integrated GPUs that sit beside a card; the picker never offers the rows above on shared memory.
_INTEGRATED = frozenset("gfx90c gfx1035 gfx1036 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153".split())


def _radeon_rows() -> dict:
    """None on a PC with different cards: the one a load lands on may not be the one that was run."""
    from utils.hardware import hardware
    from utils.hardware.amd import amd_kfd_gpu_gfx_targets

    if not hardware.IS_ROCM:
        return {}
    chips = set(amd_kfd_gpu_gfx_targets() or ()) - _INTEGRATED
    return _RADEON.get(chips.pop(), {}) if len(chips) == 1 else {}


def shared_memory_fit_tiers(
    names: Iterable[str] = (), pool_gib: float = 0.0
) -> dict[str, list[dict]]:
    """Rows for a PC whose only GPU is one of ``_RADEON_SHARED``, not under WSL2, where it was not run. ``names``: the
    GPUs' names, for Windows, where no file gives the chip. ``pool_gib``: the memory the GPU may use, 0 if unknown."""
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
    rows = _RADEON_SHARED.get(chips.pop(), {}) if len(chips) == 1 else {}
    # Memory the firmware sets aside for the GPU is missing from the RAM, and the load refuses a PC with too little.
    if rows and h3_host_total_bytes() / 1e9 + 0.5 < h3_shared_memory_host_floor_gb():
        return {}
    return {
        repo: [
            {
                "gpu_gb": pool,
                "system_ram_gb": 0.0,
                "requires_quantised_streaming": False,
                "shared_memory": True,
            }
        ]
        for repo, pool in rows.items()
        if sys.platform.startswith("linux") or pool_gib <= _INT8_POOL_MAX.get(repo, pool_gib)
    }


def measured_fit_tiers(nvidia: bool = False) -> dict[str, list[dict]]:
    """Extra picker tiers per repo. Only where they were measured: Linux, not WSL2 and not Windows, which counts a
    mapped file as used memory."""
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
                # Radeon runs int8 through its own kernels; its scheme list is always empty.
                "requires_dense_quant": nvidia,
            }
            for card, ram in rows
        ]
        for repo, rows in (_NVIDIA if nvidia else _radeon_rows()).items()
    }
