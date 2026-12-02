# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""QUIESCE_ENV=0 where re-forking Inductor's compile pool can hang (pytorch#200848).

Stdlib only: main.py imports it before torch.
"""

from __future__ import annotations

import os
import sys
from typing import MutableMapping, Optional, Tuple

QUIESCE_ENV = "TORCHINDUCTOR_QUIESCE_ASYNC_COMPILE_POOL"


def python_has_pool_refork_hang(version: Tuple[int, ...], platform: str) -> bool:
    if platform.startswith("win"):
        return False
    v = tuple(version[:3])
    if v < (3, 12, 8):
        return True
    return v[:2] == (3, 13) and v < (3, 13, 1)


def default_quiesce_env(
    environ: Optional[MutableMapping[str, str]] = None,
    version: Optional[Tuple[int, ...]] = None,
    platform: Optional[str] = None,
) -> bool:
    env = os.environ if environ is None else environ
    if version is None:
        version = tuple(sys.version_info[:3])
    if platform is None:
        platform = sys.platform
    if not python_has_pool_refork_hang(version, platform):
        return False
    if (env.get(QUIESCE_ENV) or "").strip():
        return False
    env[QUIESCE_ENV] = "0"
    return True
