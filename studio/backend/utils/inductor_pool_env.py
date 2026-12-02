# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Keep Inductor's compile pool alive on CPython builds where re-forking it can hang.

Stdlib only: main.py imports it before torch.

After 60 s without compiles Inductor shuts its compile pool down with
``shutdown(wait=False)`` and forks a new one on the next compile. On CPython
3.10, 3.11, 3.12.0-3.12.7 and 3.13.0 a fork that overlaps the old pool's
shutdown inherits a held ``_shutdown_lock``; the new worker blocks in
``concurrent/futures/process.py`` ``weakref_cb`` and the compile never returns
(pytorch/pytorch#200848, fixed in CPython 3.12.8 / 3.13.1 by
python/cpython#125599). Ubuntu 24.04's system Python is 3.12.3, which a
``--python 3.12`` / ``UNSLOTH_PYTHON=3.12`` install (the Docker images) picks.

Inductor reads the variable when ``torch._inductor.config`` is imported, so it
must be set before that; spawned workers inherit it. Fixed interpreters keep
the default so idle compile workers are still reclaimed. Windows uses spawn,
not fork, and is left alone.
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
    """setdefault QUIESCE_ENV=0 on affected interpreters. Returns True when it set it."""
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
