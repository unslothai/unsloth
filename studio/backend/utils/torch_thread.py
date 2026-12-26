# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
import threading
from concurrent.futures import Future, ThreadPoolExecutor, wait
from typing import Callable, Optional, Union

_pool: Optional[ThreadPoolExecutor] = None
_pool_lock = threading.Lock()


class _PooledRun:
    def __init__(self, target: Callable[[], None]):
        self._target: Optional[Callable[[], None]] = target
        self._future: Optional[Future] = None

    def start(self) -> None:
        global _pool
        target, self._target = self._target, None
        with _pool_lock:
            if _pool is None:
                _pool = ThreadPoolExecutor(max_workers = 1, thread_name_prefix = "generation")
            self._future = _pool.submit(target)

    def is_alive(self) -> bool:
        return self._future is not None and not self._future.done()

    def join(self, timeout: Optional[float] = None) -> None:
        wait([self._future], timeout = timeout)


def generation_thread(target: Callable[[], None]) -> Union[threading.Thread, _PooledRun]:
    """Reused on Windows: exited threads leak OpenMP workers (pytorch/pytorch#200416)."""
    return _PooledRun(target) if sys.platform == "win32" else threading.Thread(target = target)
