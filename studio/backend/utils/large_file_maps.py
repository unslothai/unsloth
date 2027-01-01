# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Linux refuses a private writable map larger than RAM plus swap. The image and video server never imports
unsloth.models, whose patch handles that, so it is loaded by path here."""

import errno
import importlib.util
import logging
import mmap
import os
import sys
import threading
from typing import Any, Optional

logger = logging.getLogger(__name__)
_MODULE = "_unsloth_large_file_maps"
_lock = threading.Lock()


def _core() -> Optional[Any]:
    with _lock:
        if _MODULE in sys.modules:
            return sys.modules[_MODULE]
        spec = importlib.util.find_spec("unsloth")
        for root in list(spec.submodule_search_locations or []) if spec else []:
            path = os.path.join(root, "models", "_large_file_maps.py")
            if os.path.isfile(path):
                file_spec = importlib.util.spec_from_file_location(_MODULE, path)
                module = importlib.util.module_from_spec(file_spec)
                file_spec.loader.exec_module(module)
                sys.modules[_MODULE] = module
                return module
    return None


def install(log = None) -> bool:
    """Call once torch is imported, before a model file is opened."""
    if sys.platform != "linux":
        return False
    try:
        core = _core()
        return core is not None and bool(core.patch_private_file_maps())
    except Exception as exc:  # noqa: BLE001 - files that fit still open
        (log or logger).debug("maps of files larger than RAM skipped: %r", exc)
        return False


def private_view(fd: int, size: int) -> mmap.mmap:
    """mmap.ACCESS_COPY, retried uncounted when Linux refuses it for its size."""
    try:
        return mmap.mmap(fd, size, access = mmap.ACCESS_COPY)
    except OSError as exc:
        if sys.platform != "linux" or exc.errno != errno.ENOMEM:
            raise
        flags = mmap.MAP_PRIVATE | getattr(mmap, "MAP_NORESERVE", 0x4000)
        return mmap.mmap(fd, size, flags = flags, prot = mmap.PROT_READ | mmap.PROT_WRITE)
