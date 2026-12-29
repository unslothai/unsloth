# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows Smart App Control can refuse a native file when it is loaded, and shows a notification for each."""

import functools
import importlib.util
import os
import sys

# Each has a Python version or a fallback in the package that imports it.
_OPTIONAL = (
    "watchfiles",
    "brotli",
    "brotlicffi",
    "yaml._yaml",
    "websockets.speedups",
    "markupsafe._speedups",
)
# What is prepared at the start for later waits for its first use.
on_first_use = False


def skip_optional_native_parts(platform: str = sys.platform) -> None:
    """Call before the first of them is imported. An install with PyTorch loads them as before."""
    global on_first_use
    if platform != "win32" or importlib.util.find_spec("torch") is not None:
        return
    on_first_use = True
    for name in _OPTIONAL:
        sys.modules.setdefault(name, None)


def is_installed(name: str) -> bool:
    """Without loading it."""
    if name in sys.modules:
        return sys.modules[name] is not None
    return importlib.util.find_spec(name) is not None


@functools.cache
def gguf_constants():
    """gguf.constants by path: its package loads NumPy."""
    package = importlib.util.find_spec("gguf")
    if package is None:
        raise ModuleNotFoundError("No module named 'gguf'", name = "gguf")
    path = os.path.join(os.path.dirname(package.origin), "constants.py")
    spec = importlib.util.spec_from_file_location("_gguf_constants", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
