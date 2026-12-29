# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows Smart App Control can refuse a native file when it is loaded, and shows a notification for each."""

import functools
import importlib.util
import os
import sys

from utils.code_integrity import smart_app_control_is_on

# Each has a Python version or a fallback in the package that imports it.
_OPTIONAL = (
    "watchfiles",
    "brotli",
    "brotlicffi",
    "yaml._yaml",
    "websockets.speedups",
    "markupsafe._speedups",
)
on_first_use = False


def skip_optional_native_parts(platform: str = sys.platform, sac: bool | None = None) -> None:
    """Call before the first of them is imported. A full install keeps them unless Windows checks them."""
    global on_first_use
    if platform != "win32":
        return
    sac = smart_app_control_is_on() if sac is None else sac
    if not sac and importlib.util.find_spec("torch") is not None:
        return
    on_first_use = True
    for name in _OPTIONAL:
        sys.modules.setdefault(name, None)


def is_installed(name: str) -> bool:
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
