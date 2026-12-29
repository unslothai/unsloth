# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""What a CUDA or CPU build of torch would say about the cards, read while nothing has imported it.

A GGUF load asks no more, and importing torch for it loads dozens of native files. ROCm, Intel and
Apple builds always answer themselves.
"""

from __future__ import annotations

import importlib
import os
import sys
from types import SimpleNamespace
from typing import Any, Optional


class _Facts:
    """Whatever is not known from outside comes from the real module, which is imported for it."""

    def __init__(self, module: str, **known: Any) -> None:
        self.__dict__.update(known, _module = module)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        importlib.import_module("torch")
        return getattr(importlib.import_module(self._module), name)


def unloaded_torch() -> Optional[Any]:
    """None when torch is loaded, absent or broken, or when only torch itself can tell."""
    if (
        "torch" in sys.modules
        or sys.platform == "darwin"
        or os.environ.get("UNSLOTH_STUDIO_TORCH_FACTS") == "0"
    ):
        return None
    from . import hardware, nvidia

    label = hardware._installed_torch_label_on_disk()
    build = hardware._installed_torch_markers_on_disk()
    if (
        not label
        or hardware.TORCH_IMPORT_ERROR is not None
        or build["hip"]
        or build["xpu"]
        or "rocm" in label
        or "xpu" in label
    ):
        return None
    count = 0
    if build["cuda"]:
        cards = nvidia.get_cuda_device_info()
        driver = nvidia.cuda_driver_major()
        # Without the driver's version, or with one older than the build, torch may see no card.
        if cards is None or (cards and (driver or 0) < int(build["cuda"].split(".")[0])):
            return None
        count = len(cards)
    return _Facts(
        "torch",
        __version__ = label,
        version = SimpleNamespace(__version__ = label, **build),
        cuda = _Facts("torch.cuda", is_available = lambda: count > 0, device_count = lambda: count),
        xpu = _Facts("torch.xpu", is_available = lambda: False, device_count = lambda: 0),
    )


def torch_facts() -> Any:
    """`import torch` for code that only asks for its build and its cards; raises like the import."""
    facts = unloaded_torch()
    if facts is None:
        import torch
        return torch
    return facts
