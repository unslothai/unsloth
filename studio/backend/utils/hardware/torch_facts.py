# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""What a CUDA or CPU build of torch would say about the cards, read without loading torch's native files."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from types import SimpleNamespace
from typing import Any, Optional


class _Facts:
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


# `-c` puts the user's folder first on sys.path, where their own json.py or torch/ would win.
_ASK_TORCH_SCRIPT = """
import sys
sys.path[:] = [entry for entry in sys.path if entry]
import json, torch
cuda, xpu = torch.cuda.is_available(), getattr(torch, "xpu", None)
print("TORCH " + json.dumps([torch.__version__, cuda, torch.cuda.device_count() if cuda else 0, bool(xpu and xpu.is_available())]))
"""


def torch_agrees_in_a_helper(facts: Any) -> bool:
    """Import torch in a process of its own, so that the server does not keep its 150 to 500 MB."""
    from utils.child_stdio import utf8_child_env
    from utils.native_path_leases import child_env_without_native_path_secret
    from utils.subprocess_compat import windows_hidden_subprocess_kwargs

    try:
        child = subprocess.run(
            [sys.executable, "-c", _ASK_TORCH_SCRIPT],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 120,
            env = utf8_child_env(child_env_without_native_path_secret()),
            **windows_hidden_subprocess_kwargs(),
        )
        answer = next(line for line in child.stdout.splitlines() if line.startswith("TORCH "))
        said = json.loads(answer.removeprefix("TORCH "))
    except (OSError, subprocess.TimeoutExpired, StopIteration, ValueError):
        return False
    count = facts.cuda.device_count()
    return child.returncode == 0 and said == [facts.__version__, count > 0, count, False]


def torch_facts() -> Any:
    facts = unloaded_torch()
    if facts is None:
        import torch
        return torch
    return facts
