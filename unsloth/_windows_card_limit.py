# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Past a card's memory Windows raises nothing: it moves data to system RAM, and training steps take many times longer."""

import os
import platform
import sys

import torch

from ._windows_commit import _charged_to_windows

__all__ = ["plan_margin"]

# Free bytes shrink between a plan and the training: kernels, driver and desktop took 0.6 GiB more on an RTX 4060 Ti.
_PLAN_MARGIN = 768 << 20


def _spills():
    return sys.platform == "win32" or "microsoft" in platform.release().lower()


def _watched(device):
    return (
        _spills()
        and os.environ.get("UNSLOTH_WINDOWS_CARD_LIMIT", "1").strip() != "0"
        and not getattr(torch.version, "hip", None)
        and not _charged_to_windows(device)
    )


def plan_margin(device = None):
    """Bytes an offload plan leaves free on Windows, where a plan that is too tight slows training down silently."""
    try:
        return _PLAN_MARGIN if _watched(device) else 0
    except Exception:
        return 0
