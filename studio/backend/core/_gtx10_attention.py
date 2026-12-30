# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Loads unsloth/_gtx10_attention.py by its path: that file imports PyTorch, which a native load goes without."""

from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)
_FILE = Path(__file__).resolve().parents[3] / "unsloth" / "_gtx10_attention.py"
_NAME = "_unsloth_gtx10_attention"


def shared_module() -> Any:
    module = sys.modules.get(_NAME)
    if module is None:
        spec = importlib.util.spec_from_file_location(_NAME, _FILE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[_NAME] = module
    return module


def attend_in_float32_on_gtx10(ordinal: int | None = None, log: Any = None) -> bool:
    """Call before a load. On any other card torch keeps its own function, so nothing is asked per call."""
    torch = sys.modules.get("torch")
    if torch is None:  # a load on the native engine
        return False
    try:
        if not torch.cuda.is_available():
            return False
        index = torch.cuda.current_device() if ordinal is None else int(ordinal)
        return shared_module().attend_in_float32_on_gtx10(index, log or logger)
    except Exception:  # noqa: BLE001 - only a speed-up
        logger.debug("float32 attention for GTX 10 not installed", exc_info = True)
        return False
