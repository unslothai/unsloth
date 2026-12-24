# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""What an install without PyTorch (--no-torch) can load on the Images and Video pages."""

from __future__ import annotations

import importlib.util
import sys
from typing import Any

TORCH_REQUIRED_MSG = "This model needs PyTorch, which this install does not have. Pick a GGUF version, or upgrade to the full install."
TORCH_REQUIRED_NO_GGUF_MSG = (
    "This model needs PyTorch, which this install does not have. Pick a model with a GGUF version, or upgrade to the "
    "full install."
)


class TorchRequiredError(ValueError):
    """A pick only the PyTorch pipelines can run. A ValueError, so the load routes answer 400 with the message."""

    def __init__(self, message: str = TORCH_REQUIRED_MSG) -> None:
        super().__init__(message)


def _torch_spec() -> Any:
    try:
        return importlib.util.find_spec("torch")
    except (ImportError, ValueError):
        return None


def torch_absent() -> bool:
    """A torch that is installed but fails to import counts as present: those hosts keep their own error."""
    return sys.modules.get("torch") is None and _torch_spec() is None


def torch_required(has_gguf: bool) -> TorchRequiredError:
    return TorchRequiredError(TORCH_REQUIRED_MSG if has_gguf else TORCH_REQUIRED_NO_GGUF_MSG)


def incompatible_plan(exc: Exception) -> dict[str, Any]:
    return {
        "entries": [],
        "total_bytes": 0,
        "required_bytes": 0,
        "checkpoint_bytes": 0,
        "incompatible_reason": str(exc),
    }
