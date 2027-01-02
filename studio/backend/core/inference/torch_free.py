# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import importlib.util
import sys
from typing import Any

from utils.portable import is_portable, not_in_portable

TORCH_REQUIRED_MSG = "This model needs PyTorch, which this install does not have. Pick a GGUF version, or upgrade to the full install."
TORCH_REQUIRED_NO_GGUF_MSG = (
    "This model needs PyTorch, which this install does not have. Pick a model with a GGUF version, or upgrade to the "
    "full install."
)
FULL_INSTALL_ADVICE = "upgrade to the full install"
if is_portable():
    # A portable build cannot become a full install.
    FULL_INSTALL_ADVICE = "use the normal Unsloth install"
    TORCH_REQUIRED_MSG, TORCH_REQUIRED_NO_GGUF_MSG = (
        text.replace("upgrade to the full install", FULL_INSTALL_ADVICE)
        for text in (TORCH_REQUIRED_MSG, TORCH_REQUIRED_NO_GGUF_MSG)
    )
NEEDS_PYTORCH_CODE = "needs_pytorch"


class TorchRequiredError(ValueError):
    def __init__(self, message: str = TORCH_REQUIRED_MSG) -> None:
        super().__init__(message)


def _torch_spec() -> Any:
    try:
        return importlib.util.find_spec("torch")
    except (ImportError, ValueError):
        return None


def torch_absent() -> bool:
    """Installed but broken counts as present: those hosts keep their own error."""
    return sys.modules.get("torch") is None and _torch_spec() is None


def torch_required_for(feature: str) -> str:
    """The pages look for "needs PyTorch, which this install does not have" to offer the upgrade."""
    return (
        not_in_portable(feature)
        or f"{feature} needs PyTorch, which this install does not have. Upgrade to the full install to add it."
    )


def torch_required(has_gguf: bool) -> TorchRequiredError:
    return TorchRequiredError(TORCH_REQUIRED_MSG if has_gguf else TORCH_REQUIRED_NO_GGUF_MSG)


def incompatible_plan(exc: Exception) -> dict[str, Any]:
    return {
        "entries": [],
        "total_bytes": 0,
        "required_bytes": 0,
        "checkpoint_bytes": 0,
        "incompatible_reason": str(exc),
        "incompatible_code": NEEDS_PYTORCH_CODE,
    }
