# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

Q4NX_EXPORT_UNAVAILABLE_DETAIL = (
    "Q4NX export needs a supported AMD Ryzen AI NPU with FastFlowLM installed. "
    "Set the NPU up from the Model Hub first."
)


def q4nx_export_allowed() -> bool:
    """Never raises: failed probes read as no NPU."""
    try:
        from hub.services.models import account_access

        if account_access.managed_account():
            return False
        from core.inference.npu_backend import get_npu_backend

        status = get_npu_backend().status()
    except Exception:
        return False
    if (status.get("hardware") or {}).get("vendor") == "qualcomm":
        return False
    return bool(status.get("supported")) and bool(status.get("ready"))
