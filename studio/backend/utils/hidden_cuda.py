# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import sys


def hidden_cuda() -> str:
    """Empty, but "-1" on Windows, where the driver reads empty as unset and the process gets the GPU; unsloth/_windows_empty_cuda_mask.py does the same."""
    return "-1" if sys.platform == "win32" else ""
