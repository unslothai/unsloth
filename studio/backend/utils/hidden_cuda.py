# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The CUDA_VISIBLE_DEVICES that hides every NVIDIA GPU from a process that runs on the CPU."""

import sys


def hidden_cuda() -> str:
    """Empty, but "-1" on Windows: the driver there reads an empty value as unset, and the process gets the GPU.
    unsloth/_windows_empty_cuda_mask.py does the same for `import unsloth`."""
    return "-1" if sys.platform == "win32" else ""
