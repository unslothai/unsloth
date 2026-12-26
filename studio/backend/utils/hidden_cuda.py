# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import sys


def hidden_cuda() -> str:
    """ "-1" on Windows, whose driver reads empty as unset; same as unsloth/_windows_empty_cuda_mask.py."""
    return "-1" if sys.platform == "win32" else ""
