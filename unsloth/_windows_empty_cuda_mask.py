# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""On Windows the CUDA driver reads CUDA_VISIBLE_DEVICES="" as unset, but torch sees no GPU; "-1" hides all."""

import os
import sys


def install(environ = None, platform = sys.platform):
    environ = os.environ if environ is None else environ
    if platform == "win32" and environ.get("CUDA_VISIBLE_DEVICES") == "":
        environ["CUDA_VISIBLE_DEVICES"] = "-1"
