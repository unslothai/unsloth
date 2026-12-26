# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""CUDA_VISIBLE_DEVICES = "" hides every GPU on Linux. On Windows the driver reads it as unset, while torch's device count
reads no GPU: training then ran on the GPU, with the CPU build of bitsandbytes. "-1" means no GPU to both."""

import os
import sys


def install(environ = None, platform = sys.platform):
    environ = os.environ if environ is None else environ
    if platform == "win32" and environ.get("CUDA_VISIBLE_DEVICES") == "":
        environ["CUDA_VISIBLE_DEVICES"] = "-1"
