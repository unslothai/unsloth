# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Pre `import unsloth`"""

import os
import sys


def _load(name, *path):
    import importlib.util

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    spec = importlib.util.spec_from_file_location(name, os.path.join(root, *path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


if "--multiprocessing-fork" in getattr(sys, "orig_argv", sys.argv) or "TEST_RANK" in os.environ:
    fixes = os.environ.get("TEST_RANK_FIXES", "").split(",")
    if "bitsandbytes" in fixes:
        shim = _load("_unsloth_bnb_shim", "unsloth", "bnb_shim", "__init__.py")
        os.environ["UNSLOTH_BNB_SHIM"] = "1"
        shim.install()
    if "peft_torchao" in fixes:
        # Studio's copy of the guard waits for PEFT to be imported, unsloth's imports it.
        _load(
            "_unsloth_torchao_patches",
            *"studio/backend/core/inference/diffusion_torchao_patches.py".split("/"),
        ).install_peft_torchao_dispatch_guard()
