# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""On PYTHONPATH only while the tests run on Unsloth's bitsandbytes stand-in (see tests/conftest.py). `import unsloth`
registers it for one process; the ones multiprocessing spawns import the test file first and would not find it."""

import sys


def _install():
    import importlib.util
    import os

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    spec = importlib.util.spec_from_file_location(
        "_unsloth_bnb_shim", os.path.join(root, "unsloth", "bnb_shim", "__init__.py")
    )
    shim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shim)
    os.environ["UNSLOTH_BNB_SHIM"] = (
        "1"  # its automatic mode wants a GPU, which tests hide from the ranks
    )
    shim.install()


if "--multiprocessing-fork" in getattr(sys, "orig_argv", sys.argv):
    _install()
