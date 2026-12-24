# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows: 4-bit and 8-bit image pipelines without the bitsandbytes package.

unsloth/__init__.py registers Unsloth's stand-in, but the image processes never import unsloth (its patches would
change their results), so they register it here from its file. Nothing else of unsloth runs, and the stand-in reads
bitsandbytes' place only when something imports it. Off Windows, and for Intel's torch, this does nothing."""

from __future__ import annotations

import os
import sys

_MODULE = "_unsloth_bnb_shim_standalone"


def install_bnb_stand_in() -> bool:
    """True when `import bitsandbytes` gives the stand-in. Never raises; stdlib only, torch is not imported."""
    if sys.platform != "win32" or "unsloth" in sys.modules:
        return False
    try:
        import importlib.util

        module = sys.modules.get(_MODULE)
        if module is None:
            package = importlib.util.find_spec("unsloth")
            for root in getattr(package, "submodule_search_locations", None) or ():
                path = os.path.join(root, "bnb_shim", "__init__.py")
                if os.path.isfile(path):
                    break
            else:
                return False
            spec = importlib.util.spec_from_file_location(_MODULE, path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            # An unsloth from before the Windows default would probe, and so import torch and bitsandbytes.
            if not getattr(module, "_windows_default", lambda: False)():
                return False
            sys.modules[_MODULE] = module
        # Inherited by the workers; one that imports unsloth ignores it.
        os.environ.setdefault("UNSLOTH_BNB_SHIM_LIGHT", "1")
        return bool(module.install())
    except Exception:  # noqa: BLE001 -- without it only 4-bit image models fail, with diffusers' own message
        return False
