# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Image processes never import unsloth: its patches change their results."""

from __future__ import annotations

import os
import sys
from typing import NamedTuple

_MODULE = "_unsloth_bnb_shim_standalone"


class LowBitSupport(NamedTuple):
    four_bit: bool
    eight_bit: bool
    eight_bit_optimizer: bool
    version: str | None


def low_bit_support() -> LowBitSupport:
    install_bnb_stand_in()
    try:
        import importlib.metadata
        import importlib.util

        if importlib.util.find_spec("bitsandbytes") is None:
            return LowBitSupport(False, False, False, None)
        version = importlib.metadata.version("bitsandbytes")
    except Exception:  # noqa: BLE001 -- a half-removed install reads as absent
        return LowBitSupport(False, False, False, None)
    stand_in = any(getattr(finder, "_unsloth_bnb_shim", False) for finder in sys.meta_path)
    module = sys.modules.get(_MODULE) or sys.modules.get("unsloth.bnb_shim")
    eight_bit = not stand_in or bool(getattr(module, "int8_layers_enabled", lambda: False)())
    return LowBitSupport(True, eight_bit, True, version)


def install_bnb_stand_in() -> bool:
    # On a Mac image models run without 4-bit.
    if sys.platform == "darwin" or "unsloth" in sys.modules:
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
            if not (module._windows_default() or module.replaces_missing()):
                return False
            sys.modules[_MODULE] = module
        os.environ.setdefault("UNSLOTH_BNB_SHIM_LIGHT", "1")
        return bool(module.install())
    except Exception:  # noqa: BLE001 -- without it only 4-bit image models fail, with diffusers' own message
        return False
