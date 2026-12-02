# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Studio's one door to Unsloth Core's model capabilities (unsloth/model_capabilities.py).

Studio decides what a model supports by asking Core, not by keeping its own model lists, so an
architecture Core trains works in Studio without a Studio change. The Core file is loaded by path:
importing unsloth patches torch, and this runs in the server and before tier activation."""

from __future__ import annotations

import importlib.util
import os
import sys
from typing import Any, Optional

_MODULE_NAME = "_studio_unsloth_model_capabilities"
_UNSET = object()
_module: Any = _UNSET


def _core_file() -> Optional[str]:
    # Studio ships inside the unsloth package, so the Core beside this tree is the one it was built with.
    here = os.path.dirname(os.path.abspath(__file__))
    sibling = os.path.join(
        here, os.pardir, os.pardir, os.pardir, "unsloth", "model_capabilities.py"
    )
    if os.path.isfile(sibling):
        return os.path.normpath(sibling)
    try:
        spec = importlib.util.find_spec("unsloth")
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    for root in spec.submodule_search_locations:
        path = os.path.join(root, "model_capabilities.py")
        if os.path.isfile(path):
            return path
    return None


def core_module():
    """unsloth/model_capabilities.py as a module, or None when this Core lacks it."""
    global _module
    if _module is not _UNSET:
        return _module
    module = None
    path = _core_file()
    if path is not None:
        try:
            spec = importlib.util.spec_from_file_location(_MODULE_NAME, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[_MODULE_NAME] = module
            spec.loader.exec_module(module)
        except Exception:  # noqa: BLE001 -- an unreadable Core file falls back to the conservative answers
            sys.modules.pop(_MODULE_NAME, None)
            module = None
    _module = module
    return module


def four_bit_load(config) -> tuple[bool, str]:
    """Core's (bitsandbytes 4-bit supported, why) for a config.json dict. Never raises."""
    module = core_module()
    if module is None:
        return False, "this Unsloth has no model capability table"
    try:
        ok, why = module.four_bit_load(config)
        return bool(ok), str(why)
    except Exception as exc:  # noqa: BLE001
        return False, f"capability check failed: {exc}"


def capabilities(config) -> Optional[dict]:
    """Core's full capability answer for a config.json dict, or None. Never raises."""
    module = core_module()
    if module is None:
        return None
    try:
        return module.capabilities(config)
    except Exception:  # noqa: BLE001
        return None


def expert_4bit_model_type(model_type) -> bool:
    """Whether Core loads this model type's experts in 4-bit itself (config not read). Never raises."""
    module = core_module()
    table = getattr(module, "EXPERT_4BIT_MODEL_TYPES", ()) if module is not None else ()
    return isinstance(model_type, str) and model_type in table
