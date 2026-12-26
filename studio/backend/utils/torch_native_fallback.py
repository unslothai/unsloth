# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""unsloth/torch_native_fallback.py for the Studio processes that use torch without importing unsloth."""

import importlib.util
import logging
import os
import sys

logger = logging.getLogger(__name__)


def install(log = None) -> bool:
    """Call after importing torch, before a model runs. Never raises."""
    log = log or logger
    try:
        if "_unsloth_torch_native" in sys.modules:
            return False
        spec = importlib.util.find_spec("unsloth")
        for root in list(spec.submodule_search_locations or []) if spec else []:
            path = os.path.join(root, "torch_native_fallback.py")
            if os.path.isfile(path):
                module_spec = importlib.util.spec_from_file_location("_unsloth_torch_native", path)
                module = importlib.util.module_from_spec(module_spec)
                # Registered: torch.compile looks a traced function's module up by name.
                sys.modules[module_spec.name] = module
                module_spec.loader.exec_module(module)
                applied = bool(module.fix_torch_native_triton_fallback(log))
                # torch 2.15 needs no fix, but builds what it ships no compiled kernel for (float16, AMD).
                if "torch._native" in sys.modules:
                    from core._linux_cc import ensure_linux_c_compiler
                    ensure_linux_c_compiler(log, warn = False)
                return applied
    except Exception as exc:  # noqa: BLE001 - torch then behaves as it does on its own
        log.debug("torch native Triton fallback skipped: %r", exc)
    return False
