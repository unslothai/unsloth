# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import importlib.util
import logging
import os
import sys

logger = logging.getLogger(__name__)


def install(log = None) -> bool:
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
                # torch.compile finds modules by name.
                sys.modules[module_spec.name] = module
                module_spec.loader.exec_module(module)
                applied = bool(module.fix_torch_native_triton_fallback(log))
                # torch 2.15 still needs a C compiler for some kernels.
                if "torch._native" in sys.modules:
                    from core._linux_cc import ensure_linux_c_compiler
                    found = ensure_linux_c_compiler(log, warn = False, download = False)
                    if found is None and sys.platform.startswith("linux"):
                        module._DRIVER["ready"] = False
                return applied
    except Exception as exc:  # noqa: BLE001 - torch then behaves as it does on its own
        log.debug("torch native Triton fallback skipped: %r", exc)
    return False


def triton_without_compiler() -> None:
    """Call before Triton's driver starts: with NVIDIA cards, a helper that cannot be built or loaded is replaced."""
    try:
        import torch  # noqa: PLC0415

        # ROCm answers torch.cuda.is_available() too.
        if torch.version.hip is not None or not torch.cuda.is_available():
            return
    except Exception:  # noqa: BLE001 - Triton then reports it itself
        return
    install()
    module = sys.modules.get("_unsloth_torch_native")
    serve = getattr(module, "_serve_triton_without_compiler", None)
    if serve is not None:
        serve()


def triton_works_now() -> None:
    module = sys.modules.get("_unsloth_torch_native")
    if module is not None:
        module._DRIVER["ready"] = True
