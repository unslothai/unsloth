# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Leaf imports must not pull the inference stack."""

import os
from typing import TYPE_CHECKING

# Opts into ROCm AOTriton, else gfx1151 runs MATH.
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

try:
    from utils.rocm_flash_attn import default_triton_amd_env as _default_triton_amd_env
    _default_triton_amd_env()
except Exception:  # noqa: BLE001
    pass

# ROCm defaults must be set before HIP init.
try:
    from utils.rocm_pal_env import (
        apply_linux_shared_ram_copy_default as _apply_linux_shared_ram_copy_default,
        apply_windows_rocm_runtime_defaults as _apply_windows_rocm_runtime_defaults,
    )
    _apply_windows_rocm_runtime_defaults()
    _apply_linux_shared_ram_copy_default()
except Exception:  # noqa: BLE001
    pass

__all__ = [
    "InferenceBackend",
    "InferenceOrchestrator",
    "get_inference_backend",
    "LlamaCppBackend",
]

_LAZY_ATTRS = {
    "InferenceOrchestrator": ("orchestrator", "InferenceOrchestrator"),
    "InferenceBackend": ("orchestrator", "InferenceOrchestrator"),
    "get_inference_backend": ("orchestrator", "get_inference_backend"),
    "LlamaCppBackend": ("llama_cpp", "LlamaCppBackend"),
}


def __getattr__(name):
    try:
        submodule, attr = _LAZY_ATTRS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    from importlib import import_module

    value = getattr(import_module(f"{__name__}.{submodule}"), attr)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))


if TYPE_CHECKING:
    from .llama_cpp import LlamaCppBackend
    from .orchestrator import InferenceOrchestrator, get_inference_backend
    InferenceBackend = InferenceOrchestrator
