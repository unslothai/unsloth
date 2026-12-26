# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""No module-level torch import."""

__all__ = ["is_rocm_torch"]


def is_rocm_torch(torch_mod = None):
    if torch_mod is None:
        try:
            import torch as torch_mod
        except Exception:
            return False
    if getattr(getattr(torch_mod, "version", None), "hip", None):
        return True
    # Never str() a TorchVersion: Dynamo fullgraph cannot trace it.
    version = getattr(torch_mod, "__version__", None)
    if type(version) is not str:
        version = getattr(getattr(torch_mod, "version", None), "__version__", None)
    if type(version) is not str:
        version = str(version or "")
    return "rocm" in version.lower()
