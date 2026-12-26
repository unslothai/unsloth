# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""No native library: handles raise when called and lack `restype`, which callers probe to detect that."""

import torch


def _is_rocm_torch(torch):
    # Inlined, not imported from unsloth: this stand-in can be imported before unsloth.
    if getattr(torch.version, "hip", None):
        return True
    version = getattr(torch, "__version__", None)
    if type(version) is not str:
        version = getattr(getattr(torch, "version", None), "__version__", None)
    if type(version) is not str:
        version = str(version or "")
    return "rocm" in version.lower()


HIP_ENVIRONMENT = _is_rocm_torch(torch)
ROCM_WARP_SIZE_64 = False
BNB_BACKEND = "Unsloth"


class _MissingNativeFunction:
    __slots__ = ("name",)

    def __init__(self, name):
        self.name = name

    def __call__(self, *args, **kwargs):
        raise RuntimeError(
            f"Unsloth: `{self.name}` is a bitsandbytes native function, and this is Unsloth's "
            "bitsandbytes stand-in (bitsandbytes is not installed or its native library could "
            "not load). Install bitsandbytes for this code path."
        )


class _MissingNativeLibrary:
    compiled_with_cuda = False

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _MissingNativeFunction(name)


lib = _MissingNativeLibrary()
