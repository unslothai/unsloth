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


# On Windows the stand-in answers even where the package is installed, so installing it is not enough.
USE_PACKAGE = "To use the package instead: `pip install bitsandbytes`, then start Python with UNSLOTH_BNB_SHIM=0."


class _MissingNativeFunction:
    __slots__ = ("name",)

    def __init__(self, name):
        self.name = name

    def __call__(self, *args, **kwargs):
        raise RuntimeError(
            f"Unsloth: `{self.name}` is a bitsandbytes native function, and this is Unsloth's "
            f"bitsandbytes stand-in, which has none. {USE_PACKAGE}"
        )


class _MissingNativeLibrary:
    compiled_with_cuda = False

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _MissingNativeFunction(name)


lib = _MissingNativeLibrary()
