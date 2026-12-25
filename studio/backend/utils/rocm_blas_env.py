# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""``HIPBLASLT_TENSILE_LIBPATH`` files only fit the build they came with, so engines with their own hipBLASLt must not get PyTorch's.
Also tells an RX 9000 hipBLASLt with wrong 16-bit products from a fixed one."""

from __future__ import annotations

import os
from typing import MutableMapping, Optional, Sequence

HIPBLASLT_LIBPATH_ENV = "HIPBLASLT_TENSILE_LIBPATH"


def strip_torch_blas_env(env: MutableMapping[str, str]) -> None:
    env.pop(HIPBLASLT_LIBPATH_ENV, None)


# AMD's hipBLASLt puts register waits into its RX 9000 kernels since rocm-libraries#16097. Older kernels sometimes return
# wrong 16-bit products (rocm-libraries#17314). This small file shows which build it is: 57 waits in a new one, 0 before.
_RX9000_ARCHS = ("gfx1200", "gfx1201")
_S_WAIT_ALU = b"\x88\xbf"


def _hipblaslt_has_waits(lib_dir: str) -> Optional[bool]:
    """None when the folder has no RX 9000 kernels or cannot be read."""
    library = os.path.join(lib_dir, "hipblaslt", "library")
    seen = None
    for arch in _RX9000_ARCHS:
        for path in (
            os.path.join(library, arch, f"extop_{arch}.co"),
            os.path.join(library, f"extop_{arch}.co"),
        ):
            try:
                with open(path, "rb") as fh:
                    code = fh.read(1 << 20)
            except OSError:
                continue
            if not any(code[i + 2 : i + 4] == _S_WAIT_ALU for i in range(0, len(code) - 3, 4)):
                return False
            seen = True
    return seen


def system_hipblaslt_is_older(system_dirs: Sequence[str], bundle_dir: str) -> bool:
    """True when a system hipBLASLt without the RX 9000 waits would load instead of a bundled one that has them."""
    for lib_dir in system_dirs:
        if os.path.exists(os.path.join(lib_dir, "libhipblaslt.so.1")):
            return (
                _hipblaslt_has_waits(lib_dir) is False and _hipblaslt_has_waits(bundle_dir) is True
            )
    return False
