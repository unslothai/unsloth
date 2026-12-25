# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""``HIPBLASLT_TENSILE_LIBPATH`` files only fit the build they came with, so engines with their own hipBLASLt must not get PyTorch's."""

from __future__ import annotations

import os
from typing import MutableMapping, Optional, Sequence

HIPBLASLT_LIBPATH_ENV = "HIPBLASLT_TENSILE_LIBPATH"


def strip_torch_blas_env(env: MutableMapping[str, str]) -> None:
    env.pop(HIPBLASLT_LIBPATH_ENV, None)


# hipBLASLt before rocm-libraries#16097 may return wrong RX 9000 16-bit products (rocm-libraries#17314).
# The waits it added only date the build (57 in this file, 0 before); they are not a proven cure.
_RX9000_ARCHS = ("gfx1200", "gfx1201")
_S_WAIT_ALU = b"\x88\xbf"


def _hipblaslt_has_waits(lib_dir: str) -> Optional[bool]:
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
    for lib_dir in system_dirs:
        if os.path.exists(os.path.join(lib_dir, "libhipblaslt.so.1")):
            return (
                _hipblaslt_has_waits(lib_dir) is False and _hipblaslt_has_waits(bundle_dir) is True
            )
    return False
