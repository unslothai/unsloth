# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""``HIPBLASLT_TENSILE_LIBPATH`` names hipBLASLt files that only fit the build they came with. The engines that are not
PyTorch bring their own hipBLASLt, so a folder set for PyTorch must not reach them."""

from __future__ import annotations

from typing import MutableMapping

HIPBLASLT_LIBPATH_ENV = "HIPBLASLT_TENSILE_LIBPATH"


def strip_torch_blas_env(env: MutableMapping[str, str]) -> None:
    env.pop(HIPBLASLT_LIBPATH_ENV, None)
