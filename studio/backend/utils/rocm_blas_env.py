# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""ROCm matrix library settings made for PyTorch that must not reach the ggml engines.

``HIPBLASLT_TENSILE_LIBPATH`` names one folder of hipBLASLt kernels and tables, and those files only fit the library
they were built with. llama-server, whisper-server and sd-server bring their own hipBLASLt, so a folder set for
PyTorch would give them the wrong files."""

from __future__ import annotations

from typing import MutableMapping

HIPBLASLT_LIBPATH_ENV = "HIPBLASLT_TENSILE_LIBPATH"


def strip_torch_blas_env(env: MutableMapping[str, str]) -> bool:
    """Drop the hipBLASLt folder meant for PyTorch from an engine's environment; True when there was one."""
    return env.pop(HIPBLASLT_LIBPATH_ENV, None) is not None
