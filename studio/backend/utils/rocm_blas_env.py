# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import importlib.util
import os
import sys
import threading
from typing import Any, MutableMapping, Optional, Sequence

from loggers import get_logger

logger = get_logger(__name__)

HIPBLASLT_LIBPATH_ENV = "HIPBLASLT_TENSILE_LIBPATH"


def strip_torch_blas_env(env: MutableMapping[str, str]) -> None:
    env.pop(HIPBLASLT_LIBPATH_ENV, None)


_PROTECT_LOCK = threading.Lock()
_PROTECTED: list = []
_SETTING: dict = {}  # its env vars; unsloth_zoo can remove them


def _gemm_tables_module() -> Optional[Any]:
    spec = importlib.util.find_spec("unsloth_zoo")
    for folder in (spec.submodule_search_locations or ()) if spec is not None else ():
        path = os.path.join(folder, "rocm_gemm_tables.py")
        if os.path.isfile(path):
            own = importlib.util.spec_from_file_location("_studio_rocm_gemm_tables", path)
            module = importlib.util.module_from_spec(own)
            own.loader.exec_module(module)
            return module
    return None


def _card_was_used(torch: Any) -> bool:
    cuda = torch.cuda
    return bool(cuda.is_initialized()) and any(
        cuda.max_memory_allocated(i) for i in range(int(cuda.device_count()))
    )


def _hand_to_unsloth_zoo(tables: Any) -> None:
    """Its import would set the tables again and run a matmul to see if they came too late. That matmul ends the process
    when the card is full. The setting stays: weights can be on the card before the first matmul reads it."""
    tables.protect = lambda *_a, **_k: "tables"
    tables.check_late = lambda *_a, **_k: None
    sys.modules.setdefault("unsloth_zoo.rocm_gemm_tables", tables)


def protect_torch_matmuls(torch: Any) -> Optional[str]:
    """Call before this process's first Radeon matmul: ROCm reads the setting only once; never raises."""
    if _PROTECTED:
        return _PROTECTED[0]
    with _PROTECT_LOCK:
        if _PROTECTED:
            return _PROTECTED[0]
        how = None
        try:
            from core.inference.rocm_bf16 import _device_gfx_arch, is_rocm_torch
            if is_rocm_torch(torch):
                archs = {_device_gfx_arch(torch, i) for i in range(int(torch.cuda.device_count()))}
                if archs.intersection(_RX9000_ARCHS):
                    tables = _gemm_tables_module()
                    how = None if tables is None else tables.protect(torch, archs, say = logger.info)
                    if how in ("tables", "rocblas"):
                        names = (HIPBLASLT_LIBPATH_ENV, "ROCBLAS_USE_HIPBLASLT")
                        _SETTING.update({k: os.environ[k] for k in names if k in os.environ})
                    if (
                        how == "tables"
                        and "unsloth_zoo" not in sys.modules
                        and not _card_was_used(torch)
                    ):
                        _hand_to_unsloth_zoo(tables)
        except Exception as exc:  # noqa: BLE001 - the matmuls run as they did before
            logger.warning("ROCm matmul kernels left as they are: %r", exc)
        _PROTECTED.append(how)
        return how


def add_torch_matmul_env(env: MutableMapping[str, str]) -> None:
    for name, value in _SETTING.items():
        env.setdefault(name, value)


# hipBLASLt before rocm-libraries#16097 may botch RX 9000 16-bit math; waits only date a build.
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
