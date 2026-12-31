# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import sys

__all__ = ["apply_debug_distributed_env", "keep_debug_nccl_env"]

# Read at process group creation, so set these before init_process_group.
_DEBUG_DISTRIBUTED_ENV = (
    ("TORCH_NCCL_DESYNC_DEBUG", "1"),
    ("TORCH_NCCL_DUMP_ON_TIMEOUT", "1"),
    ("NCCL_DEBUG", "INFO"),
)
# Both are needed: ProcessGroupNCCL gates dump on timeout on TORCH_NCCL_TRACE_BUFFER_SIZE alone.
_FR_BUFFER_NAMES = ("TORCH_FR_BUFFER_SIZE", "TORCH_NCCL_TRACE_BUFFER_SIZE")
_FR_BUFFER_SIZE = "2000"
# torch 2.15 defaults to ProcessGroupNCCL2, which ignores TORCH_NCCL_DESYNC_DEBUG.
_LEGACY_NCCL_SELECTOR = ("TORCH_DIST_USE_NCCL2", "0")


def _torch_version():
    """This runs before torch is imported."""
    try:
        from importlib.metadata import version
        major, minor = version("torch").split(".")[:2]
        return int(major), int(minor)
    except Exception:
        return None


def _enabled(environ):
    return environ.get("UNSLOTH_DEBUG_DISTRIBUTED", "0").lower() in ("1", "true", "yes", "on")


def apply_debug_distributed_env(environ = None):
    """A value under either flight recorder name is copied to the other."""
    environ = os.environ if environ is None else environ
    if not _enabled(environ):
        return []
    dist = sys.modules.get("torch.distributed")
    try:
        initialized = dist is not None and dist.is_available() and dist.is_initialized()
    except Exception:
        initialized = False
    if initialized:
        print(
            "Unsloth: UNSLOTH_DEBUG_DISTRIBUTED=1 is set but the process group already exists, "
            "so it was not applied. Import unsloth before init_process_group, or export "
            "the variables in the launcher.",
            file = sys.stderr,
        )
        return []
    changed = []
    for name, value in _DEBUG_DISTRIBUTED_ENV:
        if name not in environ:
            environ[name] = value
            changed.append(name)
    given = [environ[name] for name in _FR_BUFFER_NAMES if name in environ]
    for name in _FR_BUFFER_NAMES:
        if name not in environ:
            environ[name] = given[0] if given else _FR_BUFFER_SIZE
            changed.append(name)
    torch_version = _torch_version()
    name, value = _LEGACY_NCCL_SELECTOR
    if torch_version == (2, 15) and name not in environ:
        environ[name] = value
        changed.append(name)
    elif torch_version is not None and torch_version >= (2, 16):
        print(
            "Unsloth: UNSLOTH_DEBUG_DISTRIBUTED=1: torch >= 2.16 runs NCCL as nccl2, which has no "
            "TORCH_NCCL_DESYNC_DEBUG report. A collective timeout still dumps the flight recorder "
            "(TORCH_FR_DUMP_TEMP_FILE) on the rank that timed out.",
            file = sys.stderr,
        )
    return changed


def keep_debug_nccl_env(environ = None):
    """unsloth_zoo's import may set NCCL_DEBUG=WARN; call the returned function after it to restore."""
    environ = os.environ if environ is None else environ
    saved = environ.get("NCCL_DEBUG") if _enabled(environ) else None

    def restore():
        if saved is not None and environ.get("NCCL_DEBUG") != saved:
            environ["NCCL_DEBUG"] = saved

    return restore
