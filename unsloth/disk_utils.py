# SPDX-License-Identifier: Apache-2.0
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
"""Survives an older unsloth_zoo: the disk guard becomes a no-op, not an ImportError."""

import os

__all__ = [
    "KAGGLE_TMP",
    "KAGGLE_WORKING",
    "is_kaggle_environment",
    "is_colab_environment",
    "free_bytes",
    "logical_numel",
    "model_16bit_bytes",
    "model_logical_numel",
    "estimate_gguf_export_bytes",
    "kaggle_tmp_redirect",
    "HAS_ZOO_DISK_UTILS",
    "gguf_folder_name",
]

_WINDOWS_DEVICES = ("CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$") + tuple(
    f"{port}{number}" for port in ("COM", "LPT") for number in "123456789¹²³"
)


def gguf_folder_name(name):
    import re

    base = re.sub(
        r'[\x00-\x1f<>:"|?*]', "-", str(name).replace("\\", "/").rstrip("/").split("/")[-1]
    )
    # Windows paths end at 260 characters, other systems' names (plus "_gguf") at 255 bytes.
    base = (
        base[:50]
        if os.name == "nt"
        else base.encode("utf-8", "ignore")[:200].decode("utf-8", "ignore")
    )
    base = base.strip().rstrip(". ")
    if not base:
        base = "model"
    if base.split(".")[0].rstrip().upper() in _WINDOWS_DEVICES:
        base = f"{base.split('.')[0].rstrip()}-model"
    return base


try:
    from unsloth_zoo.disk_utils import (
        KAGGLE_TMP,
        KAGGLE_WORKING,
        is_kaggle_environment,
        is_colab_environment,
        free_bytes,
        logical_numel,
        model_16bit_bytes,
        model_logical_numel,
        estimate_gguf_export_bytes,
        kaggle_tmp_redirect,
    )
    HAS_ZOO_DISK_UTILS = True

except ImportError:
    HAS_ZOO_DISK_UTILS = False

    KAGGLE_TMP = "/tmp"
    KAGGLE_WORKING = "/kaggle/working"
    _TRUE = ("1", "true", "yes", "on")

    def is_kaggle_environment():
        # Keep in step with unsloth_zoo.disk_utils: CLI users also set KAGGLE_USERNAME locally.
        override = os.environ.get("UNSLOTH_IS_KAGGLE", None)
        if override is not None:
            return str(override).strip().lower() in _TRUE
        if not os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "").strip():
            return False
        try:
            return os.path.isdir(KAGGLE_WORKING)
        except Exception:
            return False

    def is_colab_environment():
        for key in os.environ:
            if key.startswith("COLAB_"):
                return True
        return False

    def free_bytes(path):
        import shutil

        try:
            probe = os.path.abspath(os.path.expanduser(str(path)))
        except Exception:
            return None
        while probe and not os.path.exists(probe):
            parent = os.path.dirname(probe)
            if parent == probe:
                break
            probe = parent
        try:
            return shutil.disk_usage(probe).free
        except Exception:
            return None

    def logical_numel(param, name = ""):
        # Packed storage cannot be unpacked without unsloth_zoo, so report numel().
        try:
            return int(param.numel())
        except Exception:
            return 0

    def model_logical_numel(model):
        return 0

    def model_16bit_bytes(model):
        return 0

    def estimate_gguf_export_bytes(*args, **kwargs):
        # 0 means unmeasurable, which callers treat as do not block.
        return 0

    def kaggle_tmp_redirect(save_directory, *args, **kwargs):
        return save_directory, None
