# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Optional

from loggers import get_logger
from utils.scan_listing import scan_exists, scan_is_file

logger = get_logger(__name__)

RELEASE_PARAMS = "params.json"
RELEASE_WEIGHTS = "consolidated.safetensors"


def _release_reader() -> Optional[Callable]:
    try:
        from utils.hardware import DeviceType, get_device

        if get_device() != DeviceType.MLX:
            return None
        from unsloth_zoo.mlx.loader import _mistral5_params_config

        return _mistral5_params_config
    except Exception as exc:
        logger.debug("No reader for Mistral releases: %s", exc)
        return None


def reads_mistral_releases() -> bool:
    return _release_reader() is not None


def mistral_release_config(root) -> dict:
    root = Path(root)
    try:
        if scan_exists(root / "config.json") or not scan_is_file(root / RELEASE_PARAMS):
            return {}
        read = _release_reader()
        config = read(root) if read else None
    except Exception as exc:
        logger.debug("Could not convert %s of %s: %s", RELEASE_PARAMS, root, exc)
        return {}
    # The conversion names no class, and chat checks go by its suffix.
    return {"architectures": ["Mistral5ForConditionalGeneration"], **config} if config else {}


def read_checkpoint_config(root) -> Optional[dict]:
    """Raises OSError or ValueError on an unreadable config."""
    path = Path(root) / "config.json"
    if not scan_is_file(path):
        return mistral_release_config(root) or None
    config = json.loads(path.read_text(encoding = "utf-8"))
    return config if isinstance(config, dict) else None


def holds_mistral_release(root) -> bool:
    """Requires numbered shards: mlx-vlm skips a lone consolidated.safetensors."""
    return bool(mistral_release_config(root)) and any(
        shard.is_file() for shard in Path(root).glob("consolidated-*-of-*.safetensors")
    )


def has_checkpoint_config(root) -> bool:
    return scan_is_file(Path(root) / "config.json") or holds_mistral_release(root)
