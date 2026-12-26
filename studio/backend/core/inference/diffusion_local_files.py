# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Path-only diffusion checks, kept out of core.inference.diffusion so model listing stays light."""

from pathlib import Path
from typing import Optional

from utils.paths.path_utils import is_appledouble_metadata
from utils.scan_listing import folder_entries, scan_is_file

from .diffusion_flux3 import FLUX3_INDEX


def resolve_local_single_file(model_path: str) -> Optional[str]:
    try:
        root = Path(model_path).expanduser()
        if not root.is_dir() or any(
            scan_is_file(root / index) for index in ("model_index.json", FLUX3_INDEX)
        ):
            return None
        if scan_is_file(root / "adapter_config.json"):
            return None

        checkpoints = [
            p.name
            for p in folder_entries(root)
            if p.path.suffix.lower() == ".safetensors"
            and p.is_file()
            and p.path.stem.lower() != "adapter_model"
            and not is_appledouble_metadata(p.path)
        ]
    except OSError:
        return None
    return checkpoints[0] if len(checkpoints) == 1 else None
