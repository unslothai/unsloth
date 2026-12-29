# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A local pick's other files. On Device picks the subfolder that holds the GGUF, not the release's own folder."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from .video_moe_pair import moe_partner_filename


def _pick(picked: str, filename: Optional[str]) -> tuple[Path, str]:
    path = Path(picked).expanduser()
    return (path.parent, path.name) if path.is_file() else (path, str(filename or ""))


def _folder_above(folder: Path) -> Optional[Path]:
    """Only inside a folder the user added to Studio: what lies above that is not ours to read."""
    from utils.models.model_config import _registered_custom_model_root

    # The real path: a link or '..' can lead out of the added folder.
    above = Path(os.path.realpath(folder.parent))
    return above if _registered_custom_model_root(str(above)) else None


def _holds(folder: Path, name: str) -> bool:
    from .diffusion_families import resolve_local_gguf_child
    try:
        resolve_local_gguf_child(folder, name)
    except (OSError, RuntimeError, ValueError):
        return False
    return True


def companion_folder(picked: str, name: str) -> Optional[Path]:
    """The folder that holds ``name``: the picked one first, then the one above it."""
    if not Path(picked).expanduser().exists():
        return None
    folder, _ = _pick(picked, None)
    if _holds(folder, name):
        return folder
    above = _folder_above(folder)
    return above if above is not None and _holds(above, name) else None


def _partner_above(folder: Path, name: str) -> Optional[str]:
    """HighNoise/x-HighNoise.gguf pairs with LowNoise/x-LowNoise.gguf; None if both share a folder."""
    own = Path(os.path.abspath(folder)).name
    return moe_partner_filename(f"{own}/{name}") if moe_partner_filename(own) else None


def local_partner(picked: str, filename: Optional[str]) -> Optional[Path]:
    """The other expert of a local high_noise / low_noise pick."""
    folder, name = _pick(picked, filename)
    partner = moe_partner_filename(name)
    path = Path(picked).expanduser()
    if partner is None or not path.exists():
        return None
    if path.is_file():
        if (folder / partner).is_file():
            return folder / partner
    elif _holds(folder, partner):
        return folder / partner
    moved = _partner_above(folder, name)
    above = _folder_above(folder) if moved else None
    return above / moved if above is not None and _holds(above, moved) else None


def missing_partner_message(picked: str, filename: Optional[str]) -> str:
    folder, name = _pick(picked, filename)
    start = f"'{name}' is one expert of a dual-expert pair, but its partner"
    moved = _partner_above(folder, name)
    if moved is None:
        return f"{start} '{moe_partner_filename(name)}' is not in the same folder."
    above = _folder_above(folder)
    if above is not None:
        return f"{start} '{moved}' is not in {above}. Download it into that folder."
    return (
        f"{start} '{moe_partner_filename(name)}' is not in the same folder. If it is in the folder "
        f"'{moved.split('/')[0]}' next to this one, add the folder that holds both to Unsloth."
    )
