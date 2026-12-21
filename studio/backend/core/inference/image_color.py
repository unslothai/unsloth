# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import io
import os
from typing import Any


def condition_srgb(
    image: Any,
    *,
    in_place: bool = False,
    switch: str = "UNSLOTH_CONDITION_ICC",
) -> Any:
    """Match the preview before resizing RGB uploads. Only overwrite a private decode, never a pooled frame."""
    profile = image.info.get("icc_profile")
    if not profile or image.mode not in ("RGB", "RGBA") or os.environ.get(switch, "1") == "0":
        return image
    try:
        from PIL import ImageCms
    except ImportError:
        return image  # Pillow without LittleCMS
    try:
        converted = ImageCms.profileToProfile(
            image, io.BytesIO(profile), ImageCms.createProfile("sRGB"), inPlace = in_place
        )
    except (ImageCms.PyCMSError, OSError, TypeError, ValueError):
        return image  # malformed or incompatible profile
    return image if in_place else converted
