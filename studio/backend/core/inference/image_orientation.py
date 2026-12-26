# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
from typing import Any


def exif_upright(image: Any) -> Any:
    from PIL import Image

    # getexif() also reads XMP; Chromium does not.
    exif = Image.Exif()
    try:
        if image.info.get("exif"):
            exif.load(image.info["exif"])
    except Exception:  # noqa: BLE001 - a malformed block leaves it unrotated, as the preview
        return image
    method = {
        2: Image.Transpose.FLIP_LEFT_RIGHT,
        3: Image.Transpose.ROTATE_180,
        4: Image.Transpose.FLIP_TOP_BOTTOM,
        5: Image.Transpose.TRANSPOSE,
        6: Image.Transpose.ROTATE_270,
        7: Image.Transpose.TRANSVERSE,
        8: Image.Transpose.ROTATE_90,
    }.get(None if image.format == "WEBP" else exif.get(0x0112))
    if method is None:
        return image
    upright = image.transpose(method)
    drop_orientation_sources(upright)
    return upright


def drop_orientation_sources(image: Any) -> None:
    for consumed in ("exif", "XML:com.adobe.xmp", "xmp", "Raw profile type exif"):
        image.info.pop(consumed, None)


def h3_upload_orientation_enabled() -> bool:
    return os.environ.get("UNSLOTH_H3_IMAGE_UPLOAD_ORIENTATION", "1") != "0"
