# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Must stay in utils.datasets: unsloth_zoo scales 16-bit scans only when a module here calls convert("RGB")."""

from typing import Any

from utils.image_files import has_transparency
from utils.upright import open_upright


def keep_transparency(image: Any) -> Any:
    """See-through pictures keep their transparency so the image processor can pick the background."""
    clear = has_transparency(image)
    if "A" in image.getbands():
        clear = image.getchannel("A").getextrema()[0] < 255
    return image if clear else image.convert("RGB")


def open_training_picture(source: Any) -> Any:
    image = open_upright(source)
    kept = keep_transparency(image)
    return image.copy() if kept is image else kept  # a copy: it holds no open file


def training_rgb(image: Any, image_processor: Any) -> Any:
    try:
        from unsloth_zoo.image_alpha import picture_to_rgb
    except ImportError:
        return image.convert("RGB")
    return picture_to_rgb(image, image_processor)
