# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Pictures read for training are turned by their EXIF tag, as at inference."""

from __future__ import annotations

import functools
import importlib.util
import os
from typing import Any, Callable


def _with_pillow(image: Any) -> Any:
    from PIL import ImageOps
    try:
        return ImageOps.exif_transpose(image) or image
    except Exception:  # noqa: BLE001 - a damaged tag must not stop a run
        return image


@functools.lru_cache(maxsize = None)
def _helper() -> Callable[[Any], Any]:
    # By path: importing the unsloth_zoo package loads PyTorch.
    try:
        folder = importlib.util.find_spec("unsloth_zoo").submodule_search_locations[0]
        path = os.path.join(folder, "image_orientation.py")
        spec = importlib.util.spec_from_file_location("_unsloth_image_orientation", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.turn_upright
    except Exception:  # noqa: BLE001 - an older or missing unsloth_zoo
        return _with_pillow


def turn_upright(image: Any) -> Any:
    return _helper()(image)


def open_upright(source: Any) -> Any:
    from PIL import Image
    return turn_upright(Image.open(source))


def keep_transparency(image: Any) -> Any:
    """RGB, unless a part of the picture is see-through: the model's image processor picks the background."""
    clear = image.info.get("transparency") is not None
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
    except ImportError:  # an older unsloth_zoo
        return image.convert("RGB")
    return picture_to_rgb(image, image_processor)
