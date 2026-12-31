# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import inspect
from typing import Any, Optional

DEFAULT_INPAINT_PADDING = 32

ONLY_MASKED_UNSUPPORTED_MSG = (
    "Inpaint area 'Only masked' is not supported by this model's inpaint pipeline."
)


def blur_mask(mask: Any, radius: Optional[int]) -> Any:
    if not radius or int(radius) <= 0:
        return mask
    from PIL import ImageFilter
    return mask.filter(ImageFilter.GaussianBlur(int(radius)))


def extend_fade(mask: Any) -> Any:
    """Fades a join inside the mask only: the strip Extend redraws is as wide, and still holds the picture."""
    import numpy as np
    from PIL import Image, ImageOps

    box = ImageOps.invert(mask).getbbox()
    reach = round(min(box[2] - box[0], box[3] - box[1]) * 0.02) // 2 if box else 0
    if reach < 1:
        return mask

    def window(values: Any, axis: int) -> Any:
        ends = [(0, 0), (0, 0)]
        ends[axis] = (reach, reach)
        total = np.cumsum(np.pad(values, ends, mode = "edge"), axis = axis, dtype = np.float64)
        ends[axis] = (1, 0)
        total = np.pad(total, ends)
        size = values.shape[axis]
        return np.take(total, range(2 * reach + 1, 2 * reach + 1 + size), axis) - np.take(
            total, range(size), axis
        )

    weight = np.asarray(mask)
    near = window(window(weight == 0, 0) > 0, 1) > 0
    kept = window(window(near, 0), 1) / (2 * reach + 1) ** 2
    fade = np.rint((1.0 - kept) * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(np.minimum(weight, fade))


def mask_is_empty(mask: Any) -> bool:
    return mask.convert("L").getbbox() is None


def overlay_with_mask(image: Any, source: Any, mask: Any) -> Any:
    """A redraw decodes the whole picture, so the source is put back where the mask is black."""
    from PIL import Image

    if not isinstance(image, Image.Image):
        return image
    size = source.size
    if image.size != size:
        image = image.resize(size, Image.LANCZOS)
    if mask.size != size:
        mask = mask.resize(size, Image.BILINEAR)
    mode = image.mode
    out = Image.composite(image.convert("RGB"), source.convert("RGB"), mask.convert("L"))
    return out if mode == "RGB" else out.convert(mode)


def _with_lost_strokes(mask: Any, small: Any) -> Any:
    """Adds back the thin strokes NEAREST stepped over; binarized at half, as the pipeline does."""
    from PIL import Image, ImageChops, ImageFilter

    if small.mode != "L":
        return small
    hard = [255 if v >= 128 else 0 for v in range(256)]
    covered = mask.point(hard).resize(small.size, Image.BOX).point(lambda v: 255 if v else 0)
    near = small.point(hard).filter(ImageFilter.MaxFilter(3))
    return ImageChops.lighter(small, ImageChops.subtract(covered, near))


def klein_crop_inputs(image: Any, mask: Any, *, blurred: bool) -> tuple[Any, Any]:
    import math
    import os

    w, h = image.size
    area = 1024 * 1024
    if w * h <= area or os.environ.get("UNSLOTH_KLEIN_CROP_ALIGN") == "0":
        return image, mask
    from PIL import Image

    # Flux2KleinInpaintPipeline shrinks only the image above 1 MP, not the mask.
    scale = math.sqrt(area / (w * h))
    size = (int(w * scale), int(h * scale))
    aligned = mask.resize(size, Image.BILINEAR if blurred else Image.NEAREST)
    if not blurred:
        aligned = _with_lost_strokes(mask, aligned)
    if mask_is_empty(aligned):
        aligned = mask.resize(size, Image.BOX)
        if mask_is_empty(aligned):
            raise ValueError("The inpaint mask is empty at the model's resolution.")
    return image.resize(size, Image.LANCZOS), aligned


_OVERLAY_FIX_MARK = "_unsloth_crop_overlay_scaled"


def fix_crop_overlay_scale(pipe: Any) -> bool:
    """diffusers <= 0.43 pastes a magnified centre for Flux2 (fixed in diffusers #15186)."""
    proc = getattr(pipe, "image_processor", None)
    if proc is None or getattr(proc, _OVERLAY_FIX_MARK, False):
        return False
    try:
        from diffusers.image_processor import VaeImageProcessor
    except Exception:  # noqa: BLE001 - no diffusers, nothing to fix
        return False
    cls = type(proc)
    if (
        not isinstance(proc, VaeImageProcessor)
        or getattr(cls, "_resize_and_crop", None) is VaeImageProcessor._resize_and_crop
        or getattr(cls, "apply_overlay", None) is not VaeImageProcessor.apply_overlay
    ):
        return False
    stock = proc.apply_overlay

    def apply_overlay(
        mask,
        init_image,
        image,
        crop_coords = None,
    ):
        if crop_coords is not None:
            x, y, x2, y2 = crop_coords
            # The stock call's centre crop is then the identity.
            image = VaeImageProcessor._resize_and_crop(proc, image, x2 - x, y2 - y)
        return stock(mask, init_image, image, crop_coords)

    proc.apply_overlay = apply_overlay
    setattr(proc, _OVERLAY_FIX_MARK, True)
    return True


def resolve_padding(only_masked: Optional[bool], padding: Optional[int]) -> Optional[int]:
    if not only_masked:
        return None
    return DEFAULT_INPAINT_PADDING if padding is None else int(padding)


def pipeline_accepts_padding_mask_crop(pipeline_cls: Any) -> bool:
    call = getattr(pipeline_cls, "__call__", None)
    if call is None:
        return False
    try:
        return "padding_mask_crop" in inspect.signature(call).parameters
    except (TypeError, ValueError):
        return False


def inpaint_class_accepts_padding_mask_crop(class_name: Optional[str]) -> bool:
    if not class_name:
        return False
    try:
        import diffusers
        cls = getattr(diffusers, class_name, None)
    except Exception:  # noqa: BLE001 - a status read must not fail on an import
        return False
    return cls is not None and pipeline_accepts_padding_mask_crop(cls)
