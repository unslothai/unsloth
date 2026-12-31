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


def _opaque(image: Any) -> Any:
    if image.mode != "RGBA":
        return image.convert("RGB")
    from .mcp_images import flattened_rgb
    return flattened_rgb(image)


def extend_fade(mask: Any) -> Any:
    """Fades a join inside the mask only: the strip Extend redraws is as wide, and still holds the picture."""
    from PIL import ImageChops, ImageFilter, ImageOps

    box = ImageOps.invert(mask).getbbox()
    reach = round(min(box[2] - box[0], box[3] - box[1]) * 0.02) // 2 if box else 0
    if reach < 1:
        return mask
    spread = ImageFilter.BoxBlur(reach)
    near = mask.point(lambda v: 0 if v else 255).filter(spread).point(lambda v: 255 if v else 0)
    return ImageChops.darker(mask, ImageOps.invert(near.filter(spread)))


def match_join(image: Any, source: Any, mask: Any) -> Any:
    """Decoding shifts colours by a few levels: takes that off the new area beside the join, or a smooth sky shows it."""
    import numpy as np
    from PIL import Image

    cell, reach, limit = 8, 4, 16
    box = mask.getbbox()
    if box is None:
        return image
    # The colours are read up to two windows away from the new area.
    edge = 2 * (reach + 1) * cell
    box = (max(0, box[0] - edge), max(0, box[1] - edge), box[2] + edge, box[3] + edge)
    box = (*box[:2], min(image.width, box[2]), min(image.height, box[3]))
    width, height = box[2] - box[0], box[3] - box[1]
    small = (-(-width // cell), -(-height // cell))
    new = np.asarray(mask.crop(box)) > 0
    known, render, shift = ~new, [], []
    for drawn, own in zip(image.crop(box).split(), source.crop(box).split()):
        render.append(np.asarray(drawn).astype(np.int16))
        shift.append(np.asarray(own) - render[-1])
        # A larger difference is another picture, not the decoder.
        known &= np.abs(shift[-1]) <= limit

    def resized(plane: Any, size: tuple[int, int], how: Any) -> Any:
        return np.asarray(Image.fromarray(plane.astype(np.float32)).resize(size, how))

    planes = [*(plane * known for plane in shift), known, ~new]
    sums = np.stack([resized(plane, small, Image.BOX) for plane in planes])
    for axis in (1, 2, 1, 2):
        ends = [(0, 0)] * 3
        ends[axis] = (reach, reach)
        windows = np.lib.stride_tricks.sliding_window_view(
            np.pad(sums, ends, mode = "edge"), 2 * reach + 1, axis
        )
        sums = windows.mean(-1)
    known, kept = sums[3], np.maximum(sums[4], 1e-6)
    # Beside a join that is mostly another picture nothing is matched.
    trust = np.clip(known / kept * 4 - 2, 0, 1) * np.clip(kept * 4, 0, 1)
    near = sums[:3] / np.maximum(known, 1e-6) * trust
    bands = []
    for drawn, plane in zip(render, near):
        drawn += np.rint(resized(plane, (width, height), Image.BILINEAR)).astype(np.int16) * new
        bands.append(Image.fromarray(drawn.clip(0, 255).astype(np.uint8)))
    out = image.copy()
    out.paste(Image.merge("RGB", bands), box[:2])
    return out


def keep_outside_mask(image: Any, source: Any, mask: Any) -> Any:
    """The redraw where the mask is white, the source itself everywhere else."""
    from PIL import Image

    if not isinstance(image, Image.Image):
        return image
    if image.size != source.size:
        image = image.resize(source.size, Image.LANCZOS)
    image = match_join(image.convert("RGB"), _opaque(source), mask)
    return overlay_with_mask(image, source, mask)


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
    mode, mask = image.mode, mask.convert("L")
    out = Image.composite(image.convert("RGB"), _opaque(source), mask)
    if source.mode == "RGBA":
        # What was transparent stays so; what the model drew is opaque.
        out.putalpha(Image.composite(Image.new("L", size, 255), source.getchannel("A"), mask))
        out.paste(source, mask = mask.point(lambda v: 0 if v else 255))
        return out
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
