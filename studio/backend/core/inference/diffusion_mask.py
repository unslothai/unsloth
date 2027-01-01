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


def _strip_around(mask: Any, reach: int) -> Any:
    """The mask with a strip outside it that fades out: a model draws a little beyond its mask."""
    from PIL import ImageChops, ImageFilter

    spread = ImageFilter.BoxBlur(max(1, reach // 2))
    marked = mask.point(lambda v: 255 if v else 0)
    wide = marked.filter(spread).point(lambda v: 255 if v else 0)
    return ImageChops.lighter(mask, wide.filter(spread))


# Colours are compared in cells of 8 px: texture averages out, a shift stays.
_CELL = 8


def _resized(plane: Any, size: tuple[int, int], how: Any) -> Any:
    import numpy as np
    from PIL import Image
    return np.asarray(Image.fromarray(plane.astype(np.float32)).resize(size, how))


def _in_cells(image: Any) -> Any:
    import numpy as np
    from PIL import Image

    small = (-(-image.width // _CELL), -(-image.height // _CELL))
    return np.asarray(image.resize(small, Image.BOX)).astype(np.float32)


def _kept_cells(weight: Any) -> Any:
    return _in_cells(weight.point(lambda v: 0 if v else 255)) > 254


def _around(values: Any, reach: int) -> Any:
    import numpy as np
    for axis in (0, 1, 0, 1):
        ends = [(0, 0)] * values.ndim
        ends[axis] = (reach, reach)
        padded = np.pad(values, ends, mode = "edge")
        values = np.lib.stride_tricks.sliding_window_view(padded, 2 * reach + 1, axis).mean(-1)
    return values


def _moved(image: Any, change: Any) -> Any:
    import numpy as np
    from PIL import Image

    bands = list(image.split())
    for i, plane in enumerate(np.moveaxis(change, -1, 0)):
        band = np.asarray(bands[i]) + _resized(plane, image.size, Image.BILINEAR)
        bands[i] = Image.fromarray(np.rint(band).clip(0, 255).astype(np.uint8))
    return Image.merge(image.mode, bands)


def _match_colours(image: Any, source: Any, weight: Any) -> Any:
    """Takes the decoder's colour shift, read where ``weight`` is black, off the new area."""
    import numpy as np

    kept = _kept_cells(weight)
    if not kept.any():
        return image
    shift = _in_cells(source) - _in_cells(image)
    close = kept & (np.abs(shift).max(-1) <= 40)
    # The cells beside the new area count most.
    share = kept * (1 + 8 * _around((~kept).astype(np.float32), 8))
    offset = np.zeros(3, np.float32)
    for _ in range(4):
        counted = share * close
        if not counted.any():
            return image
        offset = (shift * counted[..., None]).sum((0, 1)) / counted.sum()
        rest = np.abs(shift - offset).max(-1)
        # Cells that still differ much show another picture, not the decoder.
        close = kept & (rest <= max(6.0, 2.5 * float(np.median(rest[kept]))))
    rest = shift - offset
    known = kept & (np.abs(rest).max(-1) <= 32)
    sums = _around(np.dstack([rest * known[..., None], known, kept]).astype(np.float32), 8)
    known, all_kept = sums[..., 3:4], np.maximum(sums[..., 4:], 1e-6)
    trust = np.clip(known / all_kept * 4 - 2, 0, 1) * np.clip(all_kept * 4, 0, 1)
    near = np.clip(sums[..., :3] / np.maximum(known, 1e-6), -6, 6) * trust
    return _moved(image, np.clip(offset + near, -20, 20))


def _follow_tone(source: Any, image: Any, weight: Any) -> Any:
    """The source with the tone of ``image`` at the join, fading out within 128 px. Its detail stays."""
    import numpy as np
    from PIL import ImageChops

    kept = _kept_cells(weight)
    box = weight.point(lambda v: 0 if v else 255).getbbox()
    # At most a quarter of a small picture.
    reach = min(8, min(box[2] - box[0], box[3] - box[1]) // (8 * _CELL)) if box else 0
    if reach < 1 or not kept.any():
        return source
    # The strip that fades still holds the picture, and there the new tone is already the full one.
    held = weight.point(lambda v: 255 if v < 250 else 0)
    share = _in_cells(held)[..., None] / 255
    tone = np.dstack(
        [
            _in_cells(ImageChops.multiply(band, held)) - _in_cells(ImageChops.multiply(was, held))
            for band, was in zip(image.split(), _opaque(source).split())
        ]
    ) / np.maximum(share, 1e-3)
    share = np.where(share > 0.3, share, 0)
    most = np.where(kept, 12, 64)[..., None]
    alike = share * (np.abs(tone).max(-1, keepdims = True) <= most + 20)
    sums = _around(np.dstack([tone * alike, alike, share]).astype(np.float32), 1)
    alike, all_held = np.maximum(sums[..., 3:4], 1e-6), np.maximum(sums[..., 4:], 1e-6)
    tone = np.clip(sums[..., :3] / alike, -most, most) * np.clip(alike / all_held * 4 - 2, 0, 1)
    slope = np.clip(2 - 2 * _around(kept.astype(np.float32), reach), 0, 1)
    slope[slope < 1e-4] = 0
    return _moved(source, tone * slope[..., None])


def keep_outside_mask(
    image: Any,
    source: Any,
    mask: Any,
    extending: bool = False,
) -> Any:
    """The redraw in the mask, the source elsewhere.

    Extend fades in its own strip, and beside it only the tone of the source follows the new area.
    Inpaint fades just outside the mask: beyond that no pixel changes."""
    from PIL import Image

    if not isinstance(image, Image.Image):
        return image
    if extending:
        weight = extend_fade(mask)
    else:
        # In pixels of the render: a model works in cells of 16, and its decoder smears them.
        weight = _strip_around(mask, round(24 * source.width / image.width))
    image = image.convert("RGB")
    if image.size != source.size:
        image = image.resize(source.size, Image.LANCZOS)
    image = _match_colours(image, _opaque(source), weight)
    if extending:
        source = _follow_tone(source, image, weight)
    return overlay_with_mask(image, source, weight, mask)


def redraw_in_box(image: Any, source: Any, mask: Any, box: tuple) -> Any:
    """An 'Only masked' render back in its place; its surroundings still show the decoder's colours."""
    from diffusers.image_processor import VaeImageProcessor

    left, top, right, bottom = box
    size = (right - left, bottom - top)
    beside, marked = source.crop(box), mask.crop(box)
    drawn = VaeImageProcessor()._resize_and_crop(image, *size).convert("RGB")
    weight = marked if 0 < sum(marked.histogram()[1:255]) else _strip_around(marked, 24)
    drawn = _match_colours(drawn, beside, _strip_around(marked, 24))
    out = source.copy()
    out.paste(overlay_with_mask(drawn, beside, weight), (left, top))
    return out


def mask_is_empty(mask: Any) -> bool:
    return mask.convert("L").getbbox() is None


_SOLID = [min(255, max(0, (alpha - 223) * 8)) for alpha in range(256)]


def overlay_with_mask(
    image: Any,
    source: Any,
    mask: Any,
    marked: Any = None,
) -> Any:
    """Puts the source back where ``mask`` is black; ``marked`` is the mask as drawn, before its soft edge."""
    from PIL import Image, ImageChops

    if not isinstance(image, Image.Image):
        return image
    size = source.size
    if image.size != size:
        image = image.resize(size, Image.LANCZOS)
    if mask.size != size:
        mask = mask.resize(size, Image.BILINEAR)
    mode, mask = image.mode, mask.convert("L")
    if source.mode == "RGBA":
        if marked is not None:
            # Beside a cut-out the model saw a backdrop: only what was marked there is drawn.
            marked = marked.convert("L").resize(size, Image.NEAREST)
            solid = source.getchannel("A").point(_SOLID)
            mask = Image.composite(mask, ImageChops.darker(mask, marked), solid)
        # What was transparent stays so; what the model drew is opaque. Premultiplied, so no edge gets a halo.
        drawn = image.convert("RGB").convert("RGBA").convert("RGBa")
        out = Image.composite(drawn, source.convert("RGBa"), mask).convert("RGBA")
        out.paste(source, mask = mask.point(lambda v: 0 if v else 255))
        return out
    out = Image.composite(image.convert("RGB"), _opaque(source), mask)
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


def overlay_blended(
    image: Any,
    source: Any,
    mask: Any,
    marked: Any = None,
) -> Any:
    """``overlay_with_mask`` for a picture ``padding_mask_crop`` has blended through ``mask`` already."""
    from PIL import Image

    if not isinstance(image, Image.Image):
        return image
    if source.mode != "RGBA":
        return overlay_with_mask(image, source, mask.point(lambda v: 255 if v else 0))
    import numpy as np

    # That blend was with the flattened source: take it out, or its backdrop stays in the soft edge.
    image = image.convert("RGB").resize(source.size, Image.LANCZOS)
    mask = mask.convert("L").resize(source.size, Image.BILINEAR)
    weight = np.asarray(mask, np.float32)[..., None] / 255
    drawn = np.asarray(image) - (1 - weight) * np.asarray(_opaque(source), np.float32)
    drawn = np.rint(drawn / np.maximum(weight, 1 / 255)).clip(0, 255).astype(np.uint8)
    return overlay_with_mask(Image.fromarray(drawn), source, mask, marked)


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
