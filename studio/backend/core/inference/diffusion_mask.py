# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Inpaint mask blur and only-masked crop (padding_mask_crop); unset, 0 or False is a no-op."""

from __future__ import annotations

import inspect
from typing import Any, Optional

# A1111's "Only masked padding, pixels" default.
DEFAULT_INPAINT_PADDING = 32

ONLY_MASKED_UNSUPPORTED_MSG = (
    "Inpaint area 'Only masked' is not supported by this model's inpaint pipeline."
)


def blur_mask(mask: Any, radius: Optional[int]) -> Any:
    """``mask`` blurred by ``radius`` px; the same object when the radius is unset or 0."""
    if not radius or int(radius) <= 0:
        return mask
    from PIL import ImageFilter

    return mask.filter(ImageFilter.GaussianBlur(int(radius)))


def mask_is_empty(mask: Any) -> bool:
    """No nonzero pixel: diffusers' get_crop_region would find a zero-area box."""
    return mask.convert("L").getbbox() is None


def overlay_with_mask(image: Any, source: Any, mask: Any) -> Any:
    """Pastes image over source through the blurred mask as A1111 does; inpaint pipelines binarize
    the mask, so a blur would only move the hard edge; non-PIL output is returned unchanged."""
    from PIL import Image

    if not isinstance(image, Image.Image):
        return image
    size = image.size
    if source.size != size:
        source = source.resize(size, Image.LANCZOS)
    if mask.size != size:
        mask = mask.resize(size, Image.BILINEAR)
    mode = image.mode
    out = Image.composite(image.convert("RGB"), source.convert("RGB"), mask.convert("L"))
    return out if mode == "RGB" else out.convert(mode)


def klein_crop_inputs(image: Any, mask: Any, *, blurred: bool) -> tuple[Any, Any]:
    """Keep the mask, crop and overlay on Klein's canvas before its 16 px latent-grid rounding."""
    import math
    import os

    w, h = image.size
    area = 1024 * 1024
    if w * h <= area or os.environ.get("UNSLOTH_KLEIN_CROP_ALIGN") == "0":
        return image, mask
    from PIL import Image

    # Flux2KleinInpaintPipeline otherwise downsizes only the image before get_crop_region.
    scale = math.sqrt(area / (w * h))
    size = (int(w * scale), int(h * scale))
    aligned = mask.resize(size, Image.BILINEAR if blurred else Image.NEAREST)
    if mask_is_empty(aligned):
        # A narrow stroke can fall between samples. Never send an empty crop to diffusers.
        aligned = mask.resize(size, Image.BOX)
        if mask_is_empty(aligned):
            raise ValueError("The inpaint mask is empty at the model's resolution.")
    return image.resize(size, Image.LANCZOS), aligned


_OVERLAY_FIX_MARK = "_unsloth_crop_overlay_scaled"


def fix_crop_overlay_scale(pipe: Any) -> bool:
    """Scale the only-masked render into the crop box; True when patched.

    ``Flux2ImageProcessor._resize_and_crop`` is a pure centre crop, so diffusers <= 0.43 pastes a
    magnified centre (fixed in diffusers #15186, whose own apply_overlay retires this).
    """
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
            # Exactly box sized after this, so the stock call's own centre crop is the identity.
            image = VaeImageProcessor._resize_and_crop(proc, image, x2 - x, y2 - y)
        return stock(mask, init_image, image, crop_coords)

    proc.apply_overlay = apply_overlay
    setattr(proc, _OVERLAY_FIX_MARK, True)
    return True


def resolve_padding(only_masked: Optional[bool], padding: Optional[int]) -> Optional[int]:
    """The ``padding_mask_crop`` value, or None when "Only masked" is off."""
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
    """Whether the diffusers inpaint pipeline named ``class_name`` takes ``padding_mask_crop``."""
    if not class_name:
        return False
    try:
        import diffusers
        cls = getattr(diffusers, class_name, None)
    except Exception:  # noqa: BLE001 - a status read must not fail on an import
        return False
    return cls is not None and pipeline_accepts_padding_mask_crop(cls)
