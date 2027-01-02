# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import math
import os
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from typing import Any, Iterator, Optional, Sequence

LOCALIZED_EDIT_MODES = ("annotate", "paint", "mask")

# Decoded pixels across all condition images of one call.
MAX_CONDITION_SOURCE_PIXELS = 64_000_000

MIN_OUTPUT_SIDE = 256
# Largest family max_output_side; per-family bounds live in check_output_size.
MAX_REQUEST_SIDE = 6272
MAX_REQUEST_IMAGES = 10

# Upstream QwenImage21Pipeline's output_resolution default.
DEFAULT_REFERENCE_RESOLUTION = 1024


@dataclass(frozen = True)
class LocalizedEdit:
    mode: str
    image: str


def check_conditioned_fields(
    workflow: Optional[str],
    fam: Any,
    *,
    mask_image: Any = None,
    strength: Optional[float] = None,
    upscale: Optional[float] = None,
    controlnet: Any = None,
    localized_edit: Optional[LocalizedEdit] = None,
) -> None:
    if workflow is not None:
        for present, name in (
            (mask_image is not None, "mask_image"),
            (strength is not None, "strength"),
            (upscale is not None and upscale > 1.0, "upscale"),
            (controlnet is not None and controlnet[3] not in (None, 0, 0.0), "controlnet"),
        ):
            if present:
                raise ValueError(f"{name} is not supported by the {workflow} workflow.")
    if localized_edit is not None and not (
        workflow == "edit" and getattr(fam, "unified_edit", False)
    ):
        raise ValueError("localized_edit needs the edit workflow on a model that supports it.")


def check_output_size(fam: Any, width: int, height: int) -> None:
    """Refuse sizes the family cannot render or the pipeline would silently floor."""
    multiple = int(getattr(fam, "dimension_multiple", 16) or 16)
    max_side = int(getattr(fam, "max_output_side", 2048) or 2048)
    max_pixels = int(getattr(fam, "max_output_pixels", 2048 * 2048) or 2048 * 2048)
    name = getattr(fam, "name", "this")
    if min(width, height) < MIN_OUTPUT_SIDE:
        raise ValueError(
            f"Width and height must be at least {MIN_OUTPUT_SIDE}px (got {width}x{height})."
        )
    if width % multiple or height % multiple:
        raise ValueError(
            f"The {name} model needs width and height in multiples of {multiple} "
            f"(got {width}x{height})."
        )
    if max(width, height) > max_side:
        raise ValueError(
            f"The {name} model generates at most {max_side}px per side (got {width}x{height})."
        )
    if width * height > max_pixels:
        raise ValueError(
            f"The {name} model generates at most {max_pixels:,} pixels "
            f"(got {width}x{height} = {width * height:,})."
        )


def match_source_size(
    fam: Any,
    source_size: tuple[int, int],
    resolution: int,
    *,
    own_edit_size: bool = True,
) -> tuple[int, int]:
    """MiniMax-H3-Image uses the reference edit workflow's size, not the target area."""
    multiple = int(getattr(fam, "dimension_multiple", 16) or 16)
    max_side = int(getattr(fam, "max_output_side", 2048) or 2048)
    max_pixels = int(getattr(fam, "max_output_pixels", 2048 * 2048) or 2048 * 2048)
    sw, sh = source_size
    h3 = getattr(fam, "name", None) == "minimax-h3-image"
    if own_edit_size and h3 and sw > 0 and sh > 0:
        from .diffusion_minimax_h3_image import reference_edit_size

        w, h = reference_edit_size(int(sw), int(sh))
        if max(w, h) <= max_side and w * h <= max_pixels:
            return w, h
        resolution = int(math.sqrt(min(max_pixels, w * h)))
    ratio = max(1e-6, float(sw) / float(max(1, sh)))
    area = float(resolution) * float(resolution)
    for _ in range(64):
        w = max(multiple, int(round(math.sqrt(area * ratio) / multiple)) * multiple)
        h = max(multiple, int(round(math.sqrt(area / ratio) / multiple)) * multiple)
        if max(w, h) <= max_side and w * h <= max_pixels:
            break
        area *= 0.9
    short_min = -(-MIN_OUTPUT_SIDE // multiple) * multiple
    long_max = max_side // multiple * multiple
    if min(w, h) < short_min:
        long_side = int(round(short_min * max(ratio, 1.0 / ratio) / multiple)) * multiple
        long_side = min(max(long_side, short_min), long_max)
        while long_side > short_min and long_side * short_min > max_pixels:
            long_side -= multiple
        w, h = (long_side, short_min) if ratio >= 1.0 else (short_min, long_side)
    return w, h


# About the pixels of the 1024x1024 square that a reference run without a size used to render.
REFERENCE_OUTPUT_SIDE = 1024


def reference_output_size(
    fam: Any,
    source_size: tuple[int, int],
    device: Optional[str] = None,
) -> tuple[int, int]:
    """A reference run without a size: the photo's shape at about 1 MP, never the family's larger edit size."""
    side = edit_start_side(getattr(fam, "name", None), device)
    return match_source_size(fam, source_size, side, own_edit_size = False)


def off_by_rounding(
    source: tuple,
    width: int,
    height: int,
    multiple: int = 16,
) -> bool:
    """The size is the source's shape at some scale, off by the grid alone. Far from square, rounding also moves the
    area, so the scale by area can be more than a step off."""
    sw, sh = source
    scale = math.sqrt(width * height / float(sw * sh))
    if max(abs(sw * scale - width), abs(sh * scale - height)) <= multiple:
        return True
    half = multiple / 2
    least = max((width - half) / sw, (height - half) / sh)
    return least <= min((width + half) / sw, (height + half) / sh)


def fitted_photo_size(
    source: tuple[int, int],
    width: int,
    height: int,
    multiple: int = 16,
) -> tuple[int, int]:
    """The output's size for a photo of its shape, else the photo's own shape at the output's area."""
    sw, sh = source
    if not off_by_rounding(source, width, height, multiple):
        scale = math.sqrt(width * height / float(sw * sh))
        w, h = (max(multiple, round(side * scale / multiple) * multiple) for side in (sw, sh))
        return w, h
    return int(width), int(height)


def fit_photo_to_output(
    image: Any,
    width: int,
    height: int,
    multiple: int = 16,
) -> Any:
    from PIL import Image, ImageOps
    size = fitted_photo_size(image.size, width, height, multiple)
    return image if image.size == size else ImageOps.fit(image, size, Image.LANCZOS)


def omitted_txt2img_size(family_name: Optional[str]) -> Optional[tuple[int, int]]:
    if family_name == "minimax-h3-image":
        from .diffusion_minimax_h3_image import H3_IMAGE_DEFAULT_SIZE
        return H3_IMAGE_DEFAULT_SIZE, H3_IMAGE_DEFAULT_SIZE
    return None


# CPU renders are slow, so they start at 512, only for families whose 512 px pictures were checked.
CPU_START_SIZE_ENV = "UNSLOTH_DIFFUSION_CPU_START_SIZE"
_CPU_START_SIDE = 512
_CPU_START_FAMILIES = frozenset(
    {"flux.2-klein", "flux.3-klein", "minimax-h3-image", "qwen-image-2.1", "z-image"}
)


def cpu_start_size(family_name: Optional[str], device: Optional[str]) -> Optional[dict[str, int]]:
    if device != "cpu" or family_name not in _CPU_START_FAMILIES:
        return None
    if (os.environ.get(CPU_START_SIZE_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        return None
    return {"width": _CPU_START_SIDE, "height": _CPU_START_SIDE}


# Families whose 512 px edits were looked at and follow the instruction.
_CPU_SMALL_EDIT_FAMILIES = frozenset({"flux.3-klein", "qwen-image-2.1"})


def _small_edit_side(family_name: Optional[str], device: Optional[str]) -> Optional[int]:
    small = cpu_start_size(family_name, device)
    return small["width"] if small and family_name in _CPU_SMALL_EDIT_FAMILIES else None


def edit_start_side(family_name: Optional[str], device: Optional[str]) -> int:
    return _small_edit_side(family_name, device) or REFERENCE_OUTPUT_SIDE


def default_txt2img_size(status: dict) -> Optional[tuple[int, int]]:
    size = status.get("default_size")
    if size:
        return int(size["width"]), int(size["height"])
    return omitted_txt2img_size(status.get("family"))


def effective_reference_resolution(fam: Any, requested: Optional[int]) -> Optional[int]:
    """None when the family has no such control; an unlisted value is refused."""
    allowed = tuple(getattr(fam, "reference_resolutions", ()) or ())
    if not allowed:
        if requested is not None:
            raise ValueError(
                f"reference_resolution is not supported for the '{getattr(fam, 'name', '')}' "
                "model family."
            )
        return None
    if requested is None:
        return (
            DEFAULT_REFERENCE_RESOLUTION if DEFAULT_REFERENCE_RESOLUTION in allowed else allowed[0]
        )
    if requested not in allowed:
        raise ValueError(
            "reference_resolution must be one of "
            + ", ".join(str(v) for v in allowed)
            + f" for this model (got {requested})."
        )
    return int(requested)


def reference_request_pixels(ref_resolution: Optional[int], extra_images: int = 0) -> int:
    """Shared by edit placement at load and the render-time guard, so both price the same pixels."""
    if not ref_resolution:
        return 0
    return int((1 + max(0, int(extra_images))) * int(ref_resolution) * int(ref_resolution))


def default_reference_pixels(fam: Any) -> int:
    return reference_request_pixels(effective_reference_resolution(fam, None))


def _decode_bounded(data: str, mode: str, budget: list[int], what: str) -> Any:
    from core.inference.diffusion import decode_b64_image
    from .image_color import condition_srgb

    try:
        img = decode_b64_image(data, mode = mode, max_pixels = max(1, budget[0]))
    except ValueError as exc:
        if "source pixels" in str(exc):
            raise ValueError(
                f"The input images are too large together: {what} exceeds the "
                f"{MAX_CONDITION_SOURCE_PIXELS:,} pixel total for one request. Use smaller images."
            ) from exc
        raise ValueError(f"{what}: {exc}") from exc
    budget[0] -= img.width * img.height
    return condition_srgb(img, in_place = True)


def _to_source_geometry(img: Any, source: Any, what: str, resample: Any) -> Any:
    """Only pure scaling: another aspect ratio means the layer was drawn over another image."""
    if img.size == source.size:
        return img
    sw, sh = source.size
    iw, ih = img.size
    if abs(iw / float(ih) - sw / float(sh)) > 0.02 * (sw / float(sh)):
        raise ValueError(
            f"The {what} is {iw}x{ih} but the source image is {sw}x{sh}; it must be drawn over "
            "the same image."
        )
    return img.resize(source.size, resample)


def apply_localized_edit(source: Any, localized: LocalizedEdit, budget: list[int]) -> list[Any]:
    """Annotate/paint return [marked_source]; mask returns [source, mask]."""
    from PIL import Image

    if localized.mode == "annotate":
        overlay = _decode_bounded(localized.image, "RGBA", budget, "The annotation layer")
        overlay = _to_source_geometry(overlay, source, "annotation layer", Image.LANCZOS)
        base = source.convert("RGBA")
        marked = Image.alpha_composite(base, overlay)
        return [marked if source.mode == "RGBA" else marked.convert(source.mode)]
    if localized.mode == "paint":
        mask = _decode_bounded(localized.image, "L", budget, "The painted region")
        mask = _to_source_geometry(mask, source, "painted region", Image.LANCZOS)
        base = source.convert("RGBA")
        white = Image.new("RGBA", base.size, (255, 255, 255, 255))
        painted = Image.composite(white, base, mask)
        return [painted if source.mode == "RGBA" else painted.convert(source.mode)]
    if localized.mode == "mask":
        mask = _decode_bounded(localized.image, "L", budget, "The mask")
        # NEAREST keeps it binary; the threshold then fixes the polarity white = region.
        mask = _to_source_geometry(mask, source, "mask", Image.NEAREST)
        mask = mask.point(lambda v: 255 if v >= 128 else 0)
        if not mask.getbbox():
            raise ValueError("The mask is empty: paint the region to edit in white.")
        return [source, mask.convert("RGB")]
    raise ValueError("localized_edit mode must be one of " + ", ".join(LOCALIZED_EDIT_MODES) + ".")


def decode_condition_images(
    fam: Any,
    init_image: str,
    reference_images: Optional[Sequence[str]],
    localized: Optional[LocalizedEdit] = None,
) -> list[Any]:
    """Order: source, any mask, then references in request order."""
    limit = int(getattr(fam, "max_condition_images", 4) or 4)
    mode = getattr(fam, "condition_image_mode", "RGB") or "RGB"
    refs = [r for r in (reference_images or []) if r]
    extra_from_mask = 1 if localized is not None and localized.mode == "mask" else 0
    total = 1 + extra_from_mask + len(refs)
    if total > limit:
        raise ValueError(
            f"The {getattr(fam, 'name', 'loaded')} model takes at most {limit} input images in "
            f"total (got {total}" + (", counting the mask" if extra_from_mask else "") + ")."
        )
    budget = [MAX_CONDITION_SOURCE_PIXELS]
    source = _decode_bounded(init_image, mode, budget, "The source image")
    images = [source]
    if localized is not None:
        images = apply_localized_edit(source, localized, budget)
    for ref in refs:
        images.append(_decode_bounded(ref, mode, budget, f"Image {len(images) + 1}"))
    if getattr(fam, "name", None) == "minimax-h3-image":
        from .image_orientation import drop_orientation_sources, h3_upload_orientation_enabled

        # Orientation is already applied on upload; drop the tags PIL keeps so H3 doesn't re-apply it.
        if h3_upload_orientation_enabled():
            for image in images:
                drop_orientation_sources(image)
    return images


# Area in pixels at which each image of a multi-image edit is VAE-encoded (QwenImageEditPlus VAE_IMAGE_SIZE).
EDIT_EXTRA_IMAGE_AREA = 1024 * 1024


QWEN_EDIT_REFERENCE_MATCH_ENV = "UNSLOTH_DIFFUSION_QWEN_EDIT_REFERENCE_MATCH"
_QWEN_EDIT_GRID = 32


def qwen_edit_reads_at_output(fam: Any, source: Any, width: Any, height: Any) -> bool:
    """Only for an output below 1 MP and a photo of its shape; larger outputs keep the pipeline's 1 MP."""
    value = (os.environ.get(QWEN_EDIT_REFERENCE_MATCH_ENV) or "").strip().lower()
    if value in ("0", "off", "false", "no") or not source or not width or not height:
        return False
    if getattr(fam, "pipeline_class", None) != "QwenImageEditPlusPipeline":
        return False
    size = (int(width), int(height))
    if size[0] * size[1] >= 1024 * 1024:
        return False
    if fitted_photo_size(source, *size, _QWEN_EDIT_GRID) != size:
        return False
    # A default output can lie a little below 1 MP; the pipeline already reads the photo at that size.
    return size != match_source_size(fam, source, 1024)


def qwen_edit_photo(photo: Any, width: int, height: int) -> Any:
    """A photo of exactly the output's shape is left to the pipeline: the text encoder keeps its detail."""
    if photo.width * height == photo.height * width:
        return photo
    return fit_photo_to_output(photo, width, height, _QWEN_EDIT_GRID)


_QWEN_EDIT_CALL = threading.local()
_QWEN_EDIT_WRAP_LOCK = threading.Lock()


def _wrap_calculate_dimensions(module: Any) -> None:
    """Installed once and kept: removing it per call would let two overlapping edits undo each other's."""
    with _QWEN_EDIT_WRAP_LOCK:
        stock = module.calculate_dimensions
        if getattr(stock, "_unsloth_photo_size", False):
            return
        areas = (module.CONDITION_IMAGE_SIZE, module.VAE_IMAGE_SIZE)

        @wraps(stock)
        def calculate_dimensions(target_area, ratio):
            call = getattr(_QWEN_EDIT_CALL, "value", None)
            if call is not None:
                size, seen = call
                seen.append((target_area, ratio))
                # Upstream order: output, then text encoder and VAE per photo. Any other order stays stock.
                if len(seen) == 3 and seen[0][0] != areas[0]:
                    if seen[1:] == [(area, ratio) for area in areas]:
                        return size
            return stock(target_area, ratio)

        calculate_dimensions._unsloth_photo_size = True
        module.calculate_dimensions = calculate_dimensions


@contextmanager
def qwen_edit_first_photo_size(pipe: Any, size: Optional[tuple[int, int]]) -> Iterator[None]:
    """QwenImageEditPlus reads every photo at 1 MP; at another output size the scene comes back zoomed."""
    module = sys.modules.get(type(pipe).__module__)
    names = ("calculate_dimensions", "CONDITION_IMAGE_SIZE", "VAE_IMAGE_SIZE")
    if size is None or not all(hasattr(module, name) for name in names):
        yield
        return
    _wrap_calculate_dimensions(module)
    before = getattr(_QWEN_EDIT_CALL, "value", None)
    _QWEN_EDIT_CALL.value = (size, [])
    try:
        yield
    finally:
        _QWEN_EDIT_CALL.value = before


def edit_takes_extra_images(fam: Any) -> bool:
    return (
        bool(getattr(fam, "edit", False)) and int(getattr(fam, "max_condition_images", 4) or 4) > 1
    )


def conditioning_capabilities(
    fam: Any,
    workflows: Sequence[str],
    device: Optional[str] = None,
) -> dict[str, Any]:
    localized = bool(getattr(fam, "unified_edit", False)) and "edit" in workflows
    unified = localized or (
        bool(getattr(fam, "reference_edit", False) or getattr(fam, "edit_output_size", False))
        and "edit" in workflows
    )
    return {
        "max_condition_images": min(
            MAX_REQUEST_IMAGES, int(getattr(fam, "max_condition_images", 4) or 4)
        ),
        "alpha": (getattr(fam, "condition_image_mode", "RGB") or "RGB") == "RGBA",
        "dimension_multiple": int(getattr(fam, "dimension_multiple", 16) or 16),
        "max_output_side": int(getattr(fam, "max_output_side", 2048) or 2048),
        "max_output_pixels": int(getattr(fam, "max_output_pixels", 2048 * 2048) or 2048 * 2048),
        "reference_resolutions": list(getattr(fam, "reference_resolutions", ()) or ()),
        "edit_output_resolution": _small_edit_side(getattr(fam, "name", None), device)
        or getattr(fam, "edit_output_resolution", None),
        "unified_edit": unified,
        "multi_image_edit": edit_takes_extra_images(fam) and "edit" in workflows,
        "localized_edit_modes": list(LOCALIZED_EDIT_MODES) if localized else [],
        "restores_unchanged_areas": bool(getattr(fam, "restores_unchanged_areas", False))
        and "edit" in workflows,
    }
