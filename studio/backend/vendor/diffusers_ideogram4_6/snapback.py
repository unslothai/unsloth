# Copyright 2026 Ideogram AI and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations  # Unsloth patch: PEP 604 annotations must not evaluate on Python 3.9.

from typing import Any

import numpy as np
import PIL.Image
import torch

from diffusers.image_processor import VaeImageProcessor
from diffusers.utils import is_opencv_available


if is_opencv_available():
    import cv2


CHANGE_THRESHOLD = 15.0
BLUR = 8.0
FEATHER = 60.0


def diff_snapback(
    output: PIL.Image.Image,
    reference: PIL.Image.Image,
    mask: PIL.Image.Image | None = None,
    *,
    change_thr: float = CHANGE_THRESHOLD,
    blur: float = BLUR,
    feather: float = FEATHER,
    shade_match: bool = True,
    change_reference: PIL.Image.Image | None = None,
) -> PIL.Image.Image:
    """Restore the pixels of `output` that the edit did not change from `reference`."""
    if not is_opencv_available():
        raise ImportError("Snapback requires `opencv-python`. Install it, or pass `snapback=False`.")
    out = np.asarray(output.convert("RGB"), np.float32)
    ref_img = reference.convert("RGB")
    if ref_img.size != output.size:
        ref_img = ref_img.resize(output.size, PIL.Image.Resampling.LANCZOS)
    ref = np.asarray(ref_img, np.float32)

    cref_img = (change_reference or reference).convert("RGB")
    if cref_img.size != output.size:
        cref_img = cref_img.resize(output.size, PIL.Image.Resampling.LANCZOS)
    cref = np.asarray(cref_img, np.float32)

    d = np.abs(out - cref).mean(-1)
    if blur > 0:
        d = cv2.GaussianBlur(d, (0, 0), blur)
    core = d >= change_thr
    if mask is not None:
        m = mask.convert("L")
        if m.size != output.size:
            m = m.resize(output.size, PIL.Image.Resampling.NEAREST)
        core = core | (np.asarray(m) > 127)
    core = core.astype(np.uint8)

    if feather > 0:
        dist = cv2.distanceTransform(1 - core, cv2.DIST_L2, 5)
        a = np.clip(1.0 - dist / feather, 0.0, 1.0)
        a = a * a * (3 - 2 * a)
    else:
        a = core.astype(np.float32)

    if shade_match and core.any():
        ksz = 2 * max(int(round(feather)), 1) + 1
        ring = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))).astype(bool) & ~core.astype(
            bool
        )
        if ring.sum() > 50:
            lo_lab = _to_lab(out.astype(np.uint8))
            lr_lab = _to_lab(ref.astype(np.uint8))
            for c in range(3):
                lo_lab[..., c] += float(lr_lab[..., c][ring].mean() - lo_lab[..., c][ring].mean())
            out = np.asarray(_from_lab(lo_lab), np.float32)

    a = a[..., None]
    res = ref * (1 - a) + out * a
    return PIL.Image.fromarray(res.clip(0, 255).astype(np.uint8))


def _to_lab(rgb_uint8: np.ndarray) -> np.ndarray:
    return np.asarray(cv2.cvtColor(rgb_uint8.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB))


def _from_lab(lab: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return np.asarray((rgb.clip(0, 1) * 255).round().astype(np.uint8))


def postprocess_with_snapback(
    image_processor: VaeImageProcessor,
    decoded: torch.Tensor,
    reference_images: list[list[PIL.Image.Image]],
    num_images_per_prompt: int,
    output_type: str,
) -> Any:
    """
    Postprocess `decoded` to `output_type`, applying `diff_snapback` to each image that has the size of its prompt's
    first reference image.
    """
    images = image_processor.postprocess(decoded, output_type=output_type)
    height, width = decoded.shape[-2:]
    for i in range(decoded.shape[0]):
        references = reference_images[i // num_images_per_prompt]
        if not references or references[0].size != (width, height):
            continue
        output = image_processor.postprocess(decoded[i : i + 1], output_type="pil")[0]
        snapped = diff_snapback(output, references[0])
        if output_type == "pil":
            images[i] = snapped
        else:
            array = image_processor.pil_to_numpy(snapped)
            images[i] = array[0] if output_type == "np" else image_processor.numpy_to_pt(array)[0]
    return images
