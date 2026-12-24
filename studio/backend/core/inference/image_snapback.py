# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Restore the pixels an edit barely changed: the torch-free copy of ``vendor/diffusers_ideogram4_6/snapback.py``."""

from __future__ import annotations

import importlib.util
from typing import Any

CHANGE_THRESHOLD = 15.0
BLUR = 8.0
FEATHER = 60.0
# A different shape means the edit reframed the picture: nothing lines up to restore.
MAX_ASPECT_DRIFT = 0.01


def available() -> bool:
    return importlib.util.find_spec("cv2") is not None


def _same_shape(a: tuple[int, int], b: tuple[int, int]) -> bool:
    ratio_a, ratio_b = a[0] / float(a[1]), b[0] / float(b[1])
    return abs(ratio_a - ratio_b) <= MAX_ASPECT_DRIFT * ratio_b


def apply(output: Any, reference: Any) -> Any:
    import cv2
    import numpy as np
    from PIL import Image

    if output.mode != "RGB" or not _same_shape(output.size, reference.size):
        return output
    reference = reference.convert("RGB")
    if reference.size != output.size:
        reference = reference.resize(output.size, Image.LANCZOS)
    out = np.asarray(output, np.float32)
    ref = np.asarray(reference, np.float32)
    changed = (
        cv2.GaussianBlur(np.abs(out - ref).mean(-1), (0, 0), BLUR) >= CHANGE_THRESHOLD
    ).astype(np.uint8)
    if changed.all():
        return output
    if not changed.any():
        return reference
    distance = cv2.distanceTransform(1 - changed, cv2.DIST_L2, 5)
    ring = (distance > 0) & (distance <= FEATHER)
    if ring.sum() > 50:
        lab = cv2.cvtColor(out / 255.0, cv2.COLOR_RGB2LAB)
        ref_lab = cv2.cvtColor(ref / 255.0, cv2.COLOR_RGB2LAB)
        lab += (ref_lab[ring].mean(0) - lab[ring].mean(0)).astype(np.float32)
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).clip(0, 1) * 255.0
    weight = np.clip(1.0 - distance / FEATHER, 0.0, 1.0)
    weight = (weight * weight * (3 - 2 * weight))[..., None]
    return Image.fromarray(
        (ref * (1 - weight) + out * weight).round().clip(0, 255).astype(np.uint8)
    )
