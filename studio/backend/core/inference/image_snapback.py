# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from typing import Any

CHANGE_THRESHOLD = 15.0
BLUR = 8.0
FEATHER = 60
MAX_ASPECT_DRIFT = 0.02
MARK_DIFFERENCE = 8.0
MARK_COPIED = 40.0
MARK_CROSSED = 0.25


def same_shape(a: tuple[int, int], b: tuple[int, int]) -> bool:
    ratio_a, ratio_b = a[0] / float(a[1]), b[0] / float(b[1])
    return abs(ratio_a - ratio_b) <= MAX_ASPECT_DRIFT * ratio_b


def _blurred(plane: Any, sigma: float) -> Any:
    import numpy as np

    radius = int(4 * sigma)
    taps = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    taps = (taps / taps.sum()).astype(np.float32)
    for _ in range(2):
        padded = np.pad(plane, ((radius, radius), (0, 0)), mode = "symmetric")
        rows = plane.shape[0]
        plane = sum(tap * padded[i : i + rows] for i, tap in enumerate(taps)).T
    return np.ascontiguousarray(plane)


def _distance(changed: Any, limit: int) -> Any:
    import numpy as np

    far = np.float32(limit + 1)
    along = np.where(changed, np.float32(0), far)
    for x in range(1, along.shape[1]):
        np.minimum(along[:, x], along[:, x - 1] + 1, out = along[:, x])
    for x in range(along.shape[1] - 2, -1, -1):
        np.minimum(along[:, x], along[:, x + 1] + 1, out = along[:, x])
    along *= along
    nearest = along.copy()
    for dy in range(1, min(limit, along.shape[0] - 1) + 1):
        np.minimum(nearest[dy:], along[:-dy] + dy * dy, out = nearest[dy:])
        np.minimum(nearest[:-dy], along[dy:] + dy * dy, out = nearest[:-dy])
    return np.minimum(np.sqrt(nearest), far)


_XYZ = (
    (0.412453, 0.357580, 0.180423),
    (0.212671, 0.715160, 0.072169),
    (0.019334, 0.119193, 0.950227),
)
_WHITE = (0.950456, 1.0, 1.088754)


def _to_lab(rgb: Any) -> Any:
    import numpy as np

    v = rgb / 255.0
    linear = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    xyz = linear @ np.asarray(_XYZ, np.float32).T / np.asarray(_WHITE, np.float32)
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack(
        (116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])), -1
    )


def _to_rgb(lab: Any) -> Any:
    import numpy as np

    fy = (lab[..., 0] + 16) / 116
    f = np.stack((fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200), -1)
    xyz = np.where(f > 0.206893, f**3, (f - 16 / 116) / 7.787) * np.asarray(_WHITE, np.float32)
    linear = (xyz @ np.linalg.inv(np.asarray(_XYZ, np.float64)).astype(np.float32).T).clip(0, 1)
    return (
        np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055) * 255.0
    )


def on_white(picture: Any) -> Any:
    """RGB with clear areas white, as the image viewer lays a picture out before notes are drawn."""
    from PIL import Image

    if picture.mode == "RGB":
        return picture
    rgba = picture.convert("RGBA")
    return Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")


def _painted_across(out: Any, own: Any, copied: Any, noted: Any) -> Any:
    """Where a new object in the note's color runs past the note: a red balloon over a red ring is no copy."""
    import numpy as np
    from PIL import Image, ImageFilter

    inside = np.pad(copied, 1)
    inside = inside[:-2, 1:-1] & inside[2:, 1:-1] & inside[1:-1, :-2] & inside[1:-1, 2:]
    stroke = 2.0 * copied.sum() / max(1, (copied & ~inside).sum())
    step = max(1, int(stroke // 2))
    height, width = copied.shape
    rows, cols = -(-height // step), -(-width // step)

    def cells(plane: Any) -> Any:
        fitted = np.pad(plane, ((0, rows * step - height), (0, cols * step - width)), mode = "edge")
        return fitted.reshape(rows, step, cols, step).mean((1, 3), dtype = np.float32)

    def near(plane: Any) -> Any:
        return _blurred(plane, 2.0)

    def colors(picture: Any, where: Any) -> Any:
        return [cells(picture[..., channel] * where) for channel in range(3)]

    def apart(beside: Any) -> Any:
        return sum(
            np.abs(plane / np.maximum(share, 1e-6) - note)
            for plane, note in zip(beside, note_color)
        ) / len(note_color)

    grown = Image.fromarray((noted * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(9))
    beside_note = np.asarray(grown) == 0
    share, held = cells(beside_note), cells(copied)
    weight = np.maximum(near(held), 1e-6)
    note_color = [near(plane) / weight for plane in colors(out, copied)]
    alike = (apart(colors(out, beside_note)) < MARK_COPIED) & (
        apart(colors(own, beside_note)) > MARK_COPIED
    )
    beside = near(alike * share) / np.maximum(near(share), 1e-6)
    # One verdict across the stroke: its outer edge sees only the old picture.
    across = near(beside * held) / weight > MARK_CROSSED
    return across.repeat(step, 0).repeat(step, 1)[:height, :width]


def without_marks(output: Any, marked: Any, clean: Any) -> Any:
    """`output` with the clean pixels wherever it copied a note drawn on `marked`."""
    import numpy as np
    from PIL import Image, ImageFilter

    if clean.size != marked.size or not same_shape(output.size, clean.size):
        return output
    if output.size != clean.size:
        marked, clean = (im.resize(output.size, Image.LANCZOS) for im in (marked, clean))
    out, noted, own = (np.asarray(on_white(im), np.float32) for im in (output, marked, clean))
    note = np.abs(noted - own)
    left = np.abs(out - noted).mean(-1)
    drawn = note.max(-1) > MARK_DIFFERENCE
    copied = drawn & (_blurred(left, 1.0) < MARK_COPIED) & (left < note.mean(-1))
    if copied.any():
        copied &= ~_painted_across(out, own, copied, drawn)
    if not copied.any():
        return output
    # Wider than the mark itself: its softened edge is not an exact copy.
    cover = Image.fromarray((copied * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(9))
    if output.has_transparency_data:
        result = output.convert("RGBA")
        result.paste(clean.convert("RGBA"), mask = cover)
    else:
        result = output.convert("RGB")
        result.paste(on_white(clean), mask = cover)
    return result


def apply(output: Any, reference: Any) -> Any:
    import numpy as np
    from PIL import Image

    picture = output
    if output.mode == "RGBA" and output.getextrema()[3] == (255, 255):
        picture = output.convert("RGB")
    if picture.mode != "RGB" or not same_shape(output.size, reference.size):
        return output
    reference = reference.convert("RGB")
    if reference.size != output.size:
        reference = reference.resize(output.size, Image.LANCZOS)
    out = np.asarray(picture, np.float32)
    ref = np.asarray(reference, np.float32)
    changed = _blurred(np.abs(out - ref).mean(-1), BLUR) >= CHANGE_THRESHOLD
    if changed.all() or not changed.any():
        return output
    distance = _distance(changed, FEATHER)
    ring = (distance > 0) & (distance <= FEATHER)
    if ring.sum() > 50:
        shift = (_to_lab(ref[ring]).mean(0) - _to_lab(out[ring]).mean(0)).astype(np.float32)
        near = distance <= FEATHER
        out = out.copy()
        out[near] = _to_rgb(_to_lab(out[near]) + shift)
    weight = np.clip(1.0 - distance / FEATHER, 0.0, 1.0)
    weight = (weight * weight * (3 - 2 * weight))[..., None]
    return Image.fromarray(
        (ref * (1 - weight) + out * weight).round().clip(0, 255).astype(np.uint8)
    )
