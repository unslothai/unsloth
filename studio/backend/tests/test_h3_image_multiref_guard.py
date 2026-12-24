# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3-Image extra references are priced by their DiT rows, not a flat 8192 MiB each; text-to-image and
1-picture edits are unchanged, and the kill switch restores the flat charge."""

from __future__ import annotations

import pytest

import core.inference.diffusion_memory as dm
import core.inference.diffusion_minimax_h3_image as h3
from core.inference import diffusion as diff
from core.inference.diffusion_families import _FAMILIES

FAM = next(f for f in _FAMILIES if f.name == "minimax-h3-image")
HINT = "minimax-h3-image"
# A 24 GB L4 after the default int8 stream load: 4.9 GB free, 2.9 GB usable.
L4_FREE, L4_TOTAL = 5018, 22_563
OVERHEAD = dm.DEFAULT_BASE_OVERHEAD_MIB
CANVASES = (768, 1024, 2048)
PICTURES = (1, 2, 4, 5, 9)
REF = (1024, 1024)

# (untiled need, tiled need + overhead = the refusal message's figure, verdict) per pictures x canvas, 1024x1024
# extra references. OLD: the flat 8192 MiB per extra reference, as the L4 refusals read (66.56 GB at 9 x 768).
OLD = {
    1: {768: (4608, 6656, "run"), 1024: (8192, 10240, "run"), 2048: (32768, 10240, "tile")},
    2: {
        768: (12800, 10816, "refuse"),
        1024: (16384, 11264, "refuse"),
        2048: (40960, 14336, "refuse"),
    },
    4: {
        768: (29184, 27200, "refuse"),
        1024: (32768, 27648, "refuse"),
        2048: (57344, 30720, "refuse"),
    },
    5: {
        768: (37376, 35392, "refuse"),
        1024: (40960, 35840, "refuse"),
        2048: (65536, 38912, "refuse"),
    },
    9: {
        768: (70144, 68160, "refuse"),
        1024: (73728, 68608, "refuse"),
        2048: (98304, 71680, "refuse"),
    },
}
NEW = {
    1: OLD[1],
    2: {768: (5120, 6656, "run"), 1024: (8704, 10240, "tile"), 2048: (33280, 10240, "tile")},
    4: {768: (6144, 6656, "run"), 1024: (9728, 10240, "tile"), 2048: (34304, 10240, "tile")},
    5: {768: (6656, 6656, "run"), 1024: (10240, 10240, "tile"), 2048: (34816, 10240, "tile")},
    9: {768: (8704, 6720, "tile"), 1024: (12288, 10240, "tile"), 2048: (36864, 10240, "tile")},
}


def _price(
    pictures,
    canvas,
    ref = REF,
):
    cond = diff._guard_condition_pixels(
        FAM, True, pictures - 1, None, extra_sizes = [ref] * (pictures - 1)
    )
    verdict = dm.image_activation_verdict(
        device_memory = dm.DeviceMemory("cuda", "cuda", "discrete_vram", L4_FREE, L4_TOTAL),
        width = canvas,
        height = canvas,
        family = HINT,
        condition_pixels = cond,
        vae_tile_side = dm.DEFAULT_VAE_TILE_SIDE,
        vae_sliced = True,
        env_override = False,
    )
    return cond, verdict


@pytest.fixture
def flat(monkeypatch):
    monkeypatch.setenv(h3.GUARD_REFERENCE_PRICE_ENV, "0")


@pytest.mark.parametrize("pictures", PICTURES)
@pytest.mark.parametrize("canvas", CANVASES)
def test_rows_priced_need(pictures, canvas):
    cond, v = _price(pictures, canvas)
    assert cond == (pictures - 1) * 1024 * 1024 // 16
    assert (v.needed_mib, v.tiled_needed_mib + OVERHEAD, v.action) == NEW[pictures][canvas]


@pytest.mark.parametrize("pictures", PICTURES)
@pytest.mark.parametrize("canvas", CANVASES)
def test_kill_switch_restores_flat_need(flat, pictures, canvas):
    cond, v = _price(pictures, canvas)
    assert cond == (pictures - 1) * 1024 * 1024
    assert (v.needed_mib, v.tiled_needed_mib + OVERHEAD, v.action) == OLD[pictures][canvas]


@pytest.mark.parametrize("canvas", CANVASES)
def test_text_to_image_and_one_picture_unchanged(canvas, monkeypatch):
    t2i = dm.image_activation_verdict(
        device_memory = dm.DeviceMemory("cuda", "cuda", "discrete_vram", L4_FREE, L4_TOTAL),
        width = canvas,
        height = canvas,
        family = HINT,
        condition_pixels = diff._guard_condition_pixels(FAM, False, 0, None, extra_sizes = []),
        vae_tile_side = dm.DEFAULT_VAE_TILE_SIDE,
        vae_sliced = True,
        env_override = False,
    )
    one = _price(1, canvas)[1]
    monkeypatch.setenv(h3.GUARD_REFERENCE_PRICE_ENV, "0")
    one_old = _price(1, canvas)[1]
    assert (t2i.action, t2i.needed_mib, t2i.tiled_needed_mib) == (
        one.action,
        one.needed_mib,
        one.tiled_needed_mib,
    )
    assert (one.action, one.needed_mib, one.tiled_needed_mib) == (
        one_old.action,
        one_old.needed_mib,
        one_old.tiled_needed_mib,
    )


def test_references_priced_by_their_short_edge_area():
    # under 1024 short edge: raised to it; over 2048: brought down to it; in between: snapped to 32
    assert h3.guard_condition_pixels([(512, 512)]) == 1024 * 1024 // 16
    assert h3.guard_condition_pixels([(4096, 4096)]) == 2048 * 2048 // 16
    assert h3.guard_condition_pixels([(1920, 1080)]) == 1920 * 1088 // 16
    assert h3.guard_condition_pixels([(1080, 6000)]) == 1088 * 6016 // 16
    assert h3.guard_condition_pixels([(600, 3000)]) == 1024 * 5120 // 16
    assert h3.guard_condition_pixels([]) == 0


def test_large_references_still_refused():
    # 16 pictures with 4 MP references at 2048: priced far past what the card holds
    _, v = _price(16, 2048, ref = (2048, 2048))
    assert v.action == dm.ACTIVATION_REFUSE
    assert v.tiled_needed_mib + OVERHEAD == 4096 + 15 * 4 * 512 + OVERHEAD


def test_other_families_ignore_extra_sizes():
    for fam in _FAMILIES:
        if fam.name == FAM.name:
            continue
        res = (tuple(fam.reference_resolutions) or (None,))[0]
        for extra in (0, 3):
            assert diff._guard_condition_pixels(
                fam, True, extra, res, extra_sizes = [(4096, 4096)] * extra
            ) == diff._guard_condition_pixels(fam, True, extra, res)


def test_generate_passes_reference_sizes():
    src = (__import__("pathlib").Path(dm.__file__).parent / "diffusion.py").read_text(
        encoding = "utf-8"
    )
    call = src.index("guard_condition_pixels = _guard_condition_pixels(")
    assert "ref_resolution, ref_sizes" in src[call : call + 200]
    assert "ref_sizes = [tuple(im.size) for im in ref_extra]" in src[call - 120 : call]
