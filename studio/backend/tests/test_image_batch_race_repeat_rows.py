# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import pytest
from PIL import Image

from core.inference import diffusion_batch_race as race


def _pixel(
    prompt,
    seed,
    alpha = 255,
):
    value = hash((prompt, seed)) % 200
    return Image.new("RGBA", (2, 2), (value, 10, 20, alpha))


def _check(
    *,
    repeat_bad_slot = None,
    alpha_bad_slot = None,
    size = 4,
):
    """``_neighbour_check`` over a stub whose solos and batches agree except where told."""
    prompts = [f"p{i}" for i in range(size)]
    seeds = [100 + i for i in range(size)]
    seen = {"batches": 0}

    def batch(rows, row_seeds, *, eager):
        seen["batches"] += 1
        images = []
        for slot, (p, s) in enumerate(zip(rows, row_seeds)):
            image = _pixel(p, s, alpha = 0 if p == f"p{alpha_bad_slot}" else 255)
            # the second render of the identical original batch is the A/A repeat
            if seen["batches"] == 2 and slot == repeat_bad_slot:
                image = Image.new("RGBA", (2, 2), ((hash((p, s)) % 200) + 1, 10, 20, 255))
            images.append(image)
        return None, images

    def solo(prompt, seed, *, eager):
        return None, _pixel(prompt, seed)

    digests = [[race._digest(_pixel(p, s))] * 3 for p, s in zip(prompts, seeds)]
    verdict = race._neighbour_check(solo, batch, prompts, seeds, eager = False, solo_digests = digests)
    return verdict, seen["batches"]


def _promoted(verdict):
    return dict(verdict, promoted = True)


def test_a_clean_batch_stays_exact_with_no_extra_render():
    verdict, batches = _check()
    assert verdict["rows_exact"] is True and verdict["b_exact"] is True
    assert verdict["rows_differ"] == []
    assert race.seeded_join_ok(_promoted(verdict)) is True
    assert batches == 5


@pytest.mark.parametrize("slot", [1, 2, 3])
def test_a_row_that_moves_in_the_aa_repeat_loses_the_exact_label(slot):
    verdict, batches = _check(repeat_bad_slot = slot)
    assert verdict["aa_exact"] is True, "row 0 of the repeat still matches"
    assert verdict["rows_exact"] is False and verdict["b_exact"] is False
    assert {"order": "repeat", "slot": slot, "request": slot} in verdict["rows_differ"]
    assert race.seeded_join_ok(_promoted(verdict)) is False
    assert batches == 5, "the repeat check must not render anything extra"


def test_an_alpha_only_difference_loses_the_exact_label():
    verdict, _ = _check(alpha_bad_slot = 2)
    assert verdict["rows_exact"] is False
    assert race.seeded_join_ok(_promoted(verdict)) is False


def test_rgb_digest_is_unchanged_for_opaque_rgb_images():
    rgb = Image.new("RGB", (2, 2), (1, 2, 3))
    assert race._digest(rgb) == race._digest(rgb.copy())
    assert race._digest(rgb) != race._digest(Image.new("RGB", (2, 2), (1, 2, 4)))
    a = Image.new("RGBA", (2, 2), (1, 2, 3, 255))
    b = Image.new("RGBA", (2, 2), (1, 2, 3, 0))
    assert race._digest(a) != race._digest(b)
