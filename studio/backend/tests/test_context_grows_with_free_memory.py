# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""More free video memory gives a shorter Auto context only where the user gets something for it."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(_TESTS_DIR.parent), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "Linux launch harness")

# GB: (name, compute capability, MiB in all, lowest free MiB of the walk)
CARDS = {
    8: ("NVIDIA GeForce RTX 4060", "8.9", 8188, 5056),
    10: ("NVIDIA GeForce RTX 3080", "8.6", 10240, 6336),
    12: ("NVIDIA GeForce RTX 4070", "8.9", 12282, 7584),
    16: ("NVIDIA GeForce RTX 4060 Ti", "8.9", 16380, 10784),
    24: ("NVIDIA GeForce RTX 4090", "8.9", 24564, 17184),
}
STEP = 128
# Known: UD-IQ3_XXS on 24 GB takes a larger micro-batch in this zone, for 65,536 tokens instead of 169,728.
KNOWN = {("qwen4_35b_a3b_iq3xxs", 24): range(17633, 17888)}


def _gains(before, after):
    """What the shorter context pays for."""
    slots = [int(H.flag(argv, "--parallel") or 1) for argv in (before, after)]
    kv = [H.flag(argv, "--cache-type-k") for argv in (before, after)]
    drafts = [str(H.flag(argv, "--spec-type")).startswith("draft-") for argv in (before, after)]
    return (
        H.flag(before, "--fit") != H.flag(after, "--fit")  # every weight on the card
        or slots[1] > slots[0]
        or (kv[0] and not kv[1])  # 16-bit chat memory
        or drafts[1] > drafts[0]
        or ("--no-mmproj-offload" in before and "--no-mmproj-offload" not in after)
    )


@pytest.mark.parametrize("model", H.MODELS)
def test_context_never_falls_for_nothing(tmp_path, model):
    walk, profiles = {}, {}
    for gb, (name, sm, total, low) in CARDS.items():
        for free in range(low, total - 200, STEP):
            profiles[f"{gb}_{free}"] = {
                "cuda_card": (name, sm),
                "total_mib": total,
                "free_mib": free,
            }
            walk.setdefault(gb, []).append((free, f"cuda-linux|{model}|v{gb}|g4|r32|{gb}_{free}"))
    cells = [cell for steps in walk.values() for _, cell in steps]
    plans = H.plan_variants(tmp_path, [(cells, {}, {"LAUNCH_PLAN_RELEASE": "1"})], profiles)[0]
    falls = []
    for gb, steps in walk.items():
        for (_, low), (free, high) in zip(steps, steps[1:]):
            before, after = plans[low][2], plans[high][2]
            ctx = [int(H.flag(argv, "-c")) for argv in (before, after)]
            # A few hundred tokens are rounding.
            if (
                ctx[1] < 0.98 * ctx[0]
                and not _gains(before, after)
                and free not in KNOWN.get((model, gb), ())
            ):
                falls.append(f"{gb} GB, {free} MiB free: {ctx[0]} -> {ctx[1]}")
    assert not falls
