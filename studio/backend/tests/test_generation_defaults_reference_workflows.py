# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Default steps / guidance match the reference workflows."""

from __future__ import annotations

import pytest

from core.inference import diffusion_families as df
from core.inference import video_families as vf


@pytest.mark.parametrize(
    "repo, want",
    [
        ("OpenMOSS-Team/MOSS-Image-SFT", (25, 2.5)),
        ("OpenMOSS-Team/MOSS-Image-Base", (25, 2.5)),
        ("unsloth/MOSS-Image-SFT-FP8", (25, 2.5)),
        ("lodestones/Kromoss", (25, 2.5)),
        ("molbal/Kromoss-GGUF", (25, 2.5)),
        ("kromoss-Q8_0.gguf", (25, 2.5)),
        ("stabilityai/sdxl-turbo", (1, 0.0)),
        ("unsloth/sdxl-turbo", (1, 0.0)),
        # Unchanged: already the reference values (Z-Image's diffusers g is the reference cfg minus 1).
        ("stabilityai/stable-diffusion-xl-base-1.0", (25, 7.0)),
        ("Tongyi-MAI/Z-Image", (25, 3.0)),
        ("black-forest-labs/FLUX.3-Image-Klein-Base", (50, 4.0)),
        ("flux.3-klein", (16, 1.0)),
    ],
)
def test_image_defaults(repo, want):
    assert df.default_generation_params(repo) == want


def test_minimax_h3_default_is_the_non_lora_reference_recipe():
    fam = vf.detect_video_family("MiniMaxAI/MiniMax-H3")
    assert fam is not None and fam.name == "minimax-h3"
    assert (fam.default_steps, fam.default_guidance) == (20, 1.0)
    assert vf.default_video_generation_params(
        "MiniMaxAI/MiniMax-H3", fallback = (fam.default_steps, fam.default_guidance), family = fam.name
    ) == (20, 1.0)
    assert vf.default_video_generation_params(
        "someone/MiniMax-H3-PDD", fallback = (20, 1.0), family = fam.name
    ) == (8, 1.0)


def test_ltx2_keeps_its_single_stage_recipe():
    fam = vf.detect_video_family("Lightricks/LTX-2")
    assert (fam.default_steps, fam.default_guidance) == (40, 4.0)
