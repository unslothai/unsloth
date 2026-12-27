# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import re
from pathlib import Path

import pytest

from core.inference import diffusion_families as df
from core.inference import video_families as vf

_FRONTEND = Path(__file__).resolve().parents[2] / "frontend" / "src" / "features"
_ROW = re.compile(r'\{\s*match:\s*"([^"]+)",\s*steps:\s*([\d.]+),\s*guidance:\s*([\d.]+)\s*\}')


def _frontend_rows(relative: str) -> dict[str, tuple[int, float]]:
    text = (_FRONTEND / relative).read_text(encoding = "utf-8")
    return {m[1]: (int(m[2]), float(m[3])) for m in _ROW.finditer(text)}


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
        # Z-Image's diffusers guidance is the reference cfg minus 1.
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


@pytest.mark.parametrize(
    "ids, want",
    [
        # Lightricks' LTX_2_3_PARAMS: 30 steps; LTX_2_PARAMS (LTX-2.0): 40 steps.
        (
            (None, "ltx-2.3-22b-dev-UD-Q4_K_M.gguf", "unsloth/LTX-2.3-GGUF", "Lightricks/LTX-2"),
            (30, 4.0),
        ),
        (("ltx-2.3-22b-dev", "10Eros_v1.4_bf16.safetensors", "Lightricks/LTX-2"), (30, 4.0)),
        ((None, "10Eros_v1.5-Q4_K_M.gguf", "vantagewithai/LTX2.3-10Eros-1.5-GGUF"), (30, 4.0)),
        ((None, None, "diffusers/LTX-2.3-Diffusers"), (30, 4.0)),
        ((None, "distilled/ltx-2.3-22b-distilled-Q4_K_M.gguf", "unsloth/LTX-2.3-GGUF"), (8, 1.0)),
        ((None, "ltx-2-19b-dev-Q4_K_M.gguf", "unsloth/LTX-2-GGUF", "Lightricks/LTX-2"), (40, 4.0)),
        ((None, "ltx-2-19b-dev.safetensors", "someone/LTX-2.3-and-LTX-2"), (40, 4.0)),
        ((None, "LTX-2.3/ltx-2-19b-dev.safetensors", "someone/LTX-2.3"), (40, 4.0)),
        ((None, "LTX-2/ltx-2.3-22b-dev.safetensors", "someone/LTX-2"), (30, 4.0)),
        ((None, "model.gguf", "/models/ltx-2.3/mine", "Lightricks/LTX-2"), (40, 4.0)),
    ],
)
def test_the_full_ltx23_model_uses_its_own_recipe(ids, want):
    assert vf.default_video_generation_params(*ids, fallback = (40, 4.0), family = "ltx-2") == want


def test_the_video_page_seeds_the_same_ltx23_recipe():
    text = (_FRONTEND / "video/video-page.tsx").read_text(encoding = "utf-8")
    steps, guidance = vf.LTX23_DEV_DEFAULTS
    rule = 'if (row?.match === "ltx" && minor === 3) return '
    assert f"{rule}{{ steps: {steps}, guidance: {guidance:g} }};" in text


def test_images_page_table_matches_backend():
    rows = _frontend_rows("images/image-generation-defaults.ts")
    for key in (
        "moss-image",
        "moss_image",
        "mossimage",
        "kromoss",
        "sdxl-turbo",
        "sdxl",
        "z-image",
        "flux.3-klein-base",
    ):
        assert rows[key] == df.default_generation_params(key), key
    backend = {k: (s, g) for k, s, g in df._GENERATION_DEFAULTS}
    for key, value in rows.items():
        if key in backend:
            assert value == backend[key], key


def test_video_page_minimax_row_matches_backend():
    rows = _frontend_rows("video/video-page.tsx")
    fam = vf.detect_video_family("MiniMaxAI/MiniMax-H3")
    assert rows["minimax-h3"] == (fam.default_steps, fam.default_guidance)
