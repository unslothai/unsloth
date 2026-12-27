# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The edit-only models compile and preview at the size they render, not at the upload's."""

import pytest
from PIL import Image

from core.inference.diffusion import _compile_shape_dims
from core.inference.diffusion_families import detect_family


@pytest.mark.parametrize("repo", ["Qwen/Qwen-Image-Edit", "black-forest-labs/FLUX.1-Kontext-dev"])
def test_an_edit_model_compiles_for_the_requested_size(repo):
    src = Image.new("RGB", (4032, 3024))
    assert _compile_shape_dims("edit", src, 1184, 896, detect_family(repo)) == (1184, 896)


def test_kontext_live_preview_tiles_the_rendered_latents():
    torch = pytest.importorskip("torch")
    from core.inference.diffusion_preview import factors_for, latent_grid

    spec = factors_for("flux.1-kontext")
    assert spec is not None
    kontext = detect_family("black-forest-labs/FLUX.1-Kontext-dev")
    latents = torch.zeros(1, (832 // spec.down) * (1248 // spec.down), spec.channels)
    w, h = _compile_shape_dims("edit", Image.new("RGB", (768, 512)), 1248, 832, kontext)
    assert latent_grid(latents, spec, h, w) is not None
