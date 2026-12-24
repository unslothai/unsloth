# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""FLUX.3 edit references: ~1 MiP Lanczos, then center-cropped to the 16 px token grid (never reflect-padded)."""

from __future__ import annotations

import ast
import inspect
import math

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")

from core.inference import diffusion_flux3 as f3  # noqa: E402

GRID = 16
# landscape off-grid on both sides (1365 x 768), portrait, odd square-ish: every one leaves a remainder
SIZES = [(1600, 900), (900, 1600), (1031, 1029)]


def _photo(
    width,
    height,
    seed = 0,
):
    """Smooth gradients plus noise: Lanczos and any shift both change it, unlike a flat fill."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    base = np.stack(
        [x / width * 255, y / height * 255, (np.sin(x / 37) * np.cos(y / 23) + 1) * 127], -1
    )
    noisy = base + rng.normal(0, 12, base.shape)
    return Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8))


def _reference_stack(image):
    """The reference implementation's reference latent input: ReferenceMultiLatent ["resize", 1]
    (round(side * sqrt(2**20 / (w * h))), Lanczos), then its VAE encode's pixel crop to the 16 px grid
    (``x = d // 16 * 16``, offset ``(d % 16) // 2``), then ``2x - 1``. Returns (1, 3, H, W) float32."""
    w, h = image.size
    scale = math.sqrt(1024 * 1024 / (w * h))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    if size != (w, h):
        image = image.resize(size, Image.LANCZOS)
    px = torch.from_numpy(np.asarray(image.convert("RGB"))).float() / 255.0  # (H, W, 3)
    for d in (0, 1):
        n = px.shape[d]
        keep = n // GRID * GRID
        if keep != n:
            px = px.narrow(d, (n % GRID) // 2, keep)
    return (px * 2 - 1).permute(2, 0, 1)[None].contiguous()


def _studio_condition_images(images):
    """What Studio hands the FLUX.3 blocks' image step, run through that step's own preprocessing."""
    proc_mod = pytest.importorskip("diffusers.modular_pipelines.flux3.image_processor")
    processor = proc_mod.Flux3ImageProcessor(vae_scale_factor = 16)
    refs = [f3.prepare_reference(img) for img in images]
    resize_mode = "fill" if len(refs) == 1 else "crop"
    return [processor.preprocess(ref, resize_mode = resize_mode)[0] for ref in refs]


@pytest.mark.parametrize("size", SIZES)
def test_single_reference_matches_the_reference_stack(size):
    image = _photo(*size)
    (got,) = _studio_condition_images([image])
    want = _reference_stack(image)
    assert got.shape == want.shape, (got.shape, want.shape)
    assert got.shape[-1] % GRID == 0 and got.shape[-2] % GRID == 0
    assert torch.equal(got.float(), want)


def test_multi_reference_matches_the_reference_stack():
    images = [_photo(*size, seed = i) for i, size in enumerate(SIZES)]
    got = _studio_condition_images(images)
    for g, image in zip(got, images):
        want = _reference_stack(image)
        assert g.shape == want.shape
        assert torch.equal(g.float(), want)


def test_prepare_reference_crop_box():
    image = _photo(1600, 900)
    ref = f3.prepare_reference(image)
    # 1600 x 900 -> 1365 x 768 at 1 MiP -> 1360 x 768, 2 px off the left
    assert ref.size == (1360, 768)
    resized = f3.resize_reference(image)
    assert resized.size == (1365, 768)
    assert np.array_equal(np.asarray(ref), np.asarray(resized.crop((2, 0, 1362, 768))))
    on_grid = Image.new("RGB", (1024, 1024))
    assert f3.prepare_reference(on_grid) is on_grid
    # smaller than one token: kept as is, the blocks pad it
    tiny = Image.new("RGB", (8, 8))
    assert f3.crop_reference_to_grid(tiny).size == (8, 8)


def test_every_reference_call_site_crops_to_the_grid():
    src = inspect.getsource(f3._Flux3KleinPipelineMixin.__call__)
    calls = [
        ast.unparse(n.func)
        for n in ast.walk(ast.parse(inspect.cleandoc("\n" + src)))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    ]
    assert "resize_reference" not in calls
    assert calls.count("prepare_reference") == 2
