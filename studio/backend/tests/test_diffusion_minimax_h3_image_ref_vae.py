# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3-Image edits: the reference-latent cache is read before the VAE is placed, so an edit whose every
reference is cached never moves the VAE. CPU, tiny random release."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
for p in (_BACKEND, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

pytestmark = pytest.mark.timeout(300)


@pytest.fixture(scope = "module")
def h3i():
    pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    try:
        from diffusers import DiffusionPipeline  # noqa: F401
    except Exception as exc:  # noqa: BLE001 - a broken diffusers / hub pair
        pytest.skip(reason = f"diffusers pipelines do not import with this hub pin: {exc}")
    from core.inference import diffusion_minimax_h3_image

    return diffusion_minimax_h3_image


@pytest.fixture(scope = "module")
def release(h3i, tmp_path_factory):
    import _minimax_h3_image_tiny as tiny

    root = tmp_path_factory.mktemp("h3img_ref_vae")
    ref = tiny.make_tiny_release(root)
    te = tiny.make_text_encoder(ref["tokenizer"])
    return root, ref, te


def _probe(h3i, release, monkeypatch):
    """A pipeline in sequential placement (every _enter moves the module), counting VAE moves and encodes."""
    root, _ref, te = release
    p = h3i.load_minimax_h3_image_pipeline(str(root), device = "cpu", text_encoder = te)
    if p.processor is None:
        pytest.skip(reason = "no Qwen3-VL processor in this transformers (4.x); edits need it")
    monkeypatch.setattr(p, "_placement", lambda: h3i.PLACE_SEQUENTIAL)
    counts = {"to": 0, "encode": 0}
    real_to, real_encode = p.vae.to, p.vae.encode

    def to(*a, **k):
        counts["to"] += 1
        return real_to(*a, **k)

    def encode(*a, **k):
        counts["encode"] += 1
        return real_encode(*a, **k)

    monkeypatch.setattr(p.vae, "to", to)
    monkeypatch.setattr(p.vae, "encode", encode)
    return p, counts


def _pictures():
    import numpy as np
    from PIL import Image

    rng = np.random.RandomState(11)
    return [
        Image.fromarray((rng.rand(128, 160, 3) * 255).astype("uint8")),
        Image.fromarray((rng.rand(160, 128, 3) * 255).astype("uint8")),
    ]


def _encode(p, pictures):
    vae_refs, _vision = p.prepare_references(pictures)
    return p._encode_references(vae_refs)


def test_an_all_cached_edit_never_moves_the_vae(h3i, release, monkeypatch):
    import torch

    p, counts = _probe(h3i, release, monkeypatch)
    pictures = _pictures()
    first = _encode(p, pictures)
    # Miss: the VAE is placed (and parked again) once, both pictures encoded.
    assert counts == {"to": 2, "encode": 2}
    assert p._unsloth_h3_ref_stats == {"hits": 0, "misses": 2}
    counts.update(to = 0, encode = 0)
    hit = _encode(p, [picture.copy() for picture in pictures])
    assert counts == {"to": 0, "encode": 0}
    assert p._unsloth_h3_ref_stats == {"hits": 2, "misses": 2}
    assert all(torch.equal(a, b) for a, b in zip(first, hit))
    # Cache off: the same latents from a fresh encode.
    monkeypatch.setenv(h3i.REF_CACHE_ENV, "0")
    fresh = _encode(p, pictures)
    assert counts == {"to": 2, "encode": 2}
    assert all(torch.equal(a, b) for a, b in zip(first, fresh))
    p.release()


def test_a_partly_cached_edit_places_the_vae_once_and_counts_each_lookup(h3i, release, monkeypatch):
    import torch
    from PIL import Image

    p, counts = _probe(h3i, release, monkeypatch)
    cached, other = _pictures()
    first = _encode(p, [cached])
    counts.update(to = 0, encode = 0)
    mixed = _encode(p, [cached, other])
    assert counts == {"to": 2, "encode": 1}
    assert p._unsloth_h3_ref_stats == {"hits": 1, "misses": 2}
    assert torch.equal(mixed[0], first[0])
    # A reference the canvas rule rejects is still refused on the cached path.
    with pytest.raises(ValueError, match = "multiples of"):
        p._encode_references([Image.new("RGB", (100, 100))])
    p.release()


def test_an_edit_render_with_cached_references_matches_bitwise(h3i, release, monkeypatch):
    """The full edit path: the second render of the same pictures places no VAE and equals a cache-off render."""
    import torch

    p, counts = _probe(h3i, release, monkeypatch)
    pictures = _pictures()[:1]

    def render(seed):
        return p(
            prompt = "<Picture 1> at night",
            image = pictures,
            height = 256,
            width = 256,
            generator = torch.Generator("cpu").manual_seed(seed),
            output_type = "latent",
        ).images[0]

    render(1)
    counts.update(to = 0, encode = 0)
    hit = render(2)
    assert counts == {"to": 0, "encode": 0}
    assert p._unsloth_h3_last_stats["reference_cached"] == 1
    monkeypatch.setenv(h3i.REF_CACHE_ENV, "0")
    assert torch.equal(render(2), hit)
    assert counts["encode"] == 1
    p.release()
