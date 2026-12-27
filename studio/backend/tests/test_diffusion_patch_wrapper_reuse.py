# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Dynamo guards on patched function objects: a new one per load recompiles, then hits recompile_limit."""

from __future__ import annotations

import gc
import weakref

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")


def _zimage():
    from core.inference import diffusion_zimage_fused as zf
    from diffusers.models.transformers import transformer_z_image as mod

    def install():
        assert zf._patch_class() and zf._patch_ff()

    return (
        install,
        zf.uninstall,
        [(mod.ZSingleStreamAttnProcessor, "__call__"), (mod.FeedForward, "forward")],
    )


def _flux():
    from core.inference import diffusion_flux_convrot_fused as fused

    fused._install_patches()
    fused._install_f1_patches()
    spots = [key for key in fused._STOCK if not isinstance(key[0], str)]
    fused.uninstall()
    assert len(spots) >= 5

    def install():
        fused._install_patches()
        fused._install_f1_patches()

    return install, fused.uninstall, spots


def _krea2():
    from core.inference import diffusion_krea2_prefix_kv as kv
    from diffusers.models.transformers import transformer_krea2 as mod

    def install():
        assert kv._patch_swiglu()

    return install, kv.uninstall_swiglu_shared, [(mod.Krea2SwiGLU, "forward")]


def _qwenimage21():
    from core.inference import diffusion_qwenimage21_fused as qf
    from diffusers.models.transformers import transformer_qwenimage21 as mod

    def install():
        assert qf._patch_prepare()

    return install, qf.uninstall, [(mod, qf._PREPARE)]


def _qwenimage21_eager(monkeypatch):
    from core.inference import diffusion_qwenimage21_eager as qe
    from diffusers.models.transformers import transformer_qwenimage21 as mod

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def install():
        assert qe.install()

    return install, qe.uninstall, [(mod, "_qwenimage21_prepare_qkv")]


def _wan(monkeypatch):
    from core.inference import video_wan_fused as wf
    from diffusers.models.transformers.transformer_wan import WanTransformerBlock

    monkeypatch.setattr(wf, "wanted", lambda *args: True)

    def install():
        assert wf.install(torch.float16, "cuda")

    return install, wf.uninstall, [(WanTransformerBlock, "forward")]


@pytest.mark.parametrize(
    "family", ["zimage", "flux", "krea2", "qwenimage21", "qwenimage21_eager", "wan"]
)
def test_a_reload_puts_the_same_functions_back(family, monkeypatch):
    patched = {"qwenimage21_eager": _qwenimage21_eager, "wan": _wan}
    plain = {"zimage": _zimage, "flux": _flux, "krea2": _krea2, "qwenimage21": _qwenimage21}
    install, uninstall, spots = (
        patched[family](monkeypatch) if family in patched else plain[family]()
    )
    uninstall()
    stock = [getattr(owner, attr) for owner, attr in spots]
    try:
        install()
        first = [getattr(owner, attr) for owner, attr in spots]
        assert not any(a is b for a, b in zip(first, stock))
        uninstall()
        assert all(getattr(owner, attr) is s for (owner, attr), s in zip(spots, stock))
        install()
        again = [getattr(owner, attr) for owner, attr in spots]
        assert [a is b for a, b in zip(first, again)] == [True] * len(spots)
    finally:
        uninstall()


def test_zimage_reloads_reuse_the_code_but_not_the_model():
    from core.inference import diffusion_zimage_fused as zf
    from diffusers.models.transformers.transformer_z_image import ZImageTransformerBlock

    entries = pytest.importorskip("torch._dynamo.eval_frame")._debug_get_cache_entry_list
    code = ZImageTransformerBlock.forward.__code__
    zf.uninstall()
    torch._dynamo.reset()
    counts = []
    try:
        for _load in range(3):
            assert zf._patch_class() and zf._patch_ff()
            block = ZImageTransformerBlock(0, 64, 2, 2, 1e-5, True, modulation = False).eval()
            block.compile(backend = "eager", dynamic = True)
            args = (
                torch.randn(1, 8, 64),
                torch.ones(1, 8, dtype = torch.bool),
                torch.polar(torch.ones(1, 8, 16), torch.zeros(1, 8, 16)),
            )
            with torch.no_grad():
                # each load has weights of its own
                assert torch.equal(block(*args), block.forward(*args))
            counts.append(len(entries(code)))
            zf.uninstall()
            held = [weakref.ref(block), *map(weakref.ref, block.parameters())]
            del block
            gc.collect()
            assert not any(ref() is not None for ref in held)
    finally:
        zf.uninstall()
        torch._dynamo.reset()
    assert counts[0] >= 1
    assert counts == [counts[0]] * 3
