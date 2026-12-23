# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""FLUX.3 Klein on two cards: an even batch without guidance runs half the batch per card (the batch split), a batch
of one keeps the token split."""

import sys

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
Flux3Transformer2DModel = getattr(diffusers, "Flux3Transformer2DModel", None)
if Flux3Transformer2DModel is None:
    pytest.skip(
        reason = "diffusers < 0.42 has no Flux3Transformer2DModel (Python 3.10 pins 0.41.0)",
        allow_module_level = True,
    )

from core.inference import diffusion_cond_blocks as cond_blocks  # noqa: E402
from core.inference import diffusion_multigpu as mg  # noqa: E402
from core.inference import diffusion_sequence_parallel as sp  # noqa: E402

STEPS = 4
IMG, TXT = 24, 16
CH, JOINT = 8, 16


def _assert_same(out, ref):
    """Bit-exact only if GEMMs keep each row's bits at any row count; macOS Accelerate does not."""
    if sys.platform == "darwin":
        torch.testing.assert_close(out, ref, rtol = 1e-4, atol = 1e-5)
    else:
        assert torch.equal(out, ref)


def _assert_batch_floor(out, ref):
    """Half the rows per GEMM: CPU kernels may block a smaller batch differently, so equal to fp32 rounding only."""
    torch.testing.assert_close(out, ref, rtol = 1e-5, atol = 1e-6)


@pytest.fixture(autouse = True)
def _force(monkeypatch):
    monkeypatch.setenv(sp.SP_ENV, "force")
    monkeypatch.delenv(mg.BATCH_SPLIT_ENV, raising = False)
    for k in list(sp.STATS):
        sp.STATS[k] = None if k == "last_error" else 0


def _model(compact = False):
    torch.manual_seed(0)
    model = Flux3Transformer2DModel(
        in_channels = CH,
        cond_in_channels = CH,
        num_layers = 1,
        num_single_layers = 2,
        attention_head_dim = 16,
        num_attention_heads = 4,
        joint_attention_dim = JOINT,
        timestep_channels = 16,
        mlp_ratio = 2.0,
        axes_dims_rope = (4, 4, 4, 4),
        flow_map = True,
    ).eval()
    if compact:
        assert cond_blocks.patch_class(type(model)) is None
        model.__dict__[cond_blocks._COMPACT_ATTR] = True
    return model


def _ids(img = IMG, txt = TXT):
    h, w = 4, -(-img // 4)
    grid = torch.stack(
        torch.meshgrid(torch.arange(h), torch.arange(w), indexing = "ij"), dim = -1
    ).reshape(-1, 2)
    img_ids = torch.zeros(img, 4)
    img_ids[:, 1:3] = grid[:img].float()
    txt_ids = torch.zeros(txt, 4)
    txt_ids[:, 3] = torch.arange(txt).float()
    return img_ids, txt_ids


def _loop(
    model,
    batch,
    *,
    extra = None,
):
    """The distilled denoise loop: one call per step, ids shared by every sample (``[S, 4]``)."""
    g = torch.Generator().manual_seed(1)
    latents = torch.randn(batch, IMG, CH, generator = g)
    emb = torch.randn(batch, TXT, JOINT, generator = g)
    img_ids, txt_ids = _ids()
    for i in range(STEPS):
        t = torch.full((batch,), 0.9 - 0.2 * i)
        with torch.no_grad():
            out = model(
                hidden_states = latents,
                encoder_hidden_states = emb,
                img_ids = img_ids,
                txt_ids = txt_ids,
                timestep = t,
                target_timestep = t - 0.2,
                return_dict = False,
                **(extra or {}),
            )[0]
        latents = latents - 0.2 * out
    return latents


def _router(model):
    built = []

    def make():
        r = mg.build_replica(model, torch.device("cpu"))
        built.append(r)
        return r

    router = mg.CfgParallelRouter(model, primary = "cpu", secondary = "cpu", replica_factory = make)
    model.forward = router
    return router, built


@pytest.mark.parametrize("compact", [False, True], ids = ["stock_forward", "studio_compact_forward"])
@pytest.mark.parametrize("batch", [2, 4])
def test_an_even_batch_splits_by_batch_and_matches_one_card(batch, compact):
    ref = _loop(_model(compact), batch)
    model = _model(compact)
    router, built = _router(model)
    out = _loop(model, batch)
    _assert_batch_floor(out, ref)
    # step 1 learns there is one call per step, so steps 2-4 run half the batch per card
    assert router.stats["batch_splits"] == STEPS - 1, router.stats
    assert router.stats["sequence_splits"] == 0, router.stats
    assert sp.STATS["forwards"] == 0
    assert len(built) == 1
    # the copy carries the source's call log; each split call ran half the batch on each side
    assert router.stats["batch_split_skip"] is None


def test_a_batch_of_one_keeps_the_token_split():
    ref = _loop(_model(), 1)
    model = _model()
    router, built = _router(model)
    out = _loop(model, 1)
    _assert_same(out, ref)
    assert router.stats["batch_splits"] == 0
    assert router.stats["sequence_splits"] == STEPS - 1, router.stats
    assert len(built) == 1


def test_an_edit_batch_splits_with_its_reference_tokens():
    """Reference tokens are per sample on dim 0 and their ids are shared, so each half carries its own references."""
    g = torch.Generator().manual_seed(7)
    extra = {
        "image_cond_hidden_states": torch.randn(2, 8, CH, generator = g),
        "image_cond_ids": _ids(8)[0],
    }
    ref = _loop(_model(), 2, extra = extra)
    model = _model()
    router, built = _router(model)
    out = _loop(model, 2, extra = extra)
    _assert_batch_floor(out, ref)
    assert router.stats["batch_splits"] == STEPS - 1, router.stats
    assert router.stats["sequence_splits"] == 0
    assert len(built) == 1


def test_an_unknown_input_keeps_the_batch_whole():
    """The Studio conditioning cache's per-call states are not a known batched input: the call stays whole."""
    for extra, why in (({"unsloth_cond": {"txt_states": 1}}, "unknown inputs"),):
        model = _model()
        router, _ = _router(model)
        g = torch.Generator().manual_seed(1)
        latents = torch.randn(2, IMG, CH, generator = g)
        emb = torch.randn(2, TXT, JOINT, generator = g)
        img_ids, txt_ids = _ids()
        router.singles = 1
        kw = dict(
            hidden_states = latents,
            encoder_hidden_states = emb,
            img_ids = img_ids,
            txt_ids = txt_ids,
            timestep = torch.full((2,), 0.5),
            target_timestep = torch.full((2,), 0.3),
            return_dict = False,
            **extra,
        )
        assert router._batch_split(latents, (), kw) is None
        assert why in router.stats["batch_split_skip"], router.stats
        assert router.stats["batch_splits"] == 0


def test_the_kill_switch_hands_an_even_batch_back_to_the_token_split(monkeypatch):
    monkeypatch.setenv(mg.BATCH_SPLIT_ENV, "0")
    ref = _loop(_model(), 2)
    model = _model()
    router, _ = _router(model)
    out = _loop(model, 2)
    _assert_same(out, ref)
    assert router.stats["batch_splits"] == 0
    assert router.stats["sequence_splits"] == STEPS - 1, router.stats


def test_per_call_activation_scaling_keeps_both_splits_off(monkeypatch):
    from core.inference import diffusion_cfg_batch

    monkeypatch.setattr(
        diffusion_cfg_batch, "per_call_scaled", lambda module: "x: DynamicNVFP4Linear"
    )
    ref = _loop(_model(), 2)
    model = _model()
    router, built = _router(model)
    out = _loop(model, 2)
    _assert_same(out, ref)
    assert router.stats["batch_splits"] == 0 and router.stats["sequence_splits"] == 0
    assert "per-call activation scaling" in router.stats["batch_split_skip"]
    assert not built


def test_a_batch_larger_than_the_copy_was_priced_for_runs_whole_without_room(monkeypatch):
    ref = _loop(_model(), 2)
    model = _model()
    router, built = _router(model)
    _loop(model, 2)
    splits = router.stats["batch_splits"]
    # as if the copy had been built for a smaller canvas, with the replica card now nearly full
    router.admitted_tokens = IMG - 1
    monkeypatch.setattr(router, "_secondary_free_total_mib", lambda: (64, 15000))
    _assert_same(_loop(model, 2), ref)
    assert router.stats["batch_splits"] == splits
    assert "built for %d tokens" % (IMG - 1) in router.stats["batch_split_skip"]
    assert router.replica is built[0] and len(built) == 1
