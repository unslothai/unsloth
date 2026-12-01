# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A load whose default request splits single-branch steps by tokens builds the replica at load, so the first render
never pays the build inside a step and splits every step like later renders. Run on CPU with a tiny real diffusers
FLUX.2 transformer through the CFG router (both "cards" are the CPU); the factory records whether it ran inside a
denoiser call, i.e. on the render's critical path."""

import sys

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
Flux2Transformer2DModel = getattr(diffusers, "Flux2Transformer2DModel", None)
if Flux2Transformer2DModel is None:
    pytest.skip("diffusers has no Flux2Transformer2DModel", allow_module_level = True)

from core.inference import diffusion_multigpu as mg  # noqa: E402
from core.inference import diffusion_sequence_parallel as sp  # noqa: E402

STEPS = 4
IMG, TXT = 24, 16
CH, JOINT = 8, 16


class _Pipe:
    pass


def _model():
    torch.manual_seed(0)
    return Flux2Transformer2DModel(
        patch_size = 1,
        in_channels = CH,
        num_layers = 1,
        num_single_layers = 2,
        attention_head_dim = 16,
        num_attention_heads = 4,
        joint_attention_dim = JOINT,
        timestep_guidance_channels = 16,
        mlp_ratio = 2.0,
        axes_dims_rope = (4, 4, 4, 4),
        guidance_embeds = False,
    ).eval()


def _loop(model, *, guided = False):
    g = torch.Generator().manual_seed(1)
    latents = torch.randn(1, IMG, CH, generator = g)
    emb = torch.randn(1, TXT, JOINT, generator = g)
    neg = torch.randn(1, TXT, JOINT, generator = g)
    h, w = 4, -(-IMG // 4)
    grid = torch.stack(
        torch.meshgrid(torch.arange(h), torch.arange(w), indexing = "ij"), dim = -1
    ).reshape(-1, 2)
    img_ids = torch.zeros(1, IMG, 4)
    img_ids[0, :, 1:3] = grid[:IMG].float()
    txt_ids = torch.zeros(1, TXT, 4)
    txt_ids[0, :, 3] = torch.arange(TXT).float()
    for i in range(STEPS):
        kw = dict(
            img_ids = img_ids,
            txt_ids = txt_ids,
            timestep = torch.full((1,), 0.9 - 0.1 * i),
            return_dict = False,
        )
        with torch.no_grad():
            out = model(hidden_states = latents, encoder_hidden_states = emb, **kw)[0]
            if guided:
                unc = model(hidden_states = latents, encoder_hidden_states = neg, **kw)[0]
                out = unc + 3.0 * (out - unc)
        latents = latents - 0.1 * out
    return latents


def _assert_split_matches(out, ref):
    if sys.platform == "darwin":
        torch.testing.assert_close(out, ref, rtol = 1e-4, atol = 1e-5)
    else:
        assert torch.equal(out, ref)


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    monkeypatch.setenv(sp.SP_ENV, "force")
    monkeypatch.delenv(mg.REPLICA_AT_LOAD_ENV, raising = False)
    for k in list(sp.STATS):
        sp.STATS[k] = None if k == "last_error" else 0


def _load(
    model,
    *,
    guided = False,
    tokens = IMG,
    text_tokens = TXT,
    fail = False,
):
    """A two-card load as install_cfg_parallel leaves it: the router armed, the default request noted."""
    built, rendering = [], [False]
    real = mg.CfgParallelRouter.__call__

    def make():
        if fail:
            raise RuntimeError("out of memory on the replica card")
        r = mg.build_replica(model, torch.device("cpu"))
        built.append(
            rendering[0]
        )  # True = built inside a denoiser call (on the render's critical path)
        return r

    class Timed(mg.CfgParallelRouter):
        def __call__(self, *a, **k):
            rendering[0] = True
            try:
                return real(self, *a, **k)
            finally:
                rendering[0] = False

    router = Timed(model, primary = "cpu", secondary = "cpu", replica_factory = make)
    model.forward = router
    pipe = _Pipe()
    pipe.transformer = model
    mg._CFG_ROUTERS[pipe] = router
    mg.note_default_request(pipe, guided = guided, tokens = tokens, text_tokens = text_tokens)
    return pipe, router, built


def test_first_render_does_not_build_the_replica_and_splits_every_step():
    ref = _loop(_model())
    model = _model()
    pipe, router, built = _load(model)
    assert mg.build_token_split_replica_at_load(pipe) is None
    assert built == [False]  # built once, at load, outside any render
    out = _loop(model)
    _assert_split_matches(out, ref)
    assert built == [False]  # the first render built nothing
    assert router.stats["sequence_splits"] == STEPS, router.stats
    assert router.stats["replica_rebuilds"] == 0
    assert router.stats["replica_at_load"] == "built"
    router.end_render()
    # a later render splits every step too, on the same replica
    out2 = _loop(model)
    _assert_split_matches(out2, ref)
    assert router.stats["sequence_splits"] == 2 * STEPS
    assert built == [False]


def test_kill_switch_keeps_the_lazy_build(monkeypatch):
    monkeypatch.setenv(mg.REPLICA_AT_LOAD_ENV, "0")
    model = _model()
    pipe, router, built = _load(model)
    assert mg.build_token_split_replica_at_load(pipe) == f"{mg.REPLICA_AT_LOAD_ENV}=0"
    assert built == []
    _loop(model)
    # as before: step 1 learns the render has one call per step, step 2 builds the replica inside the render
    assert built == [True]
    assert router.stats["sequence_splits"] == STEPS - 1


def test_a_guided_default_request_builds_nothing_at_load():
    model = _model()
    pipe, router, built = _load(model, guided = True)
    assert mg.build_token_split_replica_at_load(pipe) is not None
    assert built == []
    assert router.replica is None and router.disabled_reason is None


def test_a_default_request_under_the_priced_floor_builds_nothing_at_load(monkeypatch):
    monkeypatch.setenv(sp.SP_ENV, "1")
    model = _model()
    sp.note_min_tokens(model, IMG + TXT + 1)
    pipe, router, built = _load(model)
    why = mg.build_token_split_replica_at_load(pipe)
    assert why is not None and "under" in why
    assert built == []
    assert router.replica is None and router.disabled_reason is None


def test_a_split_switched_off_builds_nothing_at_load(monkeypatch):
    monkeypatch.setenv(sp.SP_ENV, "0")
    model = _model()
    pipe, router, built = _load(model)
    assert mg.build_token_split_replica_at_load(pipe) is not None
    assert built == [] and router.replica is None


def test_a_failed_build_at_load_leaves_the_router_armed():
    model = _model()
    pipe, router, built = _load(model, fail = True)
    why = mg.build_token_split_replica_at_load(pipe)
    assert why is not None and "out of memory" in why
    assert router.replica is None and router.worker is None
    # not disabled: the first split step tries again exactly as without the build at load
    assert router.disabled_reason is None
    assert router.stats["replica_failures"] == 0
    assert router.last_render_single is False


def test_no_router_no_build():
    pipe = _Pipe()
    pipe.transformer = _model()
    assert mg.build_token_split_replica_at_load(pipe) is not None


def test_the_load_path_builds_the_replica_after_publishing_the_state():
    import ast
    from pathlib import Path

    src = (Path(mg.__file__).parent / "diffusion.py").read_text(encoding = "utf-8")
    calls = [
        n.lineno
        for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.Call)
        and getattr(n.func, "id", None) == "build_token_split_replica_at_load"
    ]
    publish = [
        n.lineno
        for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "_publish_state_locked"
    ]
    assert len(calls) == 1
    assert any(p < calls[0] < p + 15 for p in publish)
