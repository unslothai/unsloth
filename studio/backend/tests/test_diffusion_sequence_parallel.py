# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Two-card sequence parallel for single denoiser calls (diffusion_sequence_parallel), run on CPU with two threads:
a tiny real diffusers Wan transformer through the CFG router, against one card."""

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
WanTransformer3DModel = getattr(diffusers, "WanTransformer3DModel", None)
if WanTransformer3DModel is None:
    pytest.skip("diffusers has no WanTransformer3DModel", allow_module_level = True)

from core.inference import diffusion_multigpu as mg  # noqa: E402
from core.inference import diffusion_sequence_parallel as sp  # noqa: E402

STEPS = 4
FRAMES, HEIGHT, WIDTH = 3, 6, 10
TOKENS = FRAMES * (HEIGHT // 2) * (WIDTH // 2)


@pytest.fixture(autouse = True)
def _force(monkeypatch):
    # the tiny model has 45 tokens: under MIN_TOKENS, so the default would never split it
    monkeypatch.setenv(sp.SP_ENV, "force")
    for k in list(sp.STATS):
        sp.STATS[k] = None if k == "last_error" else 0


def _model():
    torch.manual_seed(0)
    return WanTransformer3DModel(
        patch_size = (1, 2, 2),
        num_attention_heads = 4,
        attention_head_dim = 12,
        in_channels = 4,
        out_channels = 4,
        text_dim = 16,
        freq_dim = 16,
        ffn_dim = 32,
        num_layers = 2,
        cross_attn_norm = True,
        qk_norm = "rms_norm_across_heads",
        rope_max_seq_len = 32,
    ).eval()


def _loop(
    model,
    *,
    per_token = False,
    guided = False,
    steps = STEPS,
):
    g = torch.Generator().manual_seed(1)
    latents = torch.randn(1, 4, FRAMES, HEIGHT, WIDTH, generator = g)
    emb = torch.randn(1, 7, 16, generator = g)
    neg = torch.randn(1, 7, 16, generator = g)
    for i in range(steps):
        if per_token:  # Wan 2.2 TI2V: one timestep per token, cut with the tokens
            t = torch.linspace(100.0, 999.0, TOKENS)[None] - 50.0 * i
        else:
            t = torch.full((1,), 900.0 - 100.0 * i)
        with torch.no_grad():
            out = model(
                hidden_states = latents, timestep = t, encoder_hidden_states = emb, return_dict = False
            )[0]
            if guided:
                unc = model(
                    hidden_states = latents, timestep = t, encoder_hidden_states = neg, return_dict = False
                )[0]
                out = unc + 3.0 * (out - unc)
        latents = latents - 0.1 * out
    return latents


def _router(model, factory = None):
    built = []

    def make():
        r = (factory or (lambda: mg.build_replica(model, torch.device("cpu"))))()
        built.append(r)
        return r

    router = mg.CfgParallelRouter(model, primary = "cpu", secondary = "cpu", replica_factory = make)
    model.forward = router
    return router, built


def test_single_call_steps_split_by_tokens_and_match_one_card_bit_for_bit():
    ref = _loop(_model())
    model = _model()
    router, built = _router(model)
    out = _loop(model)
    assert torch.equal(out, ref)
    # step 1 learns there is one call per step; steps 2-4 run half the tokens on each card
    assert router.stats["sequence_splits"] == STEPS - 1
    assert len(built) == 1
    assert sp.STATS["forwards"] == STEPS - 1
    # 2 layers x (q/k/v swap + output swap) + the gather at proj_out, per rank, per split step
    assert sp.STATS["swaps"] == (STEPS - 1) * 2 * (2 * 2 + 1)
    assert sp.STATS["failures"] == 0


def test_per_token_timesteps_are_cut_with_the_tokens():
    ref = _loop(_model(), per_token = True)
    model = _model()
    router, _ = _router(model)
    out = _loop(model, per_token = True)
    # the per-token timestep embedding runs on every token on both cards and is cut after it: the same bits
    assert torch.equal(out, ref)
    assert router.stats["sequence_splits"] == STEPS - 1


def test_the_mark_and_the_dispatch_are_put_back_after_each_split():
    from diffusers.models.transformers import transformer_wan

    before = transformer_wan.dispatch_attention_fn
    model = _model()
    router, built = _router(model)
    _loop(model)
    assert transformer_wan.dispatch_attention_fn is before
    for m in (model, built[0]):
        for sub in m.modules():
            proc = getattr(sub, "processor", None)
            if proc is not None:
                assert proc._parallel_config is None
                assert "_parallel_config" not in proc.__dict__
        assert not any(getattr(sub, "_forward_hooks", None) for sub in m.modules())
        assert not any(getattr(sub, "_forward_pre_hooks", None) for sub in m.modules())


def test_a_card_that_repeats_an_attention_reads_the_other_half_again():
    """A fused block checks itself against the stock block on its first call per card: that card runs the same
    self-attention two extra times. The swaps pair by module, so neither card falls out of step."""
    ref = _loop(_model())
    model = _model()

    def factory():
        replica = mg.build_replica(model, torch.device("cpu"))
        attn = replica.blocks[0].attn1
        stock = attn.forward

        def twice(*a, **k):
            stock(*a, **k)
            stock(*a, **k)
            return stock(*a, **k)

        attn.forward = twice
        return replica

    router, _ = _router(model, factory)
    out = _loop(model)
    assert torch.equal(out, ref)
    assert router.stats["sequence_splits"] == STEPS - 1
    assert sp.STATS["repeat_reads"] > 0


def test_a_failing_replica_reruns_the_step_on_the_source_and_stops_splitting():
    ref = _loop(_model())
    model = _model()

    def factory():
        replica = mg.build_replica(model, torch.device("cpu"))

        def boom(*a, **k):
            raise RuntimeError("replica card lost")

        replica.blocks[1].forward = boom
        return replica

    router, _ = _router(model, factory)
    out = _loop(model)
    assert torch.equal(out, ref)
    assert router.stats["sequence_splits"] == 0
    assert "replica card lost" in (router.sequence_split_off or "")
    assert sp.STATS["failures"] == 1


def test_guided_steps_keep_the_cfg_replica_and_never_split_by_tokens():
    ref = _loop(_model(), guided = True)
    model = _model()
    router, _ = _router(model)
    out = _loop(model, guided = True)
    assert torch.equal(out, ref)
    assert router.stats["sequence_splits"] == 0
    assert router.stats["replica_calls"] >= STEPS - 1


def test_kill_switch_and_short_calls_stay_whole(monkeypatch):
    monkeypatch.setenv(sp.SP_ENV, "0")
    model = _model()
    router, built = _router(model)
    _loop(model)
    assert router.stats["sequence_splits"] == 0 and not built
    assert sp.SP_ENV in router.stats["sequence_split_skip"]

    monkeypatch.delenv(sp.SP_ENV)
    model = _model()
    router, built = _router(model)
    _loop(model)
    assert router.stats["sequence_splits"] == 0 and not built
    assert f"under {sp.MIN_TOKENS}" in router.stats["sequence_split_skip"]


def test_a_plan_that_differs_from_the_checked_one_is_not_split(monkeypatch):
    plan = dict(WanTransformer3DModel._cp_plan)
    plan.pop("rope")
    monkeypatch.setattr(WanTransformer3DModel, "_cp_plan", plan)
    assert sp.read_plan(WanTransformer3DModel) is None
    model = _model()
    router, built = _router(model)
    _loop(model)
    assert router.stats["sequence_splits"] == 0 and not built
    assert "differs" in router.stats["sequence_split_skip"]


def test_the_checked_plan_matches_this_diffusers():
    assert sp.read_plan(WanTransformer3DModel) is not None


def test_mode_reads_the_switch(monkeypatch):
    for raw, want in (
        ("0", "off"),
        ("off", "off"),
        ("", "auto"),
        ("1", "auto"),
        ("force", "force"),
    ):
        monkeypatch.setenv(sp.SP_ENV, raw)
        assert sp.mode() == want


def test_neither_card_records_or_replays_a_graph_during_a_split(monkeypatch):
    """A block graph on either card would wait out the other thread's hold on every call: both halves run with
    captures suppressed, and the step after the split does not inherit it."""
    import functools
    import threading

    from diffusers.models.transformers import transformer_wan

    from core.inference.diffusion_bg_compile import capture_suppressed

    seen = []
    stock = transformer_wan.WanTransformerBlock.forward

    @functools.wraps(stock)
    def spy(self, *a, **k):
        seen.append(
            (
                threading.current_thread().name.startswith("unsloth-cfg-replica"),
                capture_suppressed(),
            )
        )
        return stock(self, *a, **k)

    monkeypatch.setattr(transformer_wan.WanTransformerBlock, "forward", spy)
    model = _model()
    router, _ = _router(model)
    _loop(model)
    assert router.stats["sequence_splits"] == STEPS - 1, (
        router.stats,
        router.sequence_split_off,
        router.disabled_reason,
    )
    whole, split = seen[:2], seen[2:]  # step 1 runs both blocks whole on the source
    assert whole == [(False, False), (False, False)]
    assert split and all(flag for _, flag in split)
    assert {True, False} == {replica for replica, _ in split}
    assert not capture_suppressed()


def test_a_denoiser_with_per_call_activation_scaling_is_not_split_by_tokens():
    # Dynamic NVFP4 linears scale by the whole call's amax, so split tokens would not match.
    class ComfyNVFP4DynamicLinear(torch.nn.Linear):
        pass

    model = _model()
    model.blocks[0].ffn.net[2] = ComfyNVFP4DynamicLinear(32, 12 * 4)
    ref = _loop(model)
    router, built = _router(model)
    out = _loop(model)
    assert torch.equal(out, ref)
    assert router.stats["sequence_splits"] == 0 and not built
    assert "per-call activation scaling" in router.stats["sequence_split_skip"]


def test_a_compile_moved_below_an_offload_hook_is_not_split():
    # diffusion_block_graph moves a regional compile below group-offload hooks and clears the block's
    # _compiled_call_impl; the compiled forward then sits in the hook registry and must still refuse the split.
    import types

    model = _model()
    blk = model.blocks[0]
    ref = types.SimpleNamespace(forward = torch.compile(blk.forward, backend = "eager"))
    blk._diffusers_hook = types.SimpleNamespace(
        hooks = {"group_offloading": object()}, _fn_refs = [ref]
    )
    assert getattr(blk, "_compiled_call_impl", None) is None
    with torch.no_grad():
        why = sp.refusal(model, 10**6)
    assert why is not None and "below its hooks" in why


@pytest.mark.parametrize("query", ["two_models", "unreadable"])
def test_two_different_cards_still_split_a_wan_call(monkeypatch, query):
    """Wan keeps the pair rule it shipped with (same device type): two card models, or a card whose properties cannot be
    read, still split by tokens."""
    import types

    monkeypatch.delenv(sp.SP_ENV)  # auto: no force to bypass a card check
    monkeypatch.setattr(sp, "MIN_TOKENS", 1)

    def props(index):
        if query == "unreadable":
            raise RuntimeError("no properties")
        return types.SimpleNamespace(name = f"card {index}", major = 12, minor = int(index))

    monkeypatch.setattr(torch.cuda, "get_device_properties", props)
    model = _model()
    router, _ = _router(model)
    router.primary, router.secondary = torch.device("cuda", 0), torch.device("cuda", 1)
    router.replica = object()
    router.worker = types.SimpleNamespace(submit = None)
    monkeypatch.setattr(router, "_to_replica", lambda value: value)
    ran = []
    monkeypatch.setattr(sp, "run", lambda *a, **k: ran.append(k["devices"]) or "split")
    g = torch.Generator().manual_seed(1)
    latent = torch.randn(1, 4, FRAMES, HEIGHT, WIDTH, generator = g)
    kwargs = {
        "hidden_states": latent,
        "timestep": torch.full((1,), 900.0),
        "encoder_hidden_states": torch.randn(1, 7, 16, generator = g),
        "return_dict": False,
    }
    with torch.no_grad():
        out = router._sequence_split(latent, (), kwargs)
    assert out == "split" and ran == [(router.primary, router.secondary)], router.stats[
        "sequence_split_skip"
    ]


def _steps_at(
    model,
    height,
    width,
    steps = STEPS,
    guided = False,
):
    g = torch.Generator().manual_seed(2)
    latents = torch.randn(1, 4, FRAMES, height, width, generator = g)
    emb = torch.randn(1, 7, 16, generator = g)
    neg = torch.randn(1, 7, 16, generator = g)
    for i in range(steps):
        t = torch.full((1,), 900.0 - 100.0 * i)
        with torch.no_grad():
            out = model(
                hidden_states = latents, timestep = t, encoder_hidden_states = emb, return_dict = False
            )[0]
            if guided:
                unc = model(
                    hidden_states = latents, timestep = t, encoder_hidden_states = neg, return_dict = False
                )[0]
                out = unc + 3.0 * (out - unc)
        latents = latents - 0.1 * out
    return latents


def test_a_larger_render_after_the_copy_was_built_is_priced_again_and_runs_whole(monkeypatch):
    """A replica built during a small render was admitted for that render's tokens only. A later render with 4x the
    tokens must be priced against what the replica card has free now: with no room its steps run whole on the source
    (the one-card bits, no out-of-memory split on the replica card), and the copy stays for the small renders."""
    big_h, big_w = 2 * HEIGHT, 2 * WIDTH
    ref_big = _steps_at(_model(), big_h, big_w)
    ref_small = _steps_at(_model(), HEIGHT, WIDTH)
    model = _model()
    router, built = _router(model)
    assert torch.equal(_steps_at(model, HEIGHT, WIDTH), ref_small)
    assert len(built) == 1
    splits = router.stats["sequence_splits"]
    assert splits == STEPS - 1
    # the replica card is nearly full now: a 4x larger call does not fit beside the copy
    monkeypatch.setattr(router, "_secondary_free_total_mib", lambda: (64, 15000))
    assert torch.equal(_steps_at(model, big_h, big_w), ref_big)
    assert router.stats["sequence_splits"] == splits, router.stats["sequence_split_skip"]
    assert "built for %d tokens" % TOKENS in router.stats["sequence_split_skip"]
    assert (
        router.replica is built[0]
        and router.sequence_split_off is None
        and router.disabled_reason is None
    )
    # the small render still splits on the same copy, without reading the card again
    monkeypatch.setattr(
        router,
        "_secondary_free_total_mib",
        lambda: pytest.fail("priced a call the copy was built for"),
    )
    assert torch.equal(_steps_at(model, HEIGHT, WIDTH), ref_small)
    assert router.stats["sequence_splits"] == splits + STEPS
    assert len(built) == 1


def test_a_larger_render_with_room_on_the_replica_card_still_splits(monkeypatch):
    big_h, big_w = 2 * HEIGHT, 2 * WIDTH
    ref_big = _steps_at(_model(), big_h, big_w)
    model = _model()
    router, built = _router(model)
    _steps_at(model, HEIGHT, WIDTH)
    splits = router.stats["sequence_splits"]
    need = mg.replica_activation_mib(model, 4 * TOKENS) + max(
        0, mg.replica_working_mib(model) - mg._REPLICA_BASE_RESERVE_MIB
    )
    room = need + mg._replica_reserve_mib(None, 15000)
    monkeypatch.setattr(router, "_secondary_free_total_mib", lambda: (room, 15000))
    assert torch.equal(_steps_at(model, big_h, big_w), ref_big)
    assert router.stats["sequence_splits"] == splits + STEPS
    assert len(built) == 1


def test_a_larger_guided_render_after_the_copy_was_built_runs_its_branches_on_the_source(
    monkeypatch,
):
    big_h, big_w = 2 * HEIGHT, 2 * WIDTH
    ref_big = _steps_at(_model(), big_h, big_w, guided = True)
    ref_small = _steps_at(_model(), HEIGHT, WIDTH, guided = True)
    model = _model()
    router, built = _router(model)
    assert torch.equal(_steps_at(model, HEIGHT, WIDTH, guided = True), ref_small)
    router.end_render()
    calls = router.stats["replica_calls"]
    assert len(built) == 1 and calls > 0
    monkeypatch.setattr(router, "_secondary_free_total_mib", lambda: (64, 15000))
    assert torch.equal(_steps_at(model, big_h, big_w, guided = True), ref_big)
    router.end_render()
    assert router.stats["replica_calls"] == calls
    assert "built for %d tokens" % TOKENS in router.stats["branch_room_skip"]
    assert router.replica is built[0] and router.disabled_reason is None
    monkeypatch.setattr(
        router,
        "_secondary_free_total_mib",
        lambda: pytest.fail("priced a call the copy was built for"),
    )
    assert torch.equal(_steps_at(model, HEIGHT, WIDTH, guided = True), ref_small)
    assert router.stats["replica_calls"] > calls and len(built) == 1
