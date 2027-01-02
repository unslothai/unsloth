# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import contextlib
import sys
import threading

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
ZImageTransformer2DModel = getattr(diffusers, "ZImageTransformer2DModel", None)
if ZImageTransformer2DModel is None:
    pytest.skip(reason = "diffusers has no ZImageTransformer2DModel", allow_module_level = True)

from core.inference import diffusion_multigpu as mg  # noqa: E402
from core.inference import diffusion_sequence_parallel as sp  # noqa: E402

if sp.read_plan(ZImageTransformer2DModel) is None and getattr(sp, "_ZIMAGE_SHA", None) is not None:
    pytest.skip(
        reason = "this diffusers' Z-Image sources are not the checked ones (Studio pins 0.42.1)",
        allow_module_level = True,
    )

STEPS = 4
CH, CAP = 4, 16
LAYERS, REFINERS = 2, 1
Z = "ZImageTransformer2DModel"


def _assert_split_matches(out, ref):
    """Bit-exact only if GEMMs keep each row's bits at any row count; macOS Accelerate does not."""
    if sys.platform == "darwin":
        torch.testing.assert_close(out, ref, rtol = 1e-4, atol = 1e-5)
    else:
        assert torch.equal(out, ref)


@pytest.fixture(autouse = True)
def _force(monkeypatch):
    monkeypatch.setenv(sp.SP_ENV, "force")
    for k in list(sp.STATS):
        sp.STATS[k] = None if k == "last_error" else 0


def _model():
    torch.manual_seed(0)
    return ZImageTransformer2DModel(
        all_patch_size = (2,),
        all_f_patch_size = (1,),
        in_channels = CH,
        dim = 64,
        n_layers = LAYERS,
        n_refiner_layers = REFINERS,
        n_heads = 4,
        n_kv_heads = 4,
        cap_feat_dim = CAP,
        axes_dims = [4, 6, 6],
        axes_lens = [128, 32, 32],
    ).eval()


def _loop(
    model,
    *,
    steps = STEPS,
    hw = (8, 8),
    cap = 10,
    batch = 1,
    extra = None,
):
    """The pipeline's call: inputs by position, one latent and one caption per image."""
    g = torch.Generator().manual_seed(1)
    latents = [torch.randn(CH, 1, *hw, generator = g) for _ in range(batch)]
    caps = [torch.randn(cap, CAP, generator = g) for _ in range(batch)]
    for i in range(steps):
        t = torch.full((batch,), 0.9 - 0.2 * i)
        with torch.no_grad():
            out = model(list(latents), t, caps, return_dict = False, **(extra or {}))[0]
        latents = [lat - 0.2 * o for lat, o in zip(latents, out)]
    return torch.stack(latents)


def _router(model, factory = None):
    built = []

    def make():
        r = (factory or (lambda: mg.build_replica(model, torch.device("cpu"))))()
        built.append(r)
        return r

    router = mg.CfgParallelRouter(model, primary = "cpu", secondary = "cpu", replica_factory = make)
    model.forward = router
    return router, built


def test_the_studio_checked_plan_admits_this_diffusers():
    assert sp.read_plan(ZImageTransformer2DModel) is not None


def test_a_changed_diffusers_forward_is_not_split(monkeypatch):
    monkeypatch.setitem(sp._ZIMAGE_SHA, "forward", frozenset({"0" * 16}))
    sp._SOURCE_CHECKED.clear()
    try:
        assert sp.read_plan(ZImageTransformer2DModel) is None
        with torch.no_grad():
            why = sp.refusal(_model(), 4096)
        assert why == f"{Z}'s diffusers source differs from the checked one", why
    finally:
        sp._SOURCE_CHECKED.clear()


@pytest.mark.parametrize(
    "hw, cap",
    [((8, 8), 10), ((8, 16), 32), ((6, 10), 40)],
    ids = ["padded_runs", "unpadded_runs", "padded_wide"],
)
def test_single_call_steps_split_by_tokens_and_match_one_card_bit_for_bit(hw, cap):
    ref = _loop(_model(), hw = hw, cap = cap)
    model = _model()
    router, built = _router(model)
    out = _loop(model, hw = hw, cap = cap)
    _assert_split_matches(out, ref)
    # step 1 learns there is one call per step, so steps 2-4 split
    assert router.stats["sequence_splits"] == STEPS - 1, router.stats
    assert len(built) == 1
    assert sp.STATS["forwards"] == STEPS - 1
    assert sp.STATS["failures"] == 0
    # per rank: (noise + context refiners + main layers) x (q/k/v + output swap), plus the final layer's gather
    assert sp.STATS["swaps"] == (STEPS - 1) * 2 * ((2 * REFINERS + LAYERS) * 2 + 1)


def _int8_model(monkeypatch):
    from core.inference import diffusion_native_quant as nq

    cls = nq.native_linear_class()
    seen = []

    def card_gemm(self, x):
        seen.append(int(x.shape[-2]) if x.dim() > 1 else 1)
        return self._forward_int_mm(self._rotate(x) if self.rot_group else x)

    monkeypatch.setattr(
        cls, "_int8pack_ok", lambda self, x: self._int_mm_ok(x.numel() // self.in_features)
    )
    monkeypatch.setattr(cls, "_forward_int8pack", card_gemm)
    model = _model()
    swapped = nq.apply_native_weight_quant(
        model,
        "int8",
        filter_fn = lambda mod, name: (
            isinstance(mod, torch.nn.Linear)
            and name.startswith(("layers.", "context_refiner.", "noise_refiner."))
            and mod.in_features % 8 == 0
        ),
        act_int8 = True,
    )
    assert swapped
    return model, seen


@pytest.mark.parametrize("cap", [10, 31, 33], ids = ["short", "31_tokens", "long"])
def test_an_int8_split_matches_one_card_for_a_short_prompt(monkeypatch, cap):
    """A prompt of up to 32 tokens leaves 16 text rows per card, one under the integer GEMM's 17."""
    hw = (16, 16)
    ref = _loop(_int8_model(monkeypatch)[0], hw = hw, cap = cap)
    model, seen = _int8_model(monkeypatch)
    router, _built = _router(model)
    out = _loop(model, hw = hw, cap = cap)
    assert router.stats["sequence_splits"] == STEPS - 1 and sp.STATS["failures"] == 0
    assert min(seen) >= 17
    _assert_split_matches(out, ref)


def test_only_token_runs_of_a_split_are_padded(monkeypatch):
    from core.inference import diffusion_native_quant as nq

    model, _seen = _int8_model(monkeypatch)
    layer = next(m for m in model.context_refiner.modules() if nq.is_native_linear(m))
    run, vector = torch.zeros(1, 16, layer.in_features), torch.zeros(1, layer.in_features)
    assert layer._short_half(run) == 0
    with nq.token_halves():
        assert layer._short_half(run) == 16
        assert layer._short_half(vector) == 0
        assert layer._short_half(run[:, :8]) == 0
        assert layer._short_half(torch.zeros(1, 17, layer.in_features)) == 0
    assert layer._short_half(run) == 0


def test_the_patches_and_hooks_are_put_back_after_each_split():
    from diffusers.models.transformers import transformer_z_image

    before = transformer_z_image.dispatch_attention_fn
    model = _model()
    router, built = _router(model)
    _loop(model)
    assert router.stats["sequence_splits"] == STEPS - 1
    assert transformer_z_image.dispatch_attention_fn is before
    for m in (model, built[0]):
        assert "_prepare_sequence" not in m.__dict__
        for sub in m.modules():
            proc = getattr(sub, "processor", None)
            if proc is not None:
                assert "_parallel_config" not in proc.__dict__
        assert not any(getattr(sub, "_forward_hooks", None) for sub in m.modules())
        assert not any(getattr(sub, "_forward_pre_hooks", None) for sub in m.modules())


def test_positional_inputs_bind_to_their_names():
    model = _model()
    x, t, cap = [torch.zeros(CH, 1, 8, 8)], torch.ones(1), [torch.zeros(10, CAP)]
    args, kwargs = sp.keyword_call(model, (x, t, cap), {"return_dict": False})
    assert args == () and kwargs["x"] is x and kwargs["t"] is t and kwargs["cap_feats"] is cap
    assert kwargs["return_dict"] is False
    assert (
        sp.call_tokens(model, t, kwargs) == 32 + 32
    )  # 4 x 4 patches and 10 rows, each padded to 32


def _swap_both(q_parts, prefix, joint, name):
    store = sp._Store((torch.device("cpu"), torch.device("cpu")))
    seen, outs, errors = {}, {}, []

    def rank(r):
        try:
            ctx = sp._Rank(store, r, prefix, joint)

            def inner(q, k, v, *a, **kw):
                seen[r] = (q.clone(), k.clone(), v.clone())
                return q * 1.0

            q = q_parts[r]
            outs[r] = sp._ulysses(ctx, name, inner, (q, q + 1.0, q + 2.0), {})
        except BaseException as exc:  # noqa: BLE001
            store.fail(repr(exc))
            errors.append(exc)

    threads = [threading.Thread(target = rank, args = (r,)) for r in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert not errors, errors
    return seen, outs


@pytest.mark.parametrize("name", ["noise_refiner.0.attention", "context_refiner.0.attention"])
def test_a_refiner_call_swaps_without_the_image_prefix(name):
    torch.manual_seed(4)
    full = torch.randn(1, 10, 4, 2)
    parts = (full[:, :5].contiguous(), full[:, 5:].contiguous())
    seen, outs = _swap_both(parts, (3, 3), sp.SP_JOINT_BLOCKS[Z], name)
    assert torch.equal(seen[0][0], full[:, :, :2]) and torch.equal(seen[1][0], full[:, :, 2:])
    assert torch.equal(outs[0], parts[0]) and torch.equal(outs[1], parts[1])


def test_a_main_layer_call_rebuilds_image_then_text_order():
    torch.manual_seed(3)
    heads, d, (n0, n1), (t0, t1) = 4, 3, (6, 5), (4, 4)
    image = torch.randn(1, n0 + n1, heads, d)
    text = torch.randn(1, t0 + t1, heads, d)
    one_card = torch.cat((image, text), dim = 1)
    parts = (
        torch.cat((image[:, :n0], text[:, :t0]), dim = 1),
        torch.cat((image[:, n0:], text[:, t0:]), dim = 1),
    )
    seen, outs = _swap_both(parts, (n0, n1), sp.SP_JOINT_BLOCKS[Z], "layers.1.attention")
    for r in (0, 1):
        own = slice(r * heads // 2, (r + 1) * heads // 2)
        assert torch.equal(seen[r][0], one_card[:, :, own])
        assert torch.equal(outs[r], parts[r])


def test_the_int8_dispatch_route_follows_the_primary_cards_floor():
    from core.inference.diffusion_int8_attention_dispatch import Int8Route

    route = Int8Route("native", 1024, torch.float16, 0, 64, cards = {0: 1024, 1: 4096})
    cuda0, cuda1 = torch.device("cuda:0"), torch.device("cuda:1")
    assert sp._primary_route(route, cuda0, cuda0) is route
    pinned = sp._primary_route(route, cuda1, cuda0)
    assert isinstance(pinned, Int8Route) and pinned is not route
    assert pinned.cards[1] == 1024 and route.cards[1] == 4096
    assert pinned.incumbent == route.incumbent and pinned.head_dim == route.head_dim
    assert sp._primary_route(route, cuda1, cuda0) is pinned
    # the primary is not a routed card: neither card runs the kernel
    assert sp._primary_route(route, cuda1, torch.device("cuda:2")) == "native"
    assert sp._primary_route("native", cuda1, cuda0) == "native"


@pytest.mark.parametrize(
    "extra, what",
    [
        ({"controlnet_block_samples": {0: torch.zeros(1)}}, "controlnet_block_samples is set"),
        ({"joint_attention_kwargs": {"scale": 0.5}}, "joint_attention_kwargs is set"),
        ({"siglip_feats": [[torch.zeros(1)]]}, "siglip_feats is set"),
        ({"patch_size": 1}, "patching other than 2-1"),
    ],
)
def test_conditioned_or_repatched_calls_are_not_split(extra, what):
    model = _model()
    kw = {"x": [torch.zeros(CH, 1, 8, 8)], "t": torch.ones(1), "cap_feats": [torch.zeros(10, CAP)]}
    assert sp.call_refusal(model, kw) is None
    assert sp.call_refusal(model, {**kw, **extra}) == what


def test_an_omni_call_is_not_split():
    model = _model()
    kw = {
        "x": [[torch.zeros(CH, 1, 8, 8)]],
        "t": torch.ones(1),
        "cap_feats": [[torch.zeros(10, CAP)]],
    }
    assert "one [C, F, H, W] latent" in sp.call_refusal(model, kw)


def test_a_batch_of_two_is_not_token_split():
    model = _model()
    kw = {
        "x": [torch.zeros(CH, 1, 8, 8)] * 2,
        "t": torch.ones(2),
        "cap_feats": [torch.zeros(10, CAP)] * 2,
    }
    assert sp.call_refusal(model, kw) == "a batch of 2 images"


def test_the_kill_switch_keeps_one_card(monkeypatch):
    monkeypatch.setenv(sp.SP_ENV, "0")
    ref = _loop(_model())
    model = _model()
    router, built = _router(model)
    out = _loop(model)
    assert torch.equal(out, ref)
    assert router.stats["sequence_splits"] == 0 and not built
    assert router.stats["sequence_split_skip"] == f"{sp.SP_ENV}=0"


def test_a_render_under_the_token_floor_stays_on_one_card(monkeypatch):
    monkeypatch.delenv(sp.SP_ENV)
    ref = _loop(_model())
    model = _model()
    router, built = _router(model)
    out = _loop(model)
    assert torch.equal(out, ref)
    assert router.stats["sequence_splits"] == 0 and not built
    assert router.stats["sequence_split_skip"] == f"64 tokens, under {sp.MIN_TOKENS}"


def test_the_default_request_size_is_the_padded_image_plus_one_text_run():
    class Turbo:
        vae_scale_factor = 8

        def __init__(self, transformer):
            self.transformer = transformer

    assert sp.default_request_tokens(Turbo(_model()), 1024, 1024) == (4096, 32)
    assert sp.default_request_tokens(Turbo(_model()), 1000, 1000) == (3872, 32)


def test_the_load_layout_takes_a_replica_for_a_guidance_free_1024px_render(monkeypatch):
    monkeypatch.delenv(sp.SP_ENV)
    model = _model()
    request = mg.DefaultRequest(guided = False, steps = 8, tokens = 4096, text_tokens = 32)
    assert mg._sequence_split_layout_refusal(model, request, None) is None
    small = mg.DefaultRequest(guided = False, steps = 8, tokens = 1024, text_tokens = 32)
    assert "under" in (mg._sequence_split_layout_refusal(model, small, None) or "")


def test_two_different_cards_are_not_paired(monkeypatch):
    monkeypatch.delenv(sp.SP_ENV)
    names = {0: ("Tesla T4", (7, 5)), 1: ("NVIDIA L4", (8, 9))}
    monkeypatch.setattr(sp, "_card_identity", lambda dev: names[torch.device(dev).index])
    why = sp.pair_refusal(torch.device("cuda:0"), torch.device("cuda:1"), Z)
    assert why is not None and "different cards" in why


def _oom(*a, **k):
    raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")


@pytest.mark.parametrize("block", ["noise_refiner", "layers"])
def test_a_replica_oom_in_a_split_step_frees_the_replica_and_keeps_the_image(block):
    ref = _loop(_model())
    model = _model()

    def factory():
        replica = mg.build_replica(model, torch.device("cpu"))
        getattr(replica, block)[-1].forward = _oom
        return replica

    router, built = _router(model, factory)
    out = _loop(model)
    assert torch.equal(out, ref)
    assert router.stats["sequence_splits"] == 0
    assert "OutOfMemoryError" in (router.sequence_split_off or ""), router.sequence_split_off
    assert router.replica is None and router.stats["replica_failures"] == 1 and len(built) == 1


def test_a_primary_oom_in_a_split_step_reruns_the_step_whole(monkeypatch):
    ref = _loop(_model())
    model = _model()
    router, built = _router(model)
    assert (
        sp.read_plan(type(model)) is not None
    )  # checked on the stock block, before the patch below
    # class level: an instance override counts as a hook and refuses the replica
    cls = type(model.layers[1])
    stock, hit = cls.forward, []

    def once(self, *a, **k):
        ctx = getattr(sp._TLS, "ctx", None)
        if not hit and ctx is not None and ctx.rank == 0:
            hit.append(1)
            raise torch.OutOfMemoryError("CUDA out of memory")
        return stock(self, *a, **k)

    monkeypatch.setattr(cls, "forward", once)
    out = _loop(model)
    assert hit and torch.equal(out, ref)
    assert router.replica is None and "OutOfMemoryError" in (router.sequence_split_off or "")


def test_a_replica_build_oom_keeps_one_card():
    ref = _loop(_model())
    model = _model()
    router, built = _router(model, _oom)
    out = _loop(model)
    assert torch.equal(out, ref)
    assert router.stats["sequence_splits"] == 0 and router.replica is None
    assert "replica unavailable" in (router.disabled_reason or "")


@pytest.mark.parametrize("split_first", [False, True])
def test_a_split_does_not_compile_the_other_graphs_again(split_first):
    from core.inference import diffusion_native_quant as nq

    graphs = []

    class Layer(torch.nn.Module):
        def forward(self, x):
            short = nq.short_token_half(x)
            return x[:, :short] if short else x * 2

    compiled = torch.compile(Layer(), backend = lambda gm, _x: graphs.append(1) or gm)
    x = torch.ones(1, 16, 64)
    for split in (split_first, not split_first, split_first):
        with nq.token_halves() if split else contextlib.nullcontext():
            nq.short_token_half(x)
            compiled(x)
    assert len(graphs) == 1
