# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""FLUX.3 two-card sequence parallel (diffusion_sequence_parallel), run on CPU with two threads: a tiny real
diffusers Flux3 transformer (flow map, per-mode text and image blocks, joint blocks) through the CFG router, against
one card, with the stock and Studio's compact forward; per-mode calls swap without the text prefix, joint calls with
it; and the refusals (reference images, odd token counts, a changed diffusers source)."""

import sys
import threading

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
# tokens per call: image (a 4 x 6 latent grid) and text (8 per card)
IMG, TXT = 24, 16
CH, JOINT = 8, 16
LAYERS, SINGLE = 1, 2
F3 = "Flux3Transformer2DModel"


def _assert_split_matches(out, ref):
    """Bit-exact only if GEMMs keep each row's bits at any row count; macOS Accelerate does not."""
    if sys.platform == "darwin":
        torch.testing.assert_close(out, ref, rtol = 1e-4, atol = 1e-5)
    else:
        assert torch.equal(out, ref)


@pytest.fixture(autouse = True)
def _force(monkeypatch):
    # 40 tokens: under MIN_TOKENS, so the default would never split it
    monkeypatch.setenv(sp.SP_ENV, "force")
    for k in list(sp.STATS):
        sp.STATS[k] = None if k == "last_error" else 0


def _model(compact = False):
    torch.manual_seed(0)
    model = Flux3Transformer2DModel(
        in_channels = CH,
        cond_in_channels = CH,
        num_layers = LAYERS,
        num_single_layers = SINGLE,
        attention_head_dim = 16,
        num_attention_heads = 4,
        joint_attention_dim = JOINT,
        timestep_channels = 16,
        mlp_ratio = 2.0,
        axes_dims_rope = (4, 4, 4, 4),
        flow_map = True,
    ).eval()
    if compact:
        # what a Studio load runs: the class forward patched, one modulation row per sample (diffusion_cond_blocks)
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
    *,
    steps = STEPS,
    img = IMG,
    txt = TXT,
    extra = None,
):
    g = torch.Generator().manual_seed(1)
    latents = torch.randn(1, img, CH, generator = g)
    emb = torch.randn(1, txt, JOINT, generator = g)
    img_ids, txt_ids = _ids(img, txt)
    for i in range(steps):
        t = torch.full((1,), 0.9 - 0.2 * i)
        kw = dict(
            img_ids = img_ids,
            txt_ids = txt_ids,
            timestep = t,
            target_timestep = t - 0.2,
            return_dict = False,
            **(extra or {}),
        )
        with torch.no_grad():
            out = model(hidden_states = latents, encoder_hidden_states = emb, **kw)[0]
        latents = latents - 0.2 * out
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


def test_the_studio_checked_plan_admits_this_diffusers():
    # diffusers attaches no context-parallel plan to FLUX.3; Studio checks the forward source it was written against
    assert sp.read_plan(Flux3Transformer2DModel) is not None


def test_a_changed_diffusers_forward_is_not_split(monkeypatch):
    monkeypatch.setattr(cond_blocks, "_FLUX3_FORWARD_SHA", frozenset({"0" * 16}))
    sp._SOURCE_CHECKED.clear()
    try:
        assert sp.read_plan(Flux3Transformer2DModel) is None
        with torch.no_grad():
            why = sp.refusal(_model(), IMG + TXT)
        assert why == f"{F3}'s diffusers source differs from the checked one", why
    finally:
        sp._SOURCE_CHECKED.clear()


@pytest.mark.parametrize("compact", [False, True], ids = ["stock_forward", "studio_compact_forward"])
def test_single_call_steps_split_by_tokens_and_match_one_card_bit_for_bit(compact):
    ref = _loop(_model(compact))
    model = _model(compact)
    router, built = _router(model)
    out = _loop(model)
    _assert_split_matches(out, ref)
    # step 1 learns there is one call per step; steps 2-4 run half the text and half the image tokens on each card
    assert router.stats["sequence_splits"] == STEPS - 1, router.stats
    assert len(built) == 1
    assert sp.STATS["forwards"] == STEPS - 1
    assert sp.STATS["failures"] == 0
    # (text + image per-mode blocks + joint blocks) x (q/k/v swap + output swap) + the gather at proj_out, per rank
    assert sp.STATS["swaps"] == (STEPS - 1) * 2 * ((2 * LAYERS + SINGLE) * 2 + 1)


def test_the_mark_and_the_dispatch_are_put_back_after_each_split():
    from diffusers.models.transformers import transformer_flux3

    before = transformer_flux3.dispatch_attention_fn
    model = _model()
    router, built = _router(model)
    _loop(model)
    assert router.stats["sequence_splits"] == STEPS - 1
    assert transformer_flux3.dispatch_attention_fn is before
    for m in (model, built[0]):
        for sub in m.modules():
            proc = getattr(sub, "processor", None)
            if proc is not None:
                assert "_parallel_config" not in proc.__dict__
        assert not any(getattr(sub, "_forward_hooks", None) for sub in m.modules())
        assert not any(getattr(sub, "_forward_pre_hooks", None) for sub in m.modules())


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


@pytest.mark.parametrize(
    "name", ["txt_mode_blocks.0.attn", "mode_blocks.image.0.attn", "mode_blocks.image_cond.0.attn"]
)
def test_a_per_mode_call_swaps_without_the_text_prefix(name):
    # each card holds half of ONE mode's tokens: the one-card order is rank 0's, then rank 1's
    torch.manual_seed(4)
    full = torch.randn(1, 10, 4, 2)
    parts = (full[:, :5].contiguous(), full[:, 5:].contiguous())
    seen, outs = _swap_both(parts, (3, 3), sp.SP_JOINT_BLOCKS[F3], name)
    assert torch.equal(seen[0][0], full[:, :, :2]) and torch.equal(seen[1][0], full[:, :, 2:])
    assert torch.equal(outs[0], parts[0]) and torch.equal(outs[1], parts[1])


def test_a_joint_call_rebuilds_text_then_image_order():
    torch.manual_seed(3)
    heads, d, (t0, t1), (n0, n1) = 4, 3, (3, 3), (5, 5)
    text = torch.randn(1, t0 + t1, heads, d)
    image = torch.randn(1, n0 + n1, heads, d)
    one_card = torch.cat((text, image), dim = 1)
    parts = (
        torch.cat((text[:, :t0], image[:, :n0]), dim = 1),
        torch.cat((text[:, t0:], image[:, n0:]), dim = 1),
    )
    seen, outs = _swap_both(
        parts, (t0, t1), sp.SP_JOINT_BLOCKS[F3], "single_transformer_blocks.1.attn"
    )
    for r in (0, 1):
        own = slice(r * heads // 2, (r + 1) * heads // 2)
        assert torch.equal(seen[r][0], one_card[:, :, own])
        assert torch.equal(outs[r], parts[r])


def test_the_int8_route_follows_the_primary_cards_floor(monkeypatch):
    from core.inference import diffusion_int8_attention as i8

    calls = []

    def kernel(
        q,
        k,
        v,
        mode = 0,
    ):
        calls.append((int(q.shape[1]), mode))
        return q * 1.0

    monkeypatch.setattr(i8, "int8_attention_call", kernel)
    torch.manual_seed(5)
    full = torch.randn(1, 10, 4, 2)
    parts = (full[:, :5].contiguous(), full[:, 5:].contiguous())
    store = sp._Store((torch.device("cpu"), torch.device("cpu")))
    used = {}

    def rank(r, route):
        def inner(q, k, v, *a, **kw):
            used[r] = "inner"
            return q * 1.0

        sp._ulysses(sp._Rank(store, r), f"blk{route[0]}", inner, (parts[r],) * 3, {}, int8 = route)

    for route in ((10, 0), (11, 0), (4, 2)):
        used.clear()
        threads = [threading.Thread(target = rank, args = (r, route)) for r in (0, 1)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        # 10 tokens in all: the kernel from a floor of 10 down, the incumbent above it, on both cards alike
        assert (used == {0: "inner", 1: "inner"}) == (route[0] > 10)
    assert calls == [(10, 0), (10, 0), (10, 2), (10, 2)]


def test_a_reference_image_call_is_not_split():
    model = _model()
    kw = {
        "hidden_states": torch.zeros(1, IMG, CH),
        "encoder_hidden_states": torch.zeros(1, TXT, JOINT),
        "image_cond_hidden_states": torch.zeros(1, IMG, CH),
        "image_cond_ids": torch.zeros(IMG, 4),
    }
    assert sp.call_refusal(model, kw) == "image_cond_hidden_states is set"
    plain = {k: v for k, v in kw.items() if not k.startswith("image_cond")}
    assert sp.call_refusal(model, plain) is None
    assert (
        sp.call_refusal(model, {**plain, "attention_kwargs": {"scale": 0.5}})
        == "attention_kwargs is set"
    )
    assert (
        sp.call_refusal(model, {**plain, "unsloth_cond": {"txt_states": 1}})
        == "unsloth_cond is set"
    )


def test_an_edit_runs_whole_on_the_source():
    g = torch.Generator().manual_seed(7)
    extra = {
        "image_cond_hidden_states": torch.randn(1, 8, CH, generator = g),
        "image_cond_ids": _ids(8)[0],
    }
    ref = _loop(_model(), extra = extra)
    model = _model()
    router, built = _router(model)
    out = _loop(model, extra = extra)
    assert torch.equal(out, ref)
    assert router.stats["sequence_splits"] == 0 and not built
    assert router.stats["sequence_split_skip"] == "image_cond_hidden_states is set"


@pytest.mark.parametrize(
    "img, txt, what",
    [
        (25, TXT, "odd hidden_states token count (25)"),
        (IMG, 15, "odd encoder_hidden_states token count (15)"),
    ],
)
def test_odd_token_counts_stay_on_one_card(img, txt, what):
    ref = _loop(_model(), img = img, txt = txt)
    model = _model()
    router, built = _router(model)
    out = _loop(model, img = img, txt = txt)
    assert torch.equal(out, ref)
    assert router.stats["sequence_splits"] == 0 and not built
    assert router.stats["sequence_split_skip"] == what


def test_the_kill_switch_keeps_one_card(monkeypatch):
    monkeypatch.setenv(sp.SP_ENV, "0")
    ref = _loop(_model())
    model = _model()
    router, built = _router(model)
    out = _loop(model)
    assert torch.equal(out, ref)
    assert router.stats["sequence_splits"] == 0 and not built
    assert router.stats["sequence_split_skip"] == f"{sp.SP_ENV}=0"


def test_studio_flux3_processors_are_split_capable():
    from core.inference.diffusion_flux3_attn import strided_processor_class
    from core.inference.diffusion_flux3_qk_rope import processor_class

    names = {strided_processor_class().__name__, processor_class().__name__, "Flux3AttnProcessor"}
    assert names <= sp.SP_PROCESSORS


def test_a_strided_processor_load_splits_and_matches_one_card():
    from core.inference.diffusion_flux3_attn import strided_processor_class

    def swapped():
        model = _model()
        for sub in model.modules():
            if type(getattr(sub, "processor", None)).__name__ == "Flux3AttnProcessor":
                sub.set_processor(strided_processor_class()())
        return model

    ref = _loop(swapped())
    model = swapped()
    router, built = _router(model)
    out = _loop(model)
    _assert_split_matches(out, ref)
    assert router.stats["sequence_splits"] == STEPS - 1, router.stats


def test_a_fast_path_that_attends_without_the_swap_reruns_the_step_on_one_card():
    from diffusers.models.transformers.transformer_flux3 import Flux3AttnProcessor

    class Bypass(Flux3AttnProcessor):
        """A marked processor that drops the mark: it would attend over this card's half of the tokens only."""

        def __call__(
            self,
            attn,
            hidden_states,
            attention_mask = None,
            image_rotary_emb = None,
        ):
            mark, self._parallel_config = self._parallel_config, None
            try:
                return super().__call__(attn, hidden_states, attention_mask, image_rotary_emb)
            finally:
                self._parallel_config = mark

    Bypass.__name__ = "Flux3AttnProcessor"

    def bypassed():
        model = _model()
        model.single_transformer_blocks[1].attn.set_processor(Bypass())
        return model

    ref = _loop(bypassed())
    model = bypassed()
    router, built = _router(model)
    out = _loop(model)
    assert torch.equal(out, ref)
    assert router.stats["sequence_splits"] == 0
    assert "attended without the swap in single_transformer_blocks.1.attn" in (
        router.sequence_split_off or ""
    )


def test_the_default_request_size_is_the_image_plus_one_text_window():
    class Klein:
        vae_scale_factor = 8

        def __init__(self, transformer):
            self.transformer = transformer

        def __call__(
            self,
            prompt = None,
            max_sequence_length: int = 8192,
        ):
            pass

    # FLUX.3 pads the prompt to a multiple of 80 tokens, not to max_sequence_length
    assert sp.default_request_tokens(Klein(_model()), 1024, 1024) == (4096, 80)
    assert sp.default_request_tokens(Klein(_model()), 768, 768) == (2304, 80)


def test_two_different_cards_are_not_paired(monkeypatch):
    monkeypatch.delenv(sp.SP_ENV)
    names = {0: ("Tesla T4", (7, 5)), 1: ("NVIDIA L4", (8, 9))}
    monkeypatch.setattr(sp, "_card_identity", lambda dev: names[torch.device(dev).index])
    why = sp.pair_refusal(torch.device("cuda:0"), torch.device("cuda:1"), F3)
    assert why is not None and "different cards" in why
    names[1] = names[0]
    assert sp.pair_refusal(torch.device("cuda:0"), torch.device("cuda:1"), F3) is None


def test_the_load_layout_takes_a_replica_for_a_guidance_free_1024px_render(monkeypatch):
    monkeypatch.delenv(sp.SP_ENV)
    model = _model()
    request = mg.DefaultRequest(guided = False, steps = 16, tokens = 4096, text_tokens = 80)
    assert mg._sequence_split_layout_refusal(model, request, None) is None
    small = mg.DefaultRequest(guided = False, steps = 16, tokens = 1024, text_tokens = 80)
    assert "under" in (mg._sequence_split_layout_refusal(model, small, None) or "")


def _oom(*a, **k):
    raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")


@pytest.mark.parametrize("block", ["mode_blocks", "single_transformer_blocks"])
def test_a_replica_oom_in_a_split_step_frees_the_replica_and_keeps_the_image(block):
    ref = _loop(_model())
    model = _model()

    def factory():
        replica = mg.build_replica(model, torch.device("cpu"))
        if block == "mode_blocks":
            next(
                m
                for n, m in replica.named_modules()
                if n.startswith("mode_blocks.") and hasattr(m, "attn")
            ).forward = _oom
        else:
            replica.single_transformer_blocks[1].forward = _oom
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
    # class level: an instance override counts as a hook and refuses the replica
    cls = type(model.single_transformer_blocks[1])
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


@pytest.mark.parametrize("short", [1, 0])
def test_the_replica_build_is_priced_against_the_cards_free_memory(monkeypatch, short):
    ref = _loop(_model())
    model = _model()
    router, built = _router(model)
    priced, stock = [], mg.replica_need_mib

    def need(*a, **k):
        priced.append(stock(*a, **k))
        return priced[-1]

    monkeypatch.setattr(mg, "replica_need_mib", need)
    total = 15360
    monkeypatch.setattr(
        router,
        "_secondary_free_total_mib",
        lambda: (priced[-1] + mg._replica_reserve_mib(total, total) - short, total),
    )
    out = _loop(model)
    if short:
        assert torch.equal(out, ref)
        assert not built and router.stats["sequence_splits"] == 0
        assert "replica needs" in (router.disabled_reason or ""), router.disabled_reason
    else:
        _assert_split_matches(out, ref)
        assert len(built) == 1 and router.stats["sequence_splits"] == STEPS - 1
