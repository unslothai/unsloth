# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
    # step 1 learns there is one call per step, so steps 2-4 split
    assert router.stats["sequence_splits"] == STEPS - 1, router.stats
    assert len(built) == 1
    assert sp.STATS["forwards"] == STEPS - 1
    assert sp.STATS["failures"] == 0
    # per rank: (per-mode + joint blocks) x (q/k/v + output swap), plus the proj_out gather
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


def _swap_both(
    q_parts,
    prefix,
    joint,
    name,
    middle = (0, 0),
):
    store = sp._Store((torch.device("cpu"), torch.device("cpu")))
    seen, outs, errors = {}, {}, []

    def rank(r):
        try:
            ctx = sp._Rank(store, r, prefix, joint, middle)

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
        assert (used == {0: "inner", 1: "inner"}) == (route[0] > 10)
    assert calls == [(10, 0), (10, 0), (10, 2), (10, 2)]


# reference (image_cond) tokens of an edit; at 4 rows per card the CPU GEMM picks another kernel than at 8
REF = 16


def _edit(
    ref = REF,
    seed = 7,
    batched_ids = False,
):
    g = torch.Generator().manual_seed(seed)
    ids = _ids(ref)[0]
    ids[:, 0] = 10.0
    return {
        "image_cond_hidden_states": torch.randn(1, ref, CH, generator = g),
        "image_cond_ids": ids[None] if batched_ids else ids,
    }


def _warm(model):
    _loop(model, steps = 2)
    assert model.forward.replica is not None


def _forward(kind):
    model = _model(compact = kind != "stock")
    if kind == "span":
        assert cond_blocks._span_ready(model) is None
        model.__dict__[cond_blocks._SPAN_ATTR] = True
    return model


def test_the_edit_call_cuts_its_reference_tokens_and_ids_per_card():
    plan = sp.read_plan(Flux3Transformer2DModel)
    root = {(p[2], p[3], p[4]) for p in plan if p[0] == ""}
    assert {
        ("image_cond_hidden_states", 1, 3),
        ("image_cond_ids", 0, 2),
        ("image_cond_ids", 1, 3),
    } <= root
    forward = Flux3Transformer2DModel.forward
    for batched in (False, True):
        kw = _edit(batched_ids = batched)
        halves = []
        for r in (0, 1):
            a, k = (), dict(kw)
            for _key, _kind, name, dim, dims in (p for p in plan if p[0] == ""):
                a, k = sp._split_input(forward, a, k, name, dim, dims, r)
            halves.append(k)
        for key in kw:
            joined = torch.cat([h[key] for h in halves], dim = kw[key].dim() - 2)
            assert torch.equal(joined, kw[key]), key
            assert halves[0][key].shape[-2] == REF // 2
        ids0 = halves[0]["image_cond_ids"].reshape(-1, 4)
        assert torch.equal(ids0, kw["image_cond_ids"].reshape(-1, 4)[: REF // 2])


def test_an_edit_call_is_split_unless_its_inputs_cannot_be(monkeypatch):
    model = _model()
    plain = {
        "hidden_states": torch.zeros(1, IMG, CH),
        "encoder_hidden_states": torch.zeros(1, TXT, JOINT),
    }
    kw = {**plain, **_edit()}
    assert sp.call_refusal(model, kw) is None
    assert sp.call_refusal(model, plain) is None
    assert sp.call_tokens(model, kw["hidden_states"], kw) == IMG + TXT + REF
    assert sp.call_tokens(model, plain["hidden_states"], plain) == IMG + TXT
    assert sp.call_refusal(model, {**plain, **_edit(ref = 7)}) is None
    monkeypatch.setenv(sp.UNEVEN_TAIL_ENV, "0")
    assert (
        sp.call_refusal(model, {**plain, **_edit(ref = 7)})
        == "odd image_cond_hidden_states token count (7)"
    )
    monkeypatch.delenv(sp.UNEVEN_TAIL_ENV)
    short = {**kw, "image_cond_ids": kw["image_cond_ids"][:-2]}
    assert sp.call_refusal(model, short) == (
        "image_cond_ids does not hold one row per image_cond_hidden_states token"
    )
    assert (
        sp.call_refusal(model, {**kw, "attention_kwargs": {"scale": 0.5}})
        == "attention_kwargs is set"
    )
    assert (
        sp.call_refusal(model, {**kw, "unsloth_cond": {"txt_states": 1}}) == "unsloth_cond is set"
    )


def test_a_joint_edit_call_rebuilds_text_image_reference_order():
    torch.manual_seed(6)
    heads, d, (t0, t1), (n0, n1), (c0, c1) = 4, 3, (3, 3), (5, 5), (4, 4)
    text = torch.randn(1, t0 + t1, heads, d)
    image = torch.randn(1, n0 + n1, heads, d)
    ref = torch.randn(1, c0 + c1, heads, d)
    one_card = torch.cat((text, image, ref), dim = 1)
    parts = (
        torch.cat((text[:, :t0], image[:, :n0], ref[:, :c0]), dim = 1),
        torch.cat((text[:, t0:], image[:, n0:], ref[:, c0:]), dim = 1),
    )
    seen, outs = _swap_both(
        parts,
        (t0, t1),
        sp.SP_JOINT_BLOCKS[F3],
        "single_transformer_blocks.0.attn",
        middle = (n0, n1),
    )
    for r in (0, 1):
        own = slice(r * heads // 2, (r + 1) * heads // 2)
        assert torch.equal(seen[r][0], one_card[:, :, own])
        assert torch.equal(outs[r], parts[r])
    seen, outs = _swap_both(
        parts, (t0, t1), sp.SP_JOINT_BLOCKS[F3], "mode_blocks.image_cond.0.attn", middle = (n0, n1)
    )
    for r in (0, 1):
        assert torch.equal(outs[r], parts[r])


@pytest.mark.parametrize("kind", ["stock", "compact", "span"])
def test_an_edit_splits_by_tokens_and_matches_one_card_bit_for_bit(kind):
    extra = _edit()
    ref = _loop(_forward(kind), extra = extra)
    model = _forward(kind)
    router, built = _router(model)
    _warm(model)
    splits, swaps = router.stats["sequence_splits"], sp.STATS["swaps"]
    out = _loop(model, extra = extra)
    _assert_split_matches(out, ref)
    assert router.stats["sequence_splits"] - splits == STEPS, router.stats
    assert len(built) == 1
    assert sp.STATS["failures"] == 0, sp.STATS["last_error"]
    assert sp.STATS["swaps"] - swaps == STEPS * 2 * ((3 * LAYERS + SINGLE) * 2 + 1)


def test_edits_and_text_to_image_steps_alternate_on_one_replica():
    extra = _edit()
    ref_edit, ref_t2i = _loop(_model(), extra = extra), _loop(_model())
    model = _model()
    router, built = _router(model)
    out_t2i, out_edit, again = _loop(model), _loop(model, extra = extra), _loop(model)
    _assert_split_matches(out_edit, ref_edit)
    _assert_split_matches(out_t2i, ref_t2i)
    _assert_split_matches(again, ref_t2i)
    assert len(built) == 1 and router.stats["sequence_splits"] == 3 * STEPS - 1, router.stats


def test_an_edit_never_builds_the_replica():
    extra = _edit()
    ref = _loop(_model(), extra = extra)
    model = _model()
    router, built = _router(model)
    out = _loop(model, extra = extra)
    assert torch.equal(out, ref)
    assert router.stats["sequence_splits"] == 0 and not built and router.disabled_reason is None
    assert router.stats["sequence_split_skip"] == "an edit split needs the replica built"


def test_edits_build_a_copy_that_was_lent_to_another_model_again(monkeypatch):
    model = _model()
    router, built = _router(model)
    _warm(model)
    pipe = type("Pipe", (), {})()
    monkeypatch.setattr(mg, "_CFG_ROUTERS", {pipe: router})
    want = _loop(model, extra = _edit())
    splits = router.stats["sequence_splits"]
    router.end_render()
    assert mg.release_idle_copy(pipe, "a chat model", lambda _index: True)
    _assert_split_matches(_loop(model, extra = _edit()), want)
    assert len(built) == 2 and router.stats["sequence_splits"] > splits


def _two_references(ref = REF):
    kw = _edit(ref = 2 * ref)
    kw["image_cond_ids"][ref:, 3] = -2.0
    kw["image_cond_ids"][:ref, 3] = -1.0
    return kw


def test_only_a_one_reference_edit_within_the_image_size_splits():
    model = _model()
    plain = {
        "hidden_states": torch.zeros(1, IMG, CH),
        "encoder_hidden_states": torch.zeros(1, TXT, JOINT),
    }
    two = _two_references(ref = 8)
    assert sp.reference_count(two["image_cond_ids"]) == 2
    assert sp.reference_count(two["image_cond_ids"][None]) == 2
    assert sp.call_refusal(model, {**plain, **two}) == (
        "an edit with 2 references (only one-reference edits split)"
    )
    one = _edit()
    assert sp.reference_count(one["image_cond_ids"]) == 1
    assert sp.call_refusal(model, {**plain, **one}) is None
    big = _edit(ref = IMG + 2)
    assert (
        sp.call_refusal(model, {**plain, **big})
        == f"{IMG + 2} reference tokens, over the image's {IMG}"
    )


def test_a_two_reference_edit_runs_whole_and_text_to_image_keeps_splitting():
    two = _two_references(ref = 8)
    ref_edit, ref_t2i = _loop(_model(), extra = two), _loop(_model())
    model = _model()
    router, built = _router(model)
    _warm(model)
    splits = router.stats["sequence_splits"]
    out = _loop(model, extra = two)
    assert torch.equal(out, ref_edit)
    assert router.stats["sequence_splits"] == splits
    assert (
        router.stats["sequence_split_skip"]
        == "an edit with 2 references (only one-reference edits split)"
    )
    _assert_split_matches(_loop(model), ref_t2i)
    assert router.stats["sequence_splits"] == splits + STEPS and router.edit_split_off is None


@pytest.mark.parametrize("where", ["replica_block", "input_copy"])
def test_an_edit_oom_reruns_whole_and_never_stops_the_text_to_image_split(monkeypatch, where):
    extra = _edit()
    ref_edit, ref_t2i = _loop(_model(), extra = extra), _loop(_model())
    model = _model()
    router, built = _router(model)
    _warm(model)
    replica = router.replica
    splits = router.stats["sequence_splits"]
    if where == "replica_block":
        target = replica.get_submodule("mode_blocks.image_cond.0")
        monkeypatch.setattr(target, "forward", _oom)
    else:
        stock = router._to_replica

        def copy(kwargs):
            if kwargs.get("image_cond_hidden_states") is not None:
                _oom()
            return stock(kwargs)

        monkeypatch.setattr(router, "_to_replica", copy)
    out = _loop(model, extra = extra)
    assert torch.equal(out, ref_edit)
    assert "OutOfMemoryError" in (router.edit_split_off or ""), router.edit_split_off
    assert router.replica is replica and router.disabled_reason is None
    assert router.sequence_split_off is None and router.stats["replica_failures"] == 0
    assert router.stats["sequence_splits"] == splits
    _assert_split_matches(_loop(model), ref_t2i)
    assert router.stats["sequence_splits"] == splits + STEPS
    assert torch.equal(_loop(model, extra = extra), ref_edit)
    assert router.stats["sequence_split_skip"] == router.edit_split_off


def test_an_odd_reference_token_count_stays_on_one_card_with_the_uneven_split_off(monkeypatch):
    monkeypatch.setenv(sp.UNEVEN_TAIL_ENV, "0")
    extra = _edit(ref = 7)
    ref = _loop(_model(), extra = extra)
    model = _model()
    router, built = _router(model)
    out = _loop(model, extra = extra)
    assert torch.equal(out, ref)
    assert router.stats["sequence_splits"] == 0 and not built
    assert router.stats["sequence_split_skip"] == "odd image_cond_hidden_states token count (7)"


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


@pytest.mark.parametrize(
    "block, edit",
    [("single_transformer_blocks.1", False), ("mode_blocks.image_cond.0", True)],
    ids = ["joint", "edit_reference"],
)
def test_a_fast_path_that_attends_without_the_swap_reruns_the_step_on_one_card(block, edit):
    extra = _edit() if edit else None
    from diffusers.models.transformers.transformer_flux3 import Flux3AttnProcessor

    class Bypass(Flux3AttnProcessor):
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
        model.get_submodule(block).attn.set_processor(Bypass())
        return model

    ref = _loop(bypassed(), extra = extra)
    model = bypassed()
    router, built = _router(model)
    if edit:
        _warm(model)
    splits = router.stats["sequence_splits"]
    out = _loop(model, extra = extra)
    assert torch.equal(out, ref)
    assert router.stats["sequence_splits"] == splits
    failed = router.edit_split_off if edit else router.sequence_split_off
    assert f"attended without the swap in {block}.attn" in (failed or "")
    if edit:
        assert router.sequence_split_off is None and router.replica is not None
        _assert_split_matches(_loop(model), _loop(bypassed()))
        assert router.stats["sequence_splits"] == splits + STEPS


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

    assert sp.default_request_tokens(Klein(_model()), 1024, 1024) == (4096, 80)
    assert sp.default_request_tokens(Klein(_model()), 768, 768) == (2304, 80)


def test_studio_klein_splits_an_edit_before_any_text_to_image_render(monkeypatch):
    from core.inference import diffusion_flux3 as f3

    monkeypatch.delenv(mg.REPLICA_AT_LOAD_ENV, raising = False)
    model = _model()
    pipe = f3.flux3_pipeline_class()(
        transformer = model,
        vae = diffusers.AutoencoderKLFlux2(
            block_out_channels = (32,) * 4, layers_per_block = 1, norm_num_groups = 8
        ),
        scheduler = diffusers.FlowMatchEulerDiscreteScheduler(),
        text_encoder = None,
        tokenizer = None,
    )
    image, text = sp.default_request_tokens(pipe, 1024, 1024) or (None, None)
    mg.note_default_request(pipe, guided = False, tokens = image, text_tokens = text)
    router, built = _router(model)
    mg._CFG_ROUTERS[pipe] = router
    try:
        with monkeypatch.context() as off:
            off.setenv(mg.REPLICA_AT_LOAD_ENV, "0")
            assert mg.build_token_split_replica_at_load(pipe) == f"{mg.REPLICA_AT_LOAD_ENV}=0"
        assert not built
        assert mg.build_token_split_replica_at_load(pipe) is None
        assert len(built) == 1 and router.admitted_tokens == 4096
        assert pipe._modular is None
        extra = _edit()
        _assert_split_matches(_loop(model, extra = extra), _loop(_model(), extra = extra))
        assert router.stats["sequence_splits"] == STEPS and len(built) == 1
    finally:
        mg.uninstall_cfg_parallel(pipe)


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


@pytest.mark.parametrize(
    "case",
    [
        "loan",
        "default",
        "cancel",
        "short",
        "off",
        "fits",
        "still_short",
        "edit",
        "small",
        "lost",
        "rollback",
        "other_card",
    ],
)
def test_klein_split_encoder_loan(monkeypatch, case):
    from core.inference import diffusion_flux3 as f3
    from core.inference import diffusion_vae_oom as recovery

    model = _model()
    encoder = torch.nn.Sequential(torch.nn.ModuleList([torch.nn.Linear(2, 2) for _ in range(32)]))
    pipe = f3.flux3_pipeline_class()(
        transformer = model,
        vae = diffusers.AutoencoderKLFlux2(
            block_out_channels = (32,) * 4, layers_per_block = 1, norm_num_groups = 8
        ),
        scheduler = diffusers.FlowMatchEulerDiscreteScheduler(),
        text_encoder = encoder,
        tokenizer = None,
    )
    router, built = _router(model)
    mg._CFG_ROUTERS[pipe] = router
    parked, returned = [], []
    if case == "default":
        monkeypatch.delenv("UNSLOTH_FLUX3_SPLIT_TE_LOAN", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_FLUX3_SPLIT_TE_LOAN", "0" if case == "off" else "1")
    card = ("NVIDIA L4", (8, 9)) if case == "other_card" else ("Tesla T4", (7, 5))
    monkeypatch.setattr(sp, "_card_identity", lambda dev: card)
    monkeypatch.setattr(recovery, "_host_free_mib", lambda: 1024 if case == "short" else 8192)

    def park(layer):
        parked.append(layer)
        if case == "rollback" and len(parked) == 3:
            raise RuntimeError("move failed")

    monkeypatch.setattr(recovery, "_to_host", park)
    monkeypatch.setattr(recovery, "_return_to", lambda layer, device: returned.append(layer))

    def room():
        freed = len(parked) == 16 and case != "still_short"
        if (case == "lost" and parked) or case == "other_card":
            return None, None
        return (5000 if freed or case == "fits" else 500), 15360

    try:
        assert router.build_at_load(4096) is None
        router.admitted_tokens = (
            IMG - 1
        )  # The small CPU model exercises the same larger-call check.
        monkeypatch.setattr(router, "_secondary_free_total_mib", room)
        side = 1024 if case == "small" else 2048
        kwargs = dict(height = side, width = side, image = 1 if case == "edit" else None)
        try:
            with mg.flux3_split_room(pipe, 16, kwargs):
                assert not parked
                result = _loop(model)
                if case != "rollback":
                    assert not returned
                if case == "cancel":
                    raise InterruptedError
        except InterruptedError:
            assert case == "cancel"
        _assert_split_matches(result, _loop(_model()))
        assert router._lend_split_room is None
        count = 16 if case in ("loan", "default", "cancel", "still_short", "lost") else 0
        assert parked == list(encoder[0])[: (3 if case == "rollback" else count)]
        assert returned == parked[::-1]
        assert router.stats["sequence_splits"] == (
            STEPS if case in ("loan", "default", "cancel", "fits", "other_card") else 0
        )
        assert len(built) == 1
    finally:
        mg.uninstall_cfg_parallel(pipe)


@pytest.mark.parametrize(
    "width,height,aspect_env,expect_loan",
    [
        (1920, 1080, None, True),
        (1536, 1024, None, True),
        (1024, 1536, None, True),
        (2048, 1152, None, True),
        (2048, 1536, None, True),
        (1024, 1024, None, False),
        (1280, 768, None, False),
        (1920, 1080, "0", False),
        (2048, 1152, "0", False),
        (1536, 1536, "0", True),
        (2048, 2048, "0", True),
    ],
)
def test_klein_split_encoder_loan_non_square_canvases(
    monkeypatch, width, height, aspect_env, expect_loan
):
    from core.inference import diffusion_flux3 as f3
    from core.inference import diffusion_vae_oom as recovery

    model = _model()
    encoder = torch.nn.Sequential(torch.nn.ModuleList([torch.nn.Linear(2, 2) for _ in range(32)]))
    pipe = f3.flux3_pipeline_class()(
        transformer = model,
        vae = diffusers.AutoencoderKLFlux2(
            block_out_channels = (32,) * 4, layers_per_block = 1, norm_num_groups = 8
        ),
        scheduler = diffusers.FlowMatchEulerDiscreteScheduler(),
        text_encoder = encoder,
        tokenizer = None,
    )
    router, built = _router(model)
    mg._CFG_ROUTERS[pipe] = router
    parked, returned = [], []
    monkeypatch.delenv("UNSLOTH_FLUX3_SPLIT_TE_LOAN", raising = False)
    if aspect_env is None:
        monkeypatch.delenv("UNSLOTH_FLUX3_SPLIT_TE_LOAN_ASPECT", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_FLUX3_SPLIT_TE_LOAN_ASPECT", aspect_env)
    monkeypatch.setattr(sp, "_card_identity", lambda dev: ("Tesla T4", (7, 5)))
    monkeypatch.setattr(recovery, "_host_free_mib", lambda: 8192)
    monkeypatch.setattr(recovery, "_to_host", lambda layer: parked.append(layer))
    monkeypatch.setattr(recovery, "_return_to", lambda layer, device: returned.append(layer))

    def room():
        return (5000 if len(parked) == 16 else 500), 15360

    try:
        assert router.build_at_load(4096) is None
        router.admitted_tokens = IMG - 1
        monkeypatch.setattr(router, "_secondary_free_total_mib", room)
        kwargs = dict(height = height, width = width, image = None)
        with mg.flux3_split_room(pipe, 16, kwargs):
            assert not parked
            result = _loop(model)
            assert not returned
        _assert_split_matches(result, _loop(_model()))
        assert router._lend_split_room is None
        assert parked == (list(encoder[0])[:16] if expect_loan else [])
        assert returned == parked[::-1]
        assert router.stats["sequence_splits"] == (STEPS if expect_loan else 0)
        assert len(built) == 1
    finally:
        mg.uninstall_cfg_parallel(pipe)
