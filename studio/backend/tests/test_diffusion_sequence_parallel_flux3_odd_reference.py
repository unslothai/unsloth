# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""FLUX.3 one-reference edits whose reference token count is odd (a 4:3 photo gives 73x55 = 4015 tokens): the
reference run splits as ceil / floor halves over the two cards, with no padding or trimming, and the result
matches one card. Even references, odd text / image runs and the kill switch keep their behaviour."""

import logging

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
if getattr(diffusers, "Flux3Transformer2DModel", None) is None:
    pytest.skip(reason = "diffusers < 0.42 has no Flux3Transformer2DModel", allow_module_level = True)

from core.inference import diffusion_sequence_parallel as sp  # noqa: E402

from .test_diffusion_sequence_parallel_flux3 import (  # noqa: E402
    F3,
    IMG,
    LAYERS,
    REF,
    SINGLE,
    STEPS,
    TXT,
    CH,
    JOINT,
    _assert_split_matches,
    _edit,
    _force,  # noqa: F401 - autouse: force mode, fresh STATS
    _forward,
    _loop,
    _model,
    _router,
    _swap_both,
    _warm,
)

# odd reference runs within the image's 24 tokens: 4 + 3, 8 + 7, 12 + 11 tokens per card
ODD = (7, 15, 23)


def _close_or_equal(out, ref, rows):
    """Bit-exact unless a card's GEMMs run on so few rows (here 3 / 4) that the CPU BLAS picks another kernel than
    the one-card call; the existing suite keeps 8+ rows per card for the same reason."""
    if rows < 8:
        torch.testing.assert_close(out, ref, rtol = 1e-5, atol = 1e-5)
    else:
        _assert_split_matches(out, ref)


@pytest.mark.parametrize("ref", ODD)
@pytest.mark.parametrize("kind", ["stock", "compact", "span"])
def test_an_odd_reference_splits_into_unequal_halves_and_matches_one_card(kind, ref):
    extra = _edit(ref = ref)
    one_card = _loop(_forward(kind), extra = extra)
    model = _forward(kind)
    router, built = _router(model)
    _warm(model)
    splits, swaps = router.stats["sequence_splits"], sp.STATS["swaps"]
    out = _loop(model, extra = extra)
    _close_or_equal(out, one_card, ref // 2)
    assert router.stats["sequence_splits"] - splits == STEPS, router.stats
    assert router.stats.get("uneven_reference_splits") == STEPS, router.stats
    assert router.stats["sequence_split_skip"] is None, router.stats
    assert len(built) == 1
    assert sp.STATS["failures"] == 0, sp.STATS["last_error"]
    # every self-attention swapped (qkv + out), the image_cond mode blocks included
    assert sp.STATS["swaps"] - swaps == STEPS * 2 * ((3 * LAYERS + SINGLE) * 2 + 1)


@pytest.mark.parametrize("batched", [False, True])
def test_the_odd_reference_and_its_rope_ids_cut_ceil_then_floor(batched):
    plan = sp.read_plan(diffusers.Flux3Transformer2DModel)
    forward = diffusers.Flux3Transformer2DModel.forward
    kw = _edit(ref = 15, batched_ids = batched)
    halves = []
    for r in (0, 1):
        a, k = (), dict(kw)
        for _key, _kind, name, dim, dims in (p for p in plan if p[0] == ""):
            a, k = sp._split_input(forward, a, k, name, dim, dims, r)
        halves.append(k)
    for key in kw:
        assert [h[key].shape[-2] for h in halves] == [8, 7], key
        joined = torch.cat([h[key] for h in halves], dim = kw[key].dim() - 2)
        assert torch.equal(joined, kw[key]), key
    # each card's id rows are exactly the rows of the reference tokens it holds
    rows = kw["image_cond_ids"].reshape(-1, 4)
    assert torch.equal(halves[0]["image_cond_ids"].reshape(-1, 4), rows[:8])
    assert torch.equal(halves[1]["image_cond_ids"].reshape(-1, 4), rows[8:])


@pytest.mark.parametrize(
    "name, middle",
    [("single_transformer_blocks.0.attn", (5, 5)), ("mode_blocks.image_cond.0.attn", (0, 0))],
)
def test_the_swap_rebuilds_one_card_order_from_unequal_reference_runs(name, middle):
    torch.manual_seed(6)
    heads, d, (t0, t1), (n0, n1), (c0, c1) = 4, 3, (3, 3), (5, 5), (4, 3)
    text = torch.randn(1, t0 + t1, heads, d)
    image = torch.randn(1, n0 + n1, heads, d)
    ref = torch.randn(1, c0 + c1, heads, d)
    if name.startswith("mode_blocks"):
        one_card = ref
        parts = (ref[:, :c0].contiguous(), ref[:, c0:].contiguous())
    else:
        one_card = torch.cat((text, image, ref), dim = 1)
        parts = (
            torch.cat((text[:, :t0], image[:, :n0], ref[:, :c0]), dim = 1),
            torch.cat((text[:, t0:], image[:, n0:], ref[:, c0:]), dim = 1),
        )
    seen, outs = _swap_both(parts, (t0, t1), sp.SP_JOINT_BLOCKS[F3], name, middle = middle)
    for r in (0, 1):
        own = slice(r * heads // 2, (r + 1) * heads // 2)
        for i, shift in enumerate((0.0, 1.0, 2.0)):
            assert torch.equal(seen[r][i], one_card[:, :, own] + shift)
        assert torch.equal(outs[r], parts[r])
    assert [outs[r].shape[1] for r in (0, 1)] == [parts[0].shape[1], parts[1].shape[1]]


def test_an_even_reference_split_is_unchanged_by_the_uneven_path(monkeypatch):
    extra = _edit(ref = REF)
    outs = []
    for value in ("1", "0"):
        monkeypatch.setenv(sp.UNEVEN_TAIL_ENV, value)
        model = _model()
        router, built = _router(model)
        _warm(model)
        splits = router.stats["sequence_splits"]
        outs.append(_loop(model, extra = extra))
        assert router.stats["sequence_splits"] - splits == STEPS
        assert not router.stats.get("uneven_reference_splits")
    assert torch.equal(outs[0], outs[1])
    _assert_split_matches(outs[0], _loop(_model(), extra = extra))


def test_the_uneven_kill_switch_keeps_an_odd_reference_on_one_card(monkeypatch):
    monkeypatch.setenv(sp.UNEVEN_TAIL_ENV, "0")
    extra = _edit(ref = 7)
    one_card = _loop(_model(), extra = extra)
    model = _model()
    router, built = _router(model)
    out = _loop(model, extra = extra)
    assert torch.equal(out, one_card)
    assert router.stats["sequence_splits"] == 0 and not built
    assert router.stats["sequence_split_skip"] == "odd image_cond_hidden_states token count (7)"


def test_only_the_reference_run_may_be_odd():
    model = _model()

    def call(
        img = IMG,
        txt = TXT,
        **extra,
    ):
        return {
            "hidden_states": torch.zeros(1, img, CH),
            "encoder_hidden_states": torch.zeros(1, txt, JOINT),
            **extra,
        }

    assert sp.call_refusal(model, call(**_edit(ref = 7))) is None
    assert sp.uneven_tail(model, call(**_edit(ref = 7))) == (4, 3)
    assert sp.uneven_tail(model, call(**_edit(ref = 8))) is None
    assert sp.uneven_tail(model, call()) is None
    assert (
        sp.call_refusal(model, call(img = 25, **_edit(ref = 7))) == "odd hidden_states token count (25)"
    )
    assert sp.call_refusal(model, call(txt = 15, **_edit(ref = 7))) == (
        "odd encoder_hidden_states token count (15)"
    )
    assert (
        sp.call_refusal(model, call(**_edit(ref = 1)))
        == "odd image_cond_hidden_states token count (1)"
    )
    assert sp.call_refusal(model, call(**_edit(ref = IMG + 1))) == (
        f"{IMG + 1} reference tokens, over the image's {IMG}"
    )
    two = _edit(ref = 15)
    two["image_cond_ids"][8:, 3] = -2.0
    two["image_cond_ids"][:8, 3] = -1.0
    assert (
        sp.call_refusal(model, call(**two))
        == "an edit with 2 references (only one-reference edits split)"
    )
    short = _edit(ref = 7)
    short["image_cond_ids"] = short["image_cond_ids"][:-1]
    assert sp.call_refusal(model, call(**short)) == (
        "image_cond_ids does not hold one row per image_cond_hidden_states token"
    )


def test_the_router_logs_the_unequal_halves_once(caplog):
    model = _model()
    router, built = _router(model)
    router.logger = logging.getLogger("test.odd_reference")
    _warm(model)
    with caplog.at_level(logging.INFO, logger = "test.odd_reference"):
        _loop(model, extra = _edit(ref = 15))
    lines = [r.getMessage() for r in caplog.records if "unequal reference halves" in r.getMessage()]
    assert lines == [
        "diffusion.multigpu: edit steps split by tokens over cpu + cpu with unequal reference halves "
        "(8 + 7 of 15 reference tokens)"
    ], lines
