# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import dataclasses
import types
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_device as dd  # noqa: E402
import core.inference.diffusion_layer_split_plan as lsp  # noqa: E402
import core.inference.diffusion_memory as dm  # noqa: E402
import core.inference.diffusion_multigpu as mg  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_diffusion_auto_placement import Card, Host, _env, _Pipe  # noqa: E402, F401

Z_IMAGE = {
    "transformer": (6000, "dit"),
    "text_encoder": (7480, "text_encoder"),
    "vae": (160, "other"),
}
KLEIN3 = {
    "transformer": (5400, "dit"),
    "text_encoder": (3826, "text_encoder"),
    "vae": (160, "other"),
}

MOSS = {
    "transformer": (4932, "dit"),
    "text_encoder": (10950, "text_encoder"),
    "vae": (287, "other"),
}
QWEN21 = {
    "transformer": (6922, "dit"),
    "text_encoder": (8917, "text_encoder"),
    "vae": (240, "other"),
}


class QwenImage21Transformer2DModel(torch.nn.Linear):
    """The planner knows the model by its class name."""


class ZImageTransformer2DModel(torch.nn.Linear):
    pass


class Flux3Transformer2DModel(torch.nn.Linear):
    pass


class MOSSImageTransformer(torch.nn.Linear):
    pass


class Flux2Transformer2DModel(torch.nn.Linear):
    pass


class Krea2Transformer2DModel(torch.nn.Linear):
    pass


def _card(
    index,
    total,
    used = 100,
    name = "NVIDIA GeForce RTX 3060",
    cap = (8, 6),
):
    return Card(index, total, used, cap = cap, name = name)


def _pair(
    total0,
    total1 = None,
    used0 = 300,
    **kw,
):
    return [_card(0, total0, used0, **kw), _card(1, total1 or total0, **kw)]


@pytest.fixture(autouse = True)
def _no_probes(monkeypatch):
    monkeypatch.setattr(dm, "_offload_cost_measurements", lambda: None)
    monkeypatch.setattr(dm, "_pipe_denoisers_hold_torchao", lambda _: True)
    monkeypatch.setattr(mg, "_smi_util_pct", lambda o: 0.0)


def _place(
    monkeypatch,
    cards,
    sizes = Z_IMAGE,
    policy = None,
    lora_mib = 0,
    resident = None,
    reserve = None,
    automatic = True,
    seen = None,
    model = ZImageTransformer2DModel,
    peak = 3072,
    set_up_for_cut = None,
):
    Host(cards).install(monkeypatch)
    monkeypatch.setattr(dm, "_loaded_component_mib", lambda _: dict(sizes))
    dit = sizes["transformer"][0]
    monkeypatch.setattr(
        lsp,
        "_denoiser_layouts",
        lambda _: {"transformer": lsp.DenoiserLayout(dit % 30, (dit // 30,) * 30)},
    )
    pipe = _Pipe()
    pipe.transformer = model(2, 2, dtype = torch.bfloat16)
    pipe.components = {"transformer": pipe.transformer}
    if set_up_for_cut is not None:
        pipe.__dict__[mg.SET_UP_FOR_CUT_ATTR] = set_up_for_cut
    memory = dm.DeviceMemory(
        "cuda", "cuda", "discrete_vram", cards[0].torch_free_mib, cards[0].torch_total_mib
    )
    encoders = sizes["text_encoder"][0]
    other = sizes["vae"][0]
    plan = dm.plan_diffusion_memory(
        target = _target(),
        device_memory = memory,
        model_dense_mib = 2 * dit + encoders + other,
        companion_dense_mib = encoders + other,
        text_encoder_dense_mib = encoders,
        runtime_headroom_mib = 6963,
    )
    if resident is None:
        fits = dm._resident_dit_fits(memory, dit, peak, other + lora_mib)
        resident = dit if fits else dit // 2
    one = dataclasses.replace(
        plan,
        offload_policy = policy or dm.OFFLOAD_GROUP,
        stream_text_encoders = (policy or dm.OFFLOAD_GROUP) == dm.OFFLOAD_GROUP,
        stream_transformer = True,
        resident_transformer_mib = resident,
        estimates = {
            **plan.estimates,
            "measured_runtime_headroom_mib": peak,
            "lora_activation_mib": lora_mib,
        },
    )
    if seen is not None:
        real = lsp.refine_plan_for_layer_split
        monkeypatch.setattr(
            lsp, "refine_plan_for_layer_split", lambda *a, **k: seen.append(1) or real(*a, **k)
        )
    with mg.selection_scope(mg.make_selection(0, range(len(cards)), automatic = automatic)):
        two = mg.refine_plan_for_multigpu(pipe, one, card_reserve_mib = reserve)
        return one, two, mg.placement_decision(pipe)


def _target():
    from test_diffusion_auto_placement import _Target
    return _Target()


def _assert_whole_with_parked_encoder(
    one,
    two,
    decision,
    names = ("text_encoder",),
):
    assert two.layer_split is None and two.secondary_ordinal is None
    # group hooks stay, so a 2048 px picture or an edit can still stream blocks out
    assert two.offload_policy == dm.OFFLOAD_GROUP and two.stream_transformer
    assert two.resident_transformer_mib == one.resident_transformer_mib
    assert (two.parked_ordinal, two.parked_components) == (1, names)
    assert (two.vae_tiling, two.vae_slicing) == (one.vae_tiling, one.vae_slicing)
    assert decision.chosen == "offload"
    assert any(r.kind == "layer_split" and "whole denoiser" in r.reason for r in decision.rejected)


@pytest.mark.parametrize("policy", [dm.OFFLOAD_GROUP, dm.OFFLOAD_STREAMING])
@pytest.mark.parametrize(
    "cards, sizes, lora_mib",
    [
        (_pair(12288), Z_IMAGE, 0),
        (_pair(12288), KLEIN3, 0),
        (_pair(12288), Z_IMAGE, 640),
        (_pair(12288, used0 = 1000), Z_IMAGE, 0),
        (_pair(12288, 24576), Z_IMAGE, 0),
    ],
    ids = ["2x12GB", "2x12GB-klein", "2x12GB-lora", "display-on-card-0", "12GB+24GB"],
)
def test_a_denoiser_one_card_holds_is_not_cut(monkeypatch, cards, sizes, lora_mib, policy):
    one, two, decision = _place(monkeypatch, cards, sizes, policy, lora_mib)
    assert one.resident_transformer_mib == sizes["transformer"][0]
    names = ("text_encoder", "vae") if cards[1].total_mib > 20000 else ("text_encoder",)
    _assert_whole_with_parked_encoder(one, two, decision, names)


def test_flux3_klein_stays_whole(monkeypatch):
    got = _place(monkeypatch, _pair(12288), KLEIN3, model = Flux3Transformer2DModel, peak = 2816)
    _assert_whole_with_parked_encoder(*got)


@pytest.mark.parametrize("gb, stays", [(12, False), (16, True)])
def test_the_encoder_leaves_the_card_that_the_copy_would_nearly_fill(monkeypatch, gb, stays):
    monkeypatch.setattr(mg, "replica_need_mib", lambda *a, **k: 6632)
    cards = _pair(gb * 1024)
    got = _place(monkeypatch, cards, KLEIN3, model = Flux3Transformer2DModel, peak = 2816)
    if stays:
        assert "text_encoder" in (got[1].parked_components or got[1].secondary_components)
        return
    assert got[1].parked_ordinal is None and got[1].layer_split is None
    assert got[1].secondary_ordinal is None and got[1].stream_text_encoders
    assert got[1].offload_policy == dm.OFFLOAD_GROUP
    assert any("beside the text encoder" in r.reason for r in got[2].rejected)


@pytest.mark.parametrize("policy", [dm.OFFLOAD_GROUP, dm.OFFLOAD_STREAMING])
@pytest.mark.parametrize("model", [Krea2Transformer2DModel, Flux2Transformer2DModel])
def test_a_model_no_pair_has_run_whole_keeps_its_placement(monkeypatch, model, policy):
    one, two, decision = _place(monkeypatch, _pair(12288), policy = policy, model = model)
    assert one.resident_transformer_mib == Z_IMAGE["transformer"][0]
    assert two.layer_split is not None and decision.chosen == "layer_split"


SMALL_PAIRS = pytest.mark.parametrize(
    "cards",
    [
        _pair(12288),
        _pair(12288, used0 = 1000),
        _pair(12282, name = "NVIDIA GeForce RTX 5070", cap = (12, 0)),
    ],
    ids = ["2x12GB", "display-on-card-0", "2x5070"],
)
NEW_MODELS = pytest.mark.parametrize(
    "model, sizes, peak",
    [(MOSSImageTransformer, MOSS, 2560)],
    ids = ["moss-image"],
)


@pytest.mark.parametrize("policy", [dm.OFFLOAD_GROUP, dm.OFFLOAD_STREAMING])
@pytest.mark.parametrize("lora_mib", [0, 300], ids = ["plain", "lora"])
@SMALL_PAIRS
@NEW_MODELS
def test_moss_image_stays_whole(monkeypatch, model, sizes, peak, cards, lora_mib, policy):
    one, two, decision = _place(monkeypatch, cards, sizes, policy, lora_mib, model = model, peak = peak)
    assert one.resident_transformer_mib == sizes["transformer"][0]
    assert two.layer_split is None and two.resident_transformer_mib == one.resident_transformer_mib
    assert decision.chosen == "offload"
    assert any(r.kind == "layer_split" and "whole denoiser" in r.reason for r in decision.rejected)


@pytest.mark.parametrize("guided", [False, True], ids = ["one-pass", "guided"])
@pytest.mark.parametrize("policy", [dm.OFFLOAD_GROUP, dm.OFFLOAD_STREAMING])
@pytest.mark.parametrize(
    "cards",
    [
        [_card(0, 12288), _card(1, 12288, name = "NVIDIA GeForce RTX 4070", cap = (8, 9))],
        [_card(0, 12288), _card(1, 8192)],
        [_card(0, 8192, cap = (8, 6)), _card(1, 12288)],
        [_card(0, 12288), _card(1, 12288), _card(2, 12288)],
        _pair(10240, name = "NVIDIA GeForce RTX 3080", cap = (8, 6)),
        _pair(8192, name = "NVIDIA GeForce RTX 3070", cap = (8, 6)),
        _pair(15360, name = "Tesla T4", cap = (7, 5)),
        _pair(16376, used0 = 5000, name = "NVIDIA GeForce RTX 4080", cap = (8, 9)),
        _pair(24576, name = "NVIDIA GeForce RTX 3090", cap = (8, 6)),
    ],
    ids = [
        "other-model",
        "other-size",
        "small-card-first",
        "three-cards",
        "2x10GB",
        "2x8GB",
        "2xT4",
        "2x16GB-chat-on-card-0",
        "2x24GB",
    ],
)
@NEW_MODELS
def test_cards_that_are_not_two_equal_ones_of_12gb_keep_their_plan(
    monkeypatch, model, sizes, peak, cards, policy, guided
):
    def place():
        if guided:
            _note_guided(monkeypatch)
        _, two, decision = _place(monkeypatch, cards, sizes, policy, model = model, peak = peak)
        return two, decision

    two, decision = place()
    with monkeypatch.context() as patch:
        patch.setattr(mg, "_WHOLE_FIRST_ON_EQUAL_CARDS", ())
        expected, before = place()
    assert two.offload_policy == expected.offload_policy
    assert two.stream_text_encoders == expected.stream_text_encoders
    assert (two.layer_split is None) == (expected.layer_split is None)
    assert (decision.chosen, decision.summary) == (before.chosen, before.summary)
    assert decision.rejected == before.rejected


@pytest.mark.parametrize(
    "names, totals, equal",
    [
        (("A", "A"), (12288, 12288), True),
        (("A", "A"), (12288, 12282), True),
        (("A", "A"), (11909, 11909), True),  # RTX 3060 12 GB, as PyTorch reads it
        (("A", "A"), (11264, 11264), False),
        (("A", "A"), (14909, 14909), False),
        (("A", "A"), (24125, 24125), False),
        (("A", "A"), (16380, 8188), False),
        (("A", "B"), (12288, 12288), False),
        ((None, None), (12288, 12288), False),
    ],
)
def test_only_two_12gb_cards_of_one_model_are_equal(monkeypatch, names, totals, equal):
    def properties(ordinal):
        if names[ordinal] is None:
            raise RuntimeError("no such card")
        return types.SimpleNamespace(name = names[ordinal], total_memory = totals[ordinal] << 20)

    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    assert mg._two_equal_12gb_cards(mg.MultiGpuSelection(0, (1,))) is equal


def test_two_equal_amd_cards_keep_their_plan(monkeypatch):
    card = types.SimpleNamespace(name = "AMD Radeon RX 7700 XT", total_memory = 12272 << 20)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda ordinal: card)
    pair = mg.MultiGpuSelection(0, (1,))
    monkeypatch.setattr(mg, "_rocm_torch", lambda: False)
    assert mg._two_equal_12gb_cards(pair)
    monkeypatch.setattr(mg, "_rocm_torch", lambda: True)
    assert not mg._two_equal_12gb_cards(pair)


def _note_guided(monkeypatch):
    monkeypatch.setattr(
        mg,
        "default_request",
        lambda _pipe: mg.DefaultRequest(guided = True, steps = 25, tokens = 4096, why = "guidance 4"),
    )
    monkeypatch.setattr(mg, "replica_need_mib", lambda *a, **k: 5900)


@pytest.mark.parametrize("policy", [dm.OFFLOAD_GROUP, dm.OFFLOAD_STREAMING])
def test_moss_image_gets_a_copy_for_its_second_guidance_pass(monkeypatch, policy):
    _note_guided(monkeypatch)
    _, two, decision = _place(
        monkeypatch, _pair(12288), MOSS, policy, model = MOSSImageTransformer, peak = 3584
    )
    assert decision.chosen == "cfg_replica" and "cuda:1" in decision.summary
    assert two.layer_split is None and two.offload_policy == dm.OFFLOAD_GROUP


@pytest.mark.parametrize("policy", [dm.OFFLOAD_GROUP, dm.OFFLOAD_STREAMING])
@pytest.mark.parametrize(
    "used, chosen", [(1000, "cfg_replica"), (1600, "cfg_replica"), (3000, "layer_split")]
)
def test_moss_image_follows_the_free_memory_of_the_first_card(monkeypatch, used, chosen, policy):
    _note_guided(monkeypatch)
    cards = _pair(12288, used0 = used)
    _, two, decision = _place(
        monkeypatch, cards, MOSS, policy, model = MOSSImageTransformer, peak = 3584
    )
    assert decision.chosen == chosen and (two.layer_split is not None) == (chosen == "layer_split")


def test_a_second_card_that_a_chat_model_fills_gives_moss_image_the_one_card_plan(monkeypatch):
    _note_guided(monkeypatch)
    cards = [_card(0, 12288), _card(1, 12288, 8000)]
    one, two, decision = _place(
        monkeypatch, cards, MOSS, dm.OFFLOAD_STREAMING, model = MOSSImageTransformer, peak = 3584
    )
    assert decision.chosen == "offload"
    assert two is one


def test_cards_the_user_picked_are_not_cut_either(monkeypatch):
    one, two, decision = _place(monkeypatch, _pair(12288), automatic = False)
    _assert_whole_with_parked_encoder(one, two, decision)


@pytest.mark.parametrize("policy", [dm.OFFLOAD_GROUP, dm.OFFLOAD_STREAMING])
def test_an_encoder_the_second_card_cannot_hold_keeps_the_one_card_plan(monkeypatch, policy):
    one, two, decision = _place(monkeypatch, [_card(0, 12288), _card(1, 8192)], policy = policy)
    assert two is one
    assert decision.chosen == "offload"


def test_a_busy_second_card_keeps_the_one_card_plan(monkeypatch):
    cards = [_card(0, 12288), _card(1, 24576, 6000)]
    one, two, _ = _place(monkeypatch, cards, policy = dm.OFFLOAD_STREAMING)
    assert two is one


def test_two_16_gb_cards_keep_the_companion_split(monkeypatch):
    one, two, decision = _place(monkeypatch, _pair(17000))
    assert two.offload_policy == dm.OFFLOAD_NONE and two.secondary_ordinal == 1
    assert "text_encoder" in two.secondary_components
    assert two.fallback_plan is one and decision.chosen == "companion_split"


def test_a_denoiser_no_card_holds_whole_is_still_cut(monkeypatch):
    sizes = {**Z_IMAGE, "transformer": (11740, "dit")}
    _, two, decision = _place(monkeypatch, _pair(16384), sizes)
    assert two.layer_split is not None and decision.chosen == "layer_split"


def test_a_forced_layer_split_still_cuts(monkeypatch):
    monkeypatch.setenv(lsp.LAYER_SPLIT_ENV, "force")
    _, two, _ = _place(monkeypatch, _pair(12288))
    assert two.layer_split is not None


def test_memory_held_on_the_first_card_asks_the_layer_split(monkeypatch):
    seen = []
    _place(monkeypatch, _pair(12288), reserve = {0: 4000}, seen = seen)
    assert seen


def test_a_guided_default_request_gets_a_copy_beside_the_whole_denoiser(monkeypatch):
    asked = []

    def layout(pipe, plan, sizes, selection, **kw):
        asked.append(plan)
        return ("one card plus a CFG replica on cuda:1", None)

    monkeypatch.setattr(mg, "replica_layout", layout)
    one, two, decision = _place(monkeypatch, _pair(12288), policy = dm.OFFLOAD_STREAMING)
    assert asked[0].offload_policy == dm.OFFLOAD_GROUP
    assert two.offload_policy == dm.OFFLOAD_GROUP and two.stream_text_encoders
    assert two.resident_transformer_mib == one.resident_transformer_mib
    assert decision.chosen == "cfg_replica"


@pytest.mark.parametrize(
    "speeds, cut",
    [
        ({0: (360.0, 49.8), 1: (672.0, 120.6)}, True),
        ({0: (360.0, 49.8), 1: (272.0, 59.0)}, False),
        ({0: (672.0, 120.6), 1: (360.0, 49.8)}, False),
        ({}, True),
    ],
    ids = ["faster", "about-equal", "slower", "unknown"],
)
def test_only_a_clearly_faster_second_card_earns_a_cut(monkeypatch, speeds, cut):
    from utils.hardware import nvidia

    monkeypatch.setattr(nvidia, "get_cuda_card_speeds", lambda **_: speeds)
    monkeypatch.setattr(dd, "physical_gpu_id_for_ordinal", lambda o: int(o))
    cards = [_card(0, 12288), _card(1, 12282, name = "NVIDIA GeForce RTX 5070")]
    one, two, decision = _place(monkeypatch, cards)
    if cut:
        assert two.layer_split is not None and decision.chosen == "layer_split"
    else:
        _assert_whole_with_parked_encoder(one, two, decision)


@pytest.mark.parametrize("policy", [dm.OFFLOAD_GROUP, dm.OFFLOAD_STREAMING])
@pytest.mark.parametrize("used0", [300, 700], ids = ["idle", "display-on-card-0"])
def test_qwen_image_21_stays_whole_on_two_12_gb_cards(monkeypatch, used0, policy):
    one, two, decision = _place(
        monkeypatch,
        _pair(12288, used0 = used0),
        QWEN21,
        policy,
        model = QwenImage21Transformer2DModel,
        peak = 2304,
    )
    assert one.resident_transformer_mib == 6922
    _assert_whole_with_parked_encoder(one, two, decision)


def test_qwen_image_21_is_not_cut_for_a_faster_card(monkeypatch):
    monkeypatch.setattr(mg, "_cut_reaches_a_faster_card", lambda _: True, raising = False)
    cards = [_card(0, 12288), _card(1, 16380, name = "NVIDIA GeForce RTX 4060 Ti")]
    qwen = dict(model = QwenImage21Transformer2DModel, peak = 2304)
    one, two, decision = _place(monkeypatch, cards, QWEN21, **qwen)
    _assert_whole_with_parked_encoder(one, two, decision)
    _, other, _ = _place(monkeypatch, cards, QWEN21, peak = 2304)
    assert other.layer_split is not None


def test_a_radeon_pair_takes_the_same_rule(monkeypatch):
    cards = _pair(12288, name = "AMD Radeon RX 7700 XT", cap = (11, 0))
    monkeypatch.setattr(mg, "_rocm_torch", lambda: True)
    one, two, decision = _place(monkeypatch, cards, policy = dm.OFFLOAD_STREAMING)
    _assert_whole_with_parked_encoder(one, two, decision)


def test_the_placement_keeps_to_what_the_speed_layer_was_set_up_for(monkeypatch):
    _, cut, _ = _place(monkeypatch, _pair(12288), set_up_for_cut = True)
    assert cut.layer_split is not None
    _, whole, decision = _place(monkeypatch, _pair(12288), resident = 4000, set_up_for_cut = False)
    assert whole.layer_split is None and decision.chosen == "offload"
    assert any("set up for" in r.reason for r in decision.rejected)


@pytest.mark.parametrize(
    "placed, setup, noted",
    [
        (dict(layer_split = object()), True, True),
        (dict(layer_split = None, offload_policy = "group"), False, False),
        (dict(layer_split = None, offload_policy = "none"), True, None),
    ],
    ids = ["cut", "whole", "resident"],
)
def test_the_speed_layer_is_set_up_for_the_measured_placement(monkeypatch, placed, setup, noted):
    import types

    from core.inference import diffusion as diff

    flat = types.SimpleNamespace(offload_policy = "group", name = "flat")
    measured = types.SimpleNamespace(offload_policy = "group", name = "measured")
    answers = {
        "flat": types.SimpleNamespace(layer_split = object(), offload_policy = "none"),
        "measured": types.SimpleNamespace(**{"offload_policy": "none", **placed}),
    }
    monkeypatch.setattr(diff, "_note_measured_seeds", lambda *a: None)
    monkeypatch.setattr(diff, "refine_plan_from_loaded_weights", lambda *a, **k: measured)
    monkeypatch.setattr(diff, "refine_plan_for_multigpu", lambda _p, plan, _l: answers[plan.name])
    pipe = _Pipe()
    pipe.__dict__[mg.SET_UP_FOR_CUT_ATTR] = "stale"
    fam = types.SimpleNamespace(name = "z-image")
    got = diff._cut_expected(pipe, flat, fam, None, diff._SplitPreviewRefine(), "default")
    assert got is setup and pipe.__dict__.get(mg.SET_UP_FOR_CUT_ATTR) is noted
