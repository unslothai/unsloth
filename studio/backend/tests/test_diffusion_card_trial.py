# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
if getattr(diffusers, "WanTransformer3DModel", None) is None:
    pytest.skip("diffusers has no WanTransformer3DModel", allow_module_level = True)

import test_diffusion_sequence_parallel as wan  # noqa: E402
from core.inference import diffusion_card_trial as card_trial  # noqa: E402
from core.inference import diffusion_multigpu as mg  # noqa: E402
from core.inference import diffusion_sequence_parallel as sp  # noqa: E402


def test_the_faster_way_stays_and_one_slow_step_does_not_change_it():
    trial = card_trial.StepTrial()
    assert not trial.share_next("a")
    trial.note_whole("a", 10.0, 4000)
    assert trial.share_next("a") and trial.wins("a") is None
    trial.note_shared("a", 6.0, 4000)
    assert trial.wins("a")
    trial.note_shared("a", 20.0, 4000)
    assert trial.wins("a")
    trial.note_shared("a", 20.0, 4000)
    assert trial.wins("a") is False and not trial.share_next("a")
    assert trial.lost_work == 0  # cards that became busy say nothing about other sizes


def test_a_gain_inside_the_margin_is_no_gain():
    trial = card_trial.StepTrial()
    trial.note_whole("a", 10.0, 4000)
    trial.note_shared("a", 9.6, 4000)
    assert trial.wins("a") is False
    assert "10.00 s a step on one card, 9.60 s on two" in trial.refusal("a")
    assert trial.refusal("b", 1000) and trial.refusal("b", 4100)
    assert trial.refusal("b", 8000) is None  # much more work: worth its own try


def test_the_clock_waits_for_a_graph_capture_in_another_thread(monkeypatch):
    from core.inference import diffusion_cuda_graph as cg

    waited = []
    monkeypatch.setattr(cg, "synchronize_outside_capture", waited.append)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: pytest.fail("breaks a recording"))
    card = torch.device("cuda", 0)
    assert card_trial.finished(card) > 0 and waited == [card]


def test_prompts_of_other_lengths_share_an_answer():
    assert card_trial.near(4000) == card_trial.near(4200) != card_trial.near(8000)
    trial = card_trial.StepTrial()
    trial.note_whole("a", 10.0, 4000)
    assert trial.whole_s("a", 4400) == pytest.approx(11.0)
    trial.note_shared("a", 9.9, 4400)  # 9 s for the 4000 timed on one card
    assert trial.wins("a")


@pytest.fixture
def clocked(monkeypatch):
    """Token-split steps on a made-up clock."""
    monkeypatch.delenv(sp.SP_ENV, raising = False)
    monkeypatch.setattr(sp, "MIN_TOKENS", 1)
    now, times, ran = [0.0], {"whole": 1.0, "shared": 2.0}, []
    monkeypatch.setattr(card_trial, "applies", lambda card: True)
    monkeypatch.setattr(card_trial, "finished", lambda card: now[0])
    real = sp.run

    def run(*a, **k):
        now[0] += times["shared"]
        ran.append("two")
        return real(*a, **k)

    monkeypatch.setattr(sp, "run", run)

    def router(model):
        r, _built = wan._router(model)
        whole = r._primary

        def primary(*a, **k):
            now[0] += times["whole"]
            ran.append("one")
            return whole(*a, **k)

        r._primary = primary
        return r

    times["now"] = now
    return times, ran, router


def test_token_split_steps_go_back_to_one_card_when_two_are_slower(clocked):
    _times, ran, make = clocked
    ref = wan._loop(wan._model(), steps = 8)
    model = wan._model()
    router = make(model)
    assert torch.equal(wan._loop(model, steps = 8), ref)
    # the first shared step warms the other card up, the second one is judged
    assert ran.count("two") == 2 and ran[-3:] == ["one"] * 3
    assert "one card is faster" in router.stats["sequence_split_skip"]
    ran.clear()
    wan._loop(model, steps = 8)
    assert ran == ["one"] * 8


def test_a_lost_size_builds_no_replica(clocked):
    _times, ran, make = clocked
    model = wan._model()
    router = make(model)
    wan._loop(model, steps = 8)
    router.drop_replica()
    ran.clear()
    wan._loop(model, steps = 8)
    assert router.replica is None and ran == ["one"] * 8


def test_token_split_steps_stay_on_two_cards_when_those_are_faster(clocked):
    times, ran, make = clocked
    times["shared"] = 0.6
    ref = wan._loop(wan._model(), steps = 8)
    model = wan._model()
    make(model)
    assert torch.equal(wan._loop(model, steps = 8), ref)
    assert ran[-4:] == ["two"] * 4


def test_new_weights_are_timed_again(clocked):
    _times, ran, make = clocked
    model = wan._model()
    make(model)
    wan._loop(model, steps = 8)
    ran.clear()
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(1.01)
    wan._loop(model, steps = 8)
    assert ran.count("two") == 2


def test_a_changed_lora_is_timed_again_without_a_replica(clocked, monkeypatch):
    _times, ran, make = clocked
    model = wan._model()
    router = make(model)
    wan._loop(model, steps = 8)
    router.drop_replica()
    pipe = object()
    monkeypatch.setattr(mg, "_CFG_ROUTERS", {pipe: router})
    mg.invalidate_cfg_replica(pipe, "the LoRA adapters changed")
    ran.clear()
    wan._loop(model, steps = 8)
    assert ran.count("two") == 2


def test_the_copies_to_the_other_card_count(clocked, monkeypatch):
    times, ran, make = clocked
    times["shared"] = 0.6
    model = wan._model()
    router = make(model)
    now, copy = times["now"], router._to_replica

    def slow(kwargs):
        now[0] += 0.6
        return copy(kwargs)

    router._to_replica = slow
    wan._loop(model, steps = 8)
    assert ran.count("two") == 2 and ran[-1] == "one"
