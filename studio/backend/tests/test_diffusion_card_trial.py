# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import threading
from types import SimpleNamespace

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
    assert trial.lost_work == 0  # newly busy cards say nothing of other sizes


def test_a_gain_inside_the_margin_is_no_gain():
    trial = card_trial.StepTrial()
    trial.note_whole("a", 10.0, 4000)
    trial.note_shared("a", 9.6, 4000)
    assert trial.wins("a") is False
    assert "10.00 s a step on one card, 9.60 s on two" in trial.refusal("a")
    assert trial.refusal("b", 1000) and trial.refusal("b", 4100)
    assert trial.refusal("b", 8000) is None  # far more work: worth a try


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


def _nobody_uses_studio(monkeypatch):
    from core.inference import diffusion_gc_settle, diffusion_gguf_int8, page_read_ahead
    from core.rag import conversation_archive

    monkeypatch.setattr(conversation_archive, "inference_holders", lambda: 0)
    monkeypatch.setattr(diffusion_gguf_int8, "_training", lambda: False)
    monkeypatch.setattr(page_read_ahead, "_on_battery", lambda: False)
    # another test's backend does not count
    monkeypatch.setattr(diffusion_gc_settle, "_BUSY", type(diffusion_gc_settle._BUSY)())


class _Kept(dict):
    """The store of a pair of cards, across two loads."""

    def put(self, key, found):
        self[key] = found


@pytest.fixture
def pictures(clocked, monkeypatch):
    """Image loads: ``load`` is a fresh start of Studio, ``picture`` one request, ``idle`` the time after it."""
    times, ran, make = clocked
    kept = _Kept()
    monkeypatch.setattr(card_trial, "KeptTimes", lambda cards, model: kept)

    def load():
        model = wan._model()
        pipe = type("Pipe", (), {})()
        router = make(model)
        monkeypatch.setitem(mg._CFG_ROUTERS, pipe, router)

        def picture(guided = False, steps = 4):
            ran.clear()
            mg.begin_image_render(pipe, guided, lambda: "model")
            out = wan._loop(model, steps = steps, guided = guided)
            mg.end_cfg_render(pipe)
            return out, list(ran)

        def idle(stopped = lambda: False):
            ran.clear()
            return router.time_one_step(stopped), list(ran)

        return router, picture, idle

    return times, kept, load


def test_pictures_of_one_seed_are_equal_and_every_step_is_shared(pictures):
    times, _kept, load = pictures
    times["shared"] = 0.6
    router, picture, idle = load()
    first, ran = picture()
    assert ran == ["two"] * 4  # the first one after the load too
    assert router.step_trial.wins(next(iter(router._split_warm))) is None
    # one card warms up, then both ways are timed
    assert idle() == (True, ["one", "one", "two"])
    assert router.timing_owed is None
    for _ in range(2):
        again, ran = picture()
        assert ran == ["two"] * 4 and torch.equal(again, first)
        assert router.timing_owed is None


def test_a_losing_pair_pays_once_and_not_after_the_next_start(pictures):
    _times, kept, load = pictures
    router, picture, idle = load()
    assert picture()[1] == ["two"] * 4
    assert idle()[0]
    assert picture()[1] == ["one"] * 4
    assert len(kept) == 1
    router, picture, _idle = load()
    assert picture()[1] == ["one"] * 4
    assert (
        router.timing_owed is None and "one card is faster" in router.stats["sequence_split_skip"]
    )


def test_a_request_stops_the_timing_after_the_step_under_way(pictures):
    _times, kept, load = pictures
    router, picture, idle = load()
    picture()
    asked = iter((False, True))
    assert idle(lambda: next(asked)) == (False, ["one"])
    assert router.timing_owed is not None and not kept  # goes on at the next idle time
    assert idle()[0] and kept


def test_a_guided_request_before_it_changes_nothing(pictures):
    times, _kept, load = pictures
    times["shared"] = 0.6
    _router, picture, _idle = load()
    want, _ran = picture()
    first, ran = picture(guided = True)
    assert "two" not in ran
    assert torch.equal(picture(guided = True)[0], first)
    again, ran = picture()
    assert ran == ["two"] * 4 and torch.equal(again, want)


def test_new_weights_drop_the_step_that_waits(pictures):
    _times, _kept, load = pictures
    router, picture, idle = load()
    picture()
    router.drop_replica()
    assert router.timing_owed is None and idle() == (True, [])


def test_the_timing_waits_for_an_idle_studio(pictures, monkeypatch):
    import time

    from core.inference import diffusion, page_read_ahead
    from core.rag import conversation_archive

    _times, _kept, load = pictures
    router, picture, _idle = load()
    pipe = next(p for p, r in mg._CFG_ROUTERS.items() if r is router)
    chats, battery = [1], [True]
    monkeypatch.setattr(card_trial, "IDLE_S", 0.0)
    _nobody_uses_studio(monkeypatch)
    monkeypatch.setattr(conversation_archive, "inference_holders", lambda: chats[0])
    monkeypatch.setattr(page_read_ahead, "_on_battery", lambda: battery[0])
    backend = (
        diffusion.DiffusionBackend()
    )  # its render lock reads as a busy Studio to everyone else
    lock = backend._generate_lock
    mg.time_steps_when_idle(pipe, lock)
    assert not router.timing  # nothing waits before the first picture
    picture()
    card_trial.time_when_idle(pipe, router, lock).join(5)
    assert router.timing_owed is not None and not router.timing  # on battery
    battery[0] = False
    thread = card_trial.time_when_idle(pipe, router, lock)
    assert card_trial.time_when_idle(pipe, router, lock) is None  # one at a time
    time.sleep(0.6)
    assert router.timing_owed is not None  # a chat answers
    with lock:
        chats[0] = 0
        time.sleep(0.6)
        assert router.timing_owed is not None  # a picture is being made
    thread.join(10)
    assert router.timing_owed is None and not router.timing


def test_a_changed_lora_looks_up_its_own_times(pictures, monkeypatch):
    times, _kept, load = pictures
    stores = {}
    monkeypatch.setattr(
        card_trial, "KeptTimes", lambda _cards, model: stores.setdefault(model, _Kept())
    )
    router, _picture, idle = load()
    pipe = next(p for p, r in mg._CFG_ROUTERS.items() if r is router)

    def picture(model):
        mg.begin_image_render(pipe, False, lambda: model)
        wan._loop(router.module_ref(), steps = 4, guided = False)
        mg.end_cfg_render(pipe)

    picture("plain")
    assert idle()[0] and stores["plain"]
    mg.invalidate_cfg_replica(pipe, "the LoRA adapters changed")
    times["shared"] = 0.6
    picture("lora")
    assert router.timing_owed is not None and idle()[0]  # not the plain model's answer
    assert stores["lora"] != stores["plain"]
    mg.invalidate_cfg_replica(pipe, "the LoRA adapters changed")
    picture("plain")
    assert (
        router.timing_owed is None and "one card is faster" in router.stats["sequence_split_skip"]
    )


def test_a_compiled_load_keeps_its_way(pictures, monkeypatch):
    from core.inference import diffusion_cfg_batch

    _times, _kept, load = pictures
    router, _picture, _idle = load()
    pipe = next(p for p, r in mg._CFG_ROUTERS.items() if r is router)
    monkeypatch.setattr(diffusion_cfg_batch, "compiled_denoiser", lambda module: "compiled")
    mg.begin_image_render(pipe, False, lambda: pytest.fail("no times for a compiled load"))
    assert router.expect_single is None and not router.between_pictures


def test_a_load_with_its_weights_in_ram_between_pictures_keeps_its_way(pictures):
    _times, _kept, load = pictures
    router, _picture, _idle = load()
    pipe = next(p for p, r in mg._CFG_ROUTERS.items() if r is router)
    router.module_ref().__dict__["_old_forward"] = mg._PagedCall(router)
    mg.begin_image_render(pipe, False, lambda: pytest.fail("nothing to time"))
    assert router.expect_single is None and not router.between_pictures


def test_a_failed_timing_is_not_tried_again(pictures, monkeypatch):
    _times, _kept, load = pictures
    router, picture, _idle = load()
    pipe = next(p for p, r in mg._CFG_ROUTERS.items() if r is router)
    monkeypatch.setattr(card_trial, "IDLE_S", 0.0)
    _nobody_uses_studio(monkeypatch)

    def fail(_stopped):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(router, "time_one_step", fail)
    picture()
    lock = threading.Lock()
    card_trial.time_when_idle(pipe, router, lock).join(10)
    assert router.timing_owed is None and not router.timing_step and not lock.locked()
    assert picture()[1] == ["two"] * 4
    assert card_trial.time_when_idle(pipe, router, lock) is None


def test_another_model_gets_the_copys_memory_while_a_step_is_timed(pictures, monkeypatch):
    from core.inference import diffusion

    _times, _kept, load = pictures
    router, picture, _idle = load()
    pipe = next(p for p, r in mg._CFG_ROUTERS.items() if r is router)
    monkeypatch.setattr(card_trial, "IDLE_S", 0.0)
    _nobody_uses_studio(monkeypatch)
    monkeypatch.setattr(diffusion, "_copy_armed", lambda _pipe: True)
    monkeypatch.setattr(mg, "_card_mib", lambda _card: 0)
    backend = diffusion.DiffusionBackend()
    backend._state = SimpleNamespace(pipe = pipe)
    under_way, go_on = threading.Event(), threading.Event()

    def slow(_stopped):
        under_way.set()
        go_on.wait(10)
        return False

    monkeypatch.setattr(router, "time_one_step", slow)
    picture()
    assert router.replica is not None
    thread = card_trial.time_when_idle(pipe, router, backend._generate_lock)
    assert under_way.wait(10) and mg.timing_a_step(pipe)
    threading.Timer(0.3, go_on.set).start()
    assert backend.release_card_copy("a chat model", lambda _ordinal: True)
    assert router.replica is None and router.timing_owed is None
    router.timing_failed = True
    monkeypatch.setattr(router, "time_one_step", lambda _stopped: True)
    thread.join(10)
    assert not thread.is_alive() and not mg.timing_a_step(pipe)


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
