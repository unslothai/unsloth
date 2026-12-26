# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""With "Keep multiple models loaded" on, an idle copy of the image model leaves the second card before another model
is priced there: no price counts it, so a chat model would get fewer layers on the GPU, or be refused."""

from __future__ import annotations

import contextlib
import copy
import sys
import threading
import weakref
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion as d  # noqa: E402
from core.inference import diffusion_batch_idle_race as idle  # noqa: E402
from core.inference import diffusion_multigpu as mg  # noqa: E402
from core.inference import gpu_arbiter as arb  # noqa: E402
from core.inference import gpu_residency as gr  # noqa: E402

COPY_MIB, CARD_MIB = 6200, 12288


class _Pipe:
    pass


@pytest.fixture
def studio(monkeypatch):
    """An idle image model on card 0 with its built copy on card 1."""
    idle._reset_for_tests()
    model = torch.nn.Sequential(torch.nn.Linear(8, 8))
    model[0].swapped = model[
        0
    ].forward  # as the INT8 kernels do: a cycle that only the collector frees
    pipe = _Pipe()
    pipe.transformer = model
    router = mg.CfgParallelRouter(model, primary = "cpu", secondary = "cpu")
    assert router._build_replica(None) is None
    router.replica[0].swapped = router.replica[0].forward
    router.secondary = SimpleNamespace(type = "test", index = 1)
    monkeypatch.setattr(mg, "_CFG_ROUTERS", {pipe: router})
    engine = object.__new__(d.DiffusionBackend)
    engine._state = SimpleNamespace(pipe = pipe)
    engine._generate_lock = threading.Lock()
    monkeypatch.setattr(d, "_diffusion_backend", engine)
    monkeypatch.setitem(sys.modules, "core.inference.diffusion", d)
    monkeypatch.setattr(
        arb, "physical_gpu_ids", lambda ids: None if ids is None else frozenset(ids)
    )
    monkeypatch.setattr(arb, "_view", lambda owner = ...: {arb.DIFFUSION: frozenset({0})})
    yield SimpleNamespace(engine = engine, router = router, model = model)
    idle._reset_for_tests()


def _load(
    owner,
    gpus,
    policy = "fit",
    need = None,
):
    gr.coreside_locked(
        owner,
        policy = policy,
        need_mib = need,
        gpu_ids = gpus,
        allow_evict = True,
        evict_first = False,
        acting = None,
        evicted = None,
    )


@pytest.mark.parametrize("policy", ["fit", "always"])
@pytest.mark.parametrize("owner", [arb.CHAT, arb.VIDEO])
def test_another_model_on_that_card_gets_the_memory_of_the_copy(studio, owner, policy):
    gone = weakref.ref(studio.router.replica)
    _load(owner, [1], policy)
    assert studio.router.replica is None and gone() is None
    assert not studio.engine._generate_lock.locked()


def test_a_load_that_may_use_every_card_counts_as_wanting_it(studio, monkeypatch):
    monkeypatch.setattr(arb, "_view", lambda owner = ...: {})
    _load(arb.CHAT, None)
    assert studio.router.replica is None


@pytest.mark.parametrize("owner, gpus", [(arb.CHAT, [2]), (arb.DIFFUSION, [1])])
def test_the_copy_stays_for_a_load_that_does_not_need_its_card(studio, owner, gpus):
    _load(owner, gpus)
    assert studio.router.replica is not None


@pytest.mark.parametrize("policy", ["fit", "always"])
@pytest.mark.parametrize("owner", [arb.CHAT, arb.VIDEO])
def test_the_free_memory_is_read_after_the_copy_left(studio, monkeypatch, owner, policy):
    reads = []

    def rows():
        used = COPY_MIB if studio.router.replica is not None else 0
        reads.append(CARD_MIB - used)
        return {1: {"free_mib": CARD_MIB - used, "total_mib": CARD_MIB}}, None

    monkeypatch.setattr(arb, "_view", lambda owner = ...: {arb.DIFFUSION: None})
    monkeypatch.setattr(gr, "_free_mib_by_gpu", rows)
    monkeypatch.setattr(gr, "_media_records", dict)
    monkeypatch.setattr(
        gr, "_evict_resident", lambda *a, **k: pytest.fail("unloaded the image model")
    )
    need = gr.MediaNeed({1: 9000}, weights_mib = 8000, headroom_mib = 1000, kind = "video")
    assert (
        gr.can_load_alongside(owner, need)[0] is False
    )  # "fit" unloaded the image model, "always" refused
    reads.clear()
    _load(owner, [1], policy, need)
    assert reads == [CARD_MIB]


@pytest.mark.parametrize("policy", ["fit", "always"])
@pytest.mark.parametrize("owner", [arb.CHAT, arb.VIDEO])
def test_a_picture_that_is_being_drawn_on_the_copy_is_not_interrupted(studio, owner, policy):
    """The load arrives while both cards work on a step, and does not wait for the picture."""
    studio.router.secondary = torch.device("cpu")
    kept, x = studio.router.replica, torch.ones(1, 8)
    waited = []

    def first_card():
        loader = threading.Thread(target = _load, args = (owner, [1], policy))
        loader.start()
        loader.join(5)
        waited.append(loader.is_alive())
        return studio.model(x)

    with studio.engine._generate_lock, torch.no_grad():
        steps = [studio.router.run_pair(first_card, (x,), {}) for _ in range(2)]
    assert waited == [False, False] and studio.router.replica is kept
    assert all(torch.equal(*step) for step in steps) and studio.router.stats["replica_calls"] == 2


def test_a_copy_that_is_being_built_is_finished_and_then_dropped(studio):
    """The build of the pass after the load holds the engine for some seconds."""
    built, studio.router.replica = studio.router.replica, None
    started, stops = threading.Event(), []

    def after_load():
        with idle.idle_render() as stopped, studio.engine._generate_lock:
            started.set()
            for _ in range(500):
                if stopped():
                    break
                threading.Event().wait(0.01)
            stops.append(stopped())
            studio.router.replica = built

    # no request is under way in this test
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(idle, "_work_in_flight", lambda: 0)
        builder = threading.Thread(target = after_load)
        builder.start()
        assert started.wait(5)
        _load(arb.CHAT, [1])
        builder.join(5)
    assert stops == [True] and studio.router.replica is None


def test_the_next_shared_picture_builds_the_copy_again(studio):
    studio.router.secondary = torch.device("cpu")
    assert mg.release_idle_copy(studio.engine._state.pipe, "a chat model", lambda index: True)
    assert studio.router.replica is None and studio.router.disabled_reason is None
    x = torch.ones(1, 8)
    got = studio.router.run_pair(lambda: studio.model(x), (x,), {})
    assert studio.router.replica is not None and torch.equal(*got)


def test_a_guided_picture_uses_the_copy_again_once_the_other_model_is_gone(studio, monkeypatch):
    router, model = studio.router, studio.model
    router.secondary, free = torch.device("cpu"), [100]
    assert mg.release_idle_copy(studio.engine._state.pipe, "a chat model", lambda index: True)
    monkeypatch.setattr(mg, "replica_need_mib", lambda *a, **k: COPY_MIB)
    monkeypatch.setattr(mg, "_replica_reserve_mib", lambda *a: 0)
    asked = []
    monkeypatch.setattr(
        router, "_secondary_free_total_mib", lambda: asked.append(1) or (free[0], CARD_MIB)
    )

    def picture():
        for step in range(4):
            latent = torch.full((1, 8), float(step))
            for _branch in range(2):  # with the prompt, without it
                assert torch.equal(router(latent), router.orig_forward(latent))
        router.end_render()

    with torch.no_grad():
        picture()
        assert router.replica is None and router.disabled_reason is None
        assert len(asked) == 1  # once per request, not on every step
        free[0] = CARD_MIB
        picture()
        assert router.replica is not None and router.stats["replica_calls"] > 0
        # a copy that lent nothing keeps the old rule: one card until the next load
        router.drop_replica()
        free[0] = 100
        picture()
        assert router.disabled_reason is not None


@pytest.mark.parametrize(
    "free, readings, built, waits",
    [
        (
            CARD_MIB,
            [100.0, 0.0],
            True,
            1,
        ),  # measured on two RTX 3060: 100% busy 0.4 s after the release
        (CARD_MIB, [100.0, 100.0], False, 1),
        (CARD_MIB, [0.0], True, 0),
        (CARD_MIB - 6000, [100.0], False, 0),  # another model is there: no request waits for it
    ],
)
def test_a_card_that_reads_busy_right_after_the_release_is_read_again(
    studio, monkeypatch, free, readings, built, waits
):
    router, slept = studio.router, []
    assert mg.release_idle_copy(studio.engine._state.pipe, "a chat model", lambda index: True)
    router.automatic_idle_only, router.replica_factory = True, lambda: copy.deepcopy(studio.model)
    monkeypatch.setattr(mg, "_device_context", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(mg, "_ReplicaWorker", lambda device: SimpleNamespace(close = lambda: None))
    monkeypatch.setattr(mg, "_smi_util_pct", lambda index: readings.pop(0))
    monkeypatch.setattr(mg.time, "sleep", slept.append)
    monkeypatch.setattr(mg, "replica_need_mib", lambda *a, **k: 100)
    monkeypatch.setattr(router, "_secondary_free_total_mib", lambda: (free, CARD_MIB))
    refused = router._build_replica(None)
    assert (refused is None) is built and len(slept) == waits
    assert router.disabled_reason is None


def test_a_pair_decodes_one_picture_at_a_time(studio):
    """Together, FLUX.3 Klein's two rows took 470 MiB more of the first card."""
    pipe = studio.engine._state.pipe
    pipe.vae = SimpleNamespace(use_slicing = False)
    with mg.flux3_rows_pair_render(pipe, True):
        assert pipe.vae.use_slicing is True and studio.router.rows_paired
    assert pipe.vae.use_slicing is False and not studio.router.rows_paired
    with mg.flux3_rows_pair_render(pipe, False):
        assert pipe.vae.use_slicing is False
