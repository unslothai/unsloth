# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen-Image-2.1 on two cards: queued pictures, several pictures of one request and two users' pictures all pair by one
rule, never two renders at once, and a Stop keeps the other picture. Real queue, routes and engine; tiny model."""

from __future__ import annotations

import sys
import threading
import types
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("diffusers.models.transformers.transformer_qwenimage21")

_TESTS = Path(__file__).resolve().parent
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))

import test_diffusion_zimage_rows_pairs as users  # noqa: E402
import test_image_queue_pairs as queued  # noqa: E402
from core.inference import diffusion as D  # noqa: E402
from core.inference import diffusion_multigpu as mg  # noqa: E402
from test_diffusion_tp2_row_pairs import _clean, _tiny_engine  # noqa: E402,F401  (fixture)
from test_image_concurrency import studio  # noqa: E402,F401  (fixture)

A, B, C = "a lighthouse", "a red fox", "a secret cat at night"


@pytest.fixture
def cards(monkeypatch):
    """The Z-Image helpers' ``_backend``, on a tensor-parallel Qwen-Image-2.1 load. ``most``: renders on the cards at once."""
    seen = types.SimpleNamespace(most = 0, engine = None)

    def backend(monkeypatch, *, two_cards):
        engine, model = _tiny_engine(monkeypatch, parallel = two_cards)

        class _Engine(type(engine)):
            # the helpers assign a Z-Image status
            status = property(
                lambda self: lambda: {
                    "loaded": True,
                    "repo_id": "r/k",
                    "family": "qwen-image-2.1",
                    "base_repo": "r/k",
                },
                lambda self, value: None,
            )

        engine.__class__ = _Engine
        router = types.SimpleNamespace(
            stats = {"pairs_parallel": 0},
            run_pair = lambda call: call(),
            _sequence_split = lambda call: call(),
        )
        if two_cards:
            stack = type(model.transformer_blocks[0])
            forward, lock, busy = stack.forward, threading.Lock(), []

            def counted(self, *args, **kwargs):
                with lock:
                    busy.append(1)
                    seen.most = max(seen.most, len(busy))
                before = self.pair_calls
                try:
                    pair = kwargs["hidden_states"].shape[0] == 2
                    route = router.run_pair if pair else router._sequence_split
                    return route(lambda: forward(self, *args, **kwargs))
                finally:
                    router.stats["pairs_parallel"] += self.pair_calls - before
                    with lock:
                        busy.pop()

            monkeypatch.setattr(stack, "forward", counted)
        seen.engine = engine
        return engine, engine._state.pipe, router

    monkeypatch.setattr(queued, "_backend", backend)
    monkeypatch.setattr(users, "_backend", backend)
    return seen


def _body(
    prompt,
    seed = 7,
    **extra,
):
    return queued._body(prompt, seed, **{"guidance": 1.0, **extra})


def test_queue_pairs_and_a_request_for_several_pictures_take_turns(monkeypatch, studio, cards):  # noqa: F811
    bodies = [_body(A, 1), _body(B, 2), _body(C, 3), _body("two owls", 4, batch_size = 2)]
    calls, jobs, _saved, at_once, router = queued._queue_run(monkeypatch, studio, bodies)
    assert calls[:2] == [[A], [B, C]] and at_once == 2
    assert {job["status"] for job in jobs.values()} == {"done"}
    assert len(jobs["two owls"]["image_ids"]) == 2
    assert (
        router.stats["pairs_parallel"] == 2 * queued.STEPS
    )  # the queue's pair and the request's own
    assert cards.most == 1


def test_a_direct_request_for_several_pictures_waits_for_the_queues_pair(
    monkeypatch, studio, cards
):  # noqa: F811
    got = []

    def direct():
        got.append(
            cards.engine.generate(
                prompt = "two owls",
                steps = queued.STEPS,
                guidance = 1.0,
                width = 256,
                height = 256,
                batch_size = 2,
                seed = 5,
                live_preview = False,
            )
        )

    late = threading.Thread(target = direct)
    backend = queued._backend

    def during_the_pair(monkeypatch, **kw):
        engine, pipe, router = backend(monkeypatch, **kw)
        router.run_pair = lambda call: (None if late.ident else late.start(), call())[1]
        return engine, pipe, router

    monkeypatch.setattr(queued, "_backend", during_the_pair)
    calls, jobs, _saved, _at_once, router = queued._queue_run(
        monkeypatch, studio, [_body(A), _body(B), _body(C)]
    )
    late.join(60)
    assert [B, C] in calls and {job["status"] for job in jobs.values()} == {"done"}
    assert len(got[0]["images"]) == 2
    assert router.stats["pairs_parallel"] == 2 * queued.STEPS and cards.most == 1


@pytest.mark.parametrize("stopped, kept", [(B, C), (C, B), ("page stop", C)])
def test_a_stop_in_a_queue_pair_keeps_the_other_picture(monkeypatch, studio, cards, stopped, kept):  # noqa: F811
    calls, jobs, saved, _at_once, _router = queued._queue_run(
        monkeypatch, studio, [_body(A), _body(B), _body(C)], during_pair = stopped
    )
    ended = B if stopped == "page stop" else stopped
    assert calls[1] == [B, C]
    assert jobs[ended]["status"] == "cancelled" and ended not in saved
    assert jobs[kept]["status"] == "done" and kept in saved
    assert calls[2:] == ([[kept]] if ended == B else []) and cards.most == 1


@pytest.mark.parametrize("stopper, other", [(None, None), ("alice", "bob"), ("bob", "alice")])
def test_two_users_pair_and_one_stop_keeps_the_others_picture(
    monkeypatch,
    studio,
    cards,
    stopper,
    other,  # noqa: F811
):
    prompts = {"alice": B, "bob": C}
    stop = stopper and (lambda engine: engine.cancel_generate(expected_account = stopper))
    _engine, router, responses, saved, later = users._two_users(
        monkeypatch, studio, (B, C), on_pair_step = stop
    )
    status = dict(zip(prompts, (r.status_code for r in responses)))
    assert status == {name: 409 if name == stopper else 200 for name in prompts}
    assert B not in responses[1].text and C not in responses[0].text
    assert set(saved) == {"carol", *prompts} - {stopper}
    assert all(saved[n]["prompt"] == p for n, p in prompts.items() if n != stopper)
    assert later == ([[C]] if stopper == "alice" else []) and cards.most == 1
    if stopper is None:
        assert router.stats["pairs_parallel"] == users.STEPS


@pytest.mark.parametrize("guided", [False, True, None])
def test_the_queue_and_the_request_path_read_one_rule(monkeypatch, cards, guided):
    engine, pipe, _router = queued._backend(monkeypatch, two_cards = True)
    mg.note_default_request(pipe, guided = guided, steps = 4)
    unset = engine.coalesce_batch_sizes(256, 256)
    assert unset == (frozenset({2}) if guided is False else frozenset())
    for guidance, pairs in ((1.0, True), (4.0, False)):
        assert bool(engine.coalesce_batch_sizes(256, 256, guidance = guidance, steps = 4)) is pairs
        assert D._qwen21_rows_pairable(engine._state, guidance, 4, 256, 256) is pairs


def test_guided_or_one_card_queues_stay_one_at_a_time(monkeypatch, studio, cards):  # noqa: F811
    bodies = [_body(p, guidance = 4.0) for p in (A, B, C)]
    calls, jobs, _saved, at_once, router = queued._queue_run(monkeypatch, studio, bodies)
    assert calls == [[A], [B], [C]] and at_once == 1 and router.stats["pairs_parallel"] == 0
    assert {job["status"] for job in jobs.values()} == {"done"}
