# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Splitting a native sd.cpp batch across two cards, tested on CPU with fake sd-servers."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

from core.inference import sd_cpp_backend as bk

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from test_sd_cpp_replicas import _auto_load, _clean_env, _start  # noqa: E402, F401

BATCH = dict(prompt = "p", width = 256, height = 256, steps = 4, seed = 7)


class _Batch(threading.Thread):
    def __init__(self, b, **kwargs):
        super().__init__(daemon = True)
        self.b, self.kwargs = b, {**BATCH, **kwargs}
        self.result = self.error = None
        self.start()

    def run(self):
        try:
            self.result = self.b.generate(**self.kwargs)
        except BaseException as exc:  # noqa: BLE001
            self.error = exc

    def done(self):
        self.join(10)
        assert not self.is_alive()
        if self.error is not None:
            raise self.error
        return self.result


def _payloads(rig):
    return [p for s in rig.servers for p in s.payloads]


def _step(
    b,
    n,
    total = 4,
):
    b._on_log(f"  |====>     | {n}/{total} - 1.00it/s")


def _warm(monkeypatch, tmp_path, **kwargs):
    b, rig = _auto_load(monkeypatch, tmp_path, **kwargs)
    first = _start(b, "warm0")
    rig.wait(lambda: len(rig.entered) == 1)
    second = _start(b, "warm1")
    rig.wait(lambda: len(rig.entered) == 2)
    rig.gate.release(2)
    first.join(5), second.join(5)
    assert first.error is None and second.error is None
    rig.entered.clear()
    for server in rig.servers:
        server.payloads.clear()
    return b, rig


@pytest.mark.parametrize("seed", [7, 0, -3, (1 << 63) - 2, None])
def test_four_pictures_use_both_servers_with_one_servers_seeds(monkeypatch, tmp_path, seed):
    monkeypatch.setenv("UNSLOTH_SD_CPP_BATCH_SPLIT", "0")
    (tmp_path / "one").mkdir()
    ref, ref_rig = _warm(monkeypatch, tmp_path / "one")
    ref_rig.gate.release(4)
    want = ref.generate(**{**BATCH, "seed": seed}, batch_size = 4)
    assert len(ref_rig.servers) == 2 and len(_payloads(ref_rig)) == 1
    monkeypatch.delenv("UNSLOTH_SD_CPP_BATCH_SPLIT")

    b, rig = _warm(monkeypatch, tmp_path)
    call = _Batch(b, batch_size = 4, seed = seed)
    rig.wait(lambda: len(rig.entered) == 2)
    assert {s for s, _p in rig.entered} == set(rig.servers)
    rig.gate.release(4)
    out = call.done()
    assert len(out["images"]) == 4 and all(s.payloads for s in rig.servers)
    if seed is None:
        assert out["seeds"] == [out["seed"] + i for i in range(4)] and out["seed"] < 1 << 53
    else:
        assert {k: v for k, v in out.items() if k != "images"} == {
            k: v for k, v in want.items() if k != "images"
        }
    assert sorted(p["seed"] for p in _payloads(rig)) == sorted(out["seeds"])
    assert {p["batch_count"] for p in _payloads(rig)} == {1}
    assert b._replicas._splits == [] and b.generate_progress()["active"] is False


def test_pictures_come_back_in_seed_order(monkeypatch, tmp_path):
    b, rig = _warm(monkeypatch, tmp_path)
    delays = {7: 0.3, 8: 0.0, 9: 0.2, 10: 0.0}

    def impl(real):
        def run(**kwargs):
            time.sleep(delays[kwargs["seed"]])
            return {
                "images": [f"img{kwargs['seed']}"],
                "seeds": [kwargs["seed"]],
                "seed": kwargs["seed"],
            }

        return run

    for backend in (b, *b._replica_backends()):
        monkeypatch.setattr(backend, "_generate_impl", impl(backend))
    out = b.generate(**BATCH, batch_size = 4)
    assert out == {"images": ["img7", "img8", "img9", "img10"], "seeds": [7, 8, 9, 10], "seed": 7}


def _early(
    monkeypatch,
    tmp_path,
    fail = None,
):
    """Picture 8 takes longest; returns (error, [(index, seed)] in saving order)."""
    from core.inference import finished_images as fi

    b, _rig = _warm(monkeypatch, tmp_path)
    late, saved = threading.Event(), []

    def run(**kwargs):
        seed = kwargs["seed"]
        if seed == 8:
            assert late.wait(10)
        if seed == 10:
            late.set()
            if fail is not None:
                fail(b)
        return {"images": [f"img{seed}"], "seeds": [seed], "seed": seed}

    for backend in (b, *b._replica_backends()):
        monkeypatch.setattr(backend, "_generate_impl", run)

    def save(result, indices, _seconds):
        assert result["seed"] == 7
        for i in indices:
            assert result["images"][i] == f"img{result['seeds'][i]}"
            saved.append((i, result["seeds"][i]))
            yield {"id": str(i)}

    finished, error = fi.FinishedImages(save, None), None
    with fi.collecting(finished):
        try:
            out = b.generate(**BATCH, batch_size = 4)
            assert out["seeds"] == [7, 8, 9, 10]
        except RuntimeError as exc:
            error = str(exc)
    finished.wait()
    return error, saved


def test_two_cards_hand_over_finished_pictures_in_seed_order(monkeypatch, tmp_path):
    # The request itself saves the last one.
    assert _early(monkeypatch, tmp_path) == (None, [(0, 7), (1, 8), (2, 9)])


def test_a_stop_on_two_cards_keeps_the_finished_pictures(monkeypatch, tmp_path):
    error, saved = _early(monkeypatch, tmp_path, fail = lambda b: b.cancel_generate())
    assert error == bk.DIFFUSION_CANCELLED_MSG and saved == [(0, 7), (1, 8), (2, 9), (3, 10)]


def test_a_failed_picture_does_not_lose_a_later_one_from_the_other_card(monkeypatch, tmp_path):
    from core.inference import finished_images as fi

    b, _rig = _warm(monkeypatch, tmp_path)
    later, saved = threading.Event(), []

    def run(**kwargs):
        seed = kwargs["seed"]
        if seed == 8:
            assert later.wait(10)
            raise RuntimeError("sd-server exited unexpectedly")
        if seed == 10:
            later.set()
        return {"images": [f"img{seed}"], "seeds": [seed], "seed": seed}

    for backend in (b, *b._replica_backends()):
        monkeypatch.setattr(backend, "_generate_impl", run)

    def save(result, indices, _seconds):
        for i in indices:
            assert result["images"][i] == f"img{result['seeds'][i]}"
            saved.append((i, result["seeds"][i]))
            yield {"id": str(i)}

    finished = fi.FinishedImages(save, None)
    with fi.collecting(finished), pytest.raises(RuntimeError, match = "exited unexpectedly"):
        b.generate(**BATCH, batch_size = 4)
    finished.wait()
    assert saved == [(0, 7), (2, 9), (3, 10)]


def test_a_cold_batch_starts_the_second_server_at_the_first_step(monkeypatch, tmp_path):
    b, rig = _auto_load(monkeypatch, tmp_path)
    rig.start_delay = 0.5
    call = _Batch(b, batch_size = 4)
    rig.wait(lambda: len(rig.entered) == 1)
    time.sleep(0.4)
    assert len(rig.servers) == 1  # nothing has been sampled: the request may still be refused
    _step(b, 1)
    rig.wait(lambda: len(rig.servers) == 2)
    rig.gate.release(1)
    rig.wait(lambda: len(rig.servers[0].payloads) == 1 and len(rig.entered) >= 2)
    rig.gate.release(3)
    assert call.done()["seeds"] == [7, 8, 9, 10]


def test_a_second_server_that_cannot_start_costs_nothing(monkeypatch, tmp_path):
    b, rig = _auto_load(monkeypatch, tmp_path)
    monkeypatch.setattr(b, "_start_replica", lambda *a: (_ for _ in ()).throw(RuntimeError("no")))
    call = _Batch(b, batch_size = 3)
    rig.wait(lambda: len(rig.entered) == 1)
    _step(b, 1)
    rig.wait(lambda: b.status()["replicas"]["cards"][1]["status"] in ("dead", "failed"))
    rig.gate.release(3)
    assert call.done()["seeds"] == [7, 8, 9]
    rig.gate.release(2)
    before = len(_payloads(rig))
    assert len(b.generate(**BATCH, batch_size = 2)["images"]) == 2
    assert len(_payloads(rig)) == before + 1


def test_a_host_too_small_for_two_servers_keeps_one_request(monkeypatch, tmp_path):
    room = [100_000]
    b, rig = _auto_load(monkeypatch, tmp_path, host_room = lambda: room[0])
    assert b._replicas is not None
    room[0] = 1_000
    rig.gate.release(1)
    out = b.generate(**BATCH, batch_size = 4)
    assert out["seeds"] == [7, 8, 9, 10] and len(rig.servers) == 1
    assert [p["batch_count"] for p in _payloads(rig)] == [4]


@pytest.mark.parametrize(
    "extra",
    [
        {"init_image": "x", "workflow": "img2img"},
        {"reference_images": ["x"]},
        {"prompts": ["a", "b"]},
        {"controlnet": ("a", "b", "c", 1.0, 0.0, 1.0)},
    ],
)
def test_conditioned_requests_keep_todays_path(monkeypatch, tmp_path, extra):
    b, rig = _warm(monkeypatch, tmp_path)
    with pytest.raises(ValueError):
        b.generate(**{**BATCH, **extra}, batch_size = 2)
    assert rig.entered == [] and b._replicas._splits == []
    assert sys.modules["core.inference.sd_cpp_replicas"].split_size({**extra, "batch_size": 2}) == 0


def test_a_refused_request_raises_todays_error_once(monkeypatch, tmp_path):
    b, rig = _auto_load(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match = "width and height"):
        b.generate(**{**BATCH, "width": None}, batch_size = 4)
    assert len(rig.servers) == 1 and rig.entered == [] and b._replicas._splits == []


@pytest.mark.parametrize("how", ["button", "ticket"])
def test_stop_ends_every_part(monkeypatch, tmp_path, how):
    from core.inference.generation_ticket import GenerationTicket, generation_ticket

    b, rig = _warm(monkeypatch, tmp_path)
    ticket = GenerationTicket()
    errors = []

    def run():
        with generation_ticket(ticket):
            try:
                b.generate(**BATCH, batch_size = 6)
            except RuntimeError as exc:
                errors.append(str(exc))

    thread = threading.Thread(target = run, daemon = True)
    thread.start()
    rig.wait(lambda: len(rig.entered) == 2)
    assert b._replicas.has_waiting_account("nobody") is False
    assert b.cancel_generate() if how == "button" else ticket.stop()
    thread.join(5)
    assert errors == [bk.DIFFUSION_CANCELLED_MSG] and len(rig.entered) == 2
    assert b.generation_in_flight() is False if hasattr(b, "generation_in_flight") else True
    rig.gate.release(1)
    assert len(b.generate(**BATCH)["images"]) == 1


def test_stop_of_another_account_leaves_the_batch_alone(monkeypatch, tmp_path):
    b, rig = _warm(monkeypatch, tmp_path)
    call = _Batch(b, batch_size = 4)
    rig.wait(lambda: len(rig.entered) == 2)
    split = b._replicas._splits[0]
    split.account = "alice"
    assert b._replicas.cancel_waiting("bob") is False
    assert b._replicas.has_waiting_account("alice") and b._replicas.has_foreign_waiting("bob")
    rig.gate.release(4)
    assert call.done()["seeds"] == [7, 8, 9, 10]


def test_progress_of_a_split_is_only_its_own_accounts(monkeypatch, tmp_path):
    from utils.account_context import AccountContext, run_as

    alice, bob = AccountContext("a" * 32, "alice"), AccountContext("b" * 32, "bob")
    b, rig = _auto_load(monkeypatch, tmp_path)
    done = []

    def ask(account, name, n):
        def call():
            done.append((name, b.generate(**{**BATCH, "prompt": name}, batch_size = n)))

        thread = threading.Thread(target = run_as, args = (account, call), daemon = True)
        thread.start()
        return thread

    # One server so far: bob's picture takes its turn between two of alice's.
    first = ask(alice, "alice", 4)
    rig.wait(lambda: len(rig.entered) == 1)
    assert run_as(alice, b.generate_progress)["total_steps"] == 16
    monkeypatch.setattr(b._replicas, "_spawn_planned_locked", lambda: None)
    second = ask(bob, "bob", 1)
    rig.wait(lambda: len(b._replicas._line) == 1)
    rig.gate.release(1)
    rig.wait(lambda: len(rig.entered) == 2)
    assert rig.entered[1][1] == "bob"
    _step(b, 2)
    assert run_as(alice, b.generate_progress)["total_steps"] == 16
    mine = run_as(bob, b.generate_progress)
    assert (mine["step"], mine["total_steps"]) == (2, 4)
    rig.gate.release(8)
    first.join(10), second.join(10)
    seeds = {name: out["seeds"] for name, out in done}
    assert seeds == {"alice": [7, 8, 9, 10], "bob": [7]}


def test_a_second_server_that_dies_mid_part_loses_no_picture(monkeypatch, tmp_path):
    b, rig = _warm(monkeypatch, tmp_path)
    rig.fail_on[1] = RuntimeError(
        "sd-server connection lost during img_gen poll (process exited, code -9)"
    )
    call = _Batch(b, batch_size = 4)
    rig.wait(lambda: b.status()["replicas"]["cards"][1]["status"] == "dead")
    rig.gate.release(4)
    assert call.done()["seeds"] == [7, 8, 9, 10]
    assert sorted(p["seed"] for p in rig.servers[0].payloads) == [7, 8, 9, 10]
    assert b.status()["replicas"]["failovers"] == 1


def test_a_primary_that_restarts_finishes_the_batch_alone(monkeypatch, tmp_path):
    b, rig = _warm(monkeypatch, tmp_path)
    call = _Batch(b, batch_size = 4)
    rig.wait(lambda: len(rig.entered) == 2)
    with b._lock:  # what _hand_over_replacement does once the primary runs under a new placement
        b._retire_replicas_locked()
    rig.wait(lambda: rig.servers[1].stopped)
    rig.gate.release(8)
    assert call.done()["seeds"] == [7, 8, 9, 10]
    assert sorted(p["seed"] for p in rig.servers[0].payloads) == [7, 8, 9, 10]


def test_unload_ends_the_batch(monkeypatch, tmp_path):
    b, rig = _warm(monkeypatch, tmp_path)
    call = _Batch(b, batch_size = 6)
    rig.wait(lambda: len(rig.entered) == 2)
    b.unload()
    with pytest.raises(RuntimeError, match = "(?i)cancel"):
        call.done()
    assert len(rig.entered) == 2 and all(s.stopped for s in rig.servers)


def test_progress_counts_every_picture_and_never_goes_back(monkeypatch, tmp_path):
    b, rig = _warm(monkeypatch, tmp_path)
    call = _Batch(b, batch_size = 4)
    rig.wait(lambda: len(rig.entered) == 2)
    (lane,) = b._replica_backends()
    seen = [b.generate_progress()]
    for backend, n in ((b, 1), (lane, 1), (b, 2), (lane, 2), (b, 3)):
        _step(backend, n)
        seen.append(b.generate_progress())
    assert {p["total_steps"] for p in seen} == {16} and all(p["active"] for p in seen)
    assert [p["step"] for p in seen] == [0, 1, 2, 3, 4, 5]
    # A bar first read late still counts from the first step that ran.
    since = min(b._gen.first_step_at, lane._gen.first_step_at)
    assert b._replicas._splits[0].first_step_at == since and seen[-1]["eta_seconds"] is not None
    rig.gate.release(1)  # one part ends, its last step was never printed
    rig.wait(lambda: len(rig.entered) == 3)
    steps = b.generate_progress()["step"]
    assert steps >= 5
    rig.gate.release(3)
    call.done()
    assert b.generate_progress()["active"] is False


def test_a_split_shows_the_previews_of_both_servers(monkeypatch, tmp_path):
    backend, rig = _warm(monkeypatch, tmp_path)
    call = _Batch(backend, batch_size = 4, live_preview = True)
    rig.wait(lambda: len(rig.entered) == 2)
    servers = (backend, *backend._replica_backends())
    for server in servers:
        _step(server, 1)
    assert backend.generate_progress()["preview"] is None
    seen = []
    for server, name in zip((*servers, servers[0]), ("one", "two", "three")):
        server._on_preview({"b64_json": name})
        shown = backend.generate_progress()
        seen.append((shown["preview"].partition(",")[2], shown["preview_seq"]))
        assert backend.generate_progress()["preview_seq"] == shown["preview_seq"]
    assert seen == [("one", 1), ("two", 2), ("three", 3)]
    rig.gate.release(6)
    call.done()


def test_another_user_waits_for_one_picture_at_most(monkeypatch, tmp_path):
    b, rig = _warm(monkeypatch, tmp_path)
    call = _Batch(b, batch_size = 6)
    rig.wait(lambda: len(rig.entered) == 2)
    other = _start(b, "other")
    rig.wait(lambda: b.status()["replicas"]["waiting"] == 1)
    rig.gate.release(1)
    rig.wait(lambda: len(rig.entered) >= 3)
    assert rig.entered[2][1] == "other"
    rig.gate.release(6)
    other.join(5)
    assert other.error is None and call.done()["seeds"] == list(range(7, 13))


def test_lora_and_hires_reach_every_part(monkeypatch, tmp_path):
    b, _rig = _warm(monkeypatch, tmp_path)
    seen = []

    def impl(**kwargs):
        seen.append(kwargs)
        return {"images": ["i"], "seeds": [kwargs["seed"]], "seed": kwargs["seed"], "hires": "h"}

    for backend in (b, *b._replica_backends()):
        monkeypatch.setattr(backend, "_generate_impl", impl)
    hires = object()
    out = b.generate(**BATCH, batch_size = 3, loras = [("a", 0.5)], hires = hires, guidance = 2.0)
    assert out["hires"] == "h" and len(seen) == 3
    for kwargs in seen:
        assert kwargs["loras"] == [("a", 0.5)] and kwargs["hires"] is hires
        assert kwargs["guidance"] == 2.0 and kwargs["batch_size"] == 1


def test_one_picture_never_splits(monkeypatch, tmp_path):
    b, rig = _auto_load(monkeypatch, tmp_path)
    rig.gate.release(1)
    monkeypatch.setattr(
        b._replicas, "_split_servers", lambda: pytest.fail("priced for one picture")
    )
    assert len(b.generate(**BATCH, batch_size = 1)["images"]) == 1
    assert len(rig.servers) == 1
