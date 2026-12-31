# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Image card replicas (diffusers engine) on fake two-card hosts, with fake replica processes."""

from __future__ import annotations

import contextlib
import importlib
import tempfile
import threading
import time
from pathlib import Path
import types

import pytest

torch = pytest.importorskip("torch")


def _cr():
    return importlib.import_module("core.inference.diffusion_card_replicas")


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch, tmp_path):
    monkeypatch.delenv("UNSLOTH_STUDIO_IMAGE_REPLICAS", raising = False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising = False)
    cr = _cr()
    monkeypatch.setattr(cr, "_store_path", lambda: tmp_path / "image_card_replicas.json")


def _selection(
    primary = 0,
    secondaries = (1,),
    automatic = True,
):
    from core.inference.diffusion_multigpu import MultiGpuSelection
    return MultiGpuSelection(primary, tuple(secondaries), automatic = automatic)


SIG = lambda ordinals: [["NVIDIA GeForce RTX 4060 Ti", 16380] for _ in ordinals]  # noqa: E731
KLEIN = {"repo_id": "black-forest-labs/flux-3-image-klein", "transformer_quant": "int8"}


def test_companion_split_whose_parts_fit_one_card_is_eligible():
    # Measured: FLUX.3 klein INT8 on 2x RTX 4060 Ti 16 GB (Dec 9).
    v = _cr().price_one_card(
        "companion_split", {0: 7600, 1: 4900}, {0: 16380, 1: 16380}, lambda t: 1536
    )
    assert (
        v.eligible
        and v.need_mib == 7600 + 4900 + _cr().PROCESS_CONTEXT_MIB
        and v.limit_mib == 16380 - 1536
    )


def test_split_that_needs_both_cards_is_not_eligible():
    v = _cr().price_one_card(
        "companion_split", {0: 10800, 1: 8900}, {0: 16380, 1: 16380}, lambda t: 1536
    )
    assert not v.eligible and "would need" in v.reason


@pytest.mark.parametrize("chosen", ["cfg_replica", "layer_split", "offload", None])
def test_a_per_request_denoiser_split_or_an_offloaded_card_is_never_eligible(chosen):
    v = _cr().price_one_card(chosen, {0: 2000}, {0: 24000, 1: 24000}, lambda t: 1536)
    assert not v.eligible


def test_verdict_round_trips_through_the_store():
    cr = _cr()
    v = cr.price_one_card("one_card", {0: 5000}, {0: 16380, 1: 16380}, lambda t: 1536)
    cr.write_verdict("k", v)
    back = cr.read_verdict("k")
    assert back is not None and back.eligible and back.need_mib == v.need_mib
    assert cr.read_verdict("other") is None


def test_measure_verdict_reads_each_used_card(monkeypatch):
    cr = _cr()
    import torch

    peaks = {0: 7600 << 20, 1: 4900 << 20}
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda o: peaks[int(o)])
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda o: types.SimpleNamespace(total_memory = 16380 << 20, name = "fake"),
    )
    monkeypatch.setattr(cr, "card_reserve_mib", lambda total: 1536)
    decision = types.SimpleNamespace(chosen = "companion_split", primary = 0)
    v = cr.measure_verdict(object(), lambda p: decision, lambda p: {"secondary": "cuda:1"})
    assert v.eligible and v.need_mib == 7600 + 4900 + cr.PROCESS_CONTEXT_MIB


def test_measure_verdict_ignores_a_smaller_card_no_replica_uses(monkeypatch):
    cr = _cr()
    import torch

    totals = {0: 24564, 1: 24564, 2: 8188}
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda o: 12000 << 20)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda o: types.SimpleNamespace(total_memory = totals[int(o)] << 20, name = "fake"),
    )
    monkeypatch.setattr(cr, "card_reserve_mib", lambda total: 1536)
    decision = types.SimpleNamespace(chosen = "one_card", primary = 0)
    v = cr.measure_verdict(object(), lambda p: decision, lambda p: {}, (0, 1))
    assert v.eligible and v.limit_mib == 24564 - 1536


def _plan(
    selection,
    verdict = None,
    kept = False,
    args = KLEIN,
):
    return _cr().plan_for_load(
        args,
        selection,
        kept_loaded = kept,
        same_model = lambda s: tuple(s.secondaries),
        signature = SIG,
        verdict_of = lambda key: verdict,
    )


def test_no_verdict_keeps_automatic_placement_and_measures():
    plan, key, _note = _plan(_selection())
    assert plan is None and key


def test_an_eligible_verdict_plans_a_one_card_primary_and_a_copy_per_other_card():
    v = _cr().Verdict(True, "fits", "companion_split", 13268, 14844)
    plan, key, note = _plan(_selection(), v)
    assert key is None and plan.primary == 0 and plan.cards == (1,) and plan.need_mib == 13268
    assert plan.drop_split and "one pipeline per card" in note


def test_an_ineligible_verdict_keeps_automatic_placement_without_measuring_again():
    plan, key, note = _plan(_selection(), _cr().Verdict(False, "too big", "companion_split"))
    assert plan is None and key is None and "too big" in note


@pytest.mark.parametrize(
    "selection, kept",
    [
        (None, False),
        (_selection(secondaries = ()), False),
        (_selection(automatic = False), False),
        (_selection(), True),
    ],
)
def test_one_card_hosts_explicit_cards_and_kept_models_never_plan(selection, kept):
    plan, key, _ = _plan(selection, _cr().Verdict(True, "fits", "one_card", 1, 2), kept = kept)
    assert plan is None and key is None


def test_kill_switch_and_force(monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_IMAGE_REPLICAS", "off")
    assert _plan(_selection(), _cr().Verdict(True, "fits", "one_card", 1, 2)) == (None, None, None)
    monkeypatch.setenv("UNSLOTH_STUDIO_IMAGE_REPLICAS", "on")
    plan, _key, _ = _plan(_selection(), None)
    assert plan is not None and plan.cards == (1,)


def test_the_verdict_key_follows_the_build_and_the_cards():
    cr = _cr()
    a = cr.load_key(KLEIN, SIG((0, 1)))
    assert a == cr.load_key({**KLEIN, "hf_token": "x", "display_repo_id": "y"}, SIG((0, 1)))
    assert a != cr.load_key({**KLEIN, "transformer_quant": "fp8"}, SIG((0, 1)))
    assert a != cr.load_key(KLEIN, [["NVIDIA GeForce RTX 3090", 24576]] * 2)


def test_child_load_drops_the_parents_card_choice_and_never_downloads():
    out = _cr().child_load_kwargs(
        {**KLEIN, "gpu_ids": [0, 1], "gpu_ordinal": 0, "_load_token": 3, "on_load_ready": print}
    )
    assert out == {**KLEIN, "local_files_only": True}


@pytest.mark.parametrize(
    "kwargs, ok",
    [
        ({"prompt": "a"}, True),
        ({"prompt": "a", "loras": [("x", 0.0)]}, True),
        ({"prompt": "a", "loras": [("x", 0.8)]}, False),
        ({"prompt": "a", "init_image": "b64"}, False),
        ({"prompt": "a", "reference_images": ["b64"]}, False),
        ({"prompt": "a", "upscale": 2.0}, False),
        ({"prompt": "a", "upscale": 1.0}, True),
        ({"prompt": "a", "hires": object()}, False),
    ],
)
def test_only_plain_text_to_image_goes_to_a_replica(kwargs, ok):
    assert _cr().replica_serves(kwargs) is ok


class _Rig:
    """A primary and fake replica processes whose renders block until the test releases them."""

    def __init__(
        self,
        cr,
        monkeypatch,
        fail_replica = None,
    ):
        self.cr = cr
        self.entered: list = []
        self.gates = {"primary": threading.Semaphore(0), "replica": threading.Semaphore(0)}
        self.started = 0
        self.fail_replica = fail_replica
        rig = self

        class FakeServer:
            ordinal = 1

            def __init__(self):
                self.alive = True

            def is_alive(self):
                return self.alive

            def stop(self):
                self.alive = False

        class FakeLane:
            def __init__(self, server):
                self.server = server
                self._generate_lock = threading.Lock()
                self._active_generate_cancel = None
                self.renders = 0

            def _generate_impl(self, **kw):
                rig.entered.append(("replica", kw["prompt"]))
                rig.gates["replica"].acquire()
                if rig.fail_replica is not None:
                    raise rig.fail_replica
                self.renders += 1
                return {"images": [kw["prompt"]], "image_card": "cuda:1"}

        real_start = cr._PrimaryOwner._start_replica

        def start(owner, pool, lane, mmap):
            if owner._free_card is not None:
                with pool.hold_primary():
                    moved = owner._free_card(lane.ordinal)
                pool.note_collapsed(lane.ordinal, moved)
            rig.started += 1
            server = FakeServer()
            assert pool.publish_server(lane, server)
            return FakeLane(server)

        monkeypatch.setattr(cr._PrimaryOwner, "_start_replica", start)
        monkeypatch.setattr(
            cr.ImageReplicaPool,
            "_price_lane",
            lambda self, lane, room: cr.ReplicaPrice(lane.ordinal, True, reason = "fake"),
        )

    def primary(self, **kw):
        self.entered.append(("primary", kw["prompt"]))
        self.gates["primary"].acquire()
        return {"images": [kw["prompt"]], "image_card": "cuda:0"}

    def pool(self, free_card = False):
        plan = self.cr.ReplicaLoadPlan(0, (1,), "auto", "test plan")
        return self.cr.ImageReplicaPool(
            self.primary, object(), plan, KLEIN, 1, free_card = self.free_card if free_card else None
        )

    def free_card(self, ordinal):
        self.entered.append(("free_card", ordinal))
        return ["text_encoder", "vae"]


def _submit(pool, results, **kw):
    t = threading.Thread(target = lambda: results.append(pool.run_request(kw)), daemon = True)
    t.start()
    return t


def _until(cond, timeout = 5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_one_request_at_a_time_never_starts_a_replica(monkeypatch):
    rig = _Rig(_cr(), monkeypatch)
    pool = rig.pool()
    out: list = []
    for i in range(3):
        rig.gates["primary"].release()
        _submit(pool, out, prompt = f"p{i}").join(5)
    assert [o["image_card"] for o in out] == ["cuda:0"] * 3 and rig.started == 0
    assert pool.describe()["servers"] == 1


def test_a_waiting_request_starts_a_replica_and_renders_there(monkeypatch):
    rig = _Rig(_cr(), monkeypatch)
    pool = rig.pool()
    out: list = []
    a = _submit(pool, out, prompt = "a")
    assert _until(lambda: ("primary", "a") in rig.entered)
    b = _submit(pool, out, prompt = "b")
    assert _until(lambda: ("replica", "b") in rig.entered)
    rig.gates["replica"].release()
    b.join(5)
    rig.gates["primary"].release()
    a.join(5)
    assert sorted(o["image_card"] for o in out) == ["cuda:0", "cuda:1"] and rig.started == 1
    d = pool.describe()
    assert d["active"] and d["servers"] == 2 and d["renders"]["cuda:1"] == 1


def test_fifo_a_conditioned_head_keeps_its_place_and_waits_for_the_primary(monkeypatch):
    rig = _Rig(_cr(), monkeypatch)
    pool = rig.pool()
    out: list = []
    a = _submit(pool, out, prompt = "a")
    assert _until(lambda: ("primary", "a") in rig.entered)
    warm = _submit(pool, out, prompt = "warm")
    assert _until(lambda: ("replica", "warm") in rig.entered)
    rig.gates["replica"].release()
    warm.join(5)
    edit = _submit(pool, out, prompt = "edit", init_image = "b64")
    time.sleep(0.2)
    plain = _submit(pool, out, prompt = "plain")
    time.sleep(0.3)
    # the replica is free, but the plain request is behind the edit, which only the primary serves
    assert ("replica", "plain") not in rig.entered and ("primary", "edit") not in rig.entered
    rig.gates["primary"].release()
    a.join(5)
    assert _until(lambda: ("primary", "edit") in rig.entered)
    assert _until(lambda: ("replica", "plain") in rig.entered)
    rig.gates["replica"].release()
    rig.gates["primary"].release()
    edit.join(5)
    plain.join(5)
    assert len(out) == 4


def test_a_failing_replica_is_retired_and_its_request_renders_on_the_primary(monkeypatch):
    cr = _cr()
    rig = _Rig(cr, monkeypatch, fail_replica = cr.ReplicaFailure("CUDA out of memory"))
    pool = rig.pool()
    out: list = []
    a = _submit(pool, out, prompt = "a")
    assert _until(lambda: ("primary", "a") in rig.entered)
    b = _submit(pool, out, prompt = "b")
    assert _until(lambda: ("replica", "b") in rig.entered)
    rig.gates["replica"].release()
    rig.gates["primary"].release()
    a.join(5)
    rig.gates["primary"].release()
    b.join(5)
    assert [o["images"][0] for o in out if o["image_card"] == "cuda:0"] == ["a", "b"]
    d = pool.describe()
    assert d["failovers"] == 1 and d["cards"][1]["status"] == "dead" and d["servers"] == 1


def test_a_request_error_on_a_healthy_replica_is_not_retried(monkeypatch):
    rig = _Rig(_cr(), monkeypatch, fail_replica = ValueError("bad size"))
    pool = rig.pool()
    out: list = []
    errors: list = []
    a = _submit(pool, out, prompt = "a")
    assert _until(lambda: ("primary", "a") in rig.entered)

    def run_b():
        try:
            pool.run_request({"prompt": "b"})
        except ValueError as exc:
            errors.append(exc)

    b = threading.Thread(target = run_b, daemon = True)
    b.start()
    assert _until(lambda: ("replica", "b") in rig.entered)
    rig.gates["replica"].release()
    b.join(5)
    rig.gates["primary"].release()
    a.join(5)
    assert len(errors) == 1 and pool.describe()["failovers"] == 0


def _backend_stub(
    plan = None,
    measure_key = None,
    token = 7,
):
    from core.inference.diffusion import DiffusionBackend

    cr = _cr()
    b = types.SimpleNamespace(
        _card_replicas_lock = threading.Lock(),
        _card_replica_pool = None,
        _card_replicas_next = cr.LoadReplicas(
            token = token, child_kwargs = dict(KLEIN), plan = plan, measure_key = measure_key
        )
        if (plan is not None or measure_key is not None)
        else None,
        _load_token = token,
        _loading = None,
        _state = types.SimpleNamespace(pipe = object()),
        _generation_cancel_lock = threading.Lock(),
        _replica_generate_cancels = {},
    )
    for name in (
        "_live_card_replica_pool",
        "_note_card_replica_measure",
        "_card_replicas_status",
        "_stop_card_replicas",
        "card_replicas_serving",
        "_multi_gpu_status",
        "_plan_card_replicas",
        "_free_card_for_replica",
        "_restore_card_after_replica",
        "_open_card_replica_measure",
        "_track_replica_cancel",
    ):
        setattr(b, name, types.MethodType(getattr(DiffusionBackend, name), b))
    return b


def test_without_a_plan_generate_is_the_same_call():
    from core.inference import diffusion as d

    calls: list = []
    sentinel = {"images": ["px"]}

    def generate(self, **kw):
        calls.append(kw)
        return sentinel

    wrapped = d._card_replica_dispatch(generate)
    b = _backend_stub()
    assert wrapped(b, prompt = "a", seed = 1) is sentinel and calls == [{"prompt": "a", "seed": 1}]
    assert b._card_replica_pool is None and not b.card_replicas_serving()


def test_dispatch_keeps_generates_signature():
    import inspect

    from core.inference.diffusion import DiffusionBackend

    params = inspect.signature(DiffusionBackend.generate).parameters
    assert "prompt" in params and "live_preview" in params and "hires" in params


def test_a_planned_load_routes_through_the_line(monkeypatch):
    from core.inference import diffusion as d

    cr = _cr()
    rig = _Rig(cr, monkeypatch)
    plan = cr.ReplicaLoadPlan(0, (1,), "auto", "test plan")

    def generate(self, **kw):
        return rig.primary(**kw)

    wrapped = d._card_replica_dispatch(generate)
    b = _backend_stub(plan = plan)
    out: list = []
    rig.gates["primary"].release()
    t = threading.Thread(target = lambda: out.append(wrapped(b, prompt = "a")), daemon = True)
    t.start()
    t.join(5)
    assert out[0]["image_card"] == "cuda:0" and b._card_replica_pool is not None
    assert b.card_replicas_serving()
    status = b._multi_gpu_status(object())
    assert status["replicas"]["summary"] == "test plan" and status["replicas"]["servers"] == 1
    b._stop_card_replicas()
    assert b._card_replica_pool is None


@pytest.mark.parametrize("status", ["refused", "dead"])
def test_a_plan_whose_every_replica_failed_lets_requests_coalesce_again(status):
    cr = _cr()
    plan = cr.ReplicaLoadPlan(0, (1,), "auto", "test plan")
    b = _backend_stub(plan = plan)
    assert b.card_replicas_serving()
    pool = b._live_card_replica_pool(lambda **kw: kw)
    assert pool is not None and b.card_replicas_serving()
    for lane_status in ("spawning", "ready"):
        pool.lanes[0].status = lane_status
        assert b.card_replicas_serving(), lane_status
    pool.lanes[0].status = status
    assert not b.card_replicas_serving()
    b._stop_card_replicas()


def test_a_measured_load_stores_its_verdict_once(monkeypatch):
    cr = _cr()
    b = _backend_stub(measure_key = "k1")
    seen: list = []

    def measure(
        pipe,
        chosen_of,
        placed_of,
        eligible = (),
    ):
        seen.append(pipe)
        return cr.Verdict(True, "fits", "companion_split", 13000, 14844)

    monkeypatch.setattr(cr, "measure_verdict", measure)
    b._note_card_replica_measure()
    b._note_card_replica_measure()
    assert len(seen) == 1 and cr.read_verdict("k1").eligible
    assert b._multi_gpu_status(object())["replicas"]["measured"]["eligible"]


def test_an_engaged_plan_keeps_automatic_placement_at_load(monkeypatch):
    from core.inference import diffusion_multigpu as mg
    from core.inference import diffusion as d

    cr = _cr()
    monkeypatch.setattr(mg, "automatic_selection", lambda primary: _selection())
    monkeypatch.setattr(mg, "models_kept_loaded", lambda: False)
    monkeypatch.setattr(mg, "same_model_secondaries", lambda s, logger = None: (1,))
    monkeypatch.setattr(
        d, "resolve_diffusion_device_target", lambda: types.SimpleNamespace(device = "cuda")
    )
    monkeypatch.setattr(cr, "_card_signature", SIG)
    real_plan = cr.plan_for_load
    monkeypatch.setattr(cr, "plan_for_load", lambda *a, **k: real_plan(*a, signature = SIG, **k))
    b = _backend_stub()
    record, ordinals = b._plan_card_replicas(dict(KLEIN), 0, mg.AUTOMATIC_ORDINALS)
    assert ordinals == mg.AUTOMATIC_ORDINALS and record.plan is None and record.measure_key
    assert record.measure_cards == (0, 1)
    cr.write_verdict(record.measure_key, cr.Verdict(True, "fits", "companion_split", 13000, 14844))
    record, ordinals = b._plan_card_replicas(dict(KLEIN), 0, mg.AUTOMATIC_ORDINALS)
    assert ordinals == mg.AUTOMATIC_ORDINALS and record.plan.cards == (1,)
    monkeypatch.setenv("UNSLOTH_STUDIO_IMAGE_REPLICAS", "off")
    assert b._plan_card_replicas(dict(KLEIN), 0, mg.AUTOMATIC_ORDINALS) == (
        None,
        mg.AUTOMATIC_ORDINALS,
    )


class _FakeChildBackend:
    def __init__(self):
        self._loading = None
        self._state = None
        self._active_generate_cancel = None
        self.loaded_with = None
        self.accounts: list = []

    def begin_load(self, **kw):
        from utils.hf_cache_settings import active_hf_hub_cache
        self.loaded_with, self.read_from = kw, active_hf_hub_cache()
        self._state = object()

    def status(self):
        return {"repo_id": self.loaded_with["repo_id"], "family": "flux.3-klein"}

    def generate(self, **kw):
        from utils.account_context import current_account_id

        self.accounts.append(current_account_id())
        cancel = threading.Event()
        self._active_generate_cancel = cancel
        try:
            if kw.get("prompt") == "slow":
                if not cancel.wait(5):
                    raise AssertionError("never cancelled")
                from core.inference.diffusion_families import DIFFUSION_CANCELLED_MSG
                raise RuntimeError(DIFFUSION_CANCELLED_MSG)
            if kw.get("prompt") == "oom":
                raise RuntimeError("CUDA out of memory")
            if kw.get("prompt") == "bad":
                raise ValueError("width must be a multiple of 16")
            return {
                "images": [f"img:{kw['prompt']}:{kw.get('seed')}"],
                "live_preview": kw.get("live_preview"),
            }
        finally:
            self._active_generate_cancel = None


def test_a_cancel_before_the_child_render_binds_its_event_still_stops_it(monkeypatch):
    from multiprocessing import Pipe

    from core.inference import diffusion as d
    from core.inference import diffusion_replica_worker as worker
    from core.inference.generation_ticket import bind_generation_cancel

    go = threading.Event()

    class Backend:
        _loading, _state, _active_generate_cancel = None, object(), None

        def begin_load(self, **kw):
            pass

        def status(self):
            return {}

        def generate(self, **kw):
            go.wait(5)
            cancel = threading.Event()
            bind_generation_cancel(cancel)
            if cancel.wait(0.5):
                raise RuntimeError("cancelled")
            return {"images": ["late"]}

    parent, child = Pipe()
    monkeypatch.setattr(worker, "_connect", lambda: child)
    monkeypatch.setattr(d, "get_diffusion_backend", lambda: Backend())
    t = threading.Thread(target = worker.main, daemon = True)
    t.start()
    parent.send(("load", {}))
    assert parent.recv()[0] == "loaded"
    parent.send(("generate", {}, None))
    parent.send(("cancel",))
    time.sleep(0.3)
    go.set()
    assert parent.poll(5)
    assert parent.recv()[0] == "err"
    parent.send(("stop",))
    t.join(5)


def test_replica_process_protocol_end_to_end(monkeypatch):
    """The real worker loop and ReplicaProcess over a real local connection; the process boundary and backend are fakes."""
    cr = _cr()
    from core.inference import diffusion as d
    from core.inference import diffusion_replica_worker as worker

    child = _FakeChildBackend()
    prepared: list = []
    monkeypatch.setattr(
        "utils.subprocess_compat.survive_refused_windows_libraries",
        lambda: prepared.append("refused"),
    )
    monkeypatch.setattr("utils.bnb_stand_in.install_bnb_stand_in", lambda: prepared.append("4-bit"))
    monkeypatch.setattr(d, "get_diffusion_backend", lambda: prepared.append("backend") or child)
    seen_env: dict = {}

    class FakePopen:
        pid = None
        returncode = None

        def __init__(
            self,
            args,
            env = None,
            **kw,
        ):
            seen_env.update(env or {})
            for k in (cr.WORKER_ADDRESS_ENV, cr.WORKER_KEY_ENV):
                monkeypatch.setenv(k, env[k])
            self.thread = threading.Thread(target = self._run, daemon = True)
            self.thread.start()

        def _run(self):
            self.returncode = worker.main()

        def poll(self):
            return None if self.thread.is_alive() else (self.returncode or 0)

        def wait(self, timeout = None):
            self.thread.join(timeout)
            return self.returncode

        def terminate(self):
            pass

        kill = terminate

    monkeypatch.setattr(cr.subprocess, "Popen", FakePopen)
    server = cr.ReplicaProcess(1)
    folder = Path(tempfile.gettempdir()) / "other drive" / "hub"
    with cr.media_hub_cache(folder):
        info = server.start(cr.child_load_kwargs({**KLEIN, "gpu_ordinal": 0}), lambda: False)
    # The environment keeps the Models folder, which holds what the folder lacks.
    assert child.read_from == str(folder) != seen_env["HF_HUB_CACHE"]
    assert prepared == ["refused", "4-bit", "backend"]
    assert info["repo_id"] == KLEIN["repo_id"] and child.loaded_with["local_files_only"] is True
    assert (
        seen_env["CUDA_VISIBLE_DEVICES"] == "1"
        and seen_env["UNSLOTH_STUDIO_IMAGE_REPLICAS"] == "off"
    )
    lane = cr.ReplicaLaneBackend(server, lambda: False)
    out = lane._generate_impl(prompt = "a", seed = 5, live_preview = True)
    assert (
        out["images"] == ["img:a:5"]
        and out["image_card"] == "cuda:1"
        and out["live_preview"] is False
    )
    with pytest.raises(ValueError, match = "multiple of 16"):
        lane._generate_impl(prompt = "bad")
    with pytest.raises(cr.ReplicaFailure, match = "out of memory"):
        lane._generate_impl(prompt = "oom")
    from core.inference.generation_ticket import GenerationTicket, generation_ticket

    ticket = GenerationTicket()
    errors: list = []

    def slow():
        with generation_ticket(ticket):
            try:
                lane._generate_impl(prompt = "slow")
            except RuntimeError as exc:
                errors.append(exc)

    t = threading.Thread(target = slow, daemon = True)
    t.start()
    assert _until(lambda: child._active_generate_cancel is not None)
    ticket.stop()
    t.join(5)
    from core.inference.diffusion_families import DIFFUSION_CANCELLED_MSG

    assert (
        errors
        and DIFFUSION_CANCELLED_MSG in str(errors[0])
        and not isinstance(errors[0], cr.ReplicaFailure)
    )
    assert lane._generate_impl(prompt = "after", seed = 2)["images"] == ["img:after:2"]
    from utils.account_context import AccountContext, run_as

    run_as(AccountContext("acct-7", "alice"), lambda: lane._generate_impl(prompt = "mine", seed = 3))
    assert child.accounts[-1] == "acct-7" and child.accounts[-2] == "owner"
    server.stop()
    assert not server.is_alive()


def test_the_replica_process_is_forked_from_the_process_lifetime_thread(monkeypatch):
    """Regression: a replica forked on a short-lived thread died with PDEATHSIG, so it must use the lifetime spawner."""
    cr = _cr()
    import utils.process_lifetime as pl

    used: list = []
    monkeypatch.setattr(
        pl,
        "spawn_on_lifetime_thread",
        lambda spawn: used.append(spawn) or (_ for _ in ()).throw(RuntimeError("spawned")),
    )
    with pytest.raises(RuntimeError, match = "spawned"):
        cr.ReplicaProcess(1).start({}, lambda: False)
    assert len(used) == 1


class _FakeChild:
    pid = 2**31 - 7

    def __init__(self):
        self.returncode, self.waited = None, 0

    def poll(self):
        return self.returncode

    def wait(self, timeout = None):
        self.waited += 1
        self.returncode = 0
        return 0

    def terminate(self):
        self.returncode = -15

    kill = terminate


def _fake_spawner(monkeypatch, children):
    import utils.process_lifetime as pl
    monkeypatch.setattr(pl, "adopt_pid", lambda *a, **k: None)
    monkeypatch.setattr(
        pl, "spawn_on_lifetime_thread", lambda spawn: children.append(_FakeChild()) or children[-1]
    )


def test_a_replica_stopped_before_it_spawned_never_spawns(monkeypatch):
    cr = _cr()
    children: list = []
    _fake_spawner(monkeypatch, children)
    server = cr.ReplicaProcess(1)
    server.stop()
    with pytest.raises(cr.ReplicaFailure):
        server.start({}, lambda: bool(children))
    assert children == []


def test_a_replica_cancelled_while_starting_stops_its_child(monkeypatch):
    cr = _cr()
    children: list = []
    _fake_spawner(monkeypatch, children)
    with pytest.raises(cr.ReplicaFailure):
        cr.ReplicaProcess(1).start({}, lambda: bool(children))
    assert len(children) == 1 and children[0].returncode is not None and children[0].waited


def test_a_replica_never_spawns_once_shutdown_has_begun(monkeypatch):
    cr = _cr()
    import utils.process_lifetime as pl

    children: list = []
    _fake_spawner(monkeypatch, children)
    monkeypatch.setattr(pl, "is_process_shutting_down", lambda: True)
    with pytest.raises(cr.ReplicaFailure, match = "shutting down"):
        cr.ReplicaProcess(1).start({}, lambda: False)
    assert children == []


def test_a_replica_started_as_shutdown_begins_is_killed_and_forgotten(monkeypatch):
    cr = _cr()
    import utils.process_lifetime as pl

    children: list = []
    _fake_spawner(monkeypatch, children)
    adopted, forgotten = [], []
    monkeypatch.setattr(pl, "adopt_pid", adopted.append)
    monkeypatch.setattr(pl, "forget_pid", forgotten.append)
    monkeypatch.setattr(pl, "is_process_shutting_down", lambda: bool(adopted))
    with pytest.raises(cr.ReplicaFailure, match = "began shutting down"):
        cr.ReplicaProcess(1).start({}, lambda: False)
    assert len(children) == 1 and children[0].returncode is not None and children[0].waited
    assert adopted == forgotten == [children[0].pid]


def test_a_lone_request_never_moves_automatics_placement(monkeypatch):
    rig = _Rig(_cr(), monkeypatch)
    pool = rig.pool(free_card = True)
    out: list = []
    for i in range(3):
        rig.gates["primary"].release()
        _submit(pool, out, prompt = f"p{i}").join(5)
    assert not any(e[0] == "free_card" for e in rig.entered)


def test_the_card_is_freed_between_two_primary_renders_before_the_replica_starts(monkeypatch):
    rig = _Rig(_cr(), monkeypatch)
    pool = rig.pool(free_card = True)
    out: list = []
    a = _submit(pool, out, prompt = "a")
    assert _until(lambda: ("primary", "a") in rig.entered)
    b = _submit(pool, out, prompt = "b")
    time.sleep(0.3)
    assert ("free_card", 1) not in rig.entered and len(rig.entered) == 1
    rig.gates["primary"].release()
    a.join(5)
    assert _until(lambda: ("free_card", 1) in rig.entered)
    assert _until(lambda: any(e[1] == "b" for e in rig.entered))
    assert rig.entered.index(("free_card", 1)) < [e[1] for e in rig.entered].index("b")
    rig.gates["primary"].release()
    rig.gates["replica"].release()
    b.join(5)
    assert _until(lambda: pool.describe()["servers"] == 2)
    assert pool.describe()["moved_to_primary"] == {"cuda:1": ["text_encoder", "vae"]}


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(256, 256)
        self.card = "cuda:0"

    def forward(self, x):
        from core.inference import diffusion_layer_split as ls
        if self.card != "cuda:0" and ls._SPLIT_ATTR not in self.__dict__:
            raise RuntimeError("Expected all tensors to be on the same device")
        return self.lin(x)


class _CutDenoiser(torch.nn.Module):
    _repeated_blocks = ["_Block"]

    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList(_Block() for _ in range(4))

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


def test_forced_copies_leave_a_layer_split_model_alone(monkeypatch):
    from core.inference import diffusion_fast_load as fl
    from core.inference import diffusion_layer_split as ls
    from core.inference import diffusion_layer_split_plan as lsp
    from core.inference import diffusion_multigpu as mg

    cr = _cr()
    priced = cr.ImageReplicaPool._price_lane
    rig = _Rig(cr, monkeypatch)
    monkeypatch.setattr(
        cr.ImageReplicaPool, "_price_lane", lambda self, lane, room: priced(self, lane, None)
    )
    monkeypatch.setattr(fl, "fast_upload", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "device", lambda o: contextlib.nullcontext())
    monkeypatch.setattr(torch.nn.Linear, "to", lambda self, *a, **k: self)
    monkeypatch.setattr(ls, "_move_weights", lambda *a, **k: None)
    monkeypatch.setattr(ls, "_probe_device", lambda probe, default: default)
    monkeypatch.setattr(mg, "move_to_device", lambda obj, device, *a, **k: obj)
    monkeypatch.setattr(mg, "_device_context", lambda device: contextlib.nullcontext())

    class Pipe:
        transformer, vae = _CutDenoiser(), torch.nn.Linear(2, 2)
        components = {"transformer": transformer, "vae": vae}

    pipe = Pipe()
    names = [f"blocks.{i}" for i in range(4)]
    monkeypatch.setitem(
        mg._PLACEMENTS, pipe, {"primary": "cuda:0", "secondary": "cuda:1", "moved": ["vae"]}
    )
    ls.place_layer_split(pipe, primary = 0, assignment = {n: i // 2 for i, n in enumerate(names)})
    monkeypatch.setitem(lsp._APPLIED, pipe, types.SimpleNamespace(cards = (0, 1)))
    for i, block in enumerate(pipe.transformer.blocks):
        block.card = f"cuda:{i // 2}"

    def primary(**kw):
        out = rig.primary(**kw)
        with torch.no_grad():
            pipe.transformer(torch.zeros(1, 256))
        return out

    plan = cr.ReplicaLoadPlan(0, (1,), "on", "forced")
    pool = cr.ImageReplicaPool(
        primary,
        types.SimpleNamespace(pipe = pipe),
        plan,
        KLEIN,
        1,
        free_card = lambda ordinal: cr.collapse_split_onto_primary(pipe, ordinal),
    )
    out: list = []
    threads = [_submit(pool, out, prompt = p) for p in "ab"]
    for _ in range(3):
        rig.gates["primary"].release()
        rig.gates["replica"].release()
    for t in threads:
        t.join(5)
    assert _until(lambda: pool.lanes[0].status not in ("idle", "spawning"))
    assert primary(prompt = "c")["images"] == ["c"]
    assert [o["image_card"] for o in out] == ["cuda:0"] * 2 and rig.started == 0
    assert pool.lanes[0].status == "refused" and "needs cuda:1" in pool.lanes[0].reason
    assert ls.is_layer_split(pipe.transformer)


@pytest.mark.parametrize("split_on", ["pipe", "transformer", "transformer_2", None])
def test_only_the_cards_of_a_layer_split_are_refused_a_copy(monkeypatch, split_on):
    from core.inference import diffusion_layer_split as ls
    from core.inference import diffusion_layer_split_plan as lsp
    from core.inference import diffusion_multigpu as mg

    cr = _cr()

    class Pipe:
        transformer, transformer_2 = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)

    pipe = Pipe()
    split = types.SimpleNamespace(cards = (0, 1))
    if split_on == "pipe":
        monkeypatch.setitem(lsp._APPLIED, pipe, split)
    elif split_on:
        denoiser = getattr(pipe, split_on)
        denoiser.__dict__[lsp._RECORD_ATTR] = split
        denoiser.__dict__[ls._SPLIT_ATTR + "_root"] = object()
    else:
        monkeypatch.setitem(
            mg._PLACEMENTS,
            pipe,
            {"primary": "cuda:0", "secondary": "cuda:1", "moved": ["text_encoder", "vae"]},
        )
    plan = cr.ReplicaLoadPlan(0, (1, 2), "on", "forced")
    pool = cr.ImageReplicaPool(None, types.SimpleNamespace(pipe = pipe), plan, KLEIN, 1)
    fits = {lane.ordinal: pool._price_lane(lane, None).fits for lane in pool.lanes}
    assert fits == {1: split_on is None, 2: True}


def test_collapse_is_a_no_op_when_nothing_is_on_that_card():
    assert _cr().collapse_split_onto_primary(object(), 1) == []


def test_a_measured_render_starts_its_peaks_fresh(monkeypatch):
    from core.inference import diffusion as d

    cr = _cr()
    resets: list = []
    monkeypatch.setattr(cr, "reset_card_peaks", lambda: resets.append(1))
    monkeypatch.setattr(
        cr, "measure_verdict", lambda *a: cr.Verdict(True, "fits", "one_card", 9000, 14844)
    )
    wrapped = d._card_replica_dispatch(lambda self, **kw: {"images": []})
    b = _backend_stub(measure_key = "k-fresh")
    b._live_card_replica_pool = lambda primary: None
    wrapped(b, prompt = "a")
    wrapped(b, prompt = "b")
    assert resets == [1]
    wrapped(_backend_stub(), prompt = "c")
    assert resets == [1]


def test_a_stale_pool_never_moves_a_later_loads_parts():
    import pytest

    b = _backend_stub()
    b._generate_lock, b._lock = threading.Lock(), threading.Lock()
    old = b._state
    b._state = types.SimpleNamespace(pipe = object())
    with pytest.raises(RuntimeError, match = "load changed"):
        b._free_card_for_replica(1, state = old)
    assert b._free_card_for_replica(1, state = b._state) == []


def test_teardown_also_stops_a_retired_replica_still_stopping():
    cr = _cr()
    release, stopped = threading.Event(), []

    class Server:
        def __init__(self, name):
            self.name = name

        def stop(self):
            if self.name == "retired" and not stopped:
                release.wait(5)
            stopped.append(self.name)

    owner = cr._PrimaryOwner(lambda **kw: None, {})
    retired = Server("retired")
    t = threading.Thread(target = owner._stop_reserved, args = (retired,), daemon = True)
    t.start()
    assert _until(lambda: owner.stopping() == [retired])
    pool = types.SimpleNamespace(_owner = owner, close = lambda: [Server("live")])
    cr.stop_pool(pool)
    assert stopped == ["live", "retired"]
    release.set()
    t.join(5)
    assert owner.stopping() == []


def test_teardown_waits_for_a_reserved_stop_whose_thread_has_not_started():
    cr = _cr()
    stopped = []

    class Server:
        def stop(self):
            stopped.append(self)

    owner = cr._PrimaryOwner(lambda **kw: None, {})
    retired = Server()
    owner._reserve_replica_stop()
    pool = types.SimpleNamespace(_owner = owner, close = lambda: [])
    done = threading.Event()
    t = threading.Thread(target = lambda: (cr.stop_pool(pool), done.set()), daemon = True)
    t.start()
    assert not done.wait(0.3)
    owner._stop_reserved(retired)
    assert done.wait(5)
    assert stopped == [retired]
    t.join(5)


def test_stop_reaches_a_render_on_a_replica_of_the_same_account():
    from core.inference.diffusion import DiffusionBackend
    from utils.account_context import AccountContext, run_as

    b = types.SimpleNamespace(
        _generation_cancel_lock = threading.Lock(),
        _replica_generate_cancels = {},
        _active_generate_cancel = None,
        _active_generate_account = None,
        _generation_owns_slot = False,
        _teardown_waiters = 0,
        _transition_owns_slot = False,
        _unload_waiters = 0,
        _stop_waiting_locked = lambda account: False,
    )
    b._track_replica_cancel = types.MethodType(DiffusionBackend._track_replica_cancel, b)
    cancel_generate = types.MethodType(DiffusionBackend.cancel_generate, b)
    alice = threading.Event()
    untrack = run_as(AccountContext("acct-a", "alice"), b._track_replica_cancel, alice)
    assert not cancel_generate("acct-b") and not alice.is_set()
    assert cancel_generate("acct-a") and alice.is_set()
    untrack()
    assert b._replica_generate_cancels == {}


def test_a_replica_refuses_a_request_pinned_to_another_checkpoint():
    import pytest

    from core.inference.diffusion_families import DiffusionModelReplacedError, pin_checkpoint

    cr = _cr()
    pool = object.__new__(cr.ImageReplicaPool)
    pool.state = types.SimpleNamespace(
        repo_id = "unsloth/X-GGUF",
        base_repo = "org/X",
        family = types.SimpleNamespace(name = "flux.3-klein"),
        gguf_filename = "x-Q4_K_M.gguf",
    )
    sent: list = []
    server = types.SimpleNamespace(ordinal = 1, call = lambda kw, cancel, closed: sent.append(kw) or {})
    lane = cr.ReplicaLaneBackend(server, lambda: False, pool.check_dispatch)
    with pin_checkpoint("x-Q8_0.gguf"):
        with pytest.raises(DiffusionModelReplacedError):
            lane._generate_impl(prompt = "a")
    assert sent == []
    with pin_checkpoint("x-Q4_K_M.gguf"):
        lane._generate_impl(prompt = "a")
    assert len(sent) == 1


def test_progress_stays_active_while_a_replica_renders():
    from core.inference.diffusion import DiffusionBackend

    b = types.SimpleNamespace(_gen = None, _replica_generate_cancels = {})
    progress = types.MethodType(DiffusionBackend.generate_progress, b)
    assert progress()["active"] is False
    b._replica_generate_cancels[threading.Event()] = "owner"
    assert progress()["active"] is True


def test_a_replica_render_holds_the_generation_slot_for_its_account():
    from core.inference.diffusion import DiffusionBackend
    from hub.services.models import account_access as aa
    from utils.account_context import AccountContext, run_as

    b = types.SimpleNamespace(
        _generation_cancel_lock = threading.Lock(), _replica_generate_cancels = {}
    )
    track = types.MethodType(DiffusionBackend._track_replica_cancel, b)
    untrack = run_as(AccountContext("acct-b", "bob"), track, threading.Event())
    try:
        assert aa.foreign_media_generations("acct-a") == 1
        assert aa.foreign_media_generations("acct-b") == 0
    finally:
        untrack()
    assert aa.foreign_media_generations("acct-a") == 0


def test_stop_beside_another_accounts_render_stops_only_the_callers(monkeypatch):
    import asyncio

    import core.inference.diffusion_engine_router as router
    import core.inference.flux3_prompt_upsampler as pup
    from routes import inference as routes

    calls, upsampling = [], []
    monkeypatch.setattr(routes.account_access, "generation_is_foreign", lambda kind: True)
    monkeypatch.setattr(routes.account_access, "tracked_generation_account", lambda: "acct-b")
    monkeypatch.setattr(pup, "cancel_active", lambda: upsampling.append(1) or True)
    monkeypatch.setattr(
        router,
        "get_active_diffusion_engine",
        lambda: types.SimpleNamespace(
            cancel_generate = lambda expected_account = None: calls.append(expected_account) or True
        ),
    )
    monkeypatch.setattr(routes.account_access, "generation_is_mine", lambda kind: True)
    out = asyncio.run(routes.cancel_diffusion_generation(target = None, current_subject = "u"))
    assert out == {"cancelled": True} and calls == ["acct-b"] and upsampling == []
    monkeypatch.setattr(routes.account_access, "generation_is_mine", lambda kind: False)
    calls.clear()
    out = asyncio.run(routes.cancel_diffusion_generation(target = None, current_subject = "u"))
    assert calls == [] and not out["cancelled"]


def test_a_failed_collapse_puts_the_parts_back_and_keeps_the_split(monkeypatch):
    import contextlib

    import pytest
    import torch

    from core.inference import diffusion_fast_load as fl
    from core.inference import diffusion_multigpu as mg

    cr = _cr()
    trail: list = []

    class Part(torch.nn.Module):
        def __init__(
            self,
            name,
            fail = False,
        ):
            super().__init__()
            self.name, self.fail = name, fail

        def to(self, device):
            trail.append((self.name, str(device)))
            if self.fail and str(device) == "cuda:0":
                raise torch.OutOfMemoryError("CUDA out of memory")
            return self

    class Pipe:
        components = {"text_encoder": Part("te"), "vae": Part("vae", fail = True)}

    pipe = Pipe()
    monkeypatch.setattr(
        mg,
        "_PLACEMENTS",
        {pipe: {"primary": "cuda:0", "secondary": "cuda:1", "moved": ["text_encoder", "vae"]}},
    )
    undone: list = []
    monkeypatch.setattr(mg, "undo_split", lambda p: undone.append(p))
    monkeypatch.setattr(fl, "fast_upload", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    with pytest.raises(torch.OutOfMemoryError):
        cr.collapse_split_onto_primary(pipe, 1)
    assert undone == []
    assert trail == [("te", "cuda:0"), ("vae", "cuda:0"), ("te", "cuda:1"), ("vae", "cuda:1")]


class _NoStartServer:
    def __init__(self, trail, fail):
        self.trail, self.fail = trail, fail

    def __call__(self, ordinal):
        self.ordinal = ordinal
        return self

    def start(self, load_kwargs, closed):
        self.trail.append("start")
        raise self.fail

    def stop(self):
        self.trail.append("stop")

    def is_alive(self):
        return False


@pytest.mark.parametrize("why", ["capacity", "start"])
def test_a_replica_that_never_starts_puts_the_split_back(monkeypatch, why):
    cr = _cr()
    trail: list = []
    server = _NoStartServer(trail, cr.ReplicaFailure("RuntimeError: CUDA out of memory"))
    monkeypatch.setattr(cr, "ReplicaProcess", server)
    monkeypatch.setattr(
        cr, "replica_card_limit_mib", lambda o: 9000 if why == "capacity" else 20000
    )

    def free_card(ordinal):
        trail.append(("collapsed", ordinal))
        return ["text_encoder", "vae"]

    def restore_card(ordinal, moved):
        trail.append(("restored", ordinal, tuple(moved)))

    plan = cr.ReplicaLoadPlan(0, (1,), "auto", "test plan", need_mib = 12000)
    pool = cr.ImageReplicaPool(
        lambda **kw: None, object(), plan, KLEIN, 1, free_card = free_card, restore_card = restore_card
    )
    lane = pool.lanes[0]
    with pytest.raises(Exception, match = "12000 MiB" if why == "capacity" else "out of memory"):
        pool._owner._start_replica(pool, lane, False)
    restored = ("restored", 1, ("text_encoder", "vae"))
    assert restored in trail
    assert trail.index("stop") < trail.index(restored)
    assert pool.describe()["moved_to_primary"] == {}


@pytest.mark.parametrize(
    "free, back",
    [(8000, False), (9000, False), (12000, True)],
    ids = ["less room", "this model's own copy is still there", "room again"],
)
def test_a_new_load_is_worth_it_only_once_the_card_has_the_missing_room(monkeypatch, free, back):
    cr = _cr()
    monkeypatch.setattr(cr, "ReplicaProcess", _NoStartServer([], None))
    limit = [9000]
    monkeypatch.setattr(cr, "replica_card_limit_mib", lambda o: limit[0])
    monkeypatch.setitem(cr.ReplicaPool.lost_a_server.__globals__, "host_room_mib", lambda: 64_000)
    plan = cr.ReplicaLoadPlan(0, (1,), "auto", "test plan", need_mib = 11000)
    pool = cr.ImageReplicaPool(lambda **kw: None, object(), plan, KLEIN, 1)
    lane = pool.lanes[0]
    with pytest.raises(RuntimeError, match = "the copy needs 11000 MiB"):
        pool._owner._start_replica(pool, lane, False)
    lane.status = "dead"
    assert pool.lost_a_server() is False
    limit[0] = free
    assert pool.lost_a_server() is back


@pytest.mark.parametrize(
    "need, free, back", [(11000, 9000, False), (11000, 12000, True), (None, 0, True)]
)
def test_a_server_that_ended_waits_for_room_for_the_next_one(monkeypatch, need, free, back):
    cr = _cr()
    monkeypatch.setattr(cr, "replica_card_limit_mib", lambda o: free)
    monkeypatch.setitem(cr.ReplicaPool.lost_a_server.__globals__, "host_room_mib", lambda: 64_000)
    plan = cr.ReplicaLoadPlan(0, (1,), "auto", "test plan", need_mib = need)
    pool = cr.ImageReplicaPool(lambda **kw: None, object(), plan, KLEIN, 1)
    pool.note_started(1, 1.0, {})
    pool.lanes[0].status = "ready"
    pool.lanes[0].server = types.SimpleNamespace(is_alive = lambda: False)
    assert pool.lost_a_server() is back


def test_a_closed_pool_does_not_put_the_split_back(monkeypatch):
    cr = _cr()
    trail: list = []
    plan = cr.ReplicaLoadPlan(0, (1,), "auto", "test plan", need_mib = 12000)
    pool = cr.ImageReplicaPool(
        lambda **kw: None,
        object(),
        plan,
        KLEIN,
        1,
        free_card = lambda o: ["vae"],
        restore_card = lambda o, m: trail.append("restored"),
    )
    pool.close()
    pool._owner._restore_after_failed_start(
        pool, pool.lanes[0], _NoStartServer(trail, None), ["vae"]
    )
    assert trail == []


def test_restoring_the_split_moves_the_parts_back_and_places_it_again(monkeypatch):
    import contextlib

    import torch

    from core.inference import diffusion_fast_load as fl
    from core.inference import diffusion_multigpu as mg

    cr = _cr()
    trail: list = []

    class Part(torch.nn.Module):
        def __init__(
            self,
            name,
            fail = False,
        ):
            super().__init__()
            self.name, self.fail = name, fail

        def to(self, device):
            trail.append((self.name, str(device)))
            if self.fail and str(device) == "cuda:1":
                raise torch.OutOfMemoryError("CUDA out of memory")
            return self

    class Pipe:
        components = {"transformer": Part("dit"), "text_encoder": Part("te"), "vae": Part("vae")}

    placed: list = []
    monkeypatch.setattr(mg, "_PLACEMENTS", {})
    monkeypatch.setattr(mg, "place_split", lambda pipe, **kw: placed.append(kw))
    monkeypatch.setattr(fl, "fast_upload", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    pipe = Pipe()
    assert cr.restore_split_onto_secondary(pipe, "cuda:0", 1, ["text_encoder", "vae"]) is True
    assert trail == [("te", "cuda:1"), ("vae", "cuda:1")]
    assert len(placed) == 1 and placed[0]["secondary_ordinal"] == 1
    assert placed[0]["names"] == ["text_encoder", "vae"] and str(placed[0]["primary"]) == "cuda:0"

    trail.clear()
    placed.clear()
    pipe.components["vae"].fail = True
    with pytest.raises(torch.OutOfMemoryError):
        cr.restore_split_onto_secondary(pipe, "cuda:0", 1, ["text_encoder", "vae"])
    assert trail == [("te", "cuda:1"), ("vae", "cuda:1"), ("te", "cuda:0"), ("vae", "cuda:0")]
    assert placed == []


def test_a_stale_pool_never_restores_onto_a_later_load(monkeypatch):
    cr = _cr()
    calls: list = []
    monkeypatch.setattr(cr, "restore_split_onto_secondary", lambda *a: calls.append(a) or True)
    b = _backend_stub(plan = cr.ReplicaLoadPlan(0, (1,), "auto", "test plan"))
    b._generate_lock, b._lock = threading.Lock(), threading.Lock()
    pool = b._live_card_replica_pool(lambda **kw: kw)
    restore = pool._owner._restore_card
    assert restore(1, ["vae"]) is True
    assert calls == [(b._state.pipe, "cuda:0", 1, ["vae"])]
    b._state = types.SimpleNamespace(pipe = object())
    assert restore(1, ["vae"]) is False and len(calls) == 1
    b._stop_card_replicas()


def _worker_in_a_thread(cr, monkeypatch, child):
    """A replica process is the real worker loop in a thread of this process, serving ``child``."""
    from core.inference import diffusion as d
    from core.inference import diffusion_replica_worker as worker

    monkeypatch.setattr(d, "get_diffusion_backend", lambda: child)

    class FakePopen:
        pid = None
        returncode = None

        def __init__(
            self,
            args,
            env = None,
            **kw,
        ):
            for k in (cr.WORKER_ADDRESS_ENV, cr.WORKER_KEY_ENV):
                monkeypatch.setenv(k, env[k])
            self.thread = threading.Thread(target = self._run, daemon = True)
            self.thread.start()

        def _run(self):
            self.returncode = worker.main()

        def poll(self):
            return None if self.thread.is_alive() else (self.returncode or 0)

        def wait(self, timeout = None):
            self.thread.join(timeout)
            return self.returncode

        def terminate(self):
            pass

        kill = terminate

    monkeypatch.setattr(cr.subprocess, "Popen", FakePopen)


def _real_worker_lane(cr, monkeypatch, generate):
    child = _FakeChildBackend()
    child.generate = generate
    _worker_in_a_thread(cr, monkeypatch, child)
    server = cr.ReplicaProcess(1)
    server.start(cr.child_load_kwargs(dict(KLEIN)), lambda: False)
    return server, cr.ReplicaLaneBackend(server, lambda: False)


def _shortfall_child(**kw):
    from core.inference.diffusion_memory import ImageActivationShortfallError

    if kw.get("prompt") == "huge":
        raise ImageActivationShortfallError("Generating at 2048x2048 needs about 19.10 GB")
    if kw.get("prompt") == "lora":
        from core.inference.diffusion_lora import LoraSelectionError
        raise LoraSelectionError("unknown adapter")
    if kw.get("prompt") == "reload":
        from core.inference.diffusion_lora import LoraReloadRequiredError
        raise LoraReloadRequiredError("needs a reload")
    return {"images": [f"img:{kw['prompt']}"]}


def test_a_memory_refusal_on_a_replica_keeps_its_type_and_is_not_a_replica_failure(monkeypatch):
    cr = _cr()
    from core.inference.diffusion_memory import ImageActivationShortfallError

    server, lane = _real_worker_lane(cr, monkeypatch, _shortfall_child)
    try:
        with pytest.raises(ImageActivationShortfallError, match = "2048x2048") as info:
            lane._generate_impl(prompt = "huge")
        assert not isinstance(info.value, cr.ReplicaFailure)
        with pytest.raises(ValueError, match = "unknown adapter") as info:
            lane._generate_impl(prompt = "lora")
        assert not isinstance(info.value, cr.ReplicaFailure)
        from core.inference.diffusion_lora import LoraReloadRequiredError

        with pytest.raises(LoraReloadRequiredError, match = "needs a reload") as info:
            lane._generate_impl(prompt = "reload")
        assert info.value.refusal == LoraReloadRequiredError.refusal
        assert lane._generate_impl(prompt = "after")["images"] == ["img:after"]
    finally:
        server.stop()


def test_request_error_kill_switch_restores_the_old_replica_failure(monkeypatch):
    cr = _cr()
    monkeypatch.setenv(cr.REQUEST_ERRORS_ENV, "0")
    server, lane = _real_worker_lane(cr, monkeypatch, _shortfall_child)
    try:
        with pytest.raises(cr.ReplicaFailure, match = "ImageActivationShortfallError"):
            lane._generate_impl(prompt = "huge")
    finally:
        server.stop()


def test_a_memory_refusal_on_a_replica_keeps_the_replica_serving(monkeypatch):
    cr = _cr()
    from core.inference.diffusion_memory import ImageActivationShortfallError

    server, real_lane = _real_worker_lane(cr, monkeypatch, _shortfall_child)
    try:
        rig = _Rig(cr, monkeypatch)

        def start(owner, pool, lane, mmap):
            rig.started += 1
            assert pool.publish_server(lane, server)
            return real_lane

        monkeypatch.setattr(cr._PrimaryOwner, "_start_replica", start)
        pool = rig.pool()
        out: list = []
        errors: list = []
        a = _submit(pool, out, prompt = "a")
        assert _until(lambda: ("primary", "a") in rig.entered)

        def run_b():
            try:
                pool.run_request({"prompt": "huge"})
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        b = threading.Thread(target = run_b, daemon = True)
        b.start()
        assert _until(lambda: bool(errors), timeout = 5)
        assert isinstance(errors[0], ImageActivationShortfallError)
        d = pool.describe()
        assert d["failovers"] == 0 and d["cards"][1]["status"] == "ready" and d["servers"] == 2
        c = _submit(pool, out, prompt = "c")
        c.join(5)
        assert [o["images"][0] for o in out] == ["img:c"]
        rig.gates["primary"].release()
        a.join(5)
    finally:
        server.stop()


def test_a_lora_load_pool_starts_a_replica_for_default_lora_requests(monkeypatch):
    cr = _cr()
    load_loras = [("tarot-lora", 0.8)]
    rig = _Rig(cr, monkeypatch)
    plan = cr.ReplicaLoadPlan(0, (1,), "auto", "test plan")
    baked_state = types.SimpleNamespace(
        pipe = types.SimpleNamespace(
            _unsloth_loras_baked = True,
            _unsloth_baked_lora_specs = (("tarot-lora", 0.8),),
            _unsloth_load_lora_specs = (("tarot-lora", 0.8),),
        ),
        speed_optims = ("compiled",),
    )
    pool = cr.ImageReplicaPool(rig.primary, baked_state, plan, {**KLEIN, "loras": load_loras}, 1)
    out: list = []
    a = _submit(pool, out, prompt = "a", loras = [("tarot-lora", 0.8)])
    assert _until(lambda: ("primary", "a") in rig.entered)
    b = _submit(pool, out, prompt = "b", loras = [("tarot-lora", 0.8)])
    try:
        assert _until(lambda: ("replica", "b") in rig.entered, timeout = 0.4)
        rig.gates["replica"].release()
        b.join(5)
        base_only = _submit(pool, out, prompt = "base", loras = None)
        time.sleep(0.15)
        assert ("replica", "base") not in rig.entered
        rig.gates["primary"].release()
        a.join(5)
        assert _until(lambda: ("primary", "base") in rig.entered)
        rig.gates["primary"].release()
        base_only.join(5)
        assert sorted(o["image_card"] for o in out) == ["cuda:0", "cuda:0", "cuda:1"]
        assert rig.started == 1 and pool.describe()["renders"]["cuda:1"] == 1
    finally:
        for _ in range(4):
            rig.gates["primary"].release()
            rig.gates["replica"].release()


def test_replica_serves_matches_the_loads_active_adapters(monkeypatch):
    cr = _cr()
    load_loras = [("tarot-lora", 0.8)]
    spec = types.SimpleNamespace(id = "tarot-lora", weight = 0.8)
    assert cr.replica_serves({"prompt": "a", "loras": [("tarot-lora", 0.8)]}, load_loras) is True
    assert (
        cr.replica_serves({"prompt": "a", "loras": [("tarot-lora", 0.8), ("off", 0.0)]}, load_loras)
        is True
    )
    assert cr.replica_serves({"prompt": "a", "loras": [spec]}, load_loras) is True
    assert cr.replica_serves({"prompt": "a"}, load_loras) is False
    assert cr.replica_serves({"prompt": "a", "loras": []}, load_loras) is False
    assert cr.replica_serves({"prompt": "a", "loras": [("tarot-lora", 0.0)]}, load_loras) is False
    assert cr.replica_serves({"prompt": "a", "loras": [("tarot-lora", 0.5)]}, load_loras) is False
    assert cr.replica_serves({"prompt": "a", "loras": [("other", 0.8)]}, load_loras) is False
    assert (
        cr.replica_serves(
            {"prompt": "a", "loras": [("tarot-lora", 0.4), ("tarot-lora", 0.4)]}, load_loras
        )
        is False
    )

    rig = _Rig(cr, monkeypatch)
    plan = cr.ReplicaLoadPlan(0, (1,), "auto", "test plan")
    compiled_dense = types.SimpleNamespace(
        pipe = types.SimpleNamespace(_unsloth_load_lora_specs = (("tarot-lora", 1.0),)),
        speed_optims = ("compiled",),
    )
    dense_pool = cr.ImageReplicaPool(
        rig.primary, compiled_dense, plan, {**KLEIN, "loras": [("tarot-lora", 1.0)]}, 2
    )
    assert dense_pool._served_lora_signature() == ()
    assert dense_pool._pinned_load_lora_signature() == (("tarot-lora", 1.0),)


def test_a_replica_refuses_a_request_pinned_to_another_lora_set():
    from core.inference.diffusion_families import DiffusionModelReplacedError

    cr = _cr()
    pool = object.__new__(cr.ImageReplicaPool)
    pool.state = types.SimpleNamespace(
        repo_id = "unsloth/X",
        base_repo = "org/X",
        family = types.SimpleNamespace(name = "flux.3-klein"),
        gguf_filename = None,
        pipe = types.SimpleNamespace(_unsloth_load_lora_specs = (("tarot-lora", 0.8),)),
    )
    sent: list = []
    server = types.SimpleNamespace(ordinal = 1, call = lambda kw, cancel, closed: sent.append(kw) or {})
    lane = cr.ReplicaLaneBackend(server, lambda: False, pool.check_dispatch)
    with pytest.raises(DiffusionModelReplacedError):
        lane._generate_impl(prompt = "a", expected_load_loras = (("other-lora", 1.0),))
    assert sent == []
    lane._generate_impl(prompt = "a", expected_load_loras = (("tarot-lora", 0.8),))
    assert len(sent) == 1


def test_replica_child_load_binds_the_loading_account_context(monkeypatch):
    from core.inference import diffusion as d
    from core.inference import diffusion_multigpu as mg
    from core.inference import diffusion_replica_worker as worker
    from utils.account_context import AccountContext, current_account_id, run_as

    cr = _cr()
    load_accounts: list[str] = []

    class _AccountChild(_FakeChildBackend):
        def begin_load(self, **kw):
            load_accounts.append(current_account_id())
            super().begin_load(**kw)

    child = _AccountChild()
    monkeypatch.setattr(d, "get_diffusion_backend", lambda: child)

    class FakePopen:
        pid = None
        returncode = None

        def __init__(
            self,
            args,
            env = None,
            **kw,
        ):
            for k in (cr.WORKER_ADDRESS_ENV, cr.WORKER_KEY_ENV):
                monkeypatch.setenv(k, env[k])
            self.thread = threading.Thread(target = self._run, daemon = True)
            self.thread.start()

        def _run(self):
            self.returncode = worker.main()

        def poll(self):
            return None if self.thread.is_alive() else (self.returncode or 0)

        def wait(self, timeout = None):
            self.thread.join(timeout)
            return self.returncode

        def terminate(self):
            pass

        kill = terminate

    monkeypatch.setattr(cr.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(mg, "automatic_selection", lambda primary: _selection())
    monkeypatch.setattr(mg, "models_kept_loaded", lambda: False)
    monkeypatch.setattr(mg, "same_model_secondaries", lambda s, logger = None: (1,))
    monkeypatch.setattr(
        d, "resolve_diffusion_device_target", lambda: types.SimpleNamespace(device = "cuda")
    )
    monkeypatch.setattr(cr, "_card_signature", SIG)
    real_plan = cr.plan_for_load
    monkeypatch.setattr(cr, "plan_for_load", lambda *a, **k: real_plan(*a, signature = SIG, **k))

    b = _backend_stub()
    verdict_key = cr.load_key({**KLEIN, "loras": [("acct-lora", 0.8)]}, SIG((0, 1)))
    cr.write_verdict(verdict_key, cr.Verdict(True, "fits", "one_card", 9000, 14844))
    record, _ = run_as(
        AccountContext("acct-7", "alice"),
        b._plan_card_replicas,
        {**KLEIN, "loras": [("acct-lora", 0.8)]},
        0,
        mg.AUTOMATIC_ORDINALS,
    )
    assert record is not None and record.plan is not None
    assert record.load_account is not None and record.load_account["account_id"] == "acct-7"

    server = cr.ReplicaProcess(1)
    try:
        server.start(record.child_kwargs, lambda: False, account = record.load_account)
        assert load_accounts == ["acct-7"]
        assert child.loaded_with["loras"] == [("acct-lora", 0.8)]
    finally:
        server.stop()


class _MergedLoraRig:
    """Both cards hold a quantized single file with its LoRAs merged into the weights; only the renders are stand-ins."""

    def __init__(
        self,
        cr,
        monkeypatch,
        loras,
        cards = (1,),
    ):
        import test_diffusion_lora_replace_in_place as host
        from core.inference import diffusion as d
        from core.inference import sd_cpp_replicas
        from core.inference.diffusion_families import (
            DiffusionModelReplacedError,
            load_identity,
            load_lora_signature,
        )

        rig = self
        self.host, self.loads, self.before_child = host, [], lambda kw: None
        host._host.__wrapped__(monkeypatch)

        def held(loras):
            state = host._load("fp8", loras)
            d._record_load_lora_specs(state.pipe, loras)
            for k, v in dict(repo_id = "org/x", base_repo = "org/x", gguf_filename = None).items():
                setattr(state, k, v)
            return state

        def render(state, kw):
            # as DiffusionBackend.generate: the pin first, then the request's LoRAs
            pin = kw.get("expected_load_loras")
            if pin is not None and tuple(pin) != load_lora_signature(
                d._default_lora_specs(state.pipe)
            ):
                loaded = load_identity(state.repo_id, state.base_repo, state.family.name)
                raise DiffusionModelReplacedError(loaded, loaded)
            host._apply(state, kw.get("loras"))
            return {"images": [kw["prompt"]]}

        class Child(_FakeChildBackend):
            def begin_load(self, **kw):
                rig.loads.append(kw["loras"])
                self.loaded_with = kw
                # In one step: the copies share this stand-in, and the other card may be rendering.
                self._state = held(kw["loras"])

            def generate(self, **kw):
                rig.before_child(kw)
                return render(self._state, kw)

        def primary(**kw):
            render(self.state, kw)
            if kw["prompt"] == "slow":
                self.gate.acquire(timeout = 10)
            return {"images": [kw["prompt"]], "image_card": "cuda:0"}

        self.child, self.state = Child(), held(loras)
        self.gate = threading.Semaphore(0)
        _worker_in_a_thread(cr, monkeypatch, self.child)
        monkeypatch.setattr(sd_cpp_replicas, "host_room_mib", lambda: 64_000)
        self.pool = cr.ImageReplicaPool(
            primary,
            self.state,
            cr.ReplicaLoadPlan(0, cards, "auto", "test plan"),
            cr.child_load_kwargs({**KLEIN, "loras": loras}),
            1,
        )

    def default(self, prompt):
        """A request for the set in the model now, pinned to the load."""
        from core.inference import diffusion as d
        from core.inference.diffusion_families import load_lora_signature

        held = load_lora_signature(d._load_lora_specs(self.state.pipe))
        pin = load_lora_signature(d._default_lora_specs(self.state.pipe))
        return dict(prompt = prompt, loras = list(held), expected_load_loras = pin)

    def beside_a_slow_render(self, **kw):
        """The card that renders ``kw`` while the first card is busy."""
        out: list = []
        slow = _submit(self.pool, out, **self.default("slow"))
        assert _until(lambda: self.pool._primary_busy)
        other = _submit(self.pool, out, **kw)
        _until(lambda: bool(out), timeout = 2)
        self.gate.release()
        slow.join(10), other.join(10)
        return next((o["image_card"] for o in out if o["images"] == [kw["prompt"]]), None)

    def assert_second_card_holds_the_same(self):
        want, got = self.host._codes(self.state), self.host._codes(self.child._state)
        assert want.keys() == got.keys()
        assert all(bool((want[k] == got[k]).all()) for k in want)
        d = self.pool.describe()
        assert d["failovers"] == 0 and d["cards"][1]["status"] == "ready"


X, Y, Z = ("x", 1.0), ("y", 0.8), ("z", 0.6)


@pytest.mark.parametrize("change", [[Y], [Z, Y], [("x", 0.5), Y], [("wide", 1.0)]])
def test_the_second_card_follows_a_lora_change_without_a_reload(monkeypatch, change):
    cr = _cr()
    rig = _MergedLoraRig(cr, monkeypatch, [X])
    try:
        assert rig.beside_a_slow_render(**rig.default("before")) == "cuda:1"
        rig.pool.run_request({"prompt": "change", "loras": change})
        assert rig.beside_a_slow_render(**rig.default("after")) == "cuda:1"
        assert rig.loads == [[X]]
        rig.assert_second_card_holds_the_same()
        # switched off for one picture: the first card renders it, the default stays
        assert rig.beside_a_slow_render(prompt = "none", loras = []) == "cuda:0"
        rig.pool.run_request(rig.default("again"))
        rig.assert_second_card_holds_the_same()
    finally:
        rig.gate.release()
        cr.stop_pool(rig.pool)


def test_the_second_card_serves_the_loads_loras_while_the_first_holds_others(monkeypatch):
    from core.inference import diffusion as d
    from core.inference.diffusion_families import load_lora_signature

    cr = _cr()
    rig = _MergedLoraRig(cr, monkeypatch, [X])
    try:
        assert rig.beside_a_slow_render(**rig.default("before")) == "cuda:1"
        rig.pool.run_request({"prompt": "change", "loras": [Y]})
        pin = load_lora_signature(d._default_lora_specs(rig.state.pipe))
        assert pin == (X,)
        unnamed = dict(prompt = "unnamed", loras = list(pin), expected_load_loras = pin)
        assert rig.beside_a_slow_render(**unnamed) == "cuda:1"
        assert load_lora_signature(d._load_lora_specs(rig.child._state.pipe)) == (X,)
        assert rig.pool.describe()["failovers"] == 0
    finally:
        rig.gate.release()
        cr.stop_pool(rig.pool)


@pytest.mark.parametrize("cached", [True, False])
def test_the_second_card_keeps_the_chats_rule_for_loras(monkeypatch, cached):
    from contextlib import nullcontext

    from core.inference import diffusion_lora

    cr = _cr()
    rig, seen = _MergedLoraRig(cr, monkeypatch, [X]), []
    rig.before_child = lambda kw: seen.append(diffusion_lora._CACHE_ONLY.get())
    try:
        assert rig.beside_a_slow_render(**rig.default("before")) == "cuda:1"
        lane = rig.pool.lanes[0]
        with diffusion_lora.cache_only_loras() if cached else nullcontext():
            lane.backend._generate_impl(**rig.default("chat"))
        assert seen == [False, cached]
    finally:
        rig.gate.release()
        cr.stop_pool(rig.pool)


def test_a_second_card_that_starts_after_a_lora_change_loads_the_new_set(monkeypatch):
    cr = _cr()
    rig = _MergedLoraRig(cr, monkeypatch, [X])
    try:
        rig.pool.run_request({"prompt": "change", "loras": [Z, Y]})
        assert rig.beside_a_slow_render(**rig.default("after")) == "cuda:1"
        assert rig.loads == [[Z, Y]]
        rig.assert_second_card_holds_the_same()
    finally:
        rig.gate.release()
        cr.stop_pool(rig.pool)


def test_a_second_card_with_loras_beside_the_weights_starts_with_the_first_set():
    # A LoRA written into the tensors of another keeps that one's rank and layers, so both cards need the same first one.
    cr = _cr()
    pool = object.__new__(cr.ImageReplicaPool)
    pipe = types.SimpleNamespace(_unsloth_loras_baked = True, _unsloth_baked_lora_specs = (Y,))
    pool.state = types.SimpleNamespace(pipe = pipe)
    assert pool.current_load_kwargs({"loras": [X]}) == {"loras": [X]}


def test_a_second_card_that_cannot_take_the_new_lora_leaves_the_picture_to_the_first(monkeypatch):
    from core.inference.diffusion_lora import LoraReloadRequiredError

    cr = _cr()
    rig = _MergedLoraRig(cr, monkeypatch, [X])
    try:
        assert rig.beside_a_slow_render(**rig.default("before")) == "cuda:1"
        rig.pool.run_request({"prompt": "change", "loras": [Y]})

        def refuse(kw):
            raise LoraReloadRequiredError("no room")

        rig.before_child = refuse
        assert rig.beside_a_slow_render(**rig.default("after")) == "cuda:0"
        d = rig.pool.describe()
        assert d["failovers"] == 1 and d["cards"][1]["status"] == "dead"
    finally:
        rig.gate.release()
        cr.stop_pool(rig.pool)


def test_a_refused_lora_goes_to_the_first_card_and_not_to_another_copy(monkeypatch):
    from core.inference.diffusion_lora import LoraReloadRequiredError

    cr = _cr()
    rig = _MergedLoraRig(cr, monkeypatch, [X], cards = (1, 2))
    try:
        assert rig.beside_a_slow_render(**rig.default("before")) in ("cuda:1", "cuda:2")
        assert _until(lambda: all(lane.status == "ready" for lane in rig.pool.lanes))
        rig.pool.run_request({"prompt": "change", "loras": [Y]})

        def refuse(kw):
            raise LoraReloadRequiredError("no room")

        rig.before_child = refuse
        assert rig.beside_a_slow_render(**rig.default("after")) == "cuda:0"
        assert [lane.status for lane in rig.pool.lanes] == ["dead", "ready"]
    finally:
        rig.gate.release()
        cr.stop_pool(rig.pool)


def test_a_change_on_the_first_card_after_the_check_leaves_the_request_its_own_lora(monkeypatch):
    from core.inference import diffusion as d

    cr = _cr()
    rig = _MergedLoraRig(cr, monkeypatch, [X])
    try:
        assert rig.beside_a_slow_render(**rig.default("before")) == "cuda:1"
        rig.pool.run_request({"prompt": "change", "loras": [Y]})
        rig.before_child = lambda kw: rig.host._apply(rig.state, [Z])
        assert rig.beside_a_slow_render(**rig.default("after")) == "cuda:1"
        assert d._load_lora_specs(rig.child._state.pipe) == [{"id": "y", "weight": 0.8}]
        rig.before_child = lambda kw: None
        assert rig.beside_a_slow_render(**rig.default("next")) == "cuda:1"
        rig.assert_second_card_holds_the_same()
    finally:
        rig.gate.release()
        cr.stop_pool(rig.pool)


def test_a_request_for_a_lora_that_needs_a_reload_still_says_so_and_keeps_the_copy(monkeypatch):
    from core.inference.diffusion_lora import LoraReloadRequiredError

    cr = _cr()
    rig = _MergedLoraRig(cr, monkeypatch, [X])
    try:
        assert rig.beside_a_slow_render(**rig.default("before")) == "cuda:1"

        def refuse(**kw):
            raise LoraReloadRequiredError("needs a reload")

        monkeypatch.setattr(rig.pool._owner, "_primary", refuse)
        with pytest.raises(LoraReloadRequiredError, match = "needs a reload"):
            rig.pool.run_request({"prompt": "other", "loras": [Y]})
        d = rig.pool.describe()
        assert d["failovers"] == 0 and d["cards"][1]["status"] == "ready"
    finally:
        rig.gate.release()
        cr.stop_pool(rig.pool)
