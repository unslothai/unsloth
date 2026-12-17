# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Cancellation, account retirement, foreign-unload guards, and liveness/progress tracking for two-card
ReplicaPool waiting requests and active diffusers card replicas."""

from __future__ import annotations

import asyncio
import sys
import threading
import time
import types
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from test_sd_cpp_replicas import _auto_load  # noqa: E402


def _until(cond, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.01)
    return False


def _as_account(
    account_id: str,
    fn,
    *args,
    role: str = "user",
    **kwargs,
):
    from utils.account_context import AccountContext, run_as
    return run_as(AccountContext(account_id, account_id, role = role), fn, *args, **kwargs)


async def _cancel_route_as(account_id: str, role: str = "user") -> dict:
    from routes import inference as routes
    from utils.account_context import AccountContext, bind_account, reset_account

    token = bind_account(AccountContext(account_id, account_id, role = role))
    try:
        return await routes.cancel_diffusion_generation(
            target = None,
            current_subject = account_id,
        )
    finally:
        reset_account(token)


def _diffusers_replica_rig(monkeypatch):
    """Build a DiffusionBackend wired to an ImageReplicaPool whose primary and replica spawn block on explicit gates."""
    from core.inference import diffusion as d
    from core.inference import diffusion_card_replicas as cr
    from core.inference.diffusion_families import DIFFUSION_CANCELLED_MSG
    from hub.services.models import account_access
    from utils.account_context import current_account_id

    backend = d.DiffusionBackend()
    state = types.SimpleNamespace(
        pipe = object(),
        repo_id = "black-forest-labs/flux-3-image-klein",
        base_repo = "black-forest-labs/flux-3-image-klein",
        family = types.SimpleNamespace(name = "flux.3-klein"),
        gguf_filename = None,
    )
    backend._state = state
    backend._load_token = 1
    plan = cr.ReplicaLoadPlan(0, (1,), "auto", "two-card test plan")
    backend._card_replicas_next = cr.LoadReplicas(
        token = 1,
        child_kwargs = {
            "repo_id": state.repo_id,
            "transformer_quant": "int8",
        },
        plan = plan,
        measure_key = None,
    )

    entered: list[tuple[str, str]] = []
    primary_release = threading.Event()
    spawn_entered = threading.Event()
    spawn_release = threading.Event()
    replica_release = threading.Event()

    class _FakeServer:
        ordinal = 1

        def __init__(self) -> None:
            self.alive = True

        def is_alive(self) -> bool:
            return self.alive

        def stop(self) -> None:
            self.alive = False

        def call(self, call_kwargs, cancel_event, closed_fn):
            entered.append(("replica", call_kwargs["prompt"]))
            while not replica_release.wait(timeout = 0.02):
                if cancel_event.is_set() or closed_fn():
                    raise RuntimeError(DIFFUSION_CANCELLED_MSG)
            if cancel_event.is_set():
                raise RuntimeError(DIFFUSION_CANCELLED_MSG)
            return {"images": [call_kwargs["prompt"]]}

    def _start_replica(owner, pool, lane, mmap):
        server = _FakeServer()
        assert pool.publish_server(lane, server)
        spawn_entered.set()
        spawn_release.wait(timeout = 5.0)
        return cr.ReplicaLaneBackend(
            server,
            lambda: pool.closed,
            pool.check_dispatch,
            owner._track_cancel,
        )

    monkeypatch.setattr(cr._PrimaryOwner, "_start_replica", _start_replica)
    monkeypatch.setattr(
        cr.ImageReplicaPool,
        "_price_lane",
        lambda self, lane, room: cr.ReplicaPrice(lane.ordinal, True, reason = "fake"),
    )

    def _primary_impl(self_backend, **kwargs):
        cancel = threading.Event()
        with self_backend._generation_cancel_lock:
            self_backend._active_generate_cancel = cancel
            self_backend._active_generate_account = current_account_id()
            self_backend._generation_owns_slot = True
        try:
            with account_access.media_generation_slot("diffusion"):
                entered.append(("primary", kwargs["prompt"]))
                while not primary_release.wait(timeout = 0.02):
                    if cancel.is_set():
                        raise RuntimeError(DIFFUSION_CANCELLED_MSG)
                if cancel.is_set():
                    raise RuntimeError(DIFFUSION_CANCELLED_MSG)
                return {"images": [kwargs["prompt"]], "image_card": "cuda:0"}
        finally:
            with self_backend._generation_cancel_lock:
                self_backend._active_generate_cancel = None
                self_backend._active_generate_account = None
                self_backend._generation_owns_slot = False

    dispatch = d._card_replica_dispatch(_primary_impl)
    return (
        backend,
        dispatch,
        entered,
        primary_release,
        spawn_entered,
        spawn_release,
        replica_release,
    )


def test_stop_route_cancels_a_managed_accounts_waiting_diffusers_replica_request_only(monkeypatch):
    import core.inference.diffusion_engine_router as router
    from core.inference.diffusion_families import DIFFUSION_CANCELLED_MSG
    from hub.services.models import account_access

    (
        backend,
        dispatch,
        entered,
        primary_release,
        spawn_entered,
        spawn_release,
        replica_release,
    ) = _diffusers_replica_rig(monkeypatch)
    monkeypatch.setattr(account_access.policy, "installation_has_managed_accounts", lambda: True)
    monkeypatch.setattr(router, "get_active_diffusion_engine", lambda: backend)

    outcomes: dict[str, object] = {}

    def _run_request(account_id: str, prompt: str) -> None:
        def _body():
            with account_access.media_generation("diffusion"):
                return dispatch(backend, prompt = prompt)

        try:
            outcomes[account_id] = _as_account(account_id, _body)
        except BaseException as exc:  # noqa: BLE001
            outcomes[account_id] = exc

    t_a = threading.Thread(target = _run_request, args = ("acct-a", "p-a"), daemon = True)
    t_b = threading.Thread(target = _run_request, args = ("acct-b", "p-b"), daemon = True)
    try:
        t_a.start()
        assert _until(lambda: ("primary", "p-a") in entered)
        t_b.start()
        assert spawn_entered.wait(timeout = 5.0)
        pool = backend._card_replica_pool
        assert pool is not None
        assert _until(lambda: pool.describe()["waiting"] == 1)

        # Unrelated account's Stop must not cancel acct-a or acct-b.
        assert asyncio.run(_cancel_route_as("acct-c")) == {"cancelled": False}
        assert t_a.is_alive() and t_b.is_alive()

        # acct-b's Stop through the real route cancels acct-b while spawn is still gated, sparing acct-a.
        assert asyncio.run(_cancel_route_as("acct-b")) == {"cancelled": True}
        t_b.join(timeout = 5.0)
        assert not t_b.is_alive()
        assert isinstance(outcomes.get("acct-b"), RuntimeError)
        assert str(outcomes["acct-b"]) == DIFFUSION_CANCELLED_MSG
        assert t_a.is_alive()

        spawn_release.set()
        replica_release.set()
        primary_release.set()
        t_a.join(timeout = 5.0)
        assert not t_a.is_alive()
        assert outcomes["acct-a"] == {"images": ["p-a"], "image_card": "cuda:0"}
        assert entered == [("primary", "p-a")]
    finally:
        spawn_release.set()
        replica_release.set()
        primary_release.set()
        backend._stop_card_replicas()


def test_single_account_stop_cancels_both_primary_and_waiting_diffusers_replica_requests(
    monkeypatch,
):
    from core.inference.diffusion_families import DIFFUSION_CANCELLED_MSG
    from hub.services.models import account_access

    (
        backend,
        dispatch,
        entered,
        primary_release,
        spawn_entered,
        spawn_release,
        replica_release,
    ) = _diffusers_replica_rig(monkeypatch)
    monkeypatch.setattr(account_access.policy, "installation_has_managed_accounts", lambda: False)

    outcomes: dict[str, object] = {}

    def _run_owner(tag: str) -> None:
        try:
            outcomes[tag] = _as_account(
                "owner", lambda: dispatch(backend, prompt = tag), role = "owner"
            )
        except BaseException as exc:  # noqa: BLE001
            outcomes[tag] = exc

    t1 = threading.Thread(target = _run_owner, args = ("r1",), daemon = True)
    t2 = threading.Thread(target = _run_owner, args = ("r2",), daemon = True)
    try:
        t1.start()
        assert _until(lambda: ("primary", "r1") in entered)
        t2.start()
        assert spawn_entered.wait(timeout = 5.0)
        pool = backend._card_replica_pool
        assert pool is not None
        assert _until(lambda: pool.describe()["waiting"] == 1)

        assert backend.cancel_generate(expected_account = "owner") is True
        t1.join(timeout = 5.0)
        t2.join(timeout = 5.0)
        assert not t1.is_alive() and not t2.is_alive()
        assert isinstance(outcomes.get("r1"), RuntimeError)
        assert str(outcomes["r1"]) == DIFFUSION_CANCELLED_MSG
        assert isinstance(outcomes.get("r2"), RuntimeError)
        assert str(outcomes["r2"]) == DIFFUSION_CANCELLED_MSG
        # Releasing primary after r1 aborted must NOT have dispatched r2 onto cuda:0.
        assert entered == [("primary", "r1")]
    finally:
        spawn_release.set()
        replica_release.set()
        primary_release.set()
        backend._stop_card_replicas()


def test_stop_route_cancels_a_waiting_sd_cpp_replica_request_while_spawn_is_in_progress(
    monkeypatch, tmp_path
):
    import core.inference.diffusion_engine_router as router
    from core.inference import sd_cpp_backend as bk
    from core.inference.diffusion_families import DIFFUSION_CANCELLED_MSG
    from hub.services.models import account_access

    b, rig = _auto_load(monkeypatch, tmp_path)
    monkeypatch.setattr(bk, "_sd_cpp_backend", b)
    monkeypatch.setattr(account_access.policy, "installation_has_managed_accounts", lambda: True)
    monkeypatch.setattr(router, "get_active_diffusion_engine", lambda: b)

    spawn_entered = threading.Event()
    spawn_release = threading.Event()
    orig_factory = rig.factory

    def _gated_replica_factory(binary):
        server = orig_factory(binary)
        orig_start = server.start

        def _gated_start(files, **kwargs):
            spawn_entered.set()
            spawn_release.wait(timeout = 5.0)
            return orig_start(files, **kwargs)

        server.start = _gated_start
        return server

    monkeypatch.setattr(bk, "SdCppServer", _gated_replica_factory)

    outcomes: dict[str, object] = {}

    def _run_sd_cpp(account_id: str, prompt: str) -> None:
        def _body():
            with account_access.media_generation("diffusion"):
                return b.generate(prompt = prompt, width = 256, height = 256, steps = 4, seed = 1)

        try:
            outcomes[account_id] = _as_account(account_id, _body)
        except BaseException as exc:  # noqa: BLE001
            outcomes[account_id] = exc

    t_a = threading.Thread(target = _run_sd_cpp, args = ("acct-a", "a"), daemon = True)
    t_b = threading.Thread(target = _run_sd_cpp, args = ("acct-b", "b"), daemon = True)
    try:
        t_a.start()
        rig.wait(lambda: len(rig.entered) == 1)
        t_b.start()
        assert spawn_entered.wait(timeout = 5.0)
        rig.wait(lambda: b.status()["replicas"]["waiting"] == 1)

        assert asyncio.run(_cancel_route_as("acct-b")) == {"cancelled": True}
        t_b.join(timeout = 5.0)
        assert not t_b.is_alive()
        assert isinstance(outcomes.get("acct-b"), RuntimeError)
        assert DIFFUSION_CANCELLED_MSG in str(outcomes["acct-b"])
        assert t_a.is_alive()

        spawn_release.set()
        rig.gate.release(1)
        t_a.join(timeout = 5.0)
        assert not t_a.is_alive()
        assert isinstance(outcomes.get("acct-a"), dict)
        assert [p for _s, p in rig.entered] == ["a"]
    finally:
        spawn_release.set()
        rig.gate.release(2)
        b.unload()


def test_account_retire_and_unload_guard_see_diffusers_replica_renders_and_replica_waiters(
    monkeypatch, tmp_path
):
    from core.inference import diffusion as d
    from core.inference import diffusion_engine_router as router
    from core.inference import sd_cpp_backend as bk
    from core.inference.diffusion_families import DIFFUSION_CANCELLED_MSG
    from core.inference.gpu_arbiter import GpuBusyForAnotherAccountError
    from hub.services.models import account_access

    monkeypatch.setattr(account_access, "require_resident_control", lambda *a, **k: None)

    # 1. Diffusers engine: active replica render on cuda:1 AND waiting request in _card_replica_pool.
    (
        backend,
        dispatch,
        entered,
        primary_release,
        spawn_entered,
        spawn_release,
        replica_release,
    ) = _diffusers_replica_rig(monkeypatch)
    monkeypatch.setattr(d, "_diffusion_backend", backend)

    outcomes: dict[str, object] = {}

    def _run_diff(account_id: str, prompt: str) -> None:
        try:
            outcomes[prompt] = _as_account(account_id, lambda: dispatch(backend, prompt = prompt))
        except BaseException as exc:  # noqa: BLE001
            outcomes[prompt] = exc

    t_a = threading.Thread(target = _run_diff, args = ("acct-a", "p-a"), daemon = True)
    t_b = threading.Thread(target = _run_diff, args = ("acct-b", "p-b"), daemon = True)
    t_c = threading.Thread(target = _run_diff, args = ("acct-c", "p-c"), daemon = True)
    try:
        t_a.start()
        assert _until(lambda: ("primary", "p-a") in entered)
        t_b.start()
        assert spawn_entered.wait(timeout = 5.0)
        pool = backend._card_replica_pool
        assert pool is not None
        assert _until(lambda: pool.describe()["waiting"] == 1)

        # Foreign waiter in _card_replica_pool blocks account-scoped unload.
        monkeypatch.setattr(backend, "_unload_locked", lambda: None)
        monkeypatch.setattr(backend, "status", lambda: {})
        with pytest.raises(GpuBusyForAnotherAccountError):
            backend.unload(expected_account = "acct-a")

        # Retiring acct-b while waiting in _card_replica_pool stops acct-b immediately.
        assert router.cancel_generation_for_account("acct-b") is True
        t_b.join(timeout = 5.0)
        assert not t_b.is_alive()
        assert str(outcomes["p-b"]) == DIFFUSION_CANCELLED_MSG

        # Let cuda:1 finish spawning, then run acct-c on the active cuda:1 replica lane.
        spawn_release.set()
        assert _until(lambda: pool.describe()["servers"] == 2)
        t_c.start()
        assert _until(lambda: ("replica", "p-c") in entered)

        # Foreign active replica render on cuda:1 blocks account-scoped unload.
        with pytest.raises(GpuBusyForAnotherAccountError):
            backend.unload(expected_account = "acct-a")

        # Retiring acct-c stops its active diffusers replica render on cuda:1 while sparing acct-a on cuda:0.
        assert router.cancel_generation_for_account("acct-c") is True
        t_c.join(timeout = 5.0)
        assert not t_c.is_alive()
        assert str(outcomes["p-c"]) == DIFFUSION_CANCELLED_MSG
        assert t_a.is_alive()

        primary_release.set()
        t_a.join(timeout = 5.0)
        assert outcomes["p-a"] == {"images": ["p-a"], "image_card": "cuda:0"}
    finally:
        spawn_release.set()
        replica_release.set()
        primary_release.set()
        backend._stop_card_replicas()

    # 2. Native sd.cpp engine: waiting request in _replicas blocks foreign unload and stops on account retire.
    monkeypatch.setattr(d, "_diffusion_backend", None)
    sd_b, rig = _auto_load(monkeypatch, tmp_path)
    monkeypatch.setattr(bk, "_sd_cpp_backend", sd_b)
    sd_spawn_entered = threading.Event()
    sd_spawn_release = threading.Event()
    orig_factory = rig.factory

    def _gated_sd_factory(binary):
        server = orig_factory(binary)
        orig_start = server.start

        def _gated_start(files, **kwargs):
            sd_spawn_entered.set()
            sd_spawn_release.wait(timeout = 5.0)
            return orig_start(files, **kwargs)

        server.start = _gated_start
        return server

    monkeypatch.setattr(bk, "SdCppServer", _gated_sd_factory)
    sd_outcomes: dict[str, object] = {}

    def _run_sd(account_id: str, prompt: str) -> None:
        try:
            sd_outcomes[prompt] = _as_account(
                account_id,
                lambda: sd_b.generate(prompt = prompt, width = 256, height = 256, steps = 4, seed = 1),
            )
        except BaseException as exc:  # noqa: BLE001
            sd_outcomes[prompt] = exc

    s_a = threading.Thread(target = _run_sd, args = ("acct-a", "sa"), daemon = True)
    s_b = threading.Thread(target = _run_sd, args = ("acct-b", "sb"), daemon = True)
    try:
        s_a.start()
        rig.wait(lambda: len(rig.entered) == 1)
        s_b.start()
        assert sd_spawn_entered.wait(timeout = 5.0)
        rig.wait(lambda: sd_b.status()["replicas"]["waiting"] == 1)

        with pytest.raises(GpuBusyForAnotherAccountError):
            sd_b.unload(expected_account = "acct-a")

        assert router.cancel_generation_for_account("acct-b") is True
        s_b.join(timeout = 5.0)
        assert not s_b.is_alive()
        assert DIFFUSION_CANCELLED_MSG in str(sd_outcomes["sb"])
        assert s_a.is_alive()
    finally:
        sd_spawn_release.set()
        rig.gate.release(2)
        sd_b.unload()


def test_progress_and_generation_in_flight_stay_true_for_diffusers_replica_and_pool_waiters(
    monkeypatch,
):
    from core.inference import diffusion as d
    from core.inference import sd_cpp_backend as bk
    from core.inference import sd_cpp_replicas as rp

    pool = object.__new__(rp.ReplicaPool)
    pool._waiting_cancels = {}
    pool._cond = threading.Condition()

    diff_b = types.SimpleNamespace(
        _gen = None,
        _replica_generate_cancels = {},
        _card_replica_pool = pool,
    )
    diff_progress = types.MethodType(d.DiffusionBackend.generate_progress, diff_b)
    monkeypatch.setattr(d, "_diffusion_backend", diff_b)

    assert diff_progress()["active"] is False
    assert d.generation_in_flight() is False

    # Active diffusers replica render keeps both generate_progress() and generation_in_flight() True.
    ev_rep = threading.Event()
    diff_b._replica_generate_cancels[ev_rep] = "owner"
    assert diff_progress()["active"] is True
    assert d.generation_in_flight() is True
    diff_b._replica_generate_cancels.clear()

    # Waiting request in ReplicaPool keeps progress and generation_in_flight() True across both engines.
    ev_wait = threading.Event()
    pool._waiting_cancels[ev_wait] = "owner"
    assert diff_progress()["active"] is True
    assert d.generation_in_flight() is True

    sd_b = types.SimpleNamespace(
        _gen = None,
        _replicas = pool,
        _replica_backends = lambda: [],
    )
    sd_progress = types.MethodType(bk.SdCppDiffusionBackend.generate_progress, sd_b)
    monkeypatch.setattr(bk, "_sd_cpp_backend", sd_b)
    assert sd_progress()["active"] is True
    assert bk.generation_in_flight() is True

    pool._waiting_cancels.clear()
    assert diff_progress()["active"] is False
    assert d.generation_in_flight() is False
    assert sd_progress()["active"] is False
    assert bk.generation_in_flight() is False
