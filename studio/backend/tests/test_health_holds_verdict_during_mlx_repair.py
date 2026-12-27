# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

import utils.hardware.hardware as hw  # noqa: E402
import utils.mlx_repair as mlx_repair  # noqa: E402


class _Worker:
    def __init__(self, alive: bool) -> None:
        self._alive = alive
        self.started = False

    def start(self) -> None:
        self.started = True

    def is_alive(self) -> bool:
        return self._alive


@pytest.fixture
def apple_silicon(monkeypatch):
    monkeypatch.delenv(mlx_repair.DISABLE_ENV_VAR, raising = False)
    # hardware.py has its own copy of the helper.
    monkeypatch.setattr(mlx_repair, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(hw, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(mlx_repair, "_attempted", False, raising = False)
    monkeypatch.setattr(mlx_repair, "_repair_thread", None, raising = False)
    monkeypatch.setattr(mlx_repair, "_repair_started_at", None, raising = False)
    # The real check imports mlx_vlm, which is not installed here.
    monkeypatch.setattr(mlx_repair, "mlx_stack_available", lambda: False)
    monkeypatch.setattr(mlx_repair, "_installed_without_torch", lambda: False)
    import main as main_mod

    monkeypatch.setattr(main_mod, "_mlx_prestart_hold", None)


class _Clock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock(monkeypatch):
    import main as main_mod

    fake = _Clock()
    monkeypatch.setattr(main_mod, "_mlx_prestart_clock", fake)
    return fake


def test_a_running_repair_is_in_flight(apple_silicon, monkeypatch):
    monkeypatch.setattr(mlx_repair, "_attempted", True, raising = False)
    monkeypatch.setattr(mlx_repair, "_repair_thread", _Worker(alive = True), raising = False)
    assert mlx_repair.mlx_repair_in_flight() is True


def test_a_finished_repair_is_not_in_flight(apple_silicon, monkeypatch):
    monkeypatch.setattr(mlx_repair, "_attempted", True, raising = False)
    monkeypatch.setattr(mlx_repair, "_repair_thread", _Worker(alive = False), raising = False)
    assert mlx_repair.mlx_repair_in_flight() is False


def test_a_repair_that_has_not_started_yet_is_in_flight(apple_silicon):
    assert mlx_repair.mlx_repair_in_flight() is True


def test_a_worker_that_could_not_be_started_settles_the_verdict(apple_silicon, monkeypatch):
    """Latch is claimed before the thread exists, so a raising start() must read as finished."""
    monkeypatch.setattr(mlx_repair, "_attempted", True, raising = False)
    monkeypatch.setattr(mlx_repair, "_repair_thread", None, raising = False)
    assert mlx_repair.mlx_repair_in_flight() is False


def test_the_opt_out_settles_the_verdict_immediately(apple_silicon, monkeypatch):
    monkeypatch.setenv(mlx_repair.DISABLE_ENV_VAR, "1")
    monkeypatch.setattr(mlx_repair, "_attempted", True, raising = False)
    monkeypatch.setattr(mlx_repair, "_repair_thread", _Worker(alive = True), raising = False)
    assert mlx_repair.mlx_repair_in_flight() is False


def test_a_no_torch_install_holds_the_verdict_for_its_repair(apple_silicon, monkeypatch):
    monkeypatch.setattr(mlx_repair, "_installed_without_torch", lambda: True)
    assert mlx_repair.mlx_repair_in_flight() is True


def test_a_non_apple_host_is_never_in_flight(apple_silicon, monkeypatch):
    monkeypatch.setattr(mlx_repair, "is_apple_silicon", lambda: False)
    assert mlx_repair.mlx_repair_in_flight() is False


def test_the_worker_is_published_together_with_the_latch(apple_silicon, monkeypatch):
    workers: list[_Worker] = []

    def _thread(*_a, **kwargs):
        assert kwargs.get("name") == "mlx-autorepair"
        workers.append(_Worker(alive = True))
        return workers[-1]

    monkeypatch.setattr(mlx_repair.threading, "Thread", _thread)

    assert mlx_repair.start_mlx_autorepair_if_needed() is True
    assert workers and workers[0].started, "the self-heal worker was never started"
    assert mlx_repair._repair_thread is workers[0]
    assert mlx_repair.mlx_repair_in_flight() is True
    assert mlx_repair.start_mlx_autorepair_if_needed() is False
    assert len(workers) == 1


def test_started_splits_the_two_halves_of_in_flight(apple_silicon, monkeypatch):
    assert mlx_repair.mlx_repair_in_flight() is True
    assert mlx_repair.mlx_repair_started() is False

    monkeypatch.setattr(mlx_repair, "_attempted", True, raising = False)
    monkeypatch.setattr(mlx_repair, "_repair_thread", _Worker(alive = True), raising = False)
    assert mlx_repair.mlx_repair_in_flight() is True
    assert mlx_repair.mlx_repair_started() is True


def test_only_the_mlx_reason_holds_a_verdict_back(apple_silicon):
    assert hw.verdict_pending_mlx_repair(True, "mlx_unavailable") is True
    for reason in ("intel_mac", "no_gpu", "detection_failed", None):
        assert hw.verdict_pending_mlx_repair(True, reason) is False, reason


def test_a_training_capable_verdict_is_never_held_back(apple_silicon):
    assert hw.verdict_pending_mlx_repair(False, None) is False
    assert hw.verdict_pending_mlx_repair(False, "mlx_unavailable") is False


def test_an_intel_mac_verdict_is_not_held_back(apple_silicon, monkeypatch):
    monkeypatch.setattr(hw, "is_apple_silicon", lambda: False)
    assert hw.verdict_pending_mlx_repair(True, "mlx_unavailable") is False


def _superseded(monkeypatch, *, warming: bool) -> bool:
    import main as main_mod
    monkeypatch.setattr(main_mod, "_torch_warm_in_progress", lambda: warming)
    return main_mod._superseded_by_mlx_repair((True, "mlx_unavailable"))


def _spend_the_handoff_grace(monkeypatch, clock) -> None:
    """The grace opens at the first stopped reading, so unasked time spends nothing."""
    import main as main_mod

    assert _superseded(monkeypatch, warming = False) is True
    clock.advance(main_mod._MLX_PRESTART_GRACE_AFTER_WARM_S + 1)


def test_a_repair_that_has_not_started_holds_the_verdict_while_the_warm_runs(
    apple_silicon, clock, monkeypatch
):
    assert _superseded(monkeypatch, warming = True) is True
    import main as main_mod

    clock.advance(main_mod._MLX_PRESTART_GRACE_AFTER_WARM_S * 10)
    assert _superseded(monkeypatch, warming = True) is True


def test_the_handoff_grace_covers_the_gap_after_the_warm(apple_silicon, clock, monkeypatch):
    import main as main_mod

    assert _superseded(monkeypatch, warming = True) is True
    clock.advance(main_mod._MLX_PRESTART_GRACE_AFTER_WARM_S - 1)
    assert _superseded(monkeypatch, warming = False) is True


def test_a_repair_that_never_starts_stops_holding_the_verdict(apple_silicon, clock, monkeypatch):
    assert _superseded(monkeypatch, warming = True) is True
    _spend_the_handoff_grace(monkeypatch, clock)
    assert _superseded(monkeypatch, warming = False) is False


def test_a_gap_in_polling_does_not_spend_the_grace_before_the_handoff(
    apple_silicon, clock, monkeypatch
):
    """The grace starts at the warm's stop, not the last poll, as GIL-holding imports delay replies."""
    import main as main_mod

    assert _superseded(monkeypatch, warming = True) is True
    clock.advance(main_mod._MLX_PRESTART_GRACE_AFTER_WARM_S * 6)
    assert _superseded(monkeypatch, warming = False) is True
    clock.advance(main_mod._MLX_PRESTART_GRACE_AFTER_WARM_S + 1)
    assert _superseded(monkeypatch, warming = False) is False


def test_a_warm_that_resumes_reopens_the_handoff_grace(apple_silicon, clock, monkeypatch):
    import main as main_mod

    assert _superseded(monkeypatch, warming = True) is True
    assert _superseded(monkeypatch, warming = False) is True
    assert _superseded(monkeypatch, warming = True) is True
    clock.advance(main_mod._MLX_PRESTART_GRACE_AFTER_WARM_S + 1)
    assert _superseded(monkeypatch, warming = False) is True


def test_a_warm_that_never_ends_hits_the_ceiling(apple_silicon, clock, monkeypatch):
    import main as main_mod

    assert _superseded(monkeypatch, warming = True) is True
    clock.advance(main_mod._MLX_PRESTART_CEILING_S + 1)
    assert _superseded(monkeypatch, warming = True) is False


def test_a_live_worker_holds_the_verdict_past_every_window(apple_silicon, clock, monkeypatch):
    import main as main_mod

    monkeypatch.setattr(mlx_repair, "_attempted", True, raising = False)
    monkeypatch.setattr(mlx_repair, "_repair_thread", _Worker(alive = True), raising = False)

    clock.advance(main_mod._MLX_PRESTART_CEILING_S * 10)
    assert _superseded(monkeypatch, warming = False) is True


def test_a_worker_parked_past_its_budget_stops_holding_the_verdict(
    apple_silicon, clock, monkeypatch
):
    worker_clock = _Clock()
    monkeypatch.setattr(mlx_repair, "_repair_clock", worker_clock, raising = False)
    monkeypatch.setattr(mlx_repair, "_attempted", True, raising = False)
    monkeypatch.setattr(mlx_repair, "_repair_thread", _Worker(alive = True), raising = False)
    monkeypatch.setattr(mlx_repair, "_repair_started_at", worker_clock.now, raising = False)

    assert mlx_repair.mlx_repair_in_flight() is True
    worker_clock.advance(mlx_repair._WORKER_BUDGET_S - 1)
    assert mlx_repair.mlx_repair_in_flight() is True
    worker_clock.advance(2)
    assert mlx_repair.mlx_repair_in_flight() is False
    assert _superseded(monkeypatch, warming = False) is False


def test_a_worker_inside_its_budget_is_never_cut_short(apple_silicon, monkeypatch):
    worker_clock = _Clock()
    monkeypatch.setattr(mlx_repair, "_repair_clock", worker_clock, raising = False)
    monkeypatch.setattr(mlx_repair, "_attempted", True, raising = False)
    monkeypatch.setattr(mlx_repair, "_repair_thread", _Worker(alive = True), raising = False)
    monkeypatch.setattr(mlx_repair, "_repair_started_at", worker_clock.now, raising = False)

    worker_clock.advance(mlx_repair._REPAIR_TIMEOUT_S)
    assert mlx_repair.mlx_repair_in_flight() is True


def test_a_worker_that_starts_late_takes_over_an_expired_window(apple_silicon, clock, monkeypatch):
    assert _superseded(monkeypatch, warming = True) is True
    _spend_the_handoff_grace(monkeypatch, clock)
    assert _superseded(monkeypatch, warming = False) is False

    monkeypatch.setattr(mlx_repair, "_attempted", True, raising = False)
    monkeypatch.setattr(mlx_repair, "_repair_thread", _Worker(alive = True), raising = False)
    assert _superseded(monkeypatch, warming = False) is True


def test_a_re_detected_verdict_gets_its_own_window(apple_silicon, clock, monkeypatch):
    assert _superseded(monkeypatch, warming = True) is True
    _spend_the_handoff_grace(monkeypatch, clock)
    assert _superseded(monkeypatch, warming = False) is False

    monkeypatch.setattr(hw, "DETECTION_GENERATION", hw.DETECTION_GENERATION + 1, raising = False)
    assert _superseded(monkeypatch, warming = False) is True


def test_a_spent_window_does_not_revive_a_settled_host(apple_silicon, clock, monkeypatch):
    import main as main_mod

    monkeypatch.setenv(mlx_repair.DISABLE_ENV_VAR, "1")
    assert _superseded(monkeypatch, warming = True) is False
    clock.advance(main_mod._MLX_PRESTART_CEILING_S + 1)
    assert _superseded(monkeypatch, warming = True) is False


def test_health_settles_the_verdict_once_the_window_is_spent(apple_silicon, clock, monkeypatch):
    import main as main_mod

    monkeypatch.setattr(main_mod, "_torch_warm_in_progress", lambda: False)
    body = _health(monkeypatch, chat_only = True, reason = "mlx_unavailable")
    assert body["hardware_detecting"] is True

    clock.advance(main_mod._MLX_PRESTART_GRACE_AFTER_WARM_S + 1)
    body = _health(monkeypatch, chat_only = True, reason = "mlx_unavailable")

    assert "hardware_detecting" not in body
    assert body["device_type"]
    assert body["chat_only"] is True
    assert body["chat_only_reason"] == "mlx_unavailable"


def test_an_unaskable_self_heal_settles_the_verdict(apple_silicon, monkeypatch):
    def _boom() -> bool:
        raise RuntimeError("mlx_repair is unimportable")

    monkeypatch.setattr(mlx_repair, "mlx_repair_in_flight", _boom)
    assert hw.verdict_pending_mlx_repair(True, "mlx_unavailable") is False


def _health(monkeypatch, *, chat_only: bool, reason: str | None) -> dict:
    import auth.authentication as _authmod
    import main as main_mod
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    hw_mod = main_mod._hw_module
    monkeypatch.setattr(hw_mod, "DEVICE", hw_mod.DeviceType.CPU, raising = False)
    monkeypatch.setattr(hw_mod, "CHAT_ONLY", chat_only, raising = False)
    monkeypatch.setattr(hw_mod, "CHAT_ONLY_REASON", reason, raising = False)
    was_complete = hw_mod.DETECTION_COMPLETE.is_set()
    hw_mod.DETECTION_COMPLETE.set()

    async def _subject(_creds):
        return "tester"

    # health_check imports get_current_subject at call time, so patching the module works.
    monkeypatch.setattr(_authmod, "get_current_subject", _subject)
    app = FastAPI()
    app.add_api_route("/api/health", main_mod.health_check, methods = ["GET"])
    app.add_api_route("/api/liveness", main_mod.liveness_check, methods = ["GET"])
    try:
        with TestClient(app) as client:
            body = client.get("/api/health", headers = {"Authorization": "Bearer probe"}).json()
            body["_liveness"] = client.get("/api/liveness").json()
            return body
    finally:
        if not was_complete:
            hw_mod.DETECTION_COMPLETE.clear()


def test_health_replies_provisionally_while_the_repair_runs(apple_silicon, monkeypatch):
    """config/env.ts keys on device_type, so omitting it keeps capabilitiesUnknown() true."""
    monkeypatch.setattr(mlx_repair, "_attempted", True, raising = False)
    monkeypatch.setattr(mlx_repair, "_repair_thread", _Worker(alive = True), raising = False)

    body = _health(monkeypatch, chat_only = True, reason = "mlx_unavailable")

    assert body["hardware_detecting"] is True, "the held-back verdict was published as measured"
    assert "device_type" not in body, (
        "the frontend caches the first reply carrying device_type as authoritative, so "
        "this one greys Train and Video for the rest of the session"
    )
    assert "chat_only_reason" not in body
    assert body["chat_only"] is True
    assert body["version"], "the launcher-facing fields are unaffected"


def test_health_settles_the_verdict_once_the_repair_has_finished(apple_silicon, monkeypatch):
    monkeypatch.setattr(mlx_repair, "_attempted", True, raising = False)
    monkeypatch.setattr(mlx_repair, "_repair_thread", _Worker(alive = False), raising = False)

    body = _health(monkeypatch, chat_only = True, reason = "mlx_unavailable")

    assert "hardware_detecting" not in body
    assert body["device_type"]
    assert body["chat_only"] is True
    assert body["chat_only_reason"] == "mlx_unavailable"


def test_a_chat_only_host_with_another_reason_still_settles(apple_silicon, monkeypatch):
    monkeypatch.setattr(mlx_repair, "_attempted", True, raising = False)
    monkeypatch.setattr(mlx_repair, "_repair_thread", _Worker(alive = True), raising = False)

    for reason in ("intel_mac", "no_gpu"):
        body = _health(monkeypatch, chat_only = True, reason = reason)
        assert "hardware_detecting" not in body, reason
        assert body["chat_only_reason"] == reason
        assert body["device_type"]


def test_a_training_capable_verdict_still_settles(apple_silicon, monkeypatch):
    monkeypatch.setattr(mlx_repair, "_attempted", True, raising = False)
    monkeypatch.setattr(mlx_repair, "_repair_thread", _Worker(alive = True), raising = False)

    body = _health(monkeypatch, chat_only = False, reason = None)

    assert "hardware_detecting" not in body
    assert body["chat_only"] is False
    assert body["device_type"]


def test_a_held_back_verdict_is_not_reported_as_deferred(apple_silicon, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_DISABLE_TORCH_WARM", "1")
    monkeypatch.setattr(mlx_repair, "_attempted", True, raising = False)
    monkeypatch.setattr(mlx_repair, "_repair_thread", _Worker(alive = True), raising = False)

    body = _health(monkeypatch, chat_only = True, reason = "mlx_unavailable")

    assert body["hardware_detecting"] is True
    assert "hardware_detection_deferred" not in body


def test_the_liveness_route_keeps_its_settled_verdict(apple_silicon, monkeypatch):
    monkeypatch.setattr(mlx_repair, "_attempted", True, raising = False)
    monkeypatch.setattr(mlx_repair, "_repair_thread", _Worker(alive = True), raising = False)

    body = _health(monkeypatch, chat_only = True, reason = "mlx_unavailable")

    assert body["hardware_detecting"] is True
    assert "hardware_detecting" not in body["_liveness"], (
        "the repair hold reached /api/liveness; the launcher's health watchdog would "
        "keep its startup grace open for the whole reinstall"
    )
