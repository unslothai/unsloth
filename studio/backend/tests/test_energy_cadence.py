# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Buffered observations must preserve short peaks even when the writer backs off."""

import threading

import pytest

from core.inference.api_monitor import ApiMonitor
from test_energy_service import OWNER, PLAN, EnergyService, EnergyStore, Rig


def point(clock):
    t = clock.t
    return dict(
        clock.sample(),
        cpuStamp = t,
        cpuTrace = [(t - i, 100 if i == 2000 else 50) for i in range(8000, -1, -2000)],
        gpuStamp = t,
        gpuTrace = [(t - i, 400 if i == 750 else 100) for i in range(7500, -1, -50)],
    )


def test_idle_samples_preserve_energy_and_tariff(tmp_path):
    clock = Rig()
    svc = EnergyService(
        EnergyStore(tmp_path / "bill.db"), clock, lambda: point(clock), now = lambda: clock.t
    )
    svc.configure(OWNER, PLAN, "UTC", 0)
    for _ in range(2):
        clock.step()
        svc.tick()
    assert svc._can_idle()
    before = svc.view(OWNER)["totals"]["Today"]
    clock.step(6000)
    svc.tick()
    after = svc.view(OWNER)["totals"]["Today"]
    cpu = (6 * 50 + 2 * 50) / 3600000
    gpu = (6 * 100 + 0.05 * 300) / 3600000
    assert after["cpu"] - before["cpu"] == pytest.approx(cpu)
    assert after["gpu"] - before["gpu"] == pytest.approx(gpu)
    assert after["cost"] - before["cost"] == pytest.approx((cpu + gpu + 60 / 3600000) * 8 / 0.8)
    assert after["missing"] == 0
    clock.complete(OWNER, 0)
    clock.step()
    svc.tick()
    assert not svc._can_idle()


@pytest.mark.parametrize("fault", ["disabled", "cpu", "gpu", "short", "stale", "write", "gap"])
def test_idle_requires_continuous_history_and_successful_commit(tmp_path, fault):
    clock = Rig()

    def sample():
        s = point(clock)
        if fault in ("cpu", "gpu"):
            s.pop(fault + "Trace")
        if fault == "short":
            s["gpuTrace"] = s["gpuTrace"][-40:]
        if fault == "stale":
            s["cpuStamp"] -= 2500
        if fault == "gap":
            del s["gpuTrace"][50:61]
        return s

    clock.enabled = fault != "disabled"
    svc = EnergyService(EnergyStore(tmp_path / "bill.db"), clock, sample, now = lambda: clock.t)
    svc.configure(OWNER, PLAN, "UTC", 0)
    for _ in range(3):
        clock.step()
        svc.tick()
    if fault == "write":
        svc.meters[OWNER].error = True
    assert not svc._can_idle()


def test_start_wakes_overlapping_lifespans_and_running_work_blocks_sleep():
    monitor = ApiMonitor()
    old, active = threading.Event(), threading.Event()
    assert monitor.arm_energy_idle(old) and monitor.arm_energy_idle(active)
    monitor.start(endpoint = "/chat", method = "POST", model = "m", prompt = "")
    assert old.is_set() and active.is_set()
    monitor.release_energy_idle(old)
    old.clear()
    assert not monitor.arm_energy_idle(active)
    monitor.start(endpoint = "/chat", method = "POST", model = "m", prompt = "")
    assert not old.is_set() and active.is_set()
    monitor.release_energy_idle(active)
    assert not ApiMonitor(enabled = False).arm_energy_idle(old)


@pytest.mark.parametrize("bad", ["shape", "range", "oversize", "stale"])
def test_idle_treats_invalid_sensor_data_like_the_integrator(tmp_path, bad):
    clock = Rig()
    svc = EnergyService(
        EnergyStore(tmp_path / "bill.db"), clock, lambda: point(clock), now = lambda: clock.t
    )
    svc.configure(OWNER, PLAN, "UTC", 0)
    for _ in range(2):
        clock.step()
        svc.tick()
    assert svc._can_idle()
    trace = svc.meters[OWNER].point["gpuTrace"]
    if bad == "shape":
        trace[-1] = None
    elif bad == "range":
        trace[-3] = (trace[-3][0], float("nan"))
    elif bad == "oversize":
        trace[:] = [(clock.t - i, 20) for i in range(8000, -1, -10)]
    else:
        clock.step(4000)
    assert not svc._can_idle()


@pytest.mark.parametrize("enabled", [True, False])
def test_writer_cancels_idle_wait_on_start_and_releases_lease(tmp_path, monkeypatch, enabled):
    from types import SimpleNamespace
    from utils import energy_service

    clock = Rig()
    monitor = ApiMonitor()
    store = EnergyStore(tmp_path / "bill.db")
    svc = EnergyService(store, monitor, lambda: point(clock), now = lambda: clock.t)
    if enabled:
        svc.configure(OWNER, PLAN, "UTC", 0)
    waits, extensions = [], []

    def wait(seconds):
        waits.append(round(seconds))
        if not enabled:
            assert not monitor._energy_waiters
        if len(waits) == 4:
            svc.closed.set()
        else:
            clock.step(round(seconds * 1000))

    def extra(seconds):
        extensions.append(round(seconds))
        assert not svc.wakeup.is_set()
        clock.step(700)
        monitor.start(endpoint = "/chat", method = "POST", model = "m", prompt = "")
        assert svc.wakeup.is_set()

    monkeypatch.setattr(
        energy_service, "time", SimpleNamespace(monotonic = lambda: clock.mono / 1000)
    )
    monkeypatch.setattr(svc.closed, "wait", wait)
    monkeypatch.setattr(svc.wakeup, "wait", extra)
    svc.lease = (tmp_path / "test.lock").open("a+b")
    svc._run()
    assert waits == [3] * 4
    assert extensions == ([3] if enabled else [])
    assert svc.lease.closed and not monitor._energy_waiters
    if enabled:
        result = svc.view(OWNER)["totals"]["Today"]
        assert result["seconds"] == pytest.approx(9.7)
        assert result["missing"] == 0
