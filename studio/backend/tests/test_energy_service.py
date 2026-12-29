# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import time

import pytest

from utils.account_context import current_account_id
from utils.energy_math import new_book
from utils.energy_service import EnergyService, MeterCurrency, hardware_sample
from utils.energy_store import Conflict, EnergyStore

OWNER = ("abc", "alice")
OTHER = ("xyz", "alice")
PLAN = dict(
    enabled = True,
    mode = "both",
    efficiency = 80,
    extra = 10,
    rates = ["8"],
    currency = "RUB",
    slots = [dict(start = "00:00", zone = 0)],
)


class Rig:
    t = 1798333200000
    mono = 100
    enabled = True

    def __init__(self):
        self.events = {}
        self.reads = 0

    def sample(self):
        self.reads += 1
        return dict(t = self.t, mono = self.mono, cpu = 50, gpu = 100, gpuSet = "1")

    def step(self, n = 3000):
        self.t += n
        self.mono += n

    def energy_snapshot(self, subject, after):
        rows = self.events.get((current_account_id(), subject), [])
        return dict(
            logging_enabled = self.enabled,
            entries = rows[int(after or len(rows)) :],
            partial = False,
            cursor = str(len(rows)),
            server_time = self.t / 1000,
        )

    def complete(
        self,
        scope,
        i,
        start = 1,
        end = 2,
        tokens = 50,
    ):
        self.events.setdefault(scope, []).append(
            dict(
                id = str(i),
                status = "completed",
                started_at = self.t / 1000 + start,
                finished_at = self.t / 1000 + end,
                completion_tokens = tokens,
            )
        )


@pytest.fixture
def rig(tmp_path):
    source = Rig()
    store = EnergyStore(tmp_path / "meter.db")
    svc = EnergyService(store, source, source.sample, now = lambda: source.t)
    svc.configure(OWNER, PLAN, "UTC", 0)
    return svc, source, store


def test_no_browser_tabs_reconnect_and_restart(rig):
    srv, hw, store = rig
    for _ in range(10):
        assert srv.view(OWNER)["sample"]["gpu"] == 100
    assert hw.reads == 1
    hw.complete(OWNER, 1)
    hw.step()
    srv.tick()
    s = srv.view(OWNER)
    total = s["totals"]["Today"]
    assert total["seconds"] == 3 and total["tokens"] == 50
    assert total["cpu"] == pytest.approx(150 / 3600000)
    assert total["gpu"] == pytest.approx(300 / 3600000)
    assert total["cost"] == pytest.approx(200 * 3 * 8 / 3600000)
    assert total["genCost"] == pytest.approx(200 * 8 / 3600000)
    assert total["pricedTokens"] == 50
    hw.step(90000)
    reboot = EnergyService(store, hw, hw.sample, now = lambda: hw.t)
    reboot.tick()
    hw.step()
    reboot.tick()
    state = reboot.view(OWNER)
    assert state["session"] != s["session"]
    assert state["totals"]["Session"]["seconds"] == 3
    assert state["totals"]["All time"]["seconds"] == 6
    assert state["totals"]["All time"]["missing"] == 0


def test_scope_and_stale_tabs(rig):
    svc, hw, store = rig
    svc.configure(OTHER, {**PLAN, "rates": ["4"]}, "UTC", 0)
    hw.complete(OWNER, 1)
    hw.complete(OTHER, 2, tokens = 5)
    hw.step()
    svc.tick()
    assert hw.reads == 3
    assert svc.view(OTHER)["totals"]["Today"]["tokens"] == 5
    with pytest.raises(MeterCurrency):
        svc.configure(OWNER, {**PLAN, "currency": "USD"}, "UTC", 1)
    svc.delete(OWNER, "0000-01-01", "9999-12-31", 1)
    with pytest.raises(Conflict):
        svc.configure(OWNER, PLAN, "UTC", 1)
    with pytest.raises(Conflict):
        svc.migrate(OWNER, dict(plan = PLAN, history = new_book()))
    hw.step()
    svc.tick()
    assert svc.view(OWNER)["totals"]["All time"]["tokens"] == 0
    assert svc.view(OTHER)["totals"]["All time"]["tokens"] == 5
    assert store.load(OWNER)["revision"] == 2


def test_disabled_and_changed_tariff(rig):
    svc, hw, _ = rig
    hw.step(1000)
    svc.configure(OWNER, {**PLAN, "rates": ["4"]}, "UTC", 1)
    hw.step(2000)
    svc.configure(OWNER, {**PLAN, "enabled": False}, "UTC", 2)
    hw.step(60000)
    svc.tick()
    svc.configure(OWNER, PLAN, "UTC", 3)
    hw.step(1000)
    svc.tick()
    s = svc.view(OWNER)["totals"]["Today"]
    assert s["seconds"] == 4 and s["missing"] == 0
    assert s["cost"] == pytest.approx(200 * 24 / 3600000)


def test_failed_write_recovers_without_recharging(rig, monkeypatch):
    svc, hw, store = rig
    hw.complete(OWNER, 1)
    hw.step()
    with monkeypatch.context() as patch:

        def fail(*args, **kwargs):
            raise OSError("disk full")

        patch.setattr(store, "save", fail)
        svc.tick()
        assert svc.view(OWNER)["error"]
        with pytest.raises(OSError):
            svc.delete(OWNER, "0000-01-01", "9999-12-31", 1)
    hw.step()
    svc.tick()
    assert not svc.view(OWNER)["error"]
    s = store.load(OWNER)["history"]["days"]
    total = next(iter(s.values()))["sum"]
    assert total["tokens"] == 50 and total["seconds"] == 6


def test_worker_without_reads_and_exclusive_writer(rig):
    _, hw, store = rig
    srv = EnergyService(store, hw, hw.sample, now = lambda: hw.t, interval = 0.03)
    other = EnergyService(store, hw, hw.sample)
    srv.start()
    try:
        with pytest.raises(OSError):
            other.start()
        deadline = time.monotonic() + 3
        while hw.reads < 2 and time.monotonic() < deadline:
            time.sleep(0.005)
        hw.step()
        while hw.reads < 3 and time.monotonic() < deadline:
            time.sleep(0.005)
        hw.step(500)
    finally:
        srv.stop()
    assert not srv.thread.is_alive()
    assert srv.view(OWNER)["totals"]["Today"]["seconds"] == 3.5
    other.start()
    other.stop()


def test_gpu_set_missing_and_cpu_independent():
    g = dict(
        available = True,
        backend = "cuda",
        devices = [dict(index = 1, power_draw_w = 30), dict(index = 0, power_draw_w = 60)],
    )

    def measure():
        return hardware_sample(lambda: (g, {}), lambda **kw: dict(power_draw_w = 10), lambda g: [])

    a = measure()
    assert a["gpu"] == 90
    g["devices"].reverse()
    assert measure()["gpuSet"] == a["gpuSet"]
    g["devices"][0]["power_draw_w"] = None
    assert measure()["gpu"] is None and measure()["cpu"] == 10


def test_tariff_change_does_not_break_active_generation(rig):
    srv, hw, store = rig
    snap = hw.energy_snapshot
    running = dict(
        id = "gen",
        started_at = hw.t / 1000 + 0.5,
        finished_at = None,
        completion_tokens = None,
        status = "running",
    )
    hw.energy_snapshot = lambda *a: {**snap(*a), "entries": [running]}
    hw.step(1000)
    srv.configure(OWNER, {**PLAN, "rates": ["4"]}, "UTC", 1)
    running.update(finished_at = hw.t / 1000 + 1, completion_tokens = 50, status = "completed")
    hw.step(2000)
    srv.tick()
    assert not srv.view(OWNER)["error"]
    result = srv.view(OWNER)["totals"]["Today"]
    assert result["pricedTokens"] == 50 and result["genSeconds"] == 1.5
    assert result["genCost"] == pytest.approx((0.5 * 8 + 4) * 200 / 3600000)


def test_same_tick_edits_keep_the_old_price_for_delayed_measurements(rig):
    srv, hw, store = rig
    hw.complete(OWNER, 1, start = 2.25, end = 2.75, tokens = 5)
    hw.step()
    srv.sampler = lambda: dict(hw.sample(), cpuStamp = hw.t - 1000)
    srv.tick()
    # Both saves see the same millisecond as the poll. Only the final
    # price applies going forward, and neither edit can reprice the reply.
    srv.configure(OWNER, {**PLAN, "rates": ["6"]}, "UTC", 1)
    srv.configure(OWNER, {**PLAN, "rates": ["4"]}, "UTC", 2)
    hw.step()
    srv.sampler = hw.sample
    srv.tick()
    s = next(iter(store.load(OWNER)["history"]["days"].values()))["sum"]
    assert s["seconds"] == 6 and s["missing"] == 0
    assert s["cost"] == pytest.approx(200 * (3 * 8 + 3 * 4) / 3600000)
    assert s["genCost"] == pytest.approx(200 * 0.5 * 8 / 3600000)
    assert s["pricedTokens"] == 5


def test_real_monitor_request_burst(rig, monkeypatch):
    from core.inference.api_monitor import ApiMonitor
    from utils.account_context import AccountContext, run_as

    _, hw, store = rig
    mon = ApiMonitor()
    srv = EnergyService(store, mon, hw.sample, now = lambda: hw.t)
    srv.tick()
    clock = [hw.t / 1000 + 0.1]
    offset = hw.t / 1000 - hw.mono / 1000
    monkeypatch.setattr(time, "time", lambda: clock[0])
    monkeypatch.setattr(time, "monotonic", lambda: clock[0] - offset)

    def complete():
        for i in range(1000):
            entry = mon.start(
                endpoint = "/v1/chat/completions",
                method = "POST",
                model = "test",
                prompt = "not persisted",
                subject = OWNER[1],
                via_api_key = bool(i % 2),
            )
            clock[0] += 0.001
            mon.set_usage(entry, completion_tokens = 3)
            mon.finish(entry)
            clock[0] += 0.001

    run_as(AccountContext(*OWNER, credential_gen = "session"), complete)
    hw.step()
    srv.tick()
    hw.step()
    srv.tick()
    total = srv.view(OWNER)["totals"]["Today"]
    assert not srv.view(OWNER)["error"]
    assert total["tokens"] == total["pricedTokens"] == 3000
    assert len(mon.snapshot()) == 50
    assert "not persisted" not in str(store.load(OWNER))


def test_shutdown_uses_next_publication_without_charging_wait(monkeypatch, rig):
    from utils import energy_service

    srv, hw, _ = rig
    start = hw.t
    hw.step()

    def read_cpu(**kw):
        yield_from = next(stamps)
        return {
            "sampled_at_ms": yield_from,
            "power_draw_w": 50 if yield_from == start + 2000 else 90,
        }

    stamps = iter((start + 2000, start + 4000))
    gpu = {"available": True, "devices": [{"power_draw_w": 100}]}

    def trace(info):
        end = 3000 if next(polled, True) else 2750
        return [(start + i, 100) for i in range(0, end + 1, 250)]

    polled = iter([False])
    monkeypatch.setattr(energy_service, "_now", lambda: start + 3000)
    monkeypatch.setattr(time, "monotonic_ns", lambda: hw.mono * 1000000)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    srv.final_sampler = lambda: hardware_sample(lambda: (gpu, {}), read_cpu, trace, settle = True)
    srv.meters[OWNER].point["gpuSet"] = hardware_sample(
        lambda: (gpu, {}), lambda **kw: {}, lambda g: []
    )["gpuSet"]
    srv.tick(finalize = True)
    s = srv.view(OWNER)["totals"]["Today"]
    assert s["seconds"] == 3 and s["missing"] == 0
    assert s["cpu"] == pytest.approx((100 + 60) / 3600000)
    assert s["gpu"] == pytest.approx(300 / 3600000)
    assert srv.meters[OWNER].point["t"] == start + 3000


def test_shutdown_without_fresh_cpu_does_not_invent_a_reading(monkeypatch):
    from utils import energy_service

    now = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    monkeypatch.setattr(time, "sleep", lambda s: now.__setitem__(0, now[0] + s))
    monkeypatch.setattr(energy_service, "_now", lambda: 3000)
    stale = lambda **kw: dict(sampled_at_ms = 2000, power_draw_w = 40)
    p = hardware_sample(lambda: ({}, {}), stale, lambda _: [], settle = True)
    assert p["cpuStamp"] == 2000 and 0 < now[0] < 2.6


def test_gpu_accounting_works_without_optional_cpu_module(monkeypatch, tmp_path):
    import sys
    from types import ModuleType
    from utils import energy_service

    hw = Rig()
    monkeypatch.setitem(sys.modules, "routes.system_live", ModuleType("routes.system_live"))
    monkeypatch.setattr(energy_service, "_now", lambda: hw.t)
    monkeypatch.setattr(time, "monotonic_ns", lambda: hw.mono * 1_000_000)

    def sample():
        return hardware_sample(
            lambda: (dict(available = True, devices = [{"power_draw_w": 100}]), {}),
            read_trace = lambda _: [],
        )

    svc = EnergyService(EnergyStore(tmp_path / "gpu.db"), hw, sample, now = lambda: hw.t)
    svc.configure(OWNER, {**PLAN, "mode": "gpu", "extra": 0, "efficiency": 100}, "UTC", 0)
    hw.complete(OWNER, "generation")
    hw.step()
    svc.tick()
    state = svc.view(OWNER)
    total = state["totals"]["Today"]
    assert state["sample"]["cpu"] is None
    assert total["seconds"] == 3 and total["missing"] == 0
    assert total["gpu"] == pytest.approx(300 / 3600000)
    assert total["cost"] == pytest.approx(8 * 300 / 3600000)
    assert total["pricedTokens"] == 50


def test_cpu_failure_does_not_cancel_final_gpu_publication(monkeypatch):
    from utils import energy_service

    stamps = iter((2750, 2850, 3000))

    def trace(gpu):
        return [(next(stamps), 100)]

    cpus = iter([dict(sampled_at_ms = 2000, power_draw_w = 40)])

    def cpu(**kwargs):
        return next(cpus)

    monkeypatch.setattr(energy_service, "_now", lambda: 3000)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    point = hardware_sample(lambda: ({}, {}), cpu, trace, settle = True)
    assert point["gpuTrace"][-1][0] == 3000
    assert point["cpuStamp"] == 2000


def test_worker_reloads_settings_after_acquiring_the_writer_lease(rig):
    srv, hw, store = rig
    waiting = EnergyService(store, hw, hw.sample, now = lambda: hw.t)
    assert waiting.view(OWNER)["plan"]["enabled"]
    srv.configure(OWNER, {**PLAN, "enabled": False}, "UTC", 1)
    waiting.start()
    try:
        assert not waiting.view(OWNER)["plan"]["enabled"]
        assert OWNER not in waiting.active
    finally:
        waiting.stop()


def test_stopped_service_cannot_rewrite_the_next_writers_archive(rig):
    srv, hw, store = rig
    srv.stop()
    with pytest.raises(RuntimeError):
        srv.configure(OWNER, {**PLAN, "enabled": False}, "UTC", 1)
    assert store.load(OWNER)["revision"] == 1


def test_transient_shutdown_write_retries_only_the_checkpoint(rig, monkeypatch):
    import sqlite3

    srv, hw, store = rig
    original = store.save
    calls = []

    def interrupted(*a, **kw):
        calls.append(True)
        if len(calls) == 1:
            raise sqlite3.OperationalError("database is locked")
        return original(*a, **kw)

    monkeypatch.setattr(store, "save", interrupted)
    hw.complete(OWNER, 1)
    hw.step()
    srv.tick(finalize = True)
    assert not srv.view(OWNER)["error"]
    total = next(iter(store.load(OWNER)["history"]["days"].values()))["sum"]
    assert total["tokens"] == 50 and total["seconds"] == 3
    assert hw.reads == 2 and len(calls) == 2


def test_final_publication_on_disable_preserves_cutoff_and_other_users(rig):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    srv, hw, store = rig
    srv.configure(OTHER, PLAN, "UTC", 0)
    start = hw.t
    hw.step()
    waiting = Event()
    publish = Event()

    def final():
        point = hw.sample()
        waiting.set()
        if not publish.wait(3):
            raise TimeoutError("waiting for final publication")
        return point

    srv.final_sampler = final
    with ThreadPoolExecutor(max_workers = 2) as pool:
        future = pool.submit(srv.configure, OWNER, {**PLAN, "enabled": False}, "UTC", 1)
        try:
            assert waiting.wait(1)
            hw.step(200)
            pool.submit(srv.tick).result(timeout = 1)
            with pytest.raises(Conflict):
                srv.delete(OWNER, "0000-01-01", "9999-12-31", 1)
            assert srv.view(OTHER)["totals"]["Today"]["seconds"] == pytest.approx(3.2)
            assert srv.view(OWNER)["sample"]["t"] == start
        finally:
            publish.set()
        result = future.result(timeout = 2)
    assert result["totals"]["Today"]["seconds"] == 3
    assert not result["plan"]["enabled"] and result["revision"] == 2


def test_deleting_one_day_does_not_rewrite_unrelated_archive_rows(rig):
    from contextlib import closing
    from storage import sqlite_gate

    srv, hw, store = rig
    hw.step()
    srv.tick()
    first = srv.view(OWNER)["today"]
    hw.step(86400000)
    srv.tick()
    day = srv.view(OWNER)["today"]
    assert day != first
    with closing(sqlite_gate.connect(store.path)) as conn:
        conn.execute(
            "CREATE TRIGGER keep_cold_days BEFORE DELETE ON energy_days "
            f"WHEN OLD.day = '{first}' BEGIN SELECT RAISE(ABORT,'rewriting archive'); END"
        )
    srv.delete(OWNER, day, day, 1)
    saved = store.load(OWNER)["history"]["days"]
    assert set(saved) == {first}


def test_sensor_outage_does_not_prevent_manual_disable(rig, monkeypatch):
    srv, hw, store = rig
    hw.step()

    def failed():
        raise OSError("Sensor unavailable")

    monkeypatch.setattr(time, "monotonic_ns", lambda: hw.mono * 1000000)
    srv.final_sampler = failed
    state = srv.configure(OWNER, {**PLAN, "enabled": False}, "UTC", 1)
    assert not state["plan"]["enabled"] and not store.active()
    assert state["totals"]["Today"]["missing"] == 3
    assert state["totals"]["Today"]["cost"] == 0


def test_request_started_during_shutdown_wait_is_outside_meter_window(rig):
    srv, hw, _ = rig
    hw.step()

    def delayed():
        sample = hw.sample()
        hw.complete(OWNER, "later", start = 0.1, end = 0.3)
        hw.step(2000)
        return sample

    srv.final_sampler = delayed
    srv.tick(finalize = True)
    assert srv.view(OWNER)["totals"]["Today"]["tokens"] == 0


def test_latest_reply_waits_for_the_sensor_instead_of_showing_previous_price(rig):
    srv, hw, _ = rig
    hw.complete(OWNER, 1, start = 0.1, end = 0.6, tokens = 7)
    hw.step()
    srv.tick()
    assert srv.view(OWNER)["totals"]["Generation"]["pricedTokens"] == 7

    hw.complete(OWNER, 2, start = 1.1, end = 2.7, tokens = 150)
    hw.step()
    srv.sampler = lambda: dict(hw.sample(), cpuStamp = hw.t - 2000)
    srv.tick()
    v = srv.view(OWNER)
    assert v.get("waiting") and v["busy"]
    assert v["totals"]["Session"]["pricedTokens"] == 7
    hw.step()
    srv.tick()
    v = srv.view(OWNER)
    assert not v["waiting"] and not v["busy"]
    assert v["totals"]["Generation"]["pricedTokens"] == 150
    assert v["totals"]["Session"]["pricedTokens"] == 157


@pytest.mark.parametrize("start, waiting", [(1.8, False), (2.1, True)])
def test_latest_distinguishes_overlaps_from_new_groups_behind_a_sensor(rig, start, waiting):
    srv, hw, _ = rig
    hw.complete(OWNER, 1, start = 0.1, end = 2, tokens = 5)
    hw.complete(OWNER, 2, start = start, end = 2.8, tokens = 3)
    hw.step()
    srv.sampler = lambda: dict(hw.sample(), cpuStamp = hw.t - 2000)
    srv.tick()
    v = srv.view(OWNER)
    assert v["history"]["pending"]
    assert v.get("waiting") is waiting
    hw.step()
    srv.tick()
    v = srv.view(OWNER)
    assert v["totals"]["Generation"]["pricedTokens"] == (3 if waiting else 8)
    assert v["totals"]["Session"]["pricedTokens"] == 8


@pytest.mark.parametrize("lag", [1000, 3000])
def test_restart_keeps_known_tokens_once_even_when_no_interval_settled(rig, lag):
    srv, hw, store = rig
    hw.complete(OWNER, 1, start = 2.15, end = 2.65, tokens = 100)
    hw.step()
    srv.sampler = lambda: dict(hw.sample(), cpuStamp = hw.t - lag)
    srv.tick()
    # Simulate a crash after a successful checkpoint. No final sample.
    for _ in range(2):
        hw.step(90000)
        srv = EnergyService(store, hw, hw.sample, now = lambda: hw.t)
        srv.tick()
        v = srv.view(OWNER)
        s = v["totals"]["Today"]
        assert s["tokens"] == 100
        assert s["pricedTokens"] == 0 and s["partialTokens"]
        assert s["missing"] == lag / 1000
        assert s["seconds"] == 3 - lag / 1000
        assert v["totals"]["Generation"]["incomplete"]
        assert v["totals"]["Session"]["tokens"] == 0
    hw.step()
    srv.tick()
    assert srv.view(OWNER)["totals"]["Today"]["tokens"] == 100


def test_recovery_marker_replaced_on_clean_shutdown(rig):
    srv, hw, store = rig
    hw.complete(OWNER, 1, start = 2.15, end = 2.65, tokens = 100)
    hw.step()
    srv.sampler = lambda: dict(hw.sample(), cpuStamp = hw.t - 1000)
    srv.tick()
    hw.step(400)
    srv.tick(finalize = True)
    reboot = EnergyService(store, hw, hw.sample, now = lambda: hw.t)
    s = reboot.view(OWNER)["totals"]["Today"]
    assert s["tokens"] == s["pricedTokens"] == 100
    assert s["missing"] == 0 and s["seconds"] == pytest.approx(3.4)


def test_crash_after_terminal_callback_during_sensor_poll(rig):
    srv, hw, store = rig
    hw.complete(OWNER, 1, start = 3.01, end = 3.1, tokens = 19)
    hw.step()
    srv.tick()
    hw.step(30000)
    reboot = EnergyService(store, hw, hw.sample, now = lambda: hw.t)
    s = reboot.view(OWNER)["totals"]["Today"]
    assert s["tokens"] == 19 and s["pricedTokens"] == 0 and s["partialTokens"]
    assert s["seconds"] == 3 and s["missing"] == 0


def test_busy_sqlite_waits_once_per_poll_without_losing_other_accounts(rig, monkeypatch):
    from contextlib import closing
    from storage import sqlite_gate

    srv, hw, store = rig
    scopes = [OWNER, OTHER, ("abc", "bob")]
    for scope in scopes[1:]:
        srv.configure(scope, PLAN, "UTC", 0)
    for i, scope in enumerate(scopes, 1):
        hw.complete(scope, i, tokens = i)

    # Count transactions under a real lock, independently of OS timer granularity.
    attempted = []
    connect = sqlite_gate.connect

    def trace(*args, **kwargs):
        db = connect(*args, **{**kwargs, "timeout": 0.01})
        db.set_trace_callback(
            lambda sql: attempted.append(sql) if sql == "BEGIN IMMEDIATE" else None
        )
        return db

    with closing(connect(store.path)) as writer, monkeypatch.context() as patch:
        writer.execute("BEGIN IMMEDIATE")
        patch.setattr(sqlite_gate, "connect", trace)
        hw.step()
        srv.tick()
        assert len(attempted) == 1
        for i, scope in enumerate(scopes, 1):
            v = srv.view(scope)
            assert v["error"] and v["totals"]["Today"]["tokens"] == i
            assert v["totals"]["Today"]["seconds"] == 3
    hw.step()
    srv.tick()
    for i, scope in enumerate(scopes, 1):
        assert not srv.view(scope)["error"]
        s = next(iter(store.load(scope)["history"]["days"].values()))["sum"]
        assert s["seconds"] == 6 and s["missing"] == 0
        assert s["pricedTokens"] == s["tokens"] == i


def test_late_revocation_does_not_block_persistence_or_disable_at_midnight(rig):
    srv, hw, store = rig
    # One 200 ms crossing group and one 450 ms group on the new day.
    # After removing the latter, the remaining cost is a few ulps below
    # the crossing subtotal. A later overlapping request must not stop writes.
    hw.t = 1767311999000
    hw.mono = 100
    hw.events.clear()
    plan = {**PLAN, "rates": ["10"], "efficiency": 100, "extra": 0}
    srv.sampler = lambda: dict(hw.sample(), cpu = 100, gpu = 40)
    srv.final_sampler = srv.sampler
    srv.configure(OTHER, plan, "UTC", 0)
    hw.complete(OTHER, 1, start = 0.9, end = 1.1, tokens = 7)
    hw.complete(OTHER, 2, start = 2.2, end = 2.65, tokens = 6)
    hw.step(2651)
    srv.tick()
    assert srv.view(OTHER)["totals"]["Today"]["pricedTokens"] == 13
    hw.complete(OTHER, 3, start = -0.002, end = 0.001, tokens = 3)
    hw.step()
    srv.tick()
    state = srv.view(OTHER)
    assert not state["error"]
    saved = store.load(OTHER)["history"]["days"][state["today"]]["sum"]
    assert saved["tokens"] == 16 and saved["pricedTokens"] == 7
    assert saved["genCost"] == pytest.approx(0.2 * 140 * 10 / 3600000)
    hw.step()
    srv.configure(OTHER, {**plan, "enabled": False}, "UTC", 1)
    assert OTHER not in store.active()


def test_day_estimate_survives_restart_without_tainting_a_measured_generation(rig):
    srv, hw, store = rig
    start = hw.t
    hw.complete(OWNER, 1, start = 0.9, end = 2, tokens = 100)
    hw.step()
    trace = [(start + t, 100) for t in range(0, 3001, 100) if not 0 < t < 700]
    srv.sampler = lambda: dict(hw.sample(), gpuTrace = trace)
    srv.tick()
    reboot = EnergyService(store, hw, hw.sample, now = lambda: hw.t)
    for service in (srv, reboot):
        totals = service.view(OWNER)["totals"]
        assert totals["All time"].get("estimated")
        assert totals["Today"].get("estimated")
        assert not totals["Generation"].get("estimated")
        assert totals["Generation"]["pricedTokens"] == 100
        assert totals["Generation"]["genCost"] == pytest.approx(1.1 * 200 * 8 / 3600000)


def test_delete_current_unsettled_generation_does_not_recover_it(rig):
    srv, hw, store = rig
    hw.complete(OWNER, 1, start = 2.15, end = 2.65, tokens = 100)
    hw.step()
    srv.sampler = lambda: dict(hw.sample(), cpuStamp = hw.t - 1000)
    srv.tick()
    today = srv.view(OWNER)["today"]
    cleared = srv.delete(OWNER, today, today, 1)
    assert not cleared["waiting"] and not cleared["busy"]
    reboot = EnergyService(store, hw, hw.sample, now = lambda: hw.t)
    v = reboot.view(OWNER)
    assert not v["history"]["days"] and not v["totals"]["Generation"]["tokens"]
    assert not v["totals"]["Today"]["missing"] and not v["totals"]["Today"]["tokens"]


def test_second_reply_after_a_pending_group_during_sensor_read(rig):
    srv, hw, _ = rig
    hw.complete(OWNER, 1, start = 0.1, end = 2.4, tokens = 5)
    hw.complete(OWNER, 2, start = 3.01, end = 3.1, tokens = 19)
    hw.step()
    srv.sampler = lambda: dict(hw.sample(), cpuStamp = hw.t - 1000)
    srv.tick()
    assert srv.view(OWNER)["waiting"]
    hw.step()
    srv.tick()
    v = srv.view(OWNER)
    assert not v["waiting"]
    assert v["totals"]["Generation"]["pricedTokens"] == 19
    assert v["totals"]["Session"]["pricedTokens"] == 24
