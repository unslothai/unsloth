# SPDX-License-Identifier: AGPL-3.0-only
"""Retain completed observations across partial telemetry and clock failures."""

from types import SimpleNamespace

import pytest

from test_energy_host import OWNER, setup
from test_energy_math import J, PLAN, T, new_book, point, request, tick, today
from test_meter_gpu_power import Driver
from utils import gpu_power


@pytest.mark.parametrize("drift", [-990, -500, 500, 990])
@pytest.mark.parametrize("midnight", [False, True])
def test_machine_uses_one_observed_rate_and_date_for_all_accounts(tmp_path, drift, midnight):
    start = T - 1000 if midnight else None
    rates = (8, 2) if midnight else (2, 8)
    for actor in ("x", "owner"):
        root = tmp_path / actor
        root.mkdir()
        hw, _, service, reopen = setup(root, start)
        hw.window(actor, 0.005, 2.990, 50)
        rows = [hw.requests[-1]]
        if actor == "owner":
            hw.complete(OWNER, 0, 0.005, 2.990, 50)
            rows.append(hw.events[OWNER][-1])
        for row in rows:
            row.update(
                started_monotonic = (hw.mono + 5) / 1000,
                finished_monotonic = (hw.mono + 2990) / 1000,
            )
        hw.step()
        hw.t += drift
        service.tick()
        for reader in (service, reopen()):
            view = reader.view(OWNER)
            total = view["totals"]["All time"]
            assert total["kwh"] * J == pytest.approx(600)
            assert total["cost"] * J == pytest.approx(200 * (rates[0] + 2 * rates[1]))
            assert total["tokens"] == (50 if actor == "owner" else 0)
            if midnight:
                for day, rate, seconds in zip(
                    (view["health"]["dayBefore"], view["totals"]["Today"]), rates, (1, 2)
                ):
                    assert day["seconds"] == pytest.approx(seconds)
                    assert day["cost"] == pytest.approx(day["kwh"] * rate)


@pytest.mark.parametrize("empty_endpoint", [False, True])
def test_invalid_lhm_publication_preserves_measured_prefix(empty_endpoint):
    from routes.system_live import _PackageHistory

    history = _PackageHistory()
    history.running = True
    start = point(0, 0, cpuTrace = history.snapshot(T, 100))
    history.add(T + 2000, 300)
    history.add(T + 4000, None)
    if empty_endpoint:
        end = point(4000, 4000, cpu = None, cpuTrace = history.snapshot(T + 4000, None))
    else:
        end = point(6000, 6000, cpuTrace = history.snapshot(T + 6000, 100))
    h = new_book()
    tick(h, start, end, [request(500, 1500)])
    assert h["generation"]["cpu"] * J == pytest.approx(200)
    assert h["generation"]["pricedTokens"] == 50
    assert not h["generation"].get("estimated")
    cpu = h["days"]["2026-01-02"]["quality"]["cpu"]
    assert cpu["measured"] == pytest.approx(2)
    if empty_endpoint:
        assert today(h)["missing"] == pytest.approx(2)
    else:
        assert cpu["interpolated"] == pytest.approx(4)


class Pulse(Driver):
    calls = 0

    def nvmlDeviceGetSamples(self, handle, field, after, kind, count, batch):
        self.calls += 1
        if self.calls == 2:
            return 999
        kind._obj.value = 1
        count._obj.value = 21
        for i in range(21):
            batch[i].timestamp = (T + i * 100) * 1000
            batch[i].milliwatts = 300000 if 5 <= i <= 15 else 20000
        return 0


def test_nvml_retry_exposes_only_fresh_samples_from_same_device(monkeypatch):
    now = [2.0]
    clock = SimpleNamespace(
        monotonic = lambda: now[0],
        time_ns = lambda: int((T + 1000 * now[0]) * 1000000),
        sleep = lambda seconds: now.__setitem__(0, now[0] + seconds),
    )
    monkeypatch.setattr(gpu_power, "time", clock)
    monkeypatch.setattr(gpu_power, "_open_driver", Pulse)
    reader = gpu_power._Reader()
    reader.running = True
    reader.expires = 10
    reader._run()
    assert not reader.running and reader.retry > 3
    now[0] = 3
    trace = reader.snapshot()
    h = new_book()
    tick(
        h,
        point(0, gpu = 20),
        point(3000, gpu = 20, gpuTrace = trace),
        [request(600, 1400)],
        plan = dict(PLAN, mode = "gpu"),
    )
    assert h["generation"]["gpu"] * J == pytest.approx(240)
    assert not h["generation"].get("estimated")
    assert today(h)["estimated"]
    assert len(trace) == 21
    now[0] = 11
    assert not reader.snapshot()
    assert not reader.running


def test_nvml_retry_never_mixes_visible_adapters(monkeypatch):
    reader = gpu_power._Reader()
    reader.retry = float("inf")
    monkeypatch.setattr(gpu_power, "_reader", reader)
    gpu = {"available": True, "backend": "cuda", "devices": [{"index": 0, "name": "A"}]}
    assert not gpu_power.history(gpu)
    item = (gpu_power.time.time_ns() / 1000000, 20)
    reader.samples.append(item)
    assert gpu_power.history(gpu) == [item]
    gpu["devices"][0]["name"] = "B"
    assert not gpu_power.history(gpu)
    gpu["devices"][0]["name"] = "A"
    assert not gpu_power.history(gpu)
