# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The periodic linked-folder rescan waits out a saturated disk instead of stalling the server.

Under a model download the rescan's first touch of a cold page waits behind the writeback for tens
of seconds, and /api/health waited with it. A timer tick is now held while the disk is saturated;
an explicit wake is never held, and a held tick runs later, so no folder change is skipped.
"""

from __future__ import annotations

import threading

import pytest

from utils.account_context import AccountContext

ALICE = AccountContext("alice-disk-account", "alice")


class _ScriptedWake:
    """Stands in for the worker's wake event: each wait returns the next scripted result."""

    def __init__(self, events: list, results: list[bool]):
        self.events = events
        self.results = list(results)

    def wait(self, timeout = None):
        self.events.append(("wait", timeout))
        return self.results.pop(0) if self.results else False

    def clear(self):
        pass

    def set(self):
        pass


@pytest.fixture
def worker(monkeypatch):
    from core.rag import config
    from core.rag import folder_sync as module

    monkeypatch.setattr(config, "FOLDER_SYNC_INTERVAL_S", 30.0)
    monkeypatch.setattr(config, "FOLDER_SYNC_MAX_DEFER_S", 600.0, raising = False)
    monkeypatch.setattr(module, "job_accounts", lambda: [ALICE])
    monkeypatch.setattr(module, "_last_job_account", None, raising = False)

    def run(
        *,
        saturated: list[bool],
        wakes: list[bool] = (),
        periodic_runs: int = 1,
    ):
        events: list = []
        stop = threading.Event()
        checks = list(saturated)

        def disk_saturated():
            value = checks.pop(0) if checks else False
            events.append(("saturated", value))
            return value

        def initialize(project_exists, *, recover = False):
            events.append(("init", recover))
            if not recover and sum(1 for e in events if e == ("init", False)) >= periodic_runs:
                stop.set()

        def next_job():
            events.append(("poll",))
            return None

        monkeypatch.setattr(module, "_disk_saturated", disk_saturated, raising = False)
        monkeypatch.setattr(module, "_write_rate_mib_s", lambda: None, raising = False)
        monkeypatch.setattr(module, "_initialize_account_sync", initialize)
        monkeypatch.setattr(module, "_next_account_job", next_job)
        monkeypatch.setattr(module, "_wake", _ScriptedWake(events, list(wakes)))
        runner = threading.Thread(target = module._worker, args = (stop, None), daemon = True)
        runner.start()
        runner.join(timeout = 10)
        assert not runner.is_alive(), events
        return events

    return run


def _after_first_wait(events):
    return events[events.index(("wait", 30.0)) :]


def test_timer_tick_waits_until_the_disk_is_no_longer_saturated(worker):
    events = worker(saturated = [True, True, False])
    tail = _after_first_wait(events)
    periodic = tail.index(("init", False))
    held = tail[:periodic]
    # No SQLite touch (queue poll or rescan) while saturated; the rescan runs once the disk is free.
    assert ("poll",) not in held
    assert [e for e in held if e[0] == "saturated"] == [
        ("saturated", True),
        ("saturated", True),
        ("saturated", False),
    ]
    assert held[-1] == ("saturated", False)
    assert all(0 < e[1] <= 10.0 for e in held[1:] if e[0] == "wait")


def test_idle_disk_runs_the_rescan_on_the_first_tick(worker):
    events = worker(saturated = [False])
    tail = _after_first_wait(events)
    assert tail[:3] == [("wait", 30.0), ("saturated", False), ("init", False)]


def test_explicit_wake_is_never_held(worker):
    # A sync request sets the wake event: it runs at once even on a saturated disk.
    events = worker(saturated = [True, True, True], wakes = [True])
    tail = _after_first_wait(events)
    assert tail[1] == ("init", False)
    assert not any(e[0] == "saturated" for e in tail[:2])


def test_wake_during_the_hold_ends_it(worker):
    events = worker(saturated = [True, True, True, True], wakes = [False, False, True])
    tail = _after_first_wait(events)
    periodic = tail.index(("init", False))
    assert [e for e in tail[:periodic] if e[0] == "saturated"] == [("saturated", True)] * 2


def test_hold_is_capped_so_changes_are_only_delayed(worker, monkeypatch):
    from core.rag import config
    from core.rag import folder_sync as module

    clock = [1000.0]

    class _Time:
        @staticmethod
        def monotonic():
            return clock[0]

        def __getattr__(self, name):
            import time
            return getattr(time, name)

    monkeypatch.setattr(config, "FOLDER_SYNC_MAX_DEFER_S", 12.0)
    monkeypatch.setattr(module, "time", _Time())
    original = _ScriptedWake.wait

    def wait(self, timeout = None):
        clock[0] += timeout or 0
        return original(self, timeout)

    monkeypatch.setattr(_ScriptedWake, "wait", wait)
    events = worker(saturated = [True] * 100)
    tail = _after_first_wait(events)
    periodic = tail.index(("init", False))
    waits = [e[1] for e in tail[1:periodic] if e[0] == "wait"]
    assert waits == [10.0, 2.0]


def test_zero_cap_disables_the_hold(worker, monkeypatch):
    from core.rag import config

    monkeypatch.setattr(config, "FOLDER_SYNC_MAX_DEFER_S", 0.0)
    events = worker(saturated = [True, True])
    tail = _after_first_wait(events)
    assert tail[1] == ("init", False)


def test_saturation_reads_io_pressure_and_the_writeback_rate(tmp_path, monkeypatch):
    from core.rag import config
    from core.rag import folder_sync as module

    psi = tmp_path / "io"
    vmstat = tmp_path / "vmstat"
    clock = [100.0]
    monkeypatch.setattr(module, "_PSI_IO_PATH", str(psi))
    monkeypatch.setattr(module, "_VMSTAT_PATH", str(vmstat))
    monkeypatch.setattr(module, "_PAGE_MIB", 4096 / 2**20)
    monkeypatch.setattr(module, "_write_baseline", None)
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(config, "FOLDER_SYNC_DEFER_IO_PSI", 20.0)
    monkeypatch.setattr(config, "FOLDER_SYNC_DEFER_WRITE_MIB_S", 32.0)

    # No procfs (macOS, Windows): never held.
    assert module._disk_saturated() is False

    def written(pages):
        vmstat.write_text(f"nr_dirty 10\nnr_written {pages}\nnr_dirtied {pages}\n")

    written(1_000_000)
    assert module._disk_saturated() is False  # first sample: a baseline only
    clock[0] += 30
    written(1_000_000 + 30 * 256)  # 1 MiB/s: a quiet disk
    assert module._disk_saturated() is False
    clock[0] += 30
    written(1_000_000 + 30 * 256 + 30 * 100 * 256)  # 100 MiB/s: a download writing back
    assert module._disk_saturated() is True

    clock[0] += 30
    psi.write_text(
        "some avg10=3.50 avg60=1.00 avg300=0.20 total=1\nfull avg10=1.00 avg60=0 avg300=0 total=1\n"
    )
    assert module._disk_saturated() is False
    psi.write_text(
        "some avg10=87.10 avg60=60.00 avg300=20.00 total=1\nfull avg10=80.00 avg60=0 avg300=0 total=1\n"
    )
    clock[0] += 30
    assert module._disk_saturated() is True
