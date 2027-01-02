# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Account attribution and edit boundaries for the two in-process meter feeds."""

from dataclasses import replace
import time

import pytest

from test_api_monitor_energy import ALICE, ApiMonitor, page, start, tokens
from test_energy_host import OWNER, setup
from test_energy_service import PLAN, EnergyService, EnergyStore, Rig
from utils.account_context import OWNER as BACKGROUND, as_api_caller
from utils.energy_service import hardware_sample

SIGNED = replace(BACKGROUND, credential_gen = "local")
KEYLESS = as_api_caller(BACKGROUND)


def test_private_cursor_skips_unauthenticated_completions_and_active_rows():
    monitor = ApiMonitor()
    cursor = page(monitor, SIGNED, server = True)["cursor"]
    for context, n in [(SIGNED, 1), (KEYLESS, 2), (BACKGROUND, 3), (as_api_caller(SIGNED), 4)]:
        start(monitor, context, n)
        start(monitor, context, n + 4, done = False)
    public = page(monitor, SIGNED, cursor)
    private = page(monitor, SIGNED, cursor, server = True)
    assert sorted(tokens(public)) == list(range(1, 9))
    assert all("unattributed" not in row for row in public["entries"])
    assert sorted(tokens(private)) == [1, 4, 5, 8]
    assert not private["partial"]
    assert private["cursor"] == public["cursor"]
    assert sorted(tokens(page(monitor, SIGNED, private["cursor"], server = True))) == [5, 8]


def test_anonymous_burst_never_silently_truncates_authenticated_usage():
    monitor = ApiMonitor(max_entries = 0)
    cursor = page(monitor, SIGNED, server = True)["cursor"]
    start(monitor, SIGNED, 7)
    for _ in range(1024):
        start(monitor, KEYLESS, 5)
    delta = page(monitor, SIGNED, cursor, server = True)
    assert delta["partial"]
    assert not delta["entries"]
    assert not page(monitor, SIGNED, delta["cursor"], server = True)["partial"]


def test_private_price_ignores_keyless_without_changing_machine_cost(tmp_path, monkeypatch):
    rig = Rig()
    monitor = ApiMonitor()
    store = EnergyStore(tmp_path / "usage.db")
    users = {"owner": (SIGNED.username, True), ALICE.account_id: (ALICE.username, True)}
    scope = (SIGNED.account_id, SIGNED.username)

    def reopen():
        return EnergyService(store, monitor, rig.sample, now = lambda: rig.t, directory = users.copy)

    svc = reopen()
    svc.configure(scope, PLAN, "UTC", 0)
    with monkeypatch.context() as clock:
        clock.setattr(time, "time", lambda: rig.t / 1000)
        clock.setattr(time, "monotonic", lambda: rig.mono / 1000)
        for context, n in [(SIGNED, 5), (KEYLESS, 19), (ALICE, 14)]:
            rig.step(1000)
            entry = start(monitor, context, n, done = False)
            rig.step(1000)
            monitor.finish(entry)
            rig.step(1000)
            svc.tick()
    for reader in (svc, reopen()):
        view = reader.view(scope)
        total = view["totals"]["Today"]
        assert total["tokens"] == total["pricedTokens"] == 5
        assert total["genCost"] == pytest.approx(8 * 200 / 3_600_000)
        assert total["cost"] == pytest.approx(8 * 200 * 9 / 3_600_000)
        assert {r["label"]: r["tokens"] for r in view["host"]["rows"]} == {
            SIGNED.username: 5,
            ALICE.username: 14,
        }


@pytest.mark.parametrize("operation", ["erase", "erase_after_poll", "currency", "timezone"])
@pytest.mark.parametrize("clock", ["wall", "monotonic"])
def test_edit_splits_both_feeds_at_exact_cutoff(tmp_path, operation, clock):
    hw, _, service, reopen = setup(tmp_path)
    for n, end in [(123, 3.00025), (11, 3.00075)]:
        hw.complete(OWNER, n, 1, end, n)
        hw.window("owner", 1, end, n)
    if clock == "monotonic":
        for row in [*hw.requests, *hw.events[OWNER]]:
            row.update(
                started_monotonic = hw.mono / 1000 + (row["started_at"] - hw.t / 1000),
                finished_monotonic = hw.mono / 1000 + (row["finished_at"] - hw.t / 1000),
            )
    hw.step()
    service.sampler = service.final_sampler = lambda: dict(
        hw.sample(), cutoff = hw.t + 0.5, monoCutoff = hw.mono + 0.5
    )
    if operation == "erase_after_poll":
        # The preceding poll already put both rows on its recovery queue.
        service.tick()
    if operation.startswith("erase"):
        service.delete(OWNER, "0000-01-01", "9999-12-31", 1)
    else:
        plan = dict(PLAN, currency = "USD") if operation == "currency" else PLAN
        zone = "Etc/GMT-1" if operation == "timezone" else "UTC"
        result = service.configure(OWNER, plan, zone, 1, archive = True)
        assert result["archives"][0]["tokens"] == 123

    def check(reader):
        view = reader.view(OWNER)
        assert view["totals"]["All time"]["tokens"] == 11
        assert [r["tokens"] for r in view["host"]["rows"]] == [11]
        if operation.startswith("erase"):
            assert view["host"]["rows"][0]["seconds"] == pytest.approx(0.00025, abs = 1e-6)

    check(reopen())
    hw.step()
    service.tick()
    check(service)
    check(reopen())
    if operation.startswith("erase"):
        assert reopen().view(OWNER)["totals"]["Today"]["seconds"] == pytest.approx(2.9995)


def test_ordinary_hardware_sample_retains_exact_boundary_for_deletion(monkeypatch):
    with monkeypatch.context() as clock:
        clock.setattr(time, "time_ns", lambda: 1_798_333_200_000_500_000)
        clock.setattr(time, "monotonic_ns", lambda: 3_100_500_000)
        point = hardware_sample(lambda: ({}, {}), lambda **kw: {}, lambda _: [])
    assert point["t"] == 1_798_333_200_000
    assert point["mono"] == 3100
    assert point.get("cutoff") == 1_798_333_200_000.5
    assert point.get("monoCutoff") == 3100.5
