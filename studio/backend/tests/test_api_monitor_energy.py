# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Energy deltas retain their sequence across UI removals and account renames."""

import pytest

from core.inference.api_monitor import ApiMonitor
from utils.account_context import AccountContext, run_as


ALICE = AccountContext("id-a", "alice", credential_gen = "session-a")
RENAMED = AccountContext("id-a", "carol", credential_gen = "session-a")
NEW_ALICE = AccountContext("id-b", "alice", credential_gen = "session-b")


def start(
    monitor,
    user,
    tokens,
    *,
    done = True,
    generates_text = True,
):
    entry = run_as(
        user,
        monitor.start,
        endpoint = "/v1/chat/completions",
        method = "POST",
        model = "example",
        prompt = "private",
        subject = user.username,
        via_api_key = user.via_api_key,
        generates_text = generates_text,
    )
    monitor.set_usage(entry, completion_tokens = tokens)
    if done:
        # Worker completion need not run in the initiating account context.
        monitor.finish(entry)
    return entry


def page(
    monitor,
    user,
    cursor = None,
    *,
    server = False,
):
    get = monitor.account_energy_snapshot if server else monitor.energy_snapshot
    return run_as(user, get, user.username, cursor)


def tokens(snapshot):
    return [entry["completion_tokens"] for entry in snapshot["entries"]]


@pytest.mark.parametrize("operation", ["remove_old", "remove_new", "clear", "clear_all"])
def test_deletion_retains_subscription_and_other_completions(operation):
    monitor = ApiMonitor()
    initial = page(monitor, ALICE)["cursor"]
    old = start(monitor, ALICE, 7)
    before = page(monitor, ALICE, initial)
    assert tokens(before) == [7]
    cursor = before["cursor"]
    new = start(monitor, ALICE, 11)
    if operation.startswith("remove"):
        entry = old if operation == "remove_old" else new
        assert run_as(ALICE, monitor.remove, entry, subject = "alice") == "removed"
    elif operation == "clear":
        run_as(ALICE, monitor.clear, subject = "alice")
    else:
        monitor.clear()
    start(monitor, ALICE, 13)
    expected = [11, 13] if operation == "remove_old" else [13]
    public = page(monitor, ALICE, cursor)
    assert tokens(public) == expected
    assert public["partial"]
    # A browser must be told about history edits. The backend knows which
    # completions have already been consumed and only flags actual gaps.
    server = page(monitor, ALICE, cursor, server = True)
    assert tokens(server) == expected
    assert server["partial"] is (operation != "remove_old")
    start(monitor, ALICE, 17)
    after = page(monitor, ALICE, server["cursor"])
    assert tokens(after) == [17]
    assert not after["partial"]


def test_rename_keeps_active_and_late_requests_without_exposing_reused_username():
    monitor = ApiMonitor()
    initial = page(monitor, ALICE)["cursor"]
    other = page(monitor, NEW_ALICE)["cursor"]
    start(monitor, ALICE, 7)
    late = start(monitor, ALICE, 11, done = False)
    start(monitor, NEW_ALICE, 41)
    before = page(monitor, RENAMED, initial)
    assert tokens(before) == [7, 11]
    assert before["entries"][-1]["status"] == "running"
    assert not before["partial"]
    monitor.finish(late)
    start(monitor, AccountContext("id-a", "carol", credential_gen = "key", via_api_key = True), 13)
    after = page(monitor, RENAMED, before["cursor"], server = True)
    assert tokens(after) == [11, 13]
    assert not after["partial"]
    assert tokens(page(monitor, NEW_ALICE, other)) == [41]
    assert not tokens(page(monitor, NEW_ALICE, initial))
    assert not run_as(RENAMED, monitor.energy_snapshot, "alice", initial)["entries"]
    run_as(RENAMED, monitor.clear, subject = "carol")
    assert tokens(page(monitor, NEW_ALICE, other)) == [41]


def test_host_snapshot_is_separate_content_free_and_not_erased_by_ui():
    monitor = ApiMonitor()
    assert not monitor.host_energy_snapshot()["entries"]
    cursor = monitor.host_energy_snapshot()["cursor"]
    user = page(monitor, ALICE)["cursor"]
    start(monitor, ALICE, 3)
    start(monitor, NEW_ALICE, 5)
    monitor.record_lifecycle(event = "load", model = "private")
    run_as(ALICE, monitor.clear, subject = "alice")
    active = start(monitor, NEW_ALICE, 7, done = False)
    public = page(monitor, NEW_ALICE)["entries"]
    assert public and all(
        "started_monotonic" not in row and "finished_monotonic" not in row for row in public
    )
    data = monitor.host_energy_snapshot(cursor)
    assert tokens(data) == [3, 5, 7]
    assert [entry["account_id"] for entry in data["entries"]] == ["id-a", "id-b", "id-b"]
    for entry in data["entries"]:
        assert set(entry) == {
            "id",
            "account_id",
            "started_at",
            "finished_at",
            "started_monotonic",
            "finished_monotonic",
            "status",
            "completion_tokens",
        }
    assert not data["partial"]
    assert not page(monitor, ALICE, user)["entries"]
    assert not page(monitor, ALICE, cursor)["entries"]
    assert not run_as(ALICE, monitor.energy_snapshot, "", cursor)["entries"]
    monitor.finish(active)
    monitor.clear()
    next_page = monitor.host_energy_snapshot(data["cursor"])
    assert tokens(next_page) == [7]
    finished = next_page["entries"][0]
    assert finished["finished_monotonic"] >= finished["started_monotonic"] > 0
    assert not next_page["partial"]
    assert not monitor.host_energy_snapshot(next_page["cursor"])["entries"]


def test_host_feed_excludes_keyless_background_and_mismatched_subjects():
    monitor = ApiMonitor()
    cursor = monitor.host_energy_snapshot()["cursor"]
    start(monitor, AccountContext("owner", "unsloth", via_api_key = True), 7)
    start(monitor, AccountContext("id-a", "alice"), 9, done = False)
    run_as(
        ALICE, monitor.start, endpoint = "/chat", method = "POST", model = "x", prompt = "", subject = "carol"
    )
    start(monitor, AccountContext("id-b", "alice", credential_gen = "key", via_api_key = True), 11)
    assert tokens(monitor.host_energy_snapshot(cursor)) == [11]


def test_host_feed_capacity_and_restarts():
    monitor = ApiMonitor(max_entries = 0)
    cursor = monitor.host_energy_snapshot()["cursor"]
    for i in range(4097):
        start(monitor, ALICE, i)
    data = monitor.host_energy_snapshot(cursor)
    assert tokens(data) == list(range(1, 4097))
    assert data["partial"]
    assert not monitor.host_energy_snapshot(data["cursor"])["partial"]
    assert ApiMonitor().host_energy_snapshot(cursor)["partial"]
    assert not ApiMonitor(enabled = False).host_energy_snapshot()["logging_enabled"]


def test_unread_removal_redacts_only_its_slot_and_clear_preserves_running():
    monitor = ApiMonitor()
    initial = page(monitor, ALICE)["cursor"]
    start(monitor, ALICE, 3)
    removed = start(monitor, ALICE, 5)
    start(monitor, ALICE, 7)
    assert run_as(NEW_ALICE, monitor.remove, removed, subject = "alice") == "missing"
    assert tokens(page(monitor, ALICE, initial)) == [3, 5, 7]
    assert run_as(ALICE, monitor.remove, removed, subject = "alice") == "removed"
    assert tokens(page(monitor, ALICE, initial)) == [3, 7]
    cursor = page(monitor, ALICE)["cursor"]
    active = start(monitor, ALICE, 11, done = False)
    run_as(ALICE, monitor.clear, subject = "alice")
    monitor.finish(active)
    actual = page(monitor, ALICE, cursor, server = True)
    assert tokens(actual) == [11]
    assert not actual["partial"]
    bad = page(monitor, ALICE, cursor + ".bad")
    assert bad["partial"] and not bad["entries"]


def test_host_stream_expires_without_keepalive(monkeypatch):
    clock = [1.0]
    monkeypatch.setattr("core.inference.api_monitor.time.monotonic", lambda: clock[0])
    monitor = ApiMonitor()
    cursor = monitor.host_energy_snapshot()["cursor"]
    start(monitor, ALICE, 3)
    clock[0] += 61
    start(monitor, ALICE, 5)
    expired = monitor.host_energy_snapshot(cursor)
    assert expired["partial"] and not expired["entries"]
    start(monitor, RENAMED, 7)
    fresh = monitor.host_energy_snapshot(expired["cursor"])
    assert not fresh["partial"]
    assert tokens(fresh) == [7]


@pytest.mark.parametrize("clear", [False, True])
def test_backend_credits_surviving_completions_once_after_restart(tmp_path, monkeypatch, clear):
    import time
    from test_energy_service import PLAN, Rig
    from utils.energy_service import EnergyService
    from utils.energy_store import EnergyStore

    hardware = Rig()
    scope = (ALICE.account_id, ALICE.username)
    monitor = ApiMonitor()
    store = EnergyStore(tmp_path / "events.db")
    now = [hardware.t / 1000]
    monkeypatch.setattr(time, "time", lambda: now[0])
    epoch = hardware.t / 1000 - hardware.mono / 1000
    monkeypatch.setattr(time, "monotonic", lambda: now[0] - epoch)

    def complete(offset, count):
        now[0] = hardware.t / 1000 + offset
        entry = start(monitor, ALICE, count, done = False)
        now[0] += 0.2
        monitor.finish(entry)
        return entry

    def service():
        return EnergyService(store, monitor, hardware.sample, now = lambda: hardware.t)

    meter = service()
    meter.configure(scope, PLAN, "UTC", 0)
    old = complete(0.1, 7)
    hardware.step()
    meter.tick()
    complete(0.1, 11)
    if clear:
        run_as(ALICE, monitor.clear, subject = "alice")
    else:
        assert run_as(ALICE, monitor.remove, old, subject = "alice") == "removed"
    complete(0.7, 13)
    hardware.step()
    meter.tick()
    complete(0.1, 17)
    hardware.step()
    meter.tick()
    restored = service().view(scope)["totals"]["All time"]
    assert restored["seconds"] == 9
    assert restored["tokens"] == (37 if clear else 48)
    assert restored["pricedTokens"] == (24 if clear else 48)
    assert bool(restored.get("partialTokens")) == clear


@pytest.fixture
def shared_meter(tmp_path, monkeypatch):
    import time
    from test_energy_service import PLAN, Rig
    from utils.energy_service import EnergyService
    from utils.energy_store import EnergyStore

    hardware = Rig()
    monkeypatch.setattr(time, "time", lambda: hardware.t / 1000)
    monkeypatch.setattr(time, "monotonic", lambda: hardware.mono / 1000)
    monitor = ApiMonitor()
    owner = AccountContext("owner", "admin", credential_gen = "session")
    scope = owner.account_id, owner.username

    def reopen():
        return EnergyService(
            EnergyStore(tmp_path / "shared.db"),
            monitor,
            hardware.sample,
            now = lambda: hardware.t,
            directory = lambda: {"owner": ("admin", True), "id-a": ("alice", True)},
        )

    service = reopen()
    service.configure(scope, PLAN, "UTC", 0)
    return hardware, monitor, owner, service, lambda: reopen().view(scope)


def test_parallel_requests_keep_account_time_and_generation_price_separate(shared_meter):
    hw, monitor, owner, service, restore = shared_meter
    guest = AccountContext("id-a", "alice", via_api_key = True, credential_gen = "key")
    receipts = []
    lease = monitor.acquire_terminal_callback(receipts.append)
    try:
        hw.step(250)
        first = start(monitor, owner, 11, done = False)
        hw.step(250)
        media = start(monitor, owner, None, done = False, generates_text = False)
        hw.step(250)
        second = start(monitor, owner, 13, done = False)
        hw.step(250)
        other = start(monitor, guest, 17, done = False)
        hw.step(250)
        service.tick()
        hw.step(250)
        monitor.finish(first)
        hw.step(500)
        monitor.finish(second)
        hw.step(250)
        monitor.finish(media)
        hw.step(250)
        monitor.finish(other)
        # A wrapper and its generator can both see the terminal event.
        monitor.fail_open(other, "late failure")
        monitor.finish(other, "cancelled")
        hw.step(500)
        service.tick()
    finally:
        monitor.release_terminal_callback(lease)
    hw.step()
    service.tick()
    assert [(r.id, r.completion_tokens) for r in receipts] == [(other, 17)]
    saved = restore()
    # Media contributes active time, never text or a partial generation bill.
    assert saved["host"] == dict(
        rows = [
            dict(kind = "user", label = "admin", tokens = 24, seconds = 2),
            dict(kind = "user", label = "alice", tokens = 17, seconds = 1.5),
        ]
    )
    totals = saved["totals"]["All time"]
    assert totals["tokens"] == totals["pricedTokens"] == 24
    assert totals["genSeconds"] == pytest.approx(1.75)
    assert totals["genCost"] == pytest.approx(1.75 * 200 * 8 / 3600000)
    assert not totals.get("partialTokens")


@pytest.mark.parametrize(
    "source,status,expected",
    [
        ("counter", "cancelled", 7),
        ("counter", "completed", 7),
        ("counter", "error", 7),
        ("chunks", "completed", 0),
        ("terminal_only", "cancelled", 0),
        ("many", "completed", 4),
    ],
)
def test_unconfirmed_tokens_are_never_priced_or_replaced_with_chunks(
    shared_meter, source, status, expected
):
    hw, monitor, owner, service, restore = shared_meter
    cursor = page(monitor, owner)["cursor"]
    hw.step(500)
    key = start(monitor, owner, None, done = False)
    if source == "terminal_only":
        monitor.expect_terminal_usage(key)
    if source == "many":
        monitor.expect_many_outputs(key)
        monitor.set_usage(key, completion_tokens = 4)  # Last choice only.
    for _ in range(13):
        monitor.append_reply(key, "some text")
    if source != "chunks":
        monitor.set_perf(key, predicted_n = 7)
    hw.step(1000)
    if status == "error":
        monitor.fail_open(key, "aborted")
    else:
        monitor.finish(key, status)
    monitor.finish(key)
    monitor.set_usage(key, completion_tokens = 999)
    # Legacy clients cannot distinguish a lower bound from a final count.
    assert tokens(page(monitor, owner, cursor)) == [None]
    hw.step(1500)
    service.tick()
    hw.step()
    service.tick()
    saved = restore()
    assert saved["host"] == dict(
        rows = [dict(kind = "user", label = "admin", tokens = expected, seconds = 1)],
        incomplete = True,
    )
    totals = saved["totals"]["All time"]
    assert totals["tokens"] == expected
    assert totals["partialTokens"]
    assert totals["pricedTokens"] == totals["genCost"] == 0
