# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import json

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from auth.authentication import get_current_subject
from routes.energy import router
from utils.account_context import AccountContext, bind_account
from utils.energy_math import new_book
from utils.energy_service import EnergyService
from utils.energy_store import EnergyStore

PLAN = dict(
    enabled = False,
    mode = "gpu",
    currency = "RUB",
    rates = ["8.50"],
    extra = 0,
    efficiency = 100,
    slots = [dict(start = "00:00", zone = 0)],
)


@pytest.fixture()
def api(tmp_path):
    app = FastAPI()
    app.include_router(router, prefix = "/api/energy")
    app.state.energy = EnergyService(EnergyStore(tmp_path / "meter.db"), None, None)
    who = [AccountContext("id1", "a", "owner", "session")]

    async def current():
        if not who[0]:
            raise HTTPException(401)
        bind_account(who[0])
        return who[0].username

    app.dependency_overrides[get_current_subject] = current
    with TestClient(app, base_url = "http://testserver/api/energy/") as c:
        yield c, who


def test_import_is_atomic_single_use_and_isolated(api):
    client, who = api
    endpoint = "/api/energy"

    def fetch():
        return client.get("http://testserver" + endpoint)

    first = fetch()
    assert first.status_code == 200 and first.headers["cache-control"] == "no-store"
    assert first.json()["canImport"] and first.json()["revision"] == 0
    data = dict(history = {**new_book(), "running": ["secret"]}, plan = PLAN, timezone = "Europe/Moscow")
    saved = client.post("import", json = data)
    assert saved.status_code == 200 and saved.json()["rate"] == 8.5
    assert "secret" not in saved.text and not saved.json()["canImport"]
    assert client.post("import", json = data).status_code == 409
    assert (
        client.put("settings", json = dict(plan = PLAN, timezone = "UTC", expected = 0)).status_code == 409
    )
    assert (
        client.post(
            "delete", json = {"from": "0000-01-01", "to": "9999-12-31", "expected": 1}
        ).status_code
        == 200
    )
    assert client.post("import", json = data).status_code == 409
    who[0] = AccountContext("id2", "a", "user", "session")
    assert fetch().json()["revision"] == 0 and not fetch().json()["canImport"]
    assert fetch().json()["ownerOnly"] and "host" not in fetch().json()
    assert (
        client.put(
            "settings", json = dict(plan = dict(PLAN, enabled = True), timezone = "UTC", expected = 0)
        ).status_code
        == 403
    )
    assert fetch().json()["revision"] == 0
    assert client.post("import", json = data).status_code == 403
    assert (
        client.put("settings", json = dict(plan = PLAN, timezone = "UTC", expected = 0)).status_code == 200
    )
    who[0] = AccountContext("id1", "a", "owner", "session")
    assert fetch().json()["timezone"] == "Europe/Moscow" and fetch().json()["revision"] == 2
    for context in (
        AccountContext("id1", "a", "owner", "key", via_api_key = True),
        AccountContext("id1", "a", "owner"),
        None,
    ):
        who[0] = context
        expected = 403 if context else 401
        assert fetch().status_code == expected
        assert client.post("delete", json = {}).status_code == expected
        assert client.put("settings", json = {}).status_code == expected


def test_archive_summary_avoids_user_directory_and_enforces_account(api, tmp_path):
    from test_energy_archive_resilience import _sealed
    from test_energy_host import OWNER

    client, who = api
    _, service, key = _sealed(tmp_path)
    client.app.state.energy = service
    who[0] = AccountContext(*OWNER, "owner", "session")
    path = "archive/" + key
    calls = []
    directory = service.directory

    def counted():
        calls.append(True)
        return directory()

    service.directory = counted
    summary = client.get(path, params = dict(detail = "false")).json()
    assert not calls
    assert summary["count"] == 2 and all("rows" not in day for day in summary["days"])
    for params in ({}, dict(detail = "true", first = "2026-01-02", last = "2026-01-02", limit = 1)):
        days = client.get(path, params = params).json()["days"]
        assert days[0]["rows"][0]["tokens"] == 35
        assert days[0]["cost"] == summary["days"][0]["cost"]
    assert len(calls) == 2
    who[0] = AccountContext("x", "Alice", "member", "session")
    for detail in ("true", "false"):
        assert client.get(path, params = dict(detail = detail)).status_code == 404
    assert len(calls) == 2


def test_archive_access_and_revision_do_not_cross_accounts(api):
    from test_energy_store import disk

    c, who = api
    first = who[0]
    data = disk(3)
    data["plan"]["enabled"] = False
    assert c.post("import", json = data).status_code == 200
    switch = dict(plan = dict(PLAN, currency = "EUR"), archiveOnChange = True, timezone = "UTC", expected = 1)
    response = c.put("settings", json = switch)
    assert response.status_code == 200
    archive = response.json()["archives"][0]
    path = "archive/" + archive["id"]
    change = {"from": "2025-01-01", "to": "2025-01-02", "expected": archive["revision"]}
    assert c.get(path, params = dict(limit = 0)).status_code == 422
    assert c.get(path, params = dict(limit = 1)).json()["count"] == 3
    for account, status in (
        (AccountContext("id2", "a", "user", "session"), 404),
        (AccountContext("id1", "a", "owner", "key", via_api_key = True), 403),
        (None, 401),
    ):
        who[0] = account
        assert c.get(path).status_code == status
        assert c.post(path + "/delete", json = change).status_code == status
    who[0] = first
    url = "http://testserver/api/energy"
    before = c.get(url, params = {"compact": "init"}).json()
    result = c.post(path + "/delete", json = change)
    updated = c.get(url, params = {"compact": before["config"]}).json()
    assert updated["revision"] == before["revision"]
    assert updated["archives"][0]["revision"] == archive["revision"] + 1
    assert result.status_code == 200
    assert result.json()["plan"]["currency"] == "EUR"
    assert result.json()["archives"][0]["currency"] == "RUB"
    assert c.post(path + "/delete", json = change).status_code == 409
    assert c.get(path).json()["count"] == 1


def test_invalid_input_never_enables_a_meter(api):
    c, _ = api
    assert c.post("import", json = {}).status_code == 422
    assert (
        c.post("delete", json = {"from": "2026-02-29", "to": "2026-03-01", "expected": 0}).status_code
        == 422
    )
    assert (
        c.post("delete", json = {"from": "2026-01-02", "to": "2026-01-01", "expected": 0}).status_code
        == 422
    )
    for edits in (
        dict(timezone = "../unknown"),
        dict(plan = {**PLAN, "rates": ["-1"]}),
        dict(expected = False),
    ):
        assert (
            c.put(
                "settings", json = {**dict(plan = PLAN, timezone = "UTC", expected = 0), **edits}
            ).status_code
            == 422
        )
    assert c.put("settings", content = b"{").status_code == 415
    assert (
        c.put("settings", content = b"{", headers = {"Content-Type": "application/json"}).status_code
        == 422
    )
    assert c.put("settings", json = {"x": "a" * 300000}).status_code == 413
    assert c.get("http://testserver/api/energy").json()["revision"] == 0
    c.app.state.energy = None
    assert c.get("http://testserver/api/energy").status_code == 503


def test_bulk_import_does_not_parse_json_on_the_event_loop(api, monkeypatch):
    import asyncio
    import json
    from routes import energy

    c, _ = api
    loads = json.loads
    parsed = []

    def load(data, *args, **kwargs):
        if isinstance(data, (bytearray, bytes)) and len(data) > 65536:
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                parsed.append("worker")
            else:
                parsed.append("loop")
        return loads(data, *args, **kwargs)

    monkeypatch.setattr(energy.json, "loads", load)
    data = dict(history = new_book(), plan = PLAN, timezone = "UTC", extra = "x" * 100000)
    assert c.post("import", json = data).status_code == 200
    assert parsed == ["worker"]


def test_service_lifecycle_releases_the_writer_and_preserves_settings(tmp_path, monkeypatch):
    import asyncio
    from routes.energy import start_service
    from utils import paths

    monkeypatch.setattr(paths, "studio_root", lambda: tmp_path)
    scope = ("id1", "owner")

    samples = []

    def read_gpu():
        samples.append(True)
        return {}, None

    async def run():
        first = start_service(None, read_gpu)
        assert first is not None
        try:
            first.configure(scope, PLAN, "UTC", 0)
            duplicate = start_service(None, read_gpu)
            if duplicate is not None:
                duplicate.stop()
            assert duplicate is None
        finally:
            await asyncio.to_thread(first.stop)
        assert not first.thread.is_alive()

        restarted = start_service(None, read_gpu)
        assert restarted is not None
        try:
            assert restarted.view(scope)["plan"] == PLAN
            assert restarted.session != first.session
        finally:
            await asyncio.to_thread(restarted.stop)
        assert not restarted.thread.is_alive()

    asyncio.run(run())
    assert samples == []


def test_usage_is_a_private_owner_snapshot_with_no_meter_fields(api, tmp_path):
    from test_energy_host import OWNER, setup

    client, who = api
    hw, people, service, _ = setup(tmp_path)
    client.app.state.energy = service
    hw.window("x", 0.25, 1, 21)
    hw.window("y", 1, 2, 5)
    hw.step()
    service.tick()
    del people["y"]
    owner = AccountContext(*OWNER, "owner", "session")
    who[0] = owner
    response = client.get("usage", params = dict(period = "today", expected = 1))
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    assert response.json() == dict(
        revision = 1,
        today = "2026-12-27",
        timezone = "UTC",
        rows = [
            dict(kind = "user", label = "Alice", tokens = 21, seconds = 0.75),
            dict(kind = "retired", label = "", tokens = 5, seconds = 1),
        ],
    )
    assert client.get("usage").json() == response.json()
    assert client.get("usage?expected=0").status_code == 409
    assert (
        client.get("usage?period=custom&first=2026-12-27&last=2026-12-27").json() == response.json()
    )
    for account, status in (
        (AccountContext("x", "Alice", "user", "session"), 403),
        (AccountContext("x", "admin", "owner", "session"), 403),
        (AccountContext(*OWNER, "user", "session"), 403),
        (AccountContext(*OWNER, "owner", "key", via_api_key = True), 403),
        (AccountContext(*OWNER, "owner"), 403),
        (None, 401),
    ):
        who[0] = account
        denied = client.get("usage?period=month")
        assert denied.status_code == status and "Alice" not in denied.text

    def offline():
        raise OSError("directory failure")

    service.directory = offline
    who[0] = owner
    failure = client.get("usage")
    assert (
        failure.status_code == 503
        and "Alice" not in failure.text
        and "directory failure" not in failure.text
    )


def test_usage_rejects_unknown_periods_and_ambiguous_dates(api, tmp_path):
    from test_energy_host import OWNER, setup

    client, who = api
    who[0] = AccountContext(*OWNER, "owner", "session")
    client.app.state.energy = setup(tmp_path)[2]
    for query in (
        "period=week",
        "period=",
        "period=today&first=2026-01-01",
        "period=month&last=2026-01-01",
        "period=all&first=&last=",
        "period=custom",
        "period=custom&first=2026-01-01",
        "period=custom&last=2026-01-01",
        "period=custom&first=2026-12-31&last=2026-01-01",
        "period=custom&first=2026-02-29&last=2026-03-01",
        "period=custom&first=0000-01-01&last=2026-03-01",
        "period=custom&first=20260101&last=2026-03-01",
        "period=custom&first=2026-01-01&last=2026-W05-1",
        "expected=false",
        "expected=-1",
    ):
        assert client.get("usage?" + query).status_code == 422, query


def test_empty_usage_matches_the_uninitialized_snapshot_without_loading_names(api):
    from test_energy_host import OWNER

    client, who = api
    who[0] = AccountContext(*OWNER, "owner", "session")
    service = client.app.state.energy
    service.now = lambda: 1798333200000
    with pytest.raises(PermissionError):
        service.usage(OWNER, "all", None, None, 0)
    reads = []
    service.directory = lambda: reads.append(True) or {}
    with pytest.raises(PermissionError):
        service.usage(("x", OWNER[1]), "today", None, None, 0)
    snapshot = client.get("http://testserver/api/energy").json()
    assert not snapshot["initialized"]
    assert client.get("usage?period=today&expected=0").json() == dict(
        rows = [], today = snapshot["today"], timezone = snapshot["timezone"], revision = 0
    )
    assert not reads


def test_gap_log_is_owner_only_and_dates_and_revision_are_strict(api, tmp_path):
    from test_energy_host import OWNER, setup

    client, who = api
    hw, _, service, _ = setup(tmp_path)
    client.app.state.energy = service
    who[0] = AccountContext(*OWNER, "owner", "session")
    hw.step(20000)
    service.tick()
    today = client.get("").json()["today"]
    path = f"gaps?day={today}&expected=1"
    result = client.get(path)
    assert result.status_code == 200 and result.headers["cache-control"] == "no-store"
    data = result.json()
    assert data["missing"] == 20 and data["measured"] == 0
    assert data["rows"] == [dict(start = hw.t - 20000, end = hw.t, seconds = 20, reason = "pause")]
    assert "gaps" not in client.get("").json()["history"]["days"][today]
    assert client.get(path.replace("expected=1", "expected=0")).status_code == 409
    for invalid in ("2024-02-30", "2024-1-01", "2024-W15-2", "0000-01-01", ""):
        assert client.get("gaps", params = dict(day = invalid, expected = 1)).status_code == 422
    for actor in (
        AccountContext("x", "Alice", "user", "session"),
        AccountContext("x", "admin", "owner", "session"),
        AccountContext(*OWNER, "user", "session"),
        AccountContext(*OWNER, "owner", "key", via_api_key = True),
    ):
        who[0] = actor
        assert client.get(path).status_code == 403
        assert "health" not in client.get("").json()
    who[0] = None
    assert client.get(path).status_code == 401


@pytest.mark.parametrize(
    "bad", [{"slots": []}, {"rates": ["-1"]}, {"slots": [{"start": "00:00", "zone": -1}]}]
)
def test_corrupt_stored_tariff_pauses_billing_and_can_be_repaired(api, tmp_path, bad):
    from test_energy_host import OWNER, PLAN as valid, setup

    client, who = api
    who[0] = AccountContext(*OWNER, "owner", "session")
    hw, _, service, reopen = setup(tmp_path)
    hw.step()
    service.tick()
    raw = json.dumps(dict(valid, **bad))
    with service.store.batch() as db:
        db.execute("UPDATE energy_meters SET plan=?", (raw,))
    client.app.state.energy = service = reopen()
    hw.step()
    service.tick()
    result = client.get("http://testserver/api/energy")
    assert result.status_code == 200
    snapshot = result.json()
    assert snapshot["damagedPlan"] and not snapshot["plan"]["enabled"]
    assert snapshot["rate"] is None
    assert snapshot["totals"]["Today"]["seconds"] == 3
    with service.store.batch() as db:
        assert db.execute("SELECT plan FROM energy_meters").fetchone()[0] == raw
    repaired = client.put("settings", json = dict(plan = valid, timezone = "UTC", expected = 1))
    assert repaired.status_code == 200 and not repaired.json().get("damagedPlan")
    hw.step()
    service.tick()
    assert reopen().view(OWNER)["totals"]["Today"]["seconds"] == 6


def test_snapshot_lookup_error_is_not_a_missing_endpoint(api, monkeypatch):
    client, _ = api

    def broken(*args, **kwargs):
        raise IndexError()

    monkeypatch.setattr(client.app.state.energy, "view", broken)
    assert client.get("http://testserver/api/energy").status_code == 503


def test_compact_poll_only_fetches_config_on_change_and_usage_on_demand(api, tmp_path):
    from test_energy_host import OWNER, PLAN as valid, setup

    client, who = api
    who[0] = AccountContext(*OWNER, "owner", "session")
    hw, people, service, reopen = setup(tmp_path)
    hw.window("x", 1, 2, 100)
    hw.step()
    service.tick()
    client.app.state.energy = service
    calls = []
    service.directory = lambda: calls.append(1) or people
    url = "http://testserver/api/energy"
    first = client.get(url, params = {"compact": "init"}).json()
    assert "host" not in first and first["activity"] and first["plan"] == valid
    params = {"compact": first["config"]}
    again = client.get(url, params = params).json()
    assert "plan" not in again and "archives" not in again and not calls
    assert again["totals"]["Today"]["seconds"] == 3
    assert client.get("usage?period=all").json()["rows"][0]["tokens"] == 100
    assert client.get(url).json()["host"]["rows"][0]["label"] == "Alice"
    service.configure(OWNER, dict(valid, rates = ["1", "2"]), "UTC", 1)
    changed = client.get(url, params = params).json()
    assert changed["plan"]["rates"] == ["1", "2"] and changed["config"] != first["config"]
    client.app.state.energy = reopen()
    assert "plan" in client.get(url, params = {"compact": changed["config"]}).json()
    who[0] = AccountContext("x", "Alice", "user", "session")
    member = client.get(url, params = params).json()
    assert member["ownerOnly"] and not member["plan"]["enabled"]
    assert not {"host", "health", "activity"}.intersection(member)
    assert client.get("usage?period=all").status_code == 403


def test_undecodable_tariff_preserves_history_across_explicit_repair(api, tmp_path):
    from test_energy_host import OWNER, PLAN as valid, setup

    client, who = api
    who[0] = AccountContext(*OWNER, "owner", "session")
    hw, _, service, reopen = setup(tmp_path)
    hw.step()
    service.tick()
    with service.store.batch() as db:
        db.execute("UPDATE energy_meters SET plan=CAST(x'ff' AS TEXT)")
    client.app.state.energy = reopen()
    result = client.get("http://testserver/api/energy")
    assert result.status_code == 200
    view = result.json()
    assert view["damagedPlan"] and view["plan"]["currency"] == "XXX"
    assert view["totals"]["Today"]["seconds"] == 3
    repair = dict(plan = valid, timezone = "UTC", expected = 1)
    # Older clients must not relabel settled amounts without requesting an archive.
    assert client.put("settings", json = repair).status_code == 400
    repaired = client.put("settings", json = dict(repair, archiveOnChange = True))
    assert repaired.status_code == 200
    archived = reopen().view(OWNER)["archives"]
    assert len(archived) == 1 and archived[0]["currency"] == "XXX"


def test_member_erases_only_own_days_even_if_previous_tariff_is_unreadable(api, tmp_path):
    from test_energy_host import OWNER, setup
    from test_energy_store import disk
    from utils.energy_store import LIVE

    client, who = api
    hw, _, srv, reopen = setup(tmp_path)
    hw.step()
    srv.tick()
    other = disk(2)
    other["plan"]["enabled"] = False
    srv.store.save(("x", LIVE), other, 0)
    with srv.store.batch() as db:
        db.execute("UPDATE energy_meters SET plan=CAST(x'ff' AS TEXT) WHERE account='x'")
    client.app.state.energy = reopen()
    who[0] = AccountContext("x", "Alice", "user", "session")
    view = client.get("http://testserver/api/energy").json()
    assert view["ownerOnly"] and view["damagedPlan"] and not view["plan"]["enabled"]
    request = {"from": "2025-01-01", "to": "2025-01-01", "expected": 1}
    response = client.post("delete", json = request)
    assert response.status_code == 200 and response.json()["damagedPlan"]
    assert client.post("delete", json = request).status_code == 409
    with srv.store.batch() as db:
        raw = db.execute(
            "SELECT CAST(plan AS BLOB) FROM energy_meters WHERE account='x'"
        ).fetchone()
        assert raw == (bytes([255]),)
    saved = srv.store.load(("x", LIVE))
    assert saved["damagedPlan"] and set(saved["history"]["days"]) == {"2025-01-02"}
    assert reopen().view(OWNER)["totals"]["Today"]["seconds"] == 3
