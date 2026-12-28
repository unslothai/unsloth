# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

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
    result = c.post(path + "/delete", json = change)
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
