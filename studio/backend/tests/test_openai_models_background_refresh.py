# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""GET /v1/models answers from the last catalog while an expired one is rebuilt (#28279)."""

import asyncio
import threading
from types import SimpleNamespace

import pytest

import routes.inference as inf
import routes.models as models_mod
from hub.services.models import account_access
from utils.account_context import AccountContext, arun_as, current_account_id


@pytest.fixture
def scan(monkeypatch):
    """A catalog scan that can be held open, counting every scan a request could wait for."""
    state = SimpleNamespace(
        name = "first", calls = [], generation = 1, open = threading.Event(), fail = False
    )
    state.open.set()

    def _collect(_root, **_kwargs):
        name = state.name
        state.calls.append("catalog")
        assert state.open.wait(10)
        if state.fail:
            raise RuntimeError("scan blew up")
        return [SimpleNamespace(id = name, model_id = name, path = f"/m/{name}", task = None)]

    def _dependent(name, value):
        def _run(*_args):
            state.calls.append(name)
            return value

        return _run

    from core.inference import media_locality, media_model_index
    from hub.services.models import cache_inventory

    monkeypatch.setattr(models_mod, "collect_local_models", _collect)
    monkeypatch.setattr(inf, "_classified_catalog", lambda rows: rows)
    monkeypatch.setattr(media_locality, "catalog_gpu_ranker", _dependent("media", None))
    monkeypatch.setattr(media_model_index, "available_media_model_ids", lambda task: [])
    monkeypatch.setattr(cache_inventory, "_scan_cached_models", _dependent("speech", []))
    monkeypatch.setattr(inf, "_inventory_generation", lambda: (state.generation, 0))
    monkeypatch.setattr(
        "core.inference.local_model_resolver.local_servable_model", lambda info: (True, ("Q4",))
    )
    monkeypatch.setattr(inf, "_resolves_to_resident", lambda key, **kw: False)
    monkeypatch.setattr(inf, "_openai_model_objects", lambda: [])
    monkeypatch.setattr(inf, "_peek_inference_backend", lambda: None)
    monkeypatch.setattr(inf, "_resident_media_status", lambda task: None)
    monkeypatch.setattr(inf, "_audio_cpp_speech_model_objects", lambda created: [])
    monkeypatch.setattr(inf, "_CATALOG_CACHE", {"at": 0.0, "models": []})
    monkeypatch.setattr(inf, "_managed_catalogs", {})
    monkeypatch.setattr(inf, "_MEDIA_PICK_CACHE", {})
    monkeypatch.setattr(inf, "_CUSTOM_STT_CACHE", {})
    monkeypatch.setattr(inf, "_SERVABLE_SCAN_CACHE", {"entry": None})
    return state


def _age(cache, seconds):
    """Move the listed catalog into the past, stamps of its scans included."""
    listed = cache["listed"]
    at, scanned_at = listed.at - seconds, listed.scanned_at and listed.scanned_at - seconds
    for stamped in (
        inf._MEDIA_PICK_CACHE,
        inf._CUSTOM_STT_CACHE,
        cache.get("media", {}),
        cache.get("speech", {}),
    ):
        if listed.at in stamped:
            stamped[at] = stamped.pop(listed.at)
    cache["listed"] = listed._replace(at = at, scanned_at = scanned_at)
    cache.update(at = at, scanned_at = scanned_at)


async def _listed(**kwargs):
    kwargs = kwargs or {"stale_ok": True}
    return [row["id"] for row in await inf._openai_catalog_objects(**kwargs)]


def test_an_expired_list_is_answered_while_one_scan_rebuilds_it(scan):
    async def _run():
        assert await _listed() == ["first"]
        scan.name = "second"
        scan.calls.clear()
        _age(inf._CATALOG_CACHE, inf._CATALOG_TTL_S + 1)
        scan.open.clear()
        try:
            for _ in range(5):
                assert await asyncio.wait_for(_listed(), 5) == ["first"]
        finally:
            scan.open.set()
        await inf._CATALOG_CACHE["refresh"]
        assert sorted(scan.calls) == ["catalog", "media", "speech"]
        assert await _listed() == ["second"]
        assert len(scan.calls) == 3, "a request rebuilt what the refresh had already built"

    asyncio.run(_run())


@pytest.mark.parametrize("why", ["changed", "too_old"])
def test_a_list_that_may_be_wrong_waits_for_the_scan(scan, why):
    async def _run():
        assert await _listed() == ["first"]
        scan.name = "second"
        if why == "changed":
            scan.generation += 1
        else:
            _age(inf._CATALOG_CACHE, inf._CATALOG_MAX_STALE_S + 1)
        assert await _listed() == ["second"]

    asyncio.run(_run())


def test_a_change_during_the_refresh_is_in_the_next_list(scan):
    async def _run():
        assert await _listed() == ["first"]
        _age(inf._CATALOG_CACHE, inf._CATALOG_TTL_S + 1)
        scan.open.clear()
        assert await _listed() == ["first"]
        while "catalog" not in scan.calls[1:]:
            await asyncio.sleep(0.01)
        scan.generation += 1
        scan.open.set()
        await inf._CATALOG_CACHE["refresh"]
        scan.name = "second"
        assert await _listed() == ["second"]
        scan.name = "third"
        assert await _listed() == ["second"], "one change caused more than one scan"

    asyncio.run(_run())


def test_detecting_the_hardware_does_not_make_the_list_wait(scan, monkeypatch):
    """The first listing detects it, after the catalog scan."""
    from utils.hardware import hardware as hw

    async def _run():
        assert await _listed() == ["first"]
        monkeypatch.setattr(hw, "DETECTION_GENERATION", hw.DETECTION_GENERATION + 1)
        scan.name = "second"
        _age(inf._CATALOG_CACHE, inf._CATALOG_TTL_S + 1)
        assert await _listed() == ["first"]
        await inf._CATALOG_CACHE["refresh"]
        assert await _listed() == ["second"]

    asyncio.run(_run())


def test_a_lookup_never_reads_an_expired_list(scan):
    async def _run():
        assert await _listed() == ["first"]
        scan.name = "second"
        _age(inf._CATALOG_CACHE, inf._CATALOG_TTL_S + 1)
        assert await _listed(stale_ok = False) == ["second"]

    asyncio.run(_run())


def test_a_failed_first_scan_is_retried_by_a_waiting_request(scan):
    async def _run():
        scan.fail = True
        assert await _listed() == []
        assert await _listed() == []
        assert scan.calls.count("catalog") == 1
        scan.fail = False
        _age(inf._CATALOG_CACHE, inf._CATALOG_TTL_S + 1)
        assert await _listed() == ["first"]

    asyncio.run(_run())


def test_a_failed_refresh_keeps_the_last_good_list_for_a_while(scan):
    async def _run():
        cache = inf._CATALOG_CACHE
        assert await _listed() == ["first"]
        scan.fail = True
        for _ in range(3):
            _age(cache, inf._CATALOG_TTL_S + 1)
            assert await _listed() == ["first"]
            await cache["refresh"]
            assert await _listed() == ["first"]
        assert scan.calls.count("catalog") == 4, "a failed scan was not left alone for the TTL"
        _age(cache, inf._CATALOG_MAX_STALE_S)
        assert await _listed() == []

    asyncio.run(_run())


def test_quant_pins_keep_their_capabilities_during_a_refresh(scan, monkeypatch):
    def _servable(info):
        info._scan_chat_capabilities = {"Q4": {"tools": True}, "Q8": {"tools": True}}
        return True, ("Q4", "Q8")

    from core.inference import local_model_resolver as resolver

    monkeypatch.setattr(resolver, "local_servable_model", _servable)
    monkeypatch.setattr(resolver, "warm_index_soon", lambda: None)
    monkeypatch.setattr(resolver, "index_is_built", lambda: True)
    monkeypatch.setattr(
        resolver, "local_gguf_pinned_variant", lambda ref, allow_scan = True: ref.rpartition(":")[2]
    )

    async def _pins():
        rows = await inf._openai_catalog_objects(quant_pins = True, stale_ok = True)
        return {row["id"]: row.get("capabilities") for row in rows if ":" in row["id"]}

    async def _run():
        expected = {"first:Q4": {"tools": True}, "first:Q8": {"tools": True}}
        assert await _pins() == expected
        _age(inf._CATALOG_CACHE, inf._CATALOG_TTL_S + 1)
        # Hold a refresh between its catalog scan and its servability scan.
        monkeypatch.setattr(inf, "_refresh_listed_catalog_soon", lambda cache: None)
        await inf._cached_local_catalog()
        assert not hasattr(inf._CATALOG_CACHE["models"][0], "_scan_chat_capabilities")
        assert await _pins() == expected

    asyncio.run(_run())


def test_many_accounts_polling_in_turn_rebuild_nothing(scan, monkeypatch):
    accounts = [AccountContext(f"{i:032x}", f"user{i}") for i in range(1, 25)]
    monkeypatch.setattr(account_access, "filter_model_rows", lambda rows: rows)
    monkeypatch.setattr(account_access, "resident_hidden", lambda *a, **k: False)

    async def _run():
        for account in accounts:
            await arun_as(account, _listed())
        scan.calls.clear()
        for account in accounts * 2:
            await arun_as(account, _listed())
        assert scan.calls == []

    asyncio.run(_run())


def test_a_failing_dependent_scan_does_not_pin_the_old_list(scan, monkeypatch):
    async def _run():
        assert await _listed() == ["first"]
        scan.name = "second"
        _age(inf._CATALOG_CACHE, inf._CATALOG_TTL_S + 1)
        built = inf._validated_media_picks

        def _boom(at):
            raise RuntimeError("media scan blew up")

        monkeypatch.setattr(inf, "_validated_media_picks", _boom)
        refresh = inf._refresh_listed_catalog(inf._CATALOG_CACHE)
        await refresh
        monkeypatch.setattr(inf, "_validated_media_picks", built)
        assert await _listed() == ["second"]

    asyncio.run(_run())


def test_the_refresh_keeps_the_callers_account(scan, monkeypatch):
    alice = AccountContext("a" * 32, "alice")
    bob = AccountContext("b" * 32, "bob")
    scanned = []
    collect = models_mod.collect_local_models

    def _collect(root, **kwargs):
        scanned.append(current_account_id())
        return collect(root, **kwargs)

    monkeypatch.setattr(models_mod, "collect_local_models", _collect)
    monkeypatch.setattr(account_access, "filter_model_rows", lambda rows: rows)
    monkeypatch.setattr(account_access, "resident_hidden", lambda *a, **k: False)

    async def _run():
        for account in (alice, bob):
            scan.name = account.username
            assert await arun_as(account, _listed()) == [account.username]
        scanned.clear()
        scan.name = "alice-2"
        cache = inf._managed_catalogs[alice.account_id]
        _age(cache, inf._CATALOG_TTL_S + 1)
        assert await arun_as(alice, _listed()) == ["alice"]
        await cache["refresh"]
        assert scanned == [alice.account_id]
        assert await arun_as(alice, _listed()) == ["alice-2"]
        assert await arun_as(bob, _listed()) == ["bob"]
        assert not inf._CATALOG_CACHE["at"], "the owner's catalog was filled"

    asyncio.run(_run())
