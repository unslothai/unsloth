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
    old = cache["at"]
    for stamped in (
        inf._MEDIA_PICK_CACHE,
        inf._CUSTOM_STT_CACHE,
        cache.get("media", {}),
        cache.get("speech", {}),
    ):
        if old in stamped:
            stamped[old - seconds] = stamped.pop(old)
    cache["at"] = old - seconds
    cache["listed"] = cache["listed"]._replace(at = cache["listed"].at - seconds)
    if cache.get("failed_at") is not None:
        cache["failed_at"] -= seconds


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
            refreshes = set()
            for _ in range(5):
                assert await asyncio.wait_for(_listed(), 5) == ["first"]
                refreshes.add(inf._CATALOG_CACHE["refresh"])
            assert len(refreshes) == 1
        finally:
            scan.open.set()
        await inf._CATALOG_CACHE["refresh"]
        assert sorted(scan.calls) == ["catalog", "media", "speech"]
        assert await _listed() == ["second"]
        assert len(scan.calls) == 3, "a request rebuilt what the refresh had already built"

    asyncio.run(_run())


def test_a_list_does_not_wait_for_the_refreshs_servability_scan(scan, monkeypatch):
    scanned, scanning, finish = [], threading.Event(), threading.Event()

    def _servable(info):
        scanned.append(info.id)
        if info.id == "second":
            scanning.set()
            assert finish.wait(10)
        return True, ("Q4",)

    monkeypatch.setattr("core.inference.local_model_resolver.local_servable_model", _servable)

    async def _run():
        assert await _listed() == ["first"]
        scan.name = "second"
        _age(inf._CATALOG_CACHE, inf._CATALOG_TTL_S + 1)
        try:
            assert await _listed() == ["first"]
            assert await asyncio.to_thread(scanning.wait, 10)
            # As if its five seconds were over.
            inf._SERVABLE_SCAN_CACHE["entry"] = None
            scan.calls.clear()
            assert await asyncio.wait_for(_listed(), 5) == ["first"]
            assert scan.calls == [], "the refresh evicted the listed catalog's media or speech scan"
        finally:
            finish.set()
        await inf._CATALOG_CACHE["refresh"]
        scanned.clear()
        assert await _listed() == ["second"]
        assert scanned == [], "the list repeated the refresh's scan"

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


def test_a_slow_refresh_does_not_replace_a_newer_list(scan, monkeypatch):
    scanning, finish = threading.Event(), threading.Event()
    servable = inf._servable_scan_entry

    def _entry(catalog, at):
        if catalog[0].id == "second":
            scanning.set()
            assert finish.wait(10)
        return servable(catalog, at)

    monkeypatch.setattr(inf, "_servable_scan_entry", _entry)

    async def _run():
        cache = inf._CATALOG_CACHE
        assert await _listed() == ["first"]
        scan.name = "second"
        _age(cache, inf._CATALOG_TTL_S + 1)
        try:
            assert await _listed() == ["first"]
            assert await asyncio.to_thread(scanning.wait, 10)
            scan.name = "third"
            scan.generation += 1
            assert await _listed() == ["third"]
            newest, entry = cache["listed"], inf._SERVABLE_SCAN_CACHE["entry"]
        finally:
            finish.set()
        await cache["refresh"]
        assert cache["listed"] is newest and inf._SERVABLE_SCAN_CACHE["entry"] is entry

    asyncio.run(_run())


def test_a_refresh_keeps_its_scan_memo_after_the_request_ends(scan, monkeypatch):
    from utils.scan_memo import scan_memo, scan_memo_active

    memo = []
    monkeypatch.setattr(
        inf, "_classified_catalog", lambda rows: memo.append(scan_memo_active()) or rows
    )

    async def _run():
        assert await _listed() == ["first"]
        _age(inf._CATALOG_CACHE, inf._CATALOG_TTL_S + 1)
        memo.clear()
        scan.open.clear()
        with scan_memo():
            assert await _listed() == ["first"]
            while scan.calls.count("catalog") < 2:
                await asyncio.sleep(0.01)
        scan.open.set()
        await inf._CATALOG_CACHE["refresh"]
        assert memo == [True]

    asyncio.run(_run())


def test_detecting_the_hardware_does_not_make_the_list_wait(scan, monkeypatch):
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


def test_a_failed_refresh_keeps_the_last_good_list_until_it_is_too_old(scan):
    async def _run():
        cache = inf._CATALOG_CACHE
        assert await _listed() == ["first"]
        scan.fail = True
        age = 0
        while age + 58 < inf._CATALOG_MAX_STALE_S:
            _age(cache, 58)
            age += 58
            assert await _listed() == ["first"]
            await cache["refresh"]
            scans = scan.calls.count("catalog")
            assert await _listed() == ["first"]
            assert scan.calls.count("catalog") == scans, "a failed scan was retried at once"
        _age(cache, inf._CATALOG_MAX_STALE_S - age + 1)
        assert await _listed() == [], "failed scans extended the limit"

    asyncio.run(_run())


@pytest.mark.parametrize("changed", [False, True])
def test_a_lookup_after_a_failed_scan_scans_again(scan, changed):
    async def _run():
        cache = inf._CATALOG_CACHE
        assert await _listed() == ["first"]
        scan.fail = True
        scan.generation += changed
        _age(cache, inf._CATALOG_TTL_S + 1)
        assert await _listed(stale_ok = False) == ["first"]
        scan.fail, scan.name = False, "second"
        assert await _listed(stale_ok = False) == ["second"]
        if changed:
            assert await _listed() == ["second"]

    asyncio.run(_run())


@pytest.fixture
def media_scan(scan, monkeypatch):
    """The real media index over a fake walk that lists an image model until told otherwise."""
    from core.inference import media_locality, media_model_index as index

    scan.image = "org/image"

    def _rows():
        return [] if scan.fail or scan.image is None else [scan.image]

    monkeypatch.setattr(index, "_scan_rows", _rows)
    monkeypatch.setattr(
        index,
        "_task_picks",
        lambda rows, task: {
            name: index.MediaModelPick(name, f"/m/{name}")
            for name in rows
            if task == index.IMAGE_TASK
        },
    )
    monkeypatch.setattr(
        index,
        "available_media_model_ids",
        lambda task: sorted(pick.model_id for pick in index._cached_index(task).values()),
    )
    monkeypatch.setattr(media_locality, "catalog_gpu_ranker", lambda: lambda owner, pick: None)
    monkeypatch.setattr(media_locality, "cached_build", lambda *a, **k: (0, None))
    monkeypatch.setattr(media_locality, "is_edit_only", lambda pick: False)
    index.invalidate_index()
    yield scan
    index.invalidate_index()


def test_a_removed_image_model_leaves_the_next_list(media_scan):
    async def _run():
        assert await _listed() == ["first", "org/image"]
        media_scan.image = None
        media_scan.generation += 1
        assert await _listed() == ["first"]

    asyncio.run(_run())


def test_a_failed_refresh_keeps_the_image_models(media_scan):
    from core.inference import media_model_index
    async def _run():
        cache = inf._CATALOG_CACHE
        assert await _listed() == ["first", "org/image"]
        media_scan.fail = True
        media_model_index.invalidate_index()
        _age(cache, inf._CATALOG_TTL_S + 1)
        assert await _listed() == ["first", "org/image"]
        await cache["refresh"]
        assert await _listed() == ["first", "org/image"]

    asyncio.run(_run())


def test_quant_pins_keep_their_capabilities_during_a_refresh(scan, monkeypatch):
    def _servable(info):
        info._scan_chat_capabilities = {"Q4": {"tools": True}, "Q8": {"tools": False}}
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
        expected = {"first:Q4": {"tools": True}, "first:Q8": {"tools": False}}
        assert await _pins() == expected
        _age(inf._CATALOG_CACHE, inf._CATALOG_TTL_S + 1)
        # Hold a refresh between its catalog scan and its servability scan.
        monkeypatch.setattr(inf, "_refresh_listed_catalog_soon", lambda cache: None)
        await inf._cached_local_catalog()
        assert not hasattr(inf._CATALOG_CACHE["models"][0], "_scan_chat_capabilities")
        assert await _pins() == expected

    asyncio.run(_run())


def test_a_pinned_lookup_reports_only_the_current_scans_capabilities(scan, monkeypatch):
    from core.inference import local_model_resolver as resolver

    monkeypatch.setattr(
        resolver, "local_gguf_pinned_variant", lambda ref, allow_scan = True: ref.rpartition(":")[2]
    )
    known = {"Q4": {"tools": True}}

    def _servable(info):
        info._scan_chat_capabilities = dict(known)
        return True, ("Q4",)

    monkeypatch.setattr(resolver, "local_servable_model", _servable)

    async def _pinned():
        objects = await inf._openai_catalog_objects()
        return inf._pinned_quant_object("first:Q4", objects).get("capabilities")

    async def _run():
        await _listed()
        assert await _pinned() == {"tools": True}
        known.clear()
        _age(inf._CATALOG_CACHE, inf._CATALOG_TTL_S + 1)
        assert await _pinned() is None

    asyncio.run(_run())


@pytest.fixture
def pinned_alias(scan, monkeypatch):
    """An alias of the only quant of a repo, which has no pin row of its own."""
    from core.inference import local_model_resolver as resolver
    from utils import model_aliases

    def _servable(info):
        info._scan_chat_capabilities = {"Q4": {"tools": info.id == "first"}}
        return True, ("Q4",)

    entry = resolver._LocalGgufEntry("first", "/m/first", ("Q4",))
    monkeypatch.setattr(resolver, "local_servable_model", _servable)
    monkeypatch.setattr(resolver, "_scan", (1.0, {"first": entry}))
    monkeypatch.setattr(resolver, "_index", lambda: {"first": entry})
    monkeypatch.setattr(resolver, "warm_index_soon", lambda: scan.calls.append("warm"))
    monkeypatch.setattr(
        model_aliases, "get_model_aliases", lambda: [{"name": "mine", "model": "first:Q4"}]
    )
    monkeypatch.setattr(inf.connection_api, "catalog", lambda: [])
    return resolver


@pytest.mark.parametrize("listing", [True, False])
def test_an_alias_describes_the_same_catalog_as_its_model(scan, pinned_alias, monkeypatch, listing):
    def _refresh_finishes():
        info = SimpleNamespace(
            id = "first",
            model_id = "first",
            path = "/m/first",
            _scan_chat_capabilities = {"Q4": {"tools": False}},
        )
        cache = inf._CATALOG_CACHE
        cache["models"] = [info]
        if cache.get("listed"):
            cache["listed"] = cache["listed"]._replace(models = [info])
        return []

    async def _run():
        # Runs between the model rows and the alias rows.
        monkeypatch.setattr(inf.connection_api, "catalog", _refresh_finishes)
        rows = await inf._openai_catalog_with_aliases(listing = listing)
        tools = {row["id"]: row["capabilities"]["tools"] for row in rows}
        assert tools == {"first": True, "mine": True}
        assert inf._pinned_quant_object("first:Q4", rows)["capabilities"] == {"tools": True}

    asyncio.run(_run())


@pytest.mark.parametrize("route", ["/v1/models", "/models"])
def test_both_list_routes_answer_from_an_expired_list(scan, pinned_alias, route):
    from routes import llama_compat

    async def _ids():
        if route == "/models":
            answer = await llama_compat.manage_list_models(current_subject = "test")
        else:
            answer = await inf.openai_list_models(current_subject = "test")
        return [row["id"] for row in answer["data"] if not row.get("alias_for")]

    async def _run():
        assert await _ids() == ["first"]
        scan.name = "second"
        _age(inf._CATALOG_CACHE, inf._CATALOG_TTL_S + 1)
        scan.open.clear()
        try:
            assert await asyncio.wait_for(_ids(), 5) == ["first"]
        finally:
            scan.open.set()
        await inf._CATALOG_CACHE["refresh"]

    asyncio.run(_run())


def test_a_listed_alias_never_waits_for_the_resolver_index(scan, pinned_alias, monkeypatch):
    async def _ids(**kwargs):
        return [row["id"] for row in await inf._openai_catalog_with_aliases(**kwargs)]

    async def _run():
        entry = pinned_alias._scan[1]
        scans = []
        monkeypatch.setattr(pinned_alias, "_index", lambda: scans.append(True) or entry)
        assert await _ids(listing = True) == ["first", "mine"]
        assert scans == [] and "warm" in scan.calls
        assert await _ids() == ["first", "mine"]
        assert len(scans) == 1
        monkeypatch.setattr(pinned_alias, "_scan", (0.0, {}))
        assert await _ids(listing = True) == ["first", "mine"]
        assert len(scans) > 1

    asyncio.run(_run())


def test_many_accounts_polling_in_turn_keep_their_catalogs(scan, monkeypatch):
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
