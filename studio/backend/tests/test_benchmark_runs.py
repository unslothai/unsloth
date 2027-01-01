# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

from auth.authentication import authenticated_via_api_key, get_current_subject
from routes import benchmarks as benchmarks_routes
from storage import benchmark_runs_db as db
from utils.account_context import OWNER, AccountContext, bind_account, reset_account


def _result(
    variant,
    rep,
    tps,
    warmup = False,
    gen_tokens = 256,
):
    return {
        "variant": variant,
        "rep": rep,
        "warmup": warmup,
        "promptIndex": rep % 5,
        "tps": tps,
        "promptTps": 300.0,
        "promptTokens": 40,
        "genTokens": gen_tokens,
        "ttftMs": 120.5,
        "wallMs": 5000.0,
        "clientTps": None,
        "draftN": 100,
        "draftAccepted": 78,
        "loadMs": 8100.0 if rep == 0 else None,
        "at": 1_700_000_000_000 + rep,
    }


def _run(run_id = "run-1", results = None):
    return {
        "id": run_id,
        "kind": "sweep",
        "sweep": "draft",
        "model": "unsloth/Qwen3.5-4B-MTP-GGUF",
        "ggufVariant": "Q4_K_M",
        "kv": "q8_0",
        "context": 32768,
        "config": {
            "sweep": "draft",
            "variants": [{"label": "Speculation off", "load": {}}],
            "repetitions": 3,
        },
        "meta": {"gpu": "AMD Radeon AI PRO R9700", "backend": "vulkan"},
        "base": [{"field": "cache_type_kv", "label": "KV Cache Dtype", "value": "q8_0"}],
        "outcomes": [{"label": "Speculation off", "state": "done"}],
        "results": results
        if results is not None
        else [
            _result("Speculation off", 0, 10.0, warmup = True),
            _result("Speculation off", 1, 30.1),
        ],
        "createdAt": 1_700_000_000_000,
        "finishedAt": None,
    }


def _client(via_api_key = False):
    """A caller with a UI session (the get_current_subject override) or, with via_api_key,
    an sk-unsloth API key, the other caller class the runs routes distinguish."""
    app = FastAPI()
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.dependency_overrides[authenticated_via_api_key] = lambda: via_api_key
    app.include_router(benchmarks_routes.router, prefix = "/api/benchmarks")
    return TestClient(app)


def test_round_trip_keeps_every_measurement_column():
    saved = db.upsert_run(_run())
    assert saved["id"] == "run-1"
    assert [r["tps"] for r in saved["results"]] == [10.0, 30.1]
    assert saved["results"][0]["warmup"] is True
    assert saved["results"][1]["warmup"] is False
    assert saved["results"][0]["loadMs"] == 8100.0
    assert saved["results"][1]["draftAccepted"] == 78
    assert saved["base"][0]["label"] == "KV Cache Dtype"
    assert saved["meta"]["gpu"] == "AMD Radeon AI PRO R9700"


def test_saving_again_replaces_results_instead_of_appending():
    db.upsert_run(_run())
    db.upsert_run(
        _run(
            results = [
                _result("Speculation off", 0, 29.7),
                _result("Speculation off", 1, 30.0),
                _result("Speculation off", 2, 30.3),
            ]
        )
    )
    run = db.get_run("run-1")
    assert [r["tps"] for r in run["results"]] == [29.7, 30.0, 30.3]


def test_list_is_newest_first_without_results_and_counts_measured_runs_only():
    db.upsert_run(_run("older"))
    later = _run("newer")
    later["createdAt"] += 1
    db.upsert_run(later)
    runs = db.list_runs()
    assert [r["id"] for r in runs] == ["newer", "older"]
    assert "results" not in runs[0]
    # One warm-up and one measured run were saved; only the measured one counts.
    assert runs[1]["resultCount"] == 1


def test_list_leaves_out_runs_saved_by_another_kind_of_benchmark():
    # Its config has no variants, which the page's History reads on every run it lists.
    db.upsert_run(_run("sweep"))
    db.upsert_run({**_run("other"), "kind": "llama-bench", "config": {"prompt_tokens": [512]}})
    assert [r["id"] for r in db.list_runs()] == ["sweep"]
    assert [r["id"] for r in db.list_runs(kind = "llama-bench")] == ["other"]


def test_list_carries_each_rows_measured_mean():
    db.upsert_run(
        _run(
            results = [
                _result("Speculation off", 0, 5.0, warmup = True),
                _result("Speculation off", 1, 30.0),
                _result("Speculation off", 2, 32.0),
                _result("MTP 3", 1, 42.0),
            ]
        )
    )
    [run] = db.list_runs()
    assert run["resultCount"] == 3
    # The warm-up's 5.0 stays out of the mean; equal lengths give 2 / (1/30 + 1/32).
    assert run["rowMeans"] == {"Speculation off": 30.968, "MTP 3": 42.0}


def test_row_mean_is_total_tokens_over_total_decode_time():
    # 256 tokens at 20 tok/s (12.8 s) and 16 tokens at 80 tok/s (0.2 s): 272 / 13.0 s, not (20 + 80) / 2.
    db.upsert_run(
        _run(
            results = [
                _result("MTP 2", 1, 20.0),
                _result("MTP 2", 2, 80.0, gen_tokens = 16),
            ]
        )
    )
    [run] = db.list_runs()
    assert run["rowMeans"] == {"MTP 2": round(272 / 13.0, 3)}


def test_list_carries_each_rows_per_rep_range():
    db.upsert_run(
        _run(
            results = [
                _result("MTP 2", 0, 5.0, warmup = True),
                _result("MTP 2", 1, 110.0),
                _result("MTP 2", 2, 118.0),
                _result("MTP 2", 3, 121.0),
                _result("Speculation off", 1, 70.0),
            ]
        )
    )
    [run] = db.list_runs()
    # Per measured rep, the warm-up left out; one rep gives a zero-width range.
    assert run["rowRanges"] == {"MTP 2": [110.0, 121.0], "Speculation off": [70.0, 70.0]}


def test_delete_cascades_to_results():
    db.upsert_run(_run())
    assert db.delete_run("run-1") is True
    assert db.get_run("run-1") is None
    assert db.delete_run("run-1") is False
    conn = db.get_connection()
    try:
        assert conn.execute("SELECT COUNT(*) FROM benchmark_results").fetchone()[0] == 0
    finally:
        conn.close()


def test_routes_round_trip_and_refuse_a_mismatched_id():
    client = _client()
    put = client.put("/api/benchmarks/runs/run-1", json = _run())
    assert put.status_code == 200, put.text
    assert put.json()["results"][1]["tps"] == 30.1

    assert client.put("/api/benchmarks/runs/other", json = _run()).status_code == 400

    listed = client.get("/api/benchmarks/runs").json()["runs"]
    assert [r["id"] for r in listed] == ["run-1"]
    assert listed[0]["resultCount"] == 1

    one = client.get("/api/benchmarks/runs/run-1")
    assert one.status_code == 200
    assert len(one.json()["results"]) == 2

    assert client.delete("/api/benchmarks/runs/run-1").status_code == 204
    assert client.get("/api/benchmarks/runs/run-1").status_code == 404
    assert client.delete("/api/benchmarks/runs/run-1").status_code == 404


def test_api_key_caller_gets_host_paths_redacted_ui_caller_does_not():
    """The runs routes hide local GGUF paths from API-key callers (the same host identity the
    inference status route hides), while a UI session sees them as stored."""
    run = _run()
    run["model"] = "/Users/dev/models/Qwen3.5-4B-Q4_K_M.gguf"
    run["config"]["tuneModel"] = "/Users/dev/checkpoints/ckpt-1000"
    db.upsert_run(run)

    ui = _client()
    listed = ui.get("/api/benchmarks/runs").json()["runs"]
    assert listed[0]["model"] == "/Users/dev/models/Qwen3.5-4B-Q4_K_M.gguf"
    assert listed[0]["config"]["tuneModel"] == "/Users/dev/checkpoints/ckpt-1000"

    api = _client(via_api_key = True)
    listed = api.get("/api/benchmarks/runs").json()["runs"]
    assert listed[0]["model"].startswith("ref:")
    assert listed[0]["config"]["tuneModel"].startswith("ref:")
    one = api.get("/api/benchmarks/runs/run-1").json()
    assert one["model"].startswith("ref:")
    # The sweep config's other fields survive the redaction untouched.
    assert one["config"]["sweep"] == "draft"


def test_unknown_kind_is_rejected_until_that_phase_ships():
    client = _client()
    body = _run()
    body["kind"] = "llama-bench"
    assert client.put("/api/benchmarks/runs/run-1", json = body).status_code == 422


def test_a_second_runner_is_refused_until_the_first_lets_go(monkeypatch):
    monkeypatch.setattr(benchmarks_routes, "_lease", None)
    client = _client()
    first = {"holder": "tab-aaaaaaaa", "kind": "sweep"}
    second = {"holder": "tab-bbbbbbbb", "kind": "sweep"}
    assert client.post("/api/benchmarks/lease", json = first).status_code == 200
    assert client.post("/api/benchmarks/lease", json = first).status_code == 200
    refused = client.post("/api/benchmarks/lease", json = second)
    assert refused.status_code == 409
    assert refused.json()["detail"]["error"] == "benchmark_running"
    client.delete("/api/benchmarks/lease", params = {"holder": second["holder"]})
    assert client.post("/api/benchmarks/lease", json = second).status_code == 409
    client.delete("/api/benchmarks/lease", params = {"holder": first["holder"]})
    assert client.post("/api/benchmarks/lease", json = second).status_code == 200


def test_an_abandoned_lease_expires(monkeypatch):
    monkeypatch.setattr(benchmarks_routes, "_lease", None)
    client = _client()
    assert client.post("/api/benchmarks/lease", json = {"holder": "tab-aaaaaaaa"}).status_code == 200
    now = benchmarks_routes.time.monotonic()
    monkeypatch.setattr(
        benchmarks_routes.time,
        "monotonic",
        lambda: now + benchmarks_routes.LEASE_TTL_SECONDS + 1,
    )
    assert client.post("/api/benchmarks/lease", json = {"holder": "tab-bbbbbbbb"}).status_code == 200


def test_other_traffic_during_a_sweep_is_counted_on_its_lease(monkeypatch):
    monkeypatch.setattr(benchmarks_routes, "_lease", None)
    app = FastAPI()
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.include_router(benchmarks_routes.router, prefix = "/api/benchmarks")
    app.post("/v1/chat/completions")(lambda: {})
    app.post("/api/inference/chat-runs")(lambda: {})
    app.add_middleware(benchmarks_routes.BenchmarkTrafficMiddleware)
    client = TestClient(app)
    mine = {"holder": "tab-aaaaaaaa", "kind": "sweep"}

    client.post("/v1/chat/completions")  # no lease yet: nothing to count
    assert client.post("/api/benchmarks/lease", json = mine).json()["outside"] == 0
    client.post("/v1/chat/completions", headers = {"X-Unsloth-Bench-Lease": mine["holder"]})
    client.post("/v1/chat/completions")
    client.post("/v1/chat/completions", headers = {"X-Unsloth-Bench-Lease": "tab-bbbbbbbb"})
    client.post("/api/inference/chat-runs")  # a chat turn with a thread open
    assert client.post("/api/benchmarks/lease", json = mine).json()["outside"] == 3
    client.delete("/api/benchmarks/lease", params = {"holder": mine["holder"]})
    other = {"holder": "tab-cccccccc", "kind": "sweep"}
    assert client.post("/api/benchmarks/lease", json = other).json()["outside"] == 0


def test_a_sweep_refuses_other_loads_until_it_lets_go(monkeypatch):
    monkeypatch.setattr(benchmarks_routes, "_lease", None)
    app = FastAPI()
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.include_router(benchmarks_routes.router, prefix = "/api/benchmarks")
    app.post("/api/inference/load")(lambda: {"ok": True})
    app.post("/api/inference/unload")(lambda: {"ok": True})
    app.add_middleware(benchmarks_routes.BenchmarkTrafficMiddleware)
    client = TestClient(app, headers = {"Authorization": "Bearer t"})
    mine = {"holder": "tab-aaaaaaaa", "kind": "sweep"}

    assert client.post("/api/inference/load").status_code == 200
    client.post("/api/benchmarks/lease", json = mine)
    assert client.post("/api/inference/unload").status_code == 409
    refused = client.post("/api/inference/load")
    assert refused.status_code == 409 and "benchmark is running" in refused.json()["detail"]
    own = client.post("/api/inference/load", headers = {"X-Unsloth-Bench-Lease": mine["holder"]})
    assert own.status_code == 200
    client.delete("/api/benchmarks/lease", params = {"holder": mine["holder"]})
    assert client.post("/api/inference/load").status_code == 200
    client.post("/api/benchmarks/lease", json = mine)
    assert (
        TestClient(app).post("/api/inference/load").status_code == 200
    )  # the route's auth decides
    client.delete("/api/benchmarks/lease", params = {"holder": mine["holder"]})
    # A llama-bench lease does not fence loads: it manages the server itself.
    client.post("/api/benchmarks/lease", json = {"holder": "tab-bbbbbbbb", "kind": "llama-bench"})
    assert client.post("/api/inference/load").status_code == 200


def test_a_running_eval_refuses_loads_from_every_tab(monkeypatch):
    import pytest

    monkeypatch.setattr(benchmarks_routes, "_lease", None)
    monkeypatch.setattr(benchmarks_routes, "_loads_in_flight", {})
    app = FastAPI()
    app.post("/api/inference/load")(lambda: {"ok": True})
    app.post("/api/inference/unload")(lambda: {"ok": True})
    app.post("/api/inference/chat/completions")(lambda: {"ok": True})
    app.add_middleware(benchmarks_routes.BenchmarkTrafficMiddleware)
    client = TestClient(app, headers = {"Authorization": "Bearer t"})

    assert benchmarks_routes.claim_run_lease("evals-test", "evals")
    refused = client.post("/api/inference/load")
    assert refused.status_code == 409 and "eval is running" in refused.json()["detail"]
    assert client.post("/api/inference/unload").status_code == 409
    # The eval's own generations still reach the server, and the route's auth decides uncredentialed loads.
    assert client.post("/api/inference/chat/completions").status_code == 200
    assert TestClient(app).post("/api/inference/load").status_code == 200
    # Nor may a training start or a llama.cpp install unload the model it scores.
    with pytest.raises(RuntimeError, match = "eval is running"):
        benchmarks_routes.admit_chat_eviction()
    benchmarks_routes.release_run_lease("evals-test")
    assert client.post("/api/inference/load").status_code == 200

    # One a client took and never released stops counting once it expires.
    lease = {"holder": "tab-aaaaaaaa", "kind": "evals"}
    assert _client().post("/api/benchmarks/lease", json = lease).status_code == 200
    assert client.post("/api/inference/load").status_code == 409
    benchmarks_routes._lease["expires"] = 0
    assert client.post("/api/inference/load").status_code == 200


def test_root_model_routes_are_fenced_and_token_counts_are_not_counted(monkeypatch):
    monkeypatch.setattr(benchmarks_routes, "_lease", None)
    app = FastAPI()
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.include_router(benchmarks_routes.router, prefix = "/api/benchmarks")
    for path in (
        "/models/load",
        "/models/load/",
        "/models/unload",
        "/models/unload/",
        "/v1/load",
        "/v1/unload",
    ):
        app.post(path)(lambda: {"ok": True})
    for path in ("/v1/messages/count_tokens", "/v1/chat/count_tokens", "/v1/embeddings"):
        app.post(path)(lambda: {})
    app.add_middleware(benchmarks_routes.BenchmarkTrafficMiddleware)
    client = TestClient(app, headers = {"Authorization": "Bearer t"})
    mine = {"holder": "tab-aaaaaaaa", "kind": "sweep"}

    client.post("/api/benchmarks/lease", json = mine)
    for path in (
        "/models/load",
        "/models/load/",
        "/models/unload",
        "/models/unload/",
        "/v1/load",
        "/v1/unload",
    ):
        assert client.post(path).status_code == 409, path
        assert (
            client.post(path, headers = {"X-Unsloth-Bench-Lease": mine["holder"]}).status_code == 200
        )
    for path in ("/v1/messages/count_tokens", "/v1/chat/count_tokens"):
        client.post(path)
    assert client.post("/api/benchmarks/lease", json = mine).json()["outside"] == 0
    client.post("/v1/embeddings")  # runs on the GPU, beside the rows
    assert client.post("/api/benchmarks/lease", json = mine).json()["outside"] == 1


def test_the_lease_outlasts_a_throttled_background_tab():
    # Chrome runs a hidden tab's 15 s renewal timer about once a minute.
    assert benchmarks_routes.LEASE_TTL_SECONDS > 2 * 60


def test_a_lease_waits_out_a_load_that_passed_the_fence_first(monkeypatch):
    import threading

    monkeypatch.setattr(benchmarks_routes, "_lease", None)
    monkeypatch.setattr(benchmarks_routes, "_loads_in_flight", {})
    entered, release = threading.Event(), threading.Event()

    def slow_load():
        entered.set()
        release.wait(5)
        return {"ok": True}

    app = FastAPI()
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.include_router(benchmarks_routes.router, prefix = "/api/benchmarks")
    app.post("/api/inference/load")(slow_load)
    app.add_middleware(benchmarks_routes.BenchmarkTrafficMiddleware)
    client = TestClient(app, headers = {"Authorization": "Bearer t"})
    mine = {"holder": "tab-aaaaaaaa", "kind": "sweep"}

    stray = threading.Thread(target = lambda: client.post("/api/inference/load"))
    stray.start()
    assert entered.wait(5)
    refused = client.post("/api/benchmarks/lease", json = mine)
    assert refused.status_code == 409 and refused.json()["detail"]["error"] == "model_loading"
    release.set()
    stray.join(5)
    assert client.post("/api/benchmarks/lease", json = mine).status_code == 200

    entered.clear()
    release.clear()
    own = threading.Thread(
        target = lambda: client.post(
            "/api/inference/load", headers = {"X-Unsloth-Bench-Lease": mine["holder"]}
        )
    )
    own.start()
    assert entered.wait(5)
    assert client.post("/api/benchmarks/lease", json = mine).status_code == 200
    release.set()
    own.join(5)
    assert benchmarks_routes._loads_in_flight == {}


def test_a_load_left_running_by_its_client_still_holds_off_a_lease(monkeypatch):
    import asyncio

    from core.inference.llama_keepwarm import detached_work_hold
    from routes import inference as inference_routes

    monkeypatch.setattr(benchmarks_routes, "_lease", None)
    monkeypatch.setattr(benchmarks_routes, "_loads_in_flight", {})
    monkeypatch.setattr(inference_routes, "_TUNNEL_KEEPALIVE_AFTER_S", 0.01)
    mine = {"holder": "tab-aaaaaaaa", "kind": "sweep"}

    async def main():
        finish = asyncio.Event()

        async def slow_load():
            await finish.wait()
            return {"ok": True}

        async def endpoint(scope, receive, send):
            # The padded answer is returned, then the client goes away: the body is never read.
            await inference_routes._tunnel_safe_json(slow_load(), label = "Model load")

        app = benchmarks_routes.BenchmarkTrafficMiddleware(endpoint)
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/api/inference/load",
            "headers": [(b"authorization", b"Bearer t")],
        }
        await app(scope, None, None)
        assert detached_work_hold.get() is None
        held = benchmarks_routes._loads_pending(mine["holder"])
        finish.set()
        await asyncio.sleep(0.05)
        return held

    assert asyncio.run(main())
    assert benchmarks_routes._loads_in_flight == {}
    client = _client()
    assert client.post("/api/benchmarks/lease", json = mine).status_code == 200


def test_a_holders_restore_waits_for_the_load_it_abandoned(monkeypatch):
    # Stop aborts a variant load whose work carries on detached; the runner's restore with the
    # same lease must not race it to the load gate.
    import asyncio

    from routes import inference as inference_routes

    monkeypatch.setattr(benchmarks_routes, "_lease", None)
    monkeypatch.setattr(benchmarks_routes, "_loads_in_flight", {})
    monkeypatch.setattr(inference_routes, "_TUNNEL_KEEPALIVE_AFTER_S", 0.01)
    lease = {"holder": "tab-aaaaaaaa", "kind": "sweep"}
    assert _client().post("/api/benchmarks/lease", json = lease).status_code == 200
    order = []

    async def main():
        finish = asyncio.Event()

        async def variant_load():
            await finish.wait()
            order.append("variant")
            return {"ok": True}

        async def endpoint(scope, receive, send):
            if scope["path"] == "/api/inference/load":
                await inference_routes._tunnel_safe_json(variant_load(), label = "Model load")
            else:
                order.append("restore")

        app = benchmarks_routes.BenchmarkTrafficMiddleware(endpoint)
        headers = [(b"authorization", b"Bearer t"), (b"x-unsloth-bench-lease", b"tab-aaaaaaaa")]
        await app(
            {"type": "http", "method": "POST", "path": "/api/inference/load", "headers": headers},
            None,
            None,
        )
        restore = asyncio.ensure_future(
            app(
                {"type": "http", "method": "POST", "path": "/models/load", "headers": headers},
                None,
                None,
            )
        )
        await asyncio.sleep(0.3)
        assert order == []
        finish.set()
        await asyncio.wait_for(restore, 5)

    asyncio.run(main())
    assert order == ["variant", "restore"]
    assert benchmarks_routes._loads_in_flight == {}


def test_a_runner_can_cancel_its_own_running_load(monkeypatch):
    # The scoped cancel ends that load, so it can't be queued behind it like the restore is.
    import asyncio

    monkeypatch.setattr(benchmarks_routes, "_lease", None)
    monkeypatch.setattr(benchmarks_routes, "_loads_in_flight", {"tab-aaaaaaaa": 1})
    asyncio.run(
        benchmarks_routes.take_lease(
            benchmarks_routes.BenchmarkLease(holder = "tab-aaaaaaaa"),
            current_subject = "unsloth",
        )
    )
    reached = []

    async def endpoint(scope, receive, send):
        reached.append(scope["path"])

    async def refuse(message):
        if message["type"] == "http.response.start":
            reached.append(message["status"])

    def unload(holder):
        headers = [(b"authorization", b"Bearer t"), (b"x-unsloth-bench-lease", holder)]
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/api/inference/unload",
            "headers": headers,
        }
        app = benchmarks_routes.BenchmarkTrafficMiddleware(endpoint)
        asyncio.run(asyncio.wait_for(app(scope, None, refuse), 5))

    unload(b"tab-aaaaaaaa")
    assert reached == ["/api/inference/unload"]
    unload(b"tab-bbbbbbbb")
    assert reached == ["/api/inference/unload", 409]


def test_a_closing_tabs_restore_waits_for_the_reply_it_dropped(monkeypatch):
    import asyncio

    import pytest
    from fastapi import HTTPException

    monkeypatch.setattr(benchmarks_routes, "_lease", None)
    monkeypatch.setattr(benchmarks_routes, "_loads_in_flight", {})
    monkeypatch.setattr(benchmarks_routes, "_generations_in_flight", {})
    asyncio.run(
        benchmarks_routes.take_lease(
            benchmarks_routes.BenchmarkLease(holder = "tab-aaaaaaaa"),
            current_subject = "unsloth",
        )
    )
    order = []

    async def main():
        dropped = asyncio.Event()

        async def endpoint(scope, receive, send):
            if scope["path"] == "/v1/chat/completions":
                await dropped.wait()
                order.append("reply ended")
            else:
                order.append("restore")

        app = benchmarks_routes.BenchmarkTrafficMiddleware(endpoint)
        headers = [(b"authorization", b"Bearer t"), (b"x-unsloth-bench-lease", b"tab-aaaaaaaa")]

        def post(path):
            scope = {"type": "http", "method": "POST", "path": path, "headers": headers}
            return asyncio.ensure_future(app(scope, None, None))

        reply = post("/v1/chat/completions")
        await asyncio.sleep(0)
        restore = post("/api/inference/load")
        await asyncio.sleep(0.2)
        assert order == []
        # The closing tab let its lease go; another tab's sweep still waits for the restore.
        benchmarks_routes.release_lease("tab-aaaaaaaa", current_subject = "unsloth")
        other = benchmarks_routes.BenchmarkLease(holder = "tab-bbbbbbbb")
        with pytest.raises(HTTPException) as refused:
            await benchmarks_routes.take_lease(other, current_subject = "unsloth")
        assert refused.value.detail["error"] == "model_loading"
        dropped.set()
        await asyncio.wait_for(asyncio.gather(reply, restore), 5)

        # One that never ends only delays the load.
        await benchmarks_routes.take_lease(
            benchmarks_routes.BenchmarkLease(holder = "tab-aaaaaaaa"), current_subject = "unsloth"
        )
        dropped.clear()
        monkeypatch.setattr(benchmarks_routes, "GENERATION_DRAIN_SECONDS", 0.1)
        stuck = post("/v1/chat/completions")
        await asyncio.sleep(0)
        await asyncio.wait_for(post("/api/inference/load"), 5)
        dropped.set()
        await stuck

    asyncio.run(main())
    assert order == ["reply ended", "restore", "restore", "reply ended"]
    assert benchmarks_routes._generations_in_flight == {}
    assert benchmarks_routes._loads_waiting == {}


def test_an_expired_lease_is_not_renewed_over_a_load_that_started_since(monkeypatch):
    monkeypatch.setattr(benchmarks_routes, "_lease", None)
    monkeypatch.setattr(benchmarks_routes, "_loads_in_flight", {})
    client = _client()
    mine = {"holder": "tab-aaaaaaaa", "kind": "sweep"}
    assert client.post("/api/benchmarks/lease", json = mine).status_code == 200
    benchmarks_routes._lease["expires"] = 0
    assert benchmarks_routes._admit_load(None)[0] is True
    refused = client.post("/api/benchmarks/lease", json = mine)
    assert refused.status_code == 409
    assert refused.json()["detail"]["error"] == "model_loading"
    benchmarks_routes._load_done(None)
    assert client.post("/api/benchmarks/lease", json = mine).status_code == 200


def test_paused_sweep_cannot_measure_or_restore_over_a_new_chat_load(monkeypatch):
    monkeypatch.setattr(benchmarks_routes, "_lease", None)
    app = FastAPI()
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.include_router(benchmarks_routes.router, prefix = "/api/benchmarks")
    app.add_middleware(benchmarks_routes.BenchmarkTrafficMiddleware)
    served = []

    @app.post("/api/inference/load")
    def load(payload: dict):
        served.append(payload["kv"])
        return {}

    @app.post("/v1/chat/completions")
    def sample():
        return {"measured": served[-1]}

    client = TestClient(app, headers = {"Authorization": "Bearer t"})
    lease = {"holder": "sweep-aaaaaaaa", "kind": "sweep"}
    headers = {"X-Unsloth-Bench-Lease": lease["holder"]}
    assert client.post("/api/benchmarks/lease", json = lease).status_code == 200
    path = "/api/inference/load"
    assert client.post(path, json = {"kv": "f16"}, headers = headers).status_code == 200
    benchmarks_routes._lease["expires"] = 0
    assert client.post(path, json = {"kv": "q4_0"}).status_code == 200
    # The tab resumes before its next heartbeat. Chat is still using the same model.
    stale = client.post("/v1/chat/completions", headers = headers)
    restore = client.post(path, json = {"kv": "q8_0"}, headers = headers)
    assert (stale.status_code, restore.status_code, served) == (409, 409, ["f16", "q4_0"])
    assert client.post("/v1/chat/completions").json() == {"measured": "q4_0"}


@pytest.mark.parametrize("new_chat_load", [False, True])
def test_a_restore_waiting_on_a_detached_load_respects_newer_chat_settings(
    monkeypatch, new_chat_load
):
    import asyncio

    monkeypatch.setattr(benchmarks_routes, "_lease", None)
    monkeypatch.setattr(benchmarks_routes, "_loads_in_flight", {})
    monkeypatch.setattr(benchmarks_routes, "_loads_waiting", {})
    holder = "sweep-aaaaaaaa"
    assert _client().post("/api/benchmarks/lease", json = {"holder": holder}).status_code == 200
    served = []

    async def endpoint(scope, receive, send):
        served.append(scope["kv"])

    async def respond(message):
        if message["type"] == "http.response.start":
            served.append(message["status"])

    app = benchmarks_routes.BenchmarkTrafficMiddleware(endpoint)

    async def load(kv, tagged):
        headers = [(b"authorization", b"Bearer t")]
        if tagged:
            headers.append((b"x-unsloth-bench-lease", holder.encode()))
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/api/inference/load",
            "headers": headers,
            "kv": kv,
        }
        await app(scope, None, respond)

    async def main():
        assert benchmarks_routes._admit_load(holder) == (True, None)
        restore = asyncio.create_task(load("q8_0", True))
        await asyncio.sleep(0)
        assert benchmarks_routes._loads_waiting == {holder: 1}
        # The detached work outlasts the closed tab's lease. Chat loads a new
        # setting after that work finishes, before the queued restore wakes.
        benchmarks_routes._lease["expires"] = 0
        benchmarks_routes._load_done(holder)
        if new_chat_load:
            await load("q4_0", False)
        await asyncio.wait_for(restore, 5)

    asyncio.run(main())
    assert served == (["q4_0", 409] if new_chat_load else ["q8_0"])
    assert benchmarks_routes._loads_waiting == {}
    assert benchmarks_routes._loads_in_flight == {}


def test_deleting_an_expired_partial_retires_its_writer(monkeypatch):
    monkeypatch.setattr(benchmarks_routes, "_lease", None)
    client = _client()
    lease = {"holder": "sweep-aaaaaaaa", "kind": "sweep"}
    headers = {"X-Unsloth-Bench-Lease": lease["holder"]}
    path = "/api/benchmarks/runs/run-1"
    assert client.post("/api/benchmarks/lease", json = lease).status_code == 200
    partial = {**_run(), "finishedAt": None}
    assert client.put(path, json = partial, headers = headers).status_code == 200
    assert client.delete(path).status_code == 409
    benchmarks_routes._lease["expires"] = 0
    assert client.delete(path).status_code == 204
    late = client.put(path, json = _run(), headers = headers)
    renewal = client.post("/api/benchmarks/lease", json = {**lease, "renew": True})
    # Deleting a partial must not prevent the sweep from restoring Chat.
    assert renewal.status_code == 200
    final = client.put(path, json = _run(), headers = headers)
    assert (late.status_code, final.status_code, client.get(path).status_code) == (409, 409, 404)


def test_a_heartbeat_fails_once_another_load_ran_after_the_lease_lapsed(monkeypatch):
    monkeypatch.setattr(benchmarks_routes, "_lease", None)
    monkeypatch.setattr(benchmarks_routes, "_loads_in_flight", {})
    client = _client()
    mine = {"holder": "tab-aaaaaaaa", "kind": "sweep"}

    def renew():
        return client.post("/api/benchmarks/lease", json = {**mine, "renew": True})

    assert client.post("/api/benchmarks/lease", json = mine).status_code == 200
    # Lapsed with nothing else on the server: the sweep goes on.
    benchmarks_routes._lease["expires"] = 0
    assert renew().status_code == 200
    # A finished load leaves nothing pending, and still ends the sweep.
    benchmarks_routes._lease["expires"] = 0
    assert benchmarks_routes._admit_load(None)[0] is True
    benchmarks_routes._load_done(None)
    lost = renew()
    assert lost.status_code == 409
    assert lost.json()["detail"]["error"] == "lease_lost"
    # So does an image model that evicted chat meanwhile.
    assert client.post("/api/benchmarks/lease", json = mine).status_code == 200
    benchmarks_routes._lease["expires"] = 0
    benchmarks_routes.admit_chat_eviction()()
    assert renew().status_code == 409


def test_an_image_or_video_load_cannot_evict_chat_mid_sweep(monkeypatch):
    import pytest

    from core.inference import gpu_arbiter

    monkeypatch.setattr(benchmarks_routes, "_lease", None)
    monkeypatch.setattr(benchmarks_routes, "_loads_in_flight", {})
    client = _client()
    mine = {"holder": "tab-aaaaaaaa", "kind": "sweep"}
    assert client.post("/api/benchmarks/lease", json = mine).status_code == 200
    # Through the arbiter, as the image, video and restyle routes do: a refusal, not a 500.
    monkeypatch.setattr(gpu_arbiter, "_owner", gpu_arbiter.CHAT)
    monkeypatch.setattr(gpu_arbiter, "_residents", {gpu_arbiter.CHAT: None})
    monkeypatch.setattr(gpu_arbiter, "_sync_from_view", lambda: None)
    with pytest.raises(HTTPException, match = "A benchmark is running") as refused:
        gpu_arbiter.acquire_for_request(gpu_arbiter.VIDEO, lambda: None)
    assert refused.value.status_code == 409
    # Chat's image tool inside the sweep's own turn swaps chat out and back.
    token = benchmarks_routes._request_holder.set("tab-aaaaaaaa")
    try:
        benchmarks_routes.admit_chat_eviction()()
    finally:
        benchmarks_routes._request_holder.reset(token)
    client.delete("/api/benchmarks/lease", params = {"holder": "tab-aaaaaaaa"})
    release = benchmarks_routes.admit_chat_eviction()
    # A run can't start while the eviction is still tearing chat down.
    assert client.post("/api/benchmarks/lease", json = mine).status_code == 409
    release()
    assert client.post("/api/benchmarks/lease", json = mine).status_code == 200
    client.delete("/api/benchmarks/lease", params = {"holder": "tab-aaaaaaaa"})


def _kept_slot(monkeypatch, unload):
    from types import SimpleNamespace

    from core.inference import model_slots

    slot = SimpleNamespace(
        orchestrator = SimpleNamespace(active_model_name = None),
        llama = SimpleNamespace(model_identifier = "kept"),
    )
    monkeypatch.setattr(model_slots, "slots", [slot])
    monkeypatch.setattr(model_slots, "unload_extra_models", unload)


def test_training_and_llama_installs_cannot_evict_chat_mid_sweep(monkeypatch):
    import asyncio

    import pytest

    from routes import llama as llama_routes
    from routes import training_vram
    from utils import llama_cpp_update

    monkeypatch.setattr(benchmarks_routes, "_lease", None)
    monkeypatch.setattr(benchmarks_routes, "_loads_in_flight", {})
    monkeypatch.setattr(llama_cpp_update, "update_checks_disabled", lambda: False)
    monkeypatch.setattr(llama_cpp_update, "_env_backend_override", lambda: None)
    client = _client()
    mine = {"holder": "tab-aaaaaaaa", "kind": "sweep"}
    assert client.post("/api/benchmarks/lease", json = mine).status_code == 200
    with pytest.raises(training_vram.ManagedEngineStillRunning, match = "A benchmark is running"):
        training_vram.free_chat_models_for_training("test")
    unloaded = []
    _kept_slot(monkeypatch, lambda **_: unloaded.append(1))
    with pytest.raises(training_vram.ManagedEngineStillRunning, match = "A benchmark is running"):
        training_vram.free_kept_models_for_training("test")
    assert not unloaded
    monkeypatch.setattr(
        llama_cpp_update,
        "_start_admitted_llama_job",
        lambda *_: {"started": False, "reason": "up_to_date", "job": {}},
    )
    installs = lambda: [
        asyncio.run(llama_routes.llama_update(current_subject = "unsloth")),
        asyncio.run(
            llama_routes.llama_backend_switch(
                llama_routes.LlamaBackendRequest(backend = "cpu"), current_subject = "unsloth"
            )
        ),
    ]
    assert [(r.started, r.reason) for r in installs()] == [(False, "benchmark_running")] * 2
    client.delete("/api/benchmarks/lease", params = {"holder": "tab-aaaaaaaa"})
    assert [r.reason for r in installs()] == ["up_to_date"] * 2
    assert training_vram.free_kept_models_for_training("test") == ["kept:kept"]
    # Neither leaves the server marked busy once it is done or refused.
    assert benchmarks_routes._loads_in_flight == {}


def test_a_lease_waits_out_chat_being_unloaded_for_something_else(monkeypatch):
    """The check and the unload are one step: a run that starts between them would lose its server."""
    from core.inference import gpu_arbiter
    from routes import training_vram
    from utils import llama_cpp_update

    monkeypatch.setattr(benchmarks_routes, "_lease", None)
    monkeypatch.setattr(benchmarks_routes, "_loads_in_flight", {})
    client = _client()
    mine = {"holder": "tab-aaaaaaaa", "kind": "sweep"}
    seen = []

    def during(*_a, **_k):
        answer = client.post("/api/benchmarks/lease", json = mine)
        seen.append((answer.status_code, answer.json()["detail"]["error"]))
        return []

    monkeypatch.setattr(gpu_arbiter, "_unload_chat", during)
    gpu_arbiter._evict_chat()
    monkeypatch.setattr(training_vram, "_free_chat_models", during)
    training_vram.free_chat_models_for_training("test")
    _kept_slot(monkeypatch, during)
    training_vram.free_kept_models_for_training("test")

    # An install unloads chat on its worker, after the request that started it was answered.
    worker = []

    def start(_request, release):
        worker.append(release)
        return {"started": True, "reason": None, "job": {}}

    monkeypatch.setattr(llama_cpp_update, "_start_admitted_llama_job", start)
    assert llama_cpp_update._start_llama_job()["started"] is True
    during()
    monkeypatch.setattr(llama_cpp_update._flow, "run_chained_update", during)
    assert llama_cpp_update._operation_lock.acquire(blocking = False)
    llama_cpp_update._run_claimed_job([], worker[0])
    assert seen == [(409, "model_loading")] * 5
    assert client.post("/api/benchmarks/lease", json = mine).status_code == 200


def test_a_lease_waits_out_a_reply_that_was_already_running(monkeypatch):
    import threading
    import time

    from core.inference import llama_keepwarm
    from state import active_generations

    monkeypatch.setattr(benchmarks_routes, "_lease", None)
    monkeypatch.setattr(benchmarks_routes, "_loads_in_flight", {})
    monkeypatch.setattr(benchmarks_routes, "LEASE_DRAIN_SECONDS", 0.2)
    monkeypatch.setattr(llama_keepwarm, "_inflight", 0)
    monkeypatch.setattr(llama_keepwarm, "_pending", 0)
    monkeypatch.setattr(active_generations, "_ACTIVE", {})
    client = _client()
    mine = {"holder": "tab-aaaaaaaa", "kind": "sweep"}
    take = lambda **more: client.post("/api/benchmarks/lease", json = {**mine, **more})

    reply = llama_keepwarm.InferenceActivityReservation()
    reply.reserve()
    refused = take()
    assert refused.status_code == 409
    assert refused.json()["detail"]["error"] == "generation_running"
    assert benchmarks_routes._lease is None

    # One that is just ending is waited for.
    monkeypatch.setattr(benchmarks_routes, "LEASE_DRAIN_SECONDS", 5)
    threading.Timer(0.2, reply.finish).start()
    assert take().status_code == 200

    # A run already going keeps its lease through its own replies, also once it has lapsed.
    llama_keepwarm._note_pending()
    assert take(renew = True).status_code == 200
    benchmarks_routes._lease["expires"] = time.monotonic() - 1
    assert take(renew = True).status_code == 200
    client.delete("/api/benchmarks/lease", params = {"holder": mine["holder"]})

    # An external provider's reply dropped its own count, so it must not cancel out the local one.
    monkeypatch.setattr(benchmarks_routes, "LEASE_DRAIN_SECONDS", 0.1)
    with active_generations.ActiveGeneration(threading.Event(), external = True):
        assert take().status_code == 409
    # Nor does it use this server. A durable run to one still holds the count it reserved.
    durable = threading.Event()
    durable.durable = True
    with active_generations.ActiveGeneration(durable, external = True):
        assert take().status_code == 200
    llama_keepwarm._note_unpending()


def test_a_reply_that_starts_while_a_suspended_tabs_lease_is_out_is_counted(monkeypatch):
    monkeypatch.setattr(benchmarks_routes, "_lease", None)
    monkeypatch.setattr(benchmarks_routes, "_loads_in_flight", {})
    client = _client()
    mine = {"holder": "tab-aaaaaaaa", "kind": "sweep"}
    assert client.post("/api/benchmarks/lease", json = mine).status_code == 200
    benchmarks_routes._lease["expires"] = 0
    benchmarks_routes.note_inference_request(None)
    benchmarks_routes.note_inference_request("tab-aaaaaaaa")
    renewed = client.post("/api/benchmarks/lease", json = {**mine, "renew": True})
    assert renewed.json()["outside"] == 1


def test_a_request_refused_by_auth_is_not_outside_traffic(monkeypatch):
    monkeypatch.setattr(benchmarks_routes, "_lease", None)
    app = FastAPI()
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.include_router(benchmarks_routes.router, prefix = "/api/benchmarks")

    @app.post("/v1/chat/completions")
    def reply(request: Request):
        if request.headers.get("authorization") != "Bearer good":
            raise HTTPException(status_code = 401)
        return {}

    app.add_middleware(benchmarks_routes.BenchmarkTrafficMiddleware)
    client = TestClient(app)
    mine = {"holder": "tab-aaaaaaaa", "kind": "sweep"}
    client.post("/api/benchmarks/lease", json = mine)
    for token in ("", "Bearer stale", "Bearer good"):
        client.post("/v1/chat/completions", json = {}, headers = {"Authorization": token})
    assert client.post("/api/benchmarks/lease", json = mine).json()["outside"] == 1


def test_a_request_whose_body_was_still_arriving_is_counted_once(monkeypatch):
    import asyncio

    monkeypatch.setattr(benchmarks_routes, "_lease", None)
    monkeypatch.setattr(benchmarks_routes, "_loads_in_flight", {})
    lease = benchmarks_routes.BenchmarkLease(holder = "tab-aaaaaaaa")

    async def main():
        chunks = asyncio.Queue()

        async def endpoint(scope, receive, send):
            while (await receive()).get("more_body"):
                pass

        app = benchmarks_routes.BenchmarkTrafficMiddleware(endpoint)

        def post():
            path = "/v1/chat/completions"
            scope = {"type": "http", "method": "POST", "path": path, "headers": []}
            return asyncio.ensure_future(app(scope, chunks.get, None))

        async def finish(request):
            await chunks.put({"type": "http.request", "body": b"b", "more_body": False})
            await request

        early = post()
        await chunks.put({"type": "http.request", "body": b"a", "more_body": True})
        await asyncio.sleep(0)
        # Nothing generates yet, so the run may start.
        await benchmarks_routes.take_lease(lease, current_subject = "unsloth")
        assert benchmarks_routes._lease["outside"] == 0
        await finish(early)
        assert benchmarks_routes._lease["outside"] == 1
        late = post()
        await asyncio.sleep(0)
        await finish(late)
        assert benchmarks_routes._lease["outside"] == 2

    asyncio.run(main())


def test_a_lease_waits_out_a_chat_turn_still_being_set_up(monkeypatch):
    """It hashes attachments and writes its row before it registers as a generation."""
    import asyncio

    import pytest
    from fastapi import HTTPException

    monkeypatch.setattr(benchmarks_routes, "_lease", None)
    monkeypatch.setattr(benchmarks_routes, "_loads_in_flight", {})
    monkeypatch.setattr(benchmarks_routes, "LEASE_DRAIN_SECONDS", 0.1)
    lease = benchmarks_routes.BenchmarkLease(holder = "tab-aaaaaaaa")

    async def main():
        ready = asyncio.Event()

        async def endpoint(scope, receive, send):
            await ready.wait()

        app = benchmarks_routes.BenchmarkTrafficMiddleware(endpoint)
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/api/inference/chat-runs",
            "headers": [],
        }
        turn = asyncio.ensure_future(app(scope, None, None))
        await asyncio.sleep(0)
        with pytest.raises(HTTPException) as refused:
            await benchmarks_routes.take_lease(lease, current_subject = "unsloth")
        assert refused.value.detail["error"] == "generation_running"
        ready.set()
        await turn
        await benchmarks_routes.take_lease(lease, current_subject = "unsloth")

    asyncio.run(main())


def test_a_model_swap_outside_the_load_routes_is_fenced_like_a_load(monkeypatch):
    import time
    from pathlib import Path

    import pytest
    from fastapi import HTTPException

    class _Req:
        def __init__(self, holder = None):
            self.headers = {"x-unsloth-bench-lease": holder} if holder else {}

    monkeypatch.setattr(benchmarks_routes, "_loads_in_flight", {})
    lease = {
        "holder": "tab-aaaaaaaa",
        "kind": "sweep",
        "expires": time.monotonic() + 60,
        "outside": 0,
    }
    monkeypatch.setattr(benchmarks_routes, "_lease", lease)
    monkeypatch.setattr(benchmarks_routes, "_loads_in_flight", {})
    with pytest.raises(HTTPException) as refused:
        benchmarks_routes.admit_swap(_Req())
    assert refused.value.status_code == 409
    benchmarks_routes.admit_swap(_Req("tab-aaaaaaaa"))()

    # With no lease, a swap counts as a load in flight, so a sweep can't take the lease under it.
    monkeypatch.setattr(benchmarks_routes, "_lease", None)
    release = benchmarks_routes.admit_swap(_Req())
    app = FastAPI()
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.include_router(benchmarks_routes.router, prefix = "/api/benchmarks")
    client = TestClient(app, headers = {"Authorization": "Bearer t"})
    held = client.post("/api/benchmarks/lease", json = {"holder": "tab-bbbbbbbb", "kind": "sweep"})
    assert held.status_code == 409
    release()
    assert (
        client.post(
            "/api/benchmarks/lease", json = {"holder": "tab-bbbbbbbb", "kind": "sweep"}
        ).status_code
        == 200
    )
    assert benchmarks_routes._loads_in_flight == {}

    # Auto-switch (GGUF/NPU) and preview swap the server without a /load call; each is admitted
    # under the swap gate and released with it.
    src = (Path(__file__).resolve().parent.parent / "routes" / "inference.py").read_text(
        encoding = "utf-8"
    )
    assert src.count("_begin_swap_admission(fastapi_request)\n") == 3
    assert src.count("_end_swap_admission()\n") == src.count("_auto_switch_process_lock.release()")


def test_capabilities_report_whether_the_build_takes_a_draft_cache_type(monkeypatch):
    from core.inference.llama_cpp import LlamaCppBackend

    client = _client()

    def caps(**kw):
        monkeypatch.setattr(
            LlamaCppBackend, "probe_server_capabilities", classmethod(lambda cls: kw)
        )
        return client.get("/api/benchmarks/capabilities").json()["draft_cache_type"]

    flags = dict(spec_draft_cache_k_flag = "-ctkd", spec_draft_cache_v_flag = "-ctvd")
    assert caps(found = True, **flags) is True
    assert caps(found = True, spec_draft_cache_k_flag = "-ctkd", spec_draft_cache_v_flag = None) is False
    assert caps(found = False) is None


def test_capabilities_say_which_drafters_can_run_before_any_load(monkeypatch):
    from types import SimpleNamespace

    from core.inference import llama_cpp as lc
    from core.inference.llama_cpp import LlamaCppBackend
    import routes.inference as inference_routes

    client = _client()
    monkeypatch.setattr(
        LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(lambda cls: {"found": True, "supports_dspark": True, "supports_dflash": False}),
    )
    backend = SimpleNamespace(
        is_loaded = True, _gguf_path = None, _hf_repo = "unsloth/Qwen4-35B-A3B-GGUF"
    )
    monkeypatch.setattr(inference_routes, "get_llama_cpp_backend", lambda: backend)
    listing = ["Qwen4-35B-A3B-UD-Q4_K_XL.gguf", "mmproj-F16.gguf"]
    monkeypatch.setattr(lc, "_companion_repo_files", lambda repo, token: listing)

    def drafters():
        return client.get("/api/benchmarks/capabilities", params = {"drafters": "true"}).json()[
            "drafters"
        ]

    # The repo lists no DSpark sidecar, and this build can't run DFlash at all.
    assert drafters() == {
        "dspark": {"available": False, "reason": "sidecar"},
        "dflash": {"available": False, "reason": "binary"},
    }
    listing.append("dspark/dspark-Qwen4-35B-A3B-Q8_0.gguf")
    assert drafters()["dspark"] == {"available": True, "reason": None}

    # A listing that didn't answer is unknown, so the row loads as before.
    def offline(repo, token):
        raise OSError("offline")

    monkeypatch.setattr(lc, "_companion_repo_files", offline)
    assert drafters()["dspark"] == {"available": None, "reason": None}
    assert "drafters" not in client.get("/api/benchmarks/capabilities").json()


def test_capabilities_answer_for_the_model_asked_about(monkeypatch):
    from types import SimpleNamespace

    from core.inference import llama_cpp as lc, model_slots
    from core.inference.llama_cpp import LlamaCppBackend
    from core.inference.orchestrator import routed_slot
    import routes.inference as inference_routes

    monkeypatch.setattr(
        LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(lambda cls: {"found": True, "supports_dspark": True, "supports_dflash": True}),
    )

    def loaded(repo):
        return SimpleNamespace(is_loaded = True, _gguf_path = None, _hf_repo = repo)

    primary, kept = loaded("unsloth/A-GGUF"), loaded("unsloth/B-GGUF")
    slot = SimpleNamespace(llama = kept, last_used = 1.0)
    monkeypatch.setattr(model_slots, "visible", lambda: [slot])

    def current():
        return routed_slot.get().llama if routed_slot.get() else primary

    monkeypatch.setattr(inference_routes, "get_llama_cpp_backend", current)
    monkeypatch.setattr(
        inference_routes, "_loaded_satisfies", lambda name: current()._hf_repo == name
    )
    files = {"unsloth/A-GGUF": [], "unsloth/B-GGUF": ["dflash-B-Q8_0.gguf"]}
    monkeypatch.setattr(lc, "_companion_repo_files", lambda repo, token: files[repo])

    def dflash(**params):
        answer = _client().get(
            "/api/benchmarks/capabilities", params = {"drafters": "true", **params}
        )
        return answer.json()["drafters"]["dflash"]["available"]

    assert dflash() is False
    assert dflash(model = "unsloth/B-GGUF") is True
    assert dflash(model = "unsloth/A-GGUF") is False


def test_drafter_listing_uses_only_the_signed_in_owners_hub_credentials(monkeypatch):
    from dataclasses import replace
    from types import SimpleNamespace

    from core.inference import llama_cpp as lc, model_slots
    from hub.services.models import account_access
    import routes.inference as inference_routes

    owner = replace(OWNER, credential_gen = "session")
    user = AccountContext("member", "member", credential_gen = "session")
    backend = SimpleNamespace(is_loaded = True, _hf_repo = "org/shared", _gguf_path = None)
    calls = []

    def listing(repo, token):
        calls.append((repo, token))
        # A concurrent load must not change the second probe's target.
        backend._hf_repo = "org/replacement"
        return ["dflash-B-Q8_0.gguf"]

    monkeypatch.setattr(
        lc.LlamaCppBackend, "probe_server_capabilities", classmethod(lambda cls: {})
    )
    monkeypatch.setattr(lc, "_companion_repo_files", listing)
    monkeypatch.setattr(inference_routes, "get_llama_cpp_backend", lambda: backend)
    monkeypatch.setattr(inference_routes, "_loaded_slot_ident", lambda: "org/shared")
    monkeypatch.setattr(model_slots, "slots", [])
    monkeypatch.setattr(account_access, "_resident_sharers", {"chat": {user.account_id}})
    monkeypatch.setattr(account_access, "model_allowlist", lambda: None)
    client = _client()
    for account, expected in (
        (owner, None),
        (replace(owner, via_api_key = True), False),
        (OWNER, False),
        (user, False),
        (replace(user, via_api_key = True), False),
    ):
        calls.clear()
        backend._hf_repo = "org/shared"
        binding = bind_account(account)
        try:
            result = client.get("/api/benchmarks/capabilities?drafters=true").json()
        finally:
            reset_account(binding)
        assert result["drafters"]["dflash"]["available"] is True
        assert calls == [("org/shared", expected)] * 2


def test_drafter_probe_excludes_hidden_primary_but_keeps_visible_slots(monkeypatch):
    from types import SimpleNamespace

    from core.inference import llama_cpp as lc, model_slots
    from core.inference.orchestrator import routed_slot
    from hub.services.models import account_access
    import routes.inference as inference_routes

    user = AccountContext("member", "member")
    primary = SimpleNamespace(is_loaded = True, _hf_repo = "org/private", _gguf_path = "private")
    kept = SimpleNamespace(is_loaded = True, _hf_repo = "org/kept", _gguf_path = "kept")
    slot = SimpleNamespace(account = user.account_id, llama = kept, last_used = 1.0)
    other = SimpleNamespace(account = "other", llama = primary, last_used = 2.0)
    inspected = []

    def current():
        return routed_slot.get().llama if routed_slot.get() else primary

    def matches(name):
        assert current() is kept
        return name == kept._hf_repo

    monkeypatch.setattr(model_slots, "slots", [slot, other])
    monkeypatch.setattr(inference_routes, "get_llama_cpp_backend", current)
    monkeypatch.setattr(inference_routes, "_loaded_satisfies", matches)
    monkeypatch.setattr(inference_routes, "_loaded_slot_ident", lambda: primary._hf_repo)
    monkeypatch.setattr(
        lc.LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(lambda cls: {"found": True, "supports_dspark": True}),
    )
    monkeypatch.setattr(lc, "_snapshot_dir_of", lambda path: inspected.append(path))
    monkeypatch.setattr(
        lc, "_companion_repo_files", lambda repo, token: inspected.append((repo, token)) or []
    )
    client = _client()
    binding = bind_account(user)
    try:
        for hidden_at in (None, primary._hf_repo):

            def hidden(modality, reference = None):
                assert modality == "chat"
                return reference == hidden_at

            monkeypatch.setattr(account_access, "resident_hidden", hidden)
            inspected.clear()
            for params in ({}, {"model": "org/private"}, {"model": "missing"}):
                answer = client.get(
                    "/api/benchmarks/capabilities", params = {"drafters": "true", **params}
                )
                assert answer.json()["drafters"] == {
                    "dspark": {"available": None, "reason": None},
                    "dflash": {"available": False, "reason": "binary"},
                }
            assert not inspected
            answer = client.get("/api/benchmarks/capabilities?drafters=true&model=org/kept")
            assert answer.json()["drafters"]["dspark"]["available"] is False
            assert inspected == ["kept", ("org/kept", False)]
    finally:
        reset_account(binding)


def test_native_drafter_source_never_walks_the_enclosing_snapshot(monkeypatch):
    from types import SimpleNamespace

    from core.inference import llama_cpp as lc
    import routes.inference as inference_routes

    backend = SimpleNamespace(
        is_loaded = True,
        _native_grant_backed = True,
        _gguf_path = "/synthetic/snapshots/revision/selected/model.gguf",
        _hf_repo = "org/model",
    )
    inspected = []
    monkeypatch.setattr(inference_routes, "get_llama_cpp_backend", lambda: backend)
    monkeypatch.setattr(
        lc.LlamaCppBackend, "probe_server_capabilities", classmethod(lambda cls: {})
    )
    monkeypatch.setattr(lc, "_snapshot_dir_of", lambda path: inspected.append(path))
    monkeypatch.setattr(lc, "_gguf_snapshot_files", lambda path: inspected.append(path) or [])
    monkeypatch.setattr(
        lc, "_companion_repo_files", lambda repo, token: inspected.append(repo) or []
    )
    client = _client()

    def drafters():
        return client.get("/api/benchmarks/capabilities?drafters=true").json()["drafters"]

    unknown = {kind: {"available": None, "reason": None} for kind in ("dspark", "dflash")}
    assert drafters() == unknown
    with lc.chat_load_in_flight():
        backend._native_grant_backed = False
        assert drafters() == unknown
    # A load can begin while the path and repo are being captured.
    with monkeypatch.context() as active:
        loading = iter([False, True])
        active.setattr(lc, "chat_load_active", lambda: next(loading))
        assert drafters() == unknown
    assert not inspected
    assert drafters()["dspark"]["available"] is False
    assert inspected == [backend._gguf_path, backend._hf_repo] * 2


def test_a_dflash_sidecar_under_mtp_counts_only_for_qwen4(monkeypatch, tmp_path):
    from core.inference import llama_cpp as lc

    listing = []
    monkeypatch.setattr(lc, "_companion_repo_files", lambda repo, token: listing)

    def offered(repo, path = None):
        return benchmarks_routes._drafter_offered(path, repo, "dflash")

    listing[:] = ["MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf"]
    assert offered("unsloth/Qwen4-35B-A3B-GGUF") is True
    assert offered("unsloth/gemma-4-E2B-it-GGUF") is False
    listing[:] = ["dflash-gemma-4-E2B-it-Q8_0.gguf"]
    assert offered("unsloth/gemma-4-E2B-it-GGUF") is True

    # Already downloaded: found in the snapshot, with nothing in the listing.
    listing.clear()
    snap = tmp_path / "models--unsloth--Qwen4-35B-A3B-GGUF" / "snapshots" / ("a" * 40)
    (snap / "MTP").mkdir(parents = True)
    weight = snap / "Qwen4-35B-A3B-Q4_K_M.gguf"
    for file in (weight, snap / "MTP" / "dflash-Qwen4-35B-A3B-Q8_0.gguf"):
        file.write_bytes(b"GGUF")
    assert offered("unsloth/Qwen4-35B-A3B-GGUF", str(weight)) is True


def test_api_key_callers_get_saved_settings_without_host_paths():
    run = _run()
    run["base"] = [
        {"field": "cache_type_kv", "label": "KV Cache Dtype", "value": "q8_0"},
        {
            "field": "llama_extra_args",
            "label": "Extra llama-server args",
            "value": "--model-draft /home/someone/models/mtp-draft.gguf --threads 8",
        },
    ]
    redacted = benchmarks_routes._redact_run(run, via_api_key = True)
    assert redacted["base"][0]["value"] == "q8_0"
    assert redacted["base"][1]["value"].startswith("--model-draft ")
    assert "/home/someone" not in redacted["base"][1]["value"]
    # The joined args lost their boundaries, so nothing after a path survives: spaces and
    # dash-led components could still be part of it.
    for path in ("/home/alice/My Models/draft.gguf", "/home/alice/My -Models/draft.gguf"):
        run["base"][1]["value"] = f"--model-draft {path} --threads 8"
        value = benchmarks_routes._redact_run(run, via_api_key = True)["base"][1]["value"]
        assert not any(part in value for part in ("alice", "Models", "draft.gguf")), value
    assert benchmarks_routes._redact_run(run, via_api_key = False)["base"] == run["base"]


def test_api_key_callers_get_outcome_reasons_without_host_paths():
    run = _run()
    run["outcomes"] = [
        {
            "label": "MTP · 2 draft tokens",
            "state": "error",
            "reason": "Failed to load /home/someone/models/Qwen4-35B-A3B-UD-Q4_K_XL.gguf: out of memory",
        },
        {"label": "Speculation off", "state": "done"},
    ]
    redacted = benchmarks_routes._redact_run(run, via_api_key = True)["outcomes"]
    assert redacted[0]["reason"].startswith("Failed to load ")
    assert "/home/someone" not in redacted[0]["reason"]
    assert redacted[0]["label"] == "MTP · 2 draft tokens" and redacted[0]["state"] == "error"
    assert redacted[1] == run["outcomes"][1]
    assert benchmarks_routes._redact_run(run, via_api_key = False)["outcomes"] == run["outcomes"]


def test_a_concurrent_run_counts_every_streams_tokens_over_wall_time():
    # Four streams of 256 tokens, the slowest done in 2.5 s: 1024 / 2.5 s, not one stream's decode rate.
    streams = [
        {
            **_result("4 parallel slots", 1, 90.0),
            "streams": 4,
            "stream": k,
            "wallMs": 2000.0 + k * 100,
        }
        for k in range(4)
    ] + [
        {**_result("4 parallel slots", 1, 90.0, warmup = True), "streams": 4, "rep": 0},
        {**_result("1 parallel slot", 1, 128.0), "streams": 1, "wallMs": 2000.0},
    ]
    db.upsert_run({**_run(results = streams), "sweep": "parallel"})
    [run] = db.list_runs()
    assert run["rowMeans"] == {"4 parallel slots": round(1024 / 2.3, 3), "1 parallel slot": 128.0}
    saved = db.get_run("run-1")["results"]
    assert {
        (r["streams"], r["stream"])
        for r in saved
        if r["variant"] == "4 parallel slots" and not r["warmup"]
    } == {(4, k) for k in range(4)}


def test_a_concurrent_rep_with_an_unknown_token_count_drops_out_of_the_summary():
    # Rep 1 is whole (512 tokens over 2 s); rep 2 has a stream with no count and is left out.
    results = [
        {
            **_result("2 parallel slots", rep, 90.0),
            "streams": 2,
            "stream": k,
            "rep": rep,
            "wallMs": 2000.0,
            "genTokens": None if (rep == 2 and k == 1) else 256,
        }
        for rep in (1, 2)
        for k in range(2)
    ] + [
        {**_result("4 parallel slots", 1, 90.0), "streams": 4, "stream": 0, "genTokens": None},
    ]
    db.upsert_run({**_run(results = results), "sweep": "parallel"})
    [run] = db.list_runs()
    assert run["rowMeans"] == {"2 parallel slots": 256.0}
    assert run["rowRanges"] == {"2 parallel slots": [256.0, 256.0]}


def test_a_concurrent_chat_session_times_each_stream_over_all_its_turns():
    # Two streams of two 256-token turns each: the slowest stream takes 1.0 + 1.5 s, so 1024 / 2.5 s.
    turns = [
        {
            **_result("2 parallel slots", 1, 90.0),
            "streams": 2,
            "stream": k,
            "turn": t,
            "wallMs": 1000.0 + t * 500 - k * 200,
        }
        for k in range(2)
        for t in range(2)
    ]
    db.upsert_run({**_run(results = turns), "sweep": "parallel"})
    [run] = db.list_runs()
    assert run["rowMeans"] == {"2 parallel slots": round(1024 / 2.5, 3)}


def test_streams_that_barely_overlap_are_timed_over_the_whole_rep():
    # 1 s each, the second starting as the first ends: 512 tokens over 2 s, not over 1 s.
    streams = [
        {
            **_result("2 parallel slots", 1, 300.0),
            "streams": 2,
            "stream": k,
            "wallMs": 1000.0,
            "at": 1_700_000_001_000 + k * 1000,
        }
        for k in range(2)
    ]
    db.upsert_run({**_run(results = streams), "sweep": "parallel"})
    [run] = db.list_runs()
    assert run["rowMeans"] == {"2 parallel slots": 256.0}
    assert run["rowRanges"]["2 parallel slots"] == [256.0, 256.0]


def test_a_slots_sweep_left_with_its_one_slot_row_still_counts_wall_time():
    row = {**_result("1 parallel slot", 1, 200.0, gen_tokens = 16), "streams": 1, "wallMs": 2000.0}
    db.upsert_run({**_run(results = [row]), "sweep": "parallel"})
    [run] = db.list_runs()
    assert run["rowMeans"] == {"1 parallel slot": 8.0}


def test_a_session_turn_and_its_cached_prompt_tokens_round_trip():
    turn = {**_result("Auto", 1, 100.0), "turn": 2, "cachedTokens": 1350, "tools": "web_search"}
    db.upsert_run(_run(results = [turn]))
    [saved] = db.get_run("run-1")["results"]
    assert (saved["turn"], saved["cachedTokens"], saved["tools"]) == (2, 1350, "web_search")


def test_a_results_table_from_before_the_stream_columns_gets_them_added():
    import sqlite3

    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE benchmark_results (id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL,"
        " variant TEXT NOT NULL, rep INTEGER NOT NULL, warmup INTEGER NOT NULL DEFAULT 0,"
        " prompt_index INTEGER NOT NULL DEFAULT 0, tps REAL, prompt_tps REAL, prompt_tokens INTEGER,"
        " gen_tokens INTEGER, ttft_ms REAL, wall_ms REAL NOT NULL, client_tps REAL, draft_n INTEGER,"
        " draft_accepted INTEGER, load_ms REAL, at INTEGER NOT NULL)"
    )
    db.ensure_schema(conn)
    db.ensure_schema(conn)
    have = {row[1] for row in conn.execute("PRAGMA table_info(benchmark_results)")}
    assert {"streams", "stream", "turn", "tools", "cached_tokens"} <= have


def test_an_account_cannot_reach_another_accounts_runs():
    accounts = {a.username: a for a in (OWNER, AccountContext("a" * 32, "alice"))}
    app = FastAPI()
    app.include_router(benchmarks_routes.router, prefix = "/api/benchmarks")

    # Binds the caller's account as the real dependency does.
    async def subject(request: Request):
        marker = bind_account(accounts[request.headers["x-test-account"]])
        try:
            yield request.headers["x-test-account"]
        finally:
            reset_account(marker)

    app.dependency_overrides[get_current_subject] = subject
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    url = "/api/benchmarks/runs"
    mine, hers = ({"x-test-account": name} for name in accounts)
    run = _run("private")
    run["config"]["customPrompt"] = "my secret prompt"

    with TestClient(app) as client:
        assert client.put(f"{url}/private", json = run, headers = mine).status_code == 200
        assert client.get(url, headers = hers).json() == {"runs": []}
        assert client.get(f"{url}/private", headers = hers).status_code == 404
        assert client.delete(f"{url}/private", headers = hers).status_code == 404
        # The same id from her is her own run, not an overwrite.
        run["config"]["customPrompt"] = "hers"
        assert client.put(f"{url}/private", json = run, headers = hers).status_code == 200
        kept = client.get(f"{url}/private", headers = mine).json()
        assert kept["config"]["customPrompt"] == "my secret prompt"
