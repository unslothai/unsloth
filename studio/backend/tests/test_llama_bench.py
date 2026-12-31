# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
import sys
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import authenticated_via_api_key, get_current_subject
from core.inference import gpu_arbiter
from routes import benchmarks as benchmarks_routes
from routes import inference as inference_routes
from routes import llama_bench
from utils import llama_cpp_update

# Prints what `llama-bench -o jsonl --progress` does: progress on stderr, one JSON row per test.
FAKE = r"""
import json, sys, time
rows = [(512, 0, 1450.5), (0, 128, 61.25)]
for i, (p, n, ts) in enumerate(rows, 1):
    print(f"llama-bench: benchmark {i}/{len(rows)}: starting", file=sys.stderr, flush=True)
    if "--slow" in sys.argv:
        time.sleep(30)
    if "--stall" in sys.argv and i == 2:
        time.sleep(30)
    print(json.dumps({
        "build_commit": "abc123", "build_number": 9000, "gpu_info": "Radeon AI PRO R9700",
        "backends": "ROCm", "model_type": "qwen3 4B Q4_K_M", "model_size": 2500000000,
        "model_n_params": 4000000000, "n_prompt": p, "n_gen": n, "n_depth": 0,
        "n_gpu_layers": 99, "flash_attn": 1, "avg_ts": ts, "stddev_ts": 1.5,
        "samples_ts": [ts - 1, ts + 1], "avg_ns": 1,
    }), flush=True)
"""


class _Backend:
    is_loaded = True
    gguf_path = "/models/qwen.gguf"
    model_identifier = "unsloth/Qwen3-4B-GGUF"
    hf_variant = "Q4_K_M"
    _last_kill_monotonic = 0.0
    _last_kill_vram_baseline = None

    def _wait_for_vram_settle(self, **_):
        pass


@pytest.fixture
def bench(tmp_path, monkeypatch):
    script = tmp_path / "fake_llama_bench.py"
    script.write_text(FAKE, encoding = "utf-8")
    slow = {"on": False}
    unloads = []
    tracked = []

    async def unload(request, subject):
        unloads.append(request.model_path)

    reloads = []
    snapshot = SimpleNamespace(model = "unsloth/Qwen3-4B-GGUF")
    monkeypatch.setattr(llama_cpp_update, "_capture_reload_snapshot", lambda _backend: snapshot)
    monkeypatch.setattr(
        llama_cpp_update, "_reload_after_update", lambda snap, _: reloads.append(snap)
    )

    monkeypatch.setattr(llama_bench, "find_llama_bench", lambda: tmp_path / "llama-bench")
    monkeypatch.setattr(
        llama_bench,
        "_command",
        lambda binary, gguf, request: [sys.executable, str(script)]
        + ([slow["on"]] if isinstance(slow["on"], str) else ["--slow"] if slow["on"] else []),
    )
    monkeypatch.setattr(
        "utils.process_lifetime.adopt_pid", lambda pid, *a, **k: tracked.append(("adopt", pid))
    )
    monkeypatch.setattr(
        "utils.process_lifetime.forget_pid", lambda pid: tracked.append(("forget", pid))
    )
    monkeypatch.setattr(inference_routes, "get_llama_cpp_backend", lambda: _Backend())
    monkeypatch.setattr(inference_routes, "_unload_model_impl", unload)
    monkeypatch.setattr(
        "core.inference.llama_cpp.LlamaCppBackend._llama_server_env_for_binary",
        staticmethod(lambda binary, **_: {**os.environ}),
    )
    monkeypatch.setattr(llama_bench, "_job", None)
    monkeypatch.setattr(benchmarks_routes, "_lease", None)
    monkeypatch.setattr(benchmarks_routes, "_loads_in_flight", {})
    monkeypatch.setattr(gpu_arbiter, "_benchmark_running", False)
    monkeypatch.setattr(gpu_arbiter, "_benchmark_restoring", False)
    # An earlier test file's owner would still be on the books: unload is a stub here.
    monkeypatch.setattr(gpu_arbiter, "_owner", None)
    monkeypatch.setattr(gpu_arbiter, "_residents", {})

    app = FastAPI()
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    app.include_router(benchmarks_routes.router, prefix = "/api/benchmarks")
    client = TestClient(app)
    client.tracked = tracked
    client.reloads = reloads
    return client, slow, unloads


def _wait(client, until = ("done", "error", "cancelled")):
    # Long: each test builds a new database, which is slow on a busy disk.
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        job = client.get("/api/benchmarks/llama-bench/run").json()["job"]
        if job["status"] in until:
            return job
        time.sleep(0.05)
    raise AssertionError(f"llama-bench job never finished: {job}")


def test_a_run_unloads_the_model_parses_rows_and_saves_as_its_own_kind(bench):
    client, _, unloads = bench
    res = client.post("/api/benchmarks/llama-bench/run", json = {"repetitions": 2})
    assert res.status_code == 200, res.text
    assert unloads == ["unsloth/Qwen3-4B-GGUF"]
    job = _wait(client)
    assert job["status"] == "done"
    assert [r["test"] for r in job["rows"]] == ["pp512", "tg128"]
    assert job["rows"][1]["avg_ts"] == 61.25
    assert job["meta"]["gpu_info"] == "Radeon AI PRO R9700"

    # Saved beside the sweeps, but the sweeps' list doesn't pick it up.
    assert client.get("/api/benchmarks/runs").json()["runs"] == []
    runs = client.get("/api/benchmarks/runs", params = {"kind": "llama-bench"}).json()["runs"]
    assert [r["id"] for r in runs] == [job["id"]]
    assert runs[0]["outcomes"][0]["test"] == "pp512"
    assert runs[0]["ggufVariant"] == "Q4_K_M"


def test_a_second_run_is_refused_while_one_is_going_and_cancel_stops_it(bench):
    client, slow, _ = bench
    slow["on"] = True
    assert client.post("/api/benchmarks/llama-bench/run", json = {}).status_code == 200
    again = client.post("/api/benchmarks/llama-bench/run", json = {})
    assert again.status_code == 409
    assert again.json()["detail"]["error"] == "benchmark_running"
    url = "/api/benchmarks/llama-bench/run"
    current = client.get(url).json()["job"]
    assert client.delete(url, params = {"expected_id": "previous"}).status_code == 409
    assert not llama_bench._job.cancelled
    assert client.delete(url, params = {"expected_id": current["id"]}).status_code == 200
    assert _wait(client)["status"] == "cancelled"


def test_missing_binary_and_no_model_are_409s_that_unload_nothing(bench, monkeypatch):
    client, _, unloads = bench
    monkeypatch.setattr(llama_bench, "find_llama_bench", lambda: None)
    res = client.post("/api/benchmarks/llama-bench/run", json = {})
    assert res.status_code == 409
    assert res.json()["detail"]["error"] == "llama_bench_missing"
    assert client.get("/api/benchmarks/llama-bench/status").json()["available"] is False

    monkeypatch.setattr(llama_bench, "find_llama_bench", lambda: Path("llama-bench"))
    monkeypatch.setattr(_Backend, "is_loaded", False)
    assert client.post("/api/benchmarks/llama-bench/run", json = {}).status_code == 409
    assert unloads == []


@pytest.mark.parametrize("label", ["picked (2).gguf", None])
def test_native_pick_shows_only_its_label_and_stays_loaded(bench, monkeypatch, tmp_path, label):
    client, _, unloads = bench
    picked = tmp_path / "private" / "picked.gguf"
    monkeypatch.setattr(_Backend, "gguf_path", str(picked))
    monkeypatch.setattr(_Backend, "model_identifier", str(picked))
    monkeypatch.setattr(_Backend, "_native_grant_backed", True, raising = False)
    monkeypatch.setattr(_Backend, "_native_display_label", label, raising = False)
    monkeypatch.setattr(llama_cpp_update, "_capture_reload_snapshot", lambda _: None)
    url = "/api/benchmarks/llama-bench"
    status = client.get(f"{url}/status").json()
    assert status["model"] == (label or picked.name)
    assert status["restores"] is False

    for body in ({}, {"model": str(picked)}):
        response = client.post(f"{url}/run", json = body)
        assert response.status_code == 409
        assert "downloaded GGUF" in response.json()["detail"]
        assert str(picked) not in response.json()["detail"]
        assert benchmarks_routes._lease is None
    assert unloads == [] and client.tracked == []
    assert client.get(f"{url}/run").json()["job"] is None


def test_a_pending_native_load_is_neither_advertised_nor_benchmarked(bench, monkeypatch):
    from core.inference.llama_cpp import chat_load_in_flight

    client, _, unloads = bench
    url = "/api/benchmarks/llama-bench"

    def check_pending():
        status = client.get(f"{url}/status").json()
        assert status["model"] is None and status["ggufVariant"] is None
        assert client.post(f"{url}/run", json = {}).status_code == 409
        assert benchmarks_routes._lease is None
        assert not unloads and not client.tracked

    with chat_load_in_flight():
        check_pending()

    class PublishingBackend(_Backend):
        _native_grant_backed = False

        @property
        def hf_variant(self):
            self._native_grant_backed = True
            return "Q4_K_M"

    monkeypatch.setattr(inference_routes, "get_llama_cpp_backend", PublishingBackend)
    check_pending()


def test_a_run_and_a_config_sweep_lock_each_other_out(bench):
    client, slow, unloads = bench
    sweep = {"holder": "sweep-test-1234", "kind": "sweep"}
    slow["on"] = True
    assert client.post("/api/benchmarks/llama-bench/run", json = {}).status_code == 200
    held = client.post("/api/benchmarks/lease", json = sweep)
    assert held.status_code == 409
    assert held.json()["detail"]["kind"] == "llama-bench"
    client.delete("/api/benchmarks/llama-bench/run")
    job = _wait(client)
    assert job["status"] == "cancelled"
    assert client.post("/api/benchmarks/lease", json = sweep).status_code == 200

    # A sweep holding the lease refuses the run before anything is unloaded.
    unloads.clear()
    res = client.post("/api/benchmarks/llama-bench/run", json = {})
    assert res.status_code == 409
    assert res.json()["detail"]["error"] == "benchmark_running"
    assert unloads == []


def test_nothing_to_measure_is_a_400(bench):
    client, _, unloads = bench
    res = client.post(
        "/api/benchmarks/llama-bench/run", json = {"prompt_tokens": [0], "gen_tokens": []}
    )
    assert res.status_code == 400
    assert unloads == []


def test_the_command_fits_the_model_unless_given_layers():
    request = llama_bench.LlamaBenchRequest(prompt_tokens = [512, 512, 128], gen_tokens = [128])
    cmd = llama_bench._command(Path("llama-bench"), "m.gguf", request)
    assert cmd[cmd.index("-p") + 1] == "128,512"
    assert "-d" not in cmd and "-fa" not in cmd and "-ngl" not in cmd
    assert cmd[-2:] == ["-fitt", "1024"]

    request = llama_bench.LlamaBenchRequest(depths = [0, 4096], flash_attn = "on", n_gpu_layers = 20)
    cmd = llama_bench._command(Path("llama-bench"), "m.gguf", request)
    assert cmd[cmd.index("-d") + 1] == "0,4096"
    assert cmd[cmd.index("-fa") + 1] == "1"
    assert cmd[-2:] == ["-ngl", "20"] and "-fitt" not in cmd


@pytest.mark.parametrize(
    "usage, kept",
    [
        ("-p, --n-prompt <n>\n-ngl <n>", False),
        ("-p, --n-prompt <n>\n-fitt, --fit-target <MiB>", True),
        ("error while loading shared libraries", True),
    ],
)
def test_an_older_llama_bench_runs_without_the_fit_flag(monkeypatch, usage, kept):
    asked = []

    def help_text(cmd, **kwargs):
        asked.append((cmd, kwargs["env"]))
        return SimpleNamespace(stdout = usage, stderr = "")

    monkeypatch.setattr(llama_bench.subprocess, "run", help_text)
    env = {"LD_LIBRARY_PATH": "/libs"}
    cmd = ["llama-bench", "-m", "m.gguf", "-fitt", "1024", "-dev", "CUDA0"]
    sent = llama_bench._without_unknown_fit(cmd, env)
    assert sent == (cmd if kept else ["llama-bench", "-m", "m.gguf", "-dev", "CUDA0"])
    assert asked == [(["llama-bench", "--help"], env)]
    layers = ["llama-bench", "-ngl", "20"]
    assert llama_bench._without_unknown_fit(layers, env) == layers and len(asked) == 1


def test_managed_accounts_do_not_see_the_owners_model_or_run(bench, monkeypatch):
    from utils.account_context import AccountContext, bind_account

    client, _slow, _unloads = bench
    assert client.post("/api/benchmarks/llama-bench/run", json = {}).status_code == 200
    _wait(client)

    async def managed():
        bind_account(AccountContext("acct-bob", "bob", "user"))
        return "bob"

    def unexpected_read():
        pytest.fail("Managed status should not inspect the owner's model or job")

    monkeypatch.setattr(inference_routes, "get_llama_cpp_backend", unexpected_read)
    monkeypatch.setattr(llama_bench._job, "snapshot", unexpected_read)
    client.app.dependency_overrides[get_current_subject] = managed
    status = client.get("/api/benchmarks/llama-bench/status").json()
    assert status["available"] is True and status["restores"] is True
    assert status["model"] is None and status["ggufVariant"] is None and status["job"] is None
    assert client.get("/api/benchmarks/llama-bench/run").json() == {"job": None}


def test_api_key_callers_get_paths_redacted_from_the_error_and_log(bench, tmp_path, monkeypatch):
    client, _slow, _unloads = bench
    secret = str(tmp_path / "private" / "owner-model.gguf")
    failing = tmp_path / "failing.py"
    failing.write_text(
        f"import sys; print('main: error: failed to load model ' + {secret!r}, file=sys.stderr); sys.exit(1)\n",
        encoding = "utf-8",
    )
    monkeypatch.setattr(llama_bench, "_command", lambda *_: [sys.executable, str(failing)])
    client.app.dependency_overrides[authenticated_via_api_key] = lambda: True
    assert client.post("/api/benchmarks/llama-bench/run", json = {}).status_code == 200
    job = _wait(client)
    assert job["status"] == "error"
    assert secret not in job["error"] and all(secret not in line for line in job["log"])


@pytest.mark.skipif(sys.platform == "win32", reason = "POSIX mode bits")
def test_a_non_executable_llama_bench_is_not_offered(tmp_path, monkeypatch):
    server = tmp_path / "llama-server"
    server.write_text("", encoding = "utf-8")
    bench_bin = tmp_path / "llama-bench"
    bench_bin.write_text("", encoding = "utf-8")
    bench_bin.chmod(0o644)
    monkeypatch.setattr(
        "core.inference.llama_cpp.LlamaCppBackend._find_llama_server_binary",
        staticmethod(lambda: str(server)),
    )
    assert llama_bench.find_llama_bench() is None
    bench_bin.chmod(0o755)
    assert llama_bench.find_llama_bench() == bench_bin


def test_the_server_puts_chats_model_back_before_the_run_reads_done(bench, monkeypatch):
    from core.inference import diffusion_segment
    from core.systemone import laya_runtime

    client, _, unloads = bench
    seen = []

    def reload(snapshot, _):
        sweep = {"holder": "sweep-test-1234", "kind": "sweep"}
        refused = client.post("/api/benchmarks/lease", json = sweep).json()["detail"]["error"]
        # The reload itself passes both fences.
        assert benchmarks_routes._admit_load(None)
        benchmarks_routes._load_done(None)
        gpu_arbiter.refuse_during_benchmark(gpu_arbiter.CHAT)
        assert gpu_arbiter.LLAMA_BENCH not in gpu_arbiter.residents()
        # Image masks and decision models never acquire, so they look before placing themselves.
        assert diffusion_segment._other_owner_on(0) == gpu_arbiter.LLAMA_BENCH
        assert laya_runtime._gpu_taken()
        # Training, export and image loads would take the memory it is loading into.
        for owner in (None, gpu_arbiter.DIFFUSION):
            with pytest.raises(gpu_arbiter.BenchmarkRunningError):
                gpu_arbiter.refuse_during_benchmark(owner)
        # Last, since a failed assert in here only reads as a failed reload.
        seen.append((snapshot.model, llama_bench._job.status, refused))

    monkeypatch.setattr(llama_cpp_update, "_reload_after_update", reload)
    assert client.post("/api/benchmarks/llama-bench/run", json = {}).status_code == 200
    job = _wait(client)
    assert unloads == ["unsloth/Qwen3-4B-GGUF"]
    assert seen == [("unsloth/Qwen3-4B-GGUF", "running", "model_loading")]
    assert job["status"] == "done" and job["notice"] is None
    assert benchmarks_routes._lease is None and not benchmarks_routes._loads_pending("other")
    gpu_arbiter.refuse_during_benchmark()


@pytest.mark.parametrize("ending", ["stop", "error"])
def test_chats_model_comes_back_after_a_stop_or_an_error(bench, monkeypatch, ending):
    client, slow, _ = bench
    if ending == "stop":
        slow["on"] = True
    else:
        monkeypatch.setattr(llama_bench, "_command", lambda *_: [sys.executable, "-c", "exit(3)"])
    assert client.post("/api/benchmarks/llama-bench/run", json = {}).status_code == 200
    if ending == "stop":
        client.delete("/api/benchmarks/llama-bench/run")
    assert _wait(client)["status"] == {"stop": "cancelled", "error": "error"}[ending]
    assert len(client.reloads) == 1


@pytest.mark.parametrize("failed", [None, RuntimeError("out of memory")])
def test_a_reload_that_outlasts_the_wait_keeps_the_run_and_the_gpu_until_it_ends(
    bench, monkeypatch, failed
):
    client, _, _ = bench
    reload = Future()
    waited = threading.Event()

    def timed_out(_snap, still_running):
        still_running(reload)
        waited.set()
        return "TimeoutError"

    monkeypatch.setattr(llama_cpp_update, "_reload_after_update", timed_out)
    monkeypatch.setattr("core.inference.llama_keepwarm.loaded_identity", lambda: None)
    assert client.post("/api/benchmarks/llama-bench/run", json = {}).status_code == 200
    assert waited.wait(10)
    job = client.get("/api/benchmarks/llama-bench/status").json()["job"]
    assert (job["status"], job["stage"]) == ("running", "Loading chat's model back")
    with pytest.raises(gpu_arbiter.BenchmarkRunningError):
        gpu_arbiter.refuse_during_benchmark()
    assert benchmarks_routes._loads_pending("other")
    if failed:
        reload.set_exception(failed)
    else:
        reload.set_result(None)
    job = _wait(client)
    # Only what the reload came to is told, not that it was slow.
    assert job["status"] == "done"
    assert ("out of memory" in job["notice"]) if failed else job["notice"] is None
    gpu_arbiter.refuse_during_benchmark()
    assert not benchmarks_routes._loads_pending("other")


def test_the_reload_is_handed_over_only_while_it_still_runs(monkeypatch):
    import asyncio

    from core.inference import chat_media_swap

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target = loop.run_forever, daemon = True)
    thread.start()
    go = asyncio.Event()

    async def reload(self, snap, _):
        if snap == "slow":
            await go.wait()
        elif snap == "broken":
            raise RuntimeError("no such file")

    monkeypatch.setattr(chat_media_swap.StudioChat, "reload", reload)
    monkeypatch.setattr(llama_cpp_update, "_reload_loop", loop)
    monkeypatch.setattr(llama_cpp_update, "_RELOAD_TIMEOUT_SECONDS", 0.2)
    left = []
    try:
        assert llama_cpp_update._reload_after_update("quick", left.append) is None
        assert llama_cpp_update._reload_after_update("broken", left.append) == "no such file"
        assert left == []
        assert llama_cpp_update._reload_after_update("slow", left.append)
        assert len(left) == 1 and not left[0].done()
        loop.call_soon_threadsafe(go.set)
        left[0].result(timeout = 5)
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(5)
        loop.close()


@pytest.mark.filterwarnings("ignore:coroutine .* was never awaited")
def test_a_reload_the_closing_server_never_started_says_why(monkeypatch):
    def closed(*_):
        raise RuntimeError("Event loop is closed")

    loop = SimpleNamespace(is_closed = lambda: False, call_soon_threadsafe = closed)
    monkeypatch.setattr(llama_cpp_update, "_reload_loop", loop)
    left = []
    assert llama_cpp_update._reload_after_update(None, left.append) == "Event loop is closed"
    assert left == []


def test_each_account_keeps_its_own_runs(monkeypatch, tmp_path):
    from storage import benchmark_runs_db
    from utils.account_context import AccountContext, run_as

    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    alice = AccountContext("a" * 32, "alice")
    # llama-bench is the owner's only, and its runs are saved in the owner's database.
    job = llama_bench._Job("llama-bench-x", llama_bench.LlamaBenchRequest(), "/models/q.gguf", None)
    llama_bench._save(job, "done")
    assert [r["model"] for r in benchmark_runs_db.list_runs(kind = "llama-bench")] == [
        "/models/q.gguf"
    ]
    assert run_as(alice, benchmark_runs_db.list_runs, 100, "llama-bench") == []


def test_a_model_that_cannot_come_back_is_said_before_and_after(bench, monkeypatch):
    client, _, _ = bench
    status = "/api/benchmarks/llama-bench/status"
    assert client.get(status).json()["restores"] is True
    monkeypatch.setattr(llama_cpp_update, "_capture_reload_snapshot", lambda _backend: None)
    assert client.get(status).json()["restores"] is False
    assert client.post("/api/benchmarks/llama-bench/run", json = {}).status_code == 200
    job = _wait(client)
    assert job["status"] == "done" and "again" in job["notice"] and client.reloads == []


@pytest.mark.parametrize("now, notice", [(None, True), (("other", None, "other"), False)])
def test_a_failed_reload_is_told_unless_another_model_was_loaded(bench, monkeypatch, now, notice):
    client, _, _ = bench
    monkeypatch.setattr(llama_cpp_update, "_reload_after_update", lambda *_: "out of memory")
    monkeypatch.setattr("core.inference.llama_keepwarm.loaded_identity", lambda: now)
    assert client.post("/api/benchmarks/llama-bench/run", json = {}).status_code == 200
    job = _wait(client)
    assert job["status"] == "done"
    assert ("out of memory" in job["notice"]) if notice else job["notice"] is None


def test_a_pick_runs_from_disk_without_loading_into_chat(bench, monkeypatch, tmp_path):
    client, _, unloads = bench
    (tmp_path / "Llama-Q8_0.gguf").write_bytes(b"GGUF")
    asked = []

    def resolve(name):
        asked.append(name)
        return (str(tmp_path), "Q8_0", "org/Llama-GGUF") if name == "org/Llama-GGUF:Q8_0" else None

    monkeypatch.setattr(
        "core.inference.local_model_resolver.resolve_local_gguf_for_switch", resolve
    )
    used = []
    command = llama_bench._command
    monkeypatch.setattr(
        llama_bench,
        "_command",
        lambda binary, gguf, request: used.append(gguf) or command(binary, gguf, request),
    )
    pick = {"model": "org/Llama-GGUF", "variant": "Q8_0"}
    res = client.post("/api/benchmarks/llama-bench/run", json = pick)
    assert res.status_code == 200, res.text
    job = _wait(client)
    assert used == [str(tmp_path / "Llama-Q8_0.gguf")]
    assert (job["model"], job["ggufVariant"]) == ("org/Llama-GGUF", "Q8_0")
    assert "model" not in job["config"]
    # Chat's own model made room and came back.
    assert unloads == ["unsloth/Qwen3-4B-GGUF"] and len(client.reloads) == 1

    unloads.clear()
    missing = client.post("/api/benchmarks/llama-bench/run", json = {"model": "/etc/passwd"})
    assert missing.status_code == 409 and "downloaded" in missing.json()["detail"]
    assert unloads == [] and benchmarks_routes._lease is None


def test_an_ollama_pick_runs_its_blob_under_the_tag_name(monkeypatch, tmp_path):
    from fastapi import HTTPException

    from hub.services.models import ollama

    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    from test_ollama_manifest_load_resolution import _write_ollama_store

    root = tmp_path / "ollama"
    tag = _write_ollama_store(root)
    monkeypatch.setattr(ollama, "ollama_model_dirs", lambda: [root])
    row = ollama.scan_ollama_dir(root)[0]
    monkeypatch.setattr(
        "core.inference.local_model_resolver.resolve_local_gguf_for_switch",
        lambda name: (row.load_id, None, row.model_id) if name == row.load_id else None,
    )
    chat = SimpleNamespace(is_loaded = False, gguf_path = None, model_identifier = None, hf_variant = None)
    pick = llama_bench.LlamaBenchRequest(model = row.load_id)
    path, model, variant = llama_bench._target(chat, pick)
    assert Path(path).read_bytes() == b"GGUF-not-really"
    assert (model, variant) == ("ollama/llama3:latest", None)

    tag.unlink()
    with pytest.raises(HTTPException) as refused:
        llama_bench._target(chat, pick)
    assert refused.value.status_code == 409


def test_a_run_whose_thread_cannot_start_unloads_and_holds_nothing(bench, monkeypatch):
    client, _, unloads = bench

    class NoThread:
        def __init__(self, **_):
            pass

        def start(self):
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(llama_bench, "threading", SimpleNamespace(Thread = NoThread))
    with pytest.raises(RuntimeError, match = "can't start new thread"):
        client.post("/api/benchmarks/llama-bench/run", json = {})
    assert unloads == [] and benchmarks_routes._lease is None
    assert not gpu_arbiter._benchmark_running and llama_bench._job is None


def test_a_run_waits_out_a_load_that_passed_the_fence_first(bench, monkeypatch):
    client, _, unloads = bench
    monkeypatch.setattr(benchmarks_routes, "_loads_in_flight", {None: 1})
    res = client.post("/api/benchmarks/llama-bench/run", json = {})
    assert res.status_code == 409 and res.json()["detail"]["error"] == "model_loading"
    assert unloads == [] and benchmarks_routes._lease is None
    monkeypatch.setattr(benchmarks_routes, "_loads_in_flight", {})
    assert client.post("/api/benchmarks/llama-bench/run", json = {}).status_code == 200
    _wait(client)


def test_llama_bench_starts_once_the_memory_of_chats_model_is_free(bench, monkeypatch):
    client, _, unloads = bench
    order = []
    spawn = llama_bench._spawn
    monkeypatch.setattr(llama_bench, "_spawn", lambda *a: order.append("spawn") or spawn(*a))
    monkeypatch.setattr(_Backend, "_last_kill_monotonic", 12.5)
    monkeypatch.setattr(_Backend, "_last_kill_vram_baseline", {0: (100, 900.0)})
    monkeypatch.setattr(
        _Backend,
        "_wait_for_vram_settle",
        lambda self, **k: order.append((len(unloads), k["since_kill"], k["baseline"])),
    )
    assert client.post("/api/benchmarks/llama-bench/run", json = {}).status_code == 200
    _wait(client)
    assert order == [(1, 12.5, {0: (100, 900.0)}), "spawn"]


def test_the_run_is_saved_with_its_status_before_the_job_reads_terminal(bench, monkeypatch):
    client, _, _ = bench
    seen = []
    save = llama_bench._save

    def record(job, status):
        seen.append(job.status)
        save(job, status)

    monkeypatch.setattr(llama_bench, "_save", record)
    assert client.post("/api/benchmarks/llama-bench/run", json = {}).status_code == 200
    job = _wait(client)
    assert job["status"] == "done" and seen == ["running"]
    runs = client.get("/api/benchmarks/runs", params = {"kind": "llama-bench"}).json()["runs"]
    assert runs[0]["meta"]["status"] == "done" and runs[0]["meta"]["total"] == 2


def test_a_stopped_run_keeps_its_rows_and_says_it_stopped(bench):
    client, slow, _ = bench
    slow["on"] = "--stall"
    assert client.post("/api/benchmarks/llama-bench/run", json = {}).status_code == 200
    for _ in range(200):
        if client.get("/api/benchmarks/llama-bench/run").json()["job"]["rows"]:
            break
        time.sleep(0.05)
    client.delete("/api/benchmarks/llama-bench/run")
    assert _wait(client)["status"] == "cancelled"
    run = client.get("/api/benchmarks/runs", params = {"kind": "llama-bench"}).json()["runs"][0]
    assert run["meta"]["status"] == "cancelled" and len(run["outcomes"]) == 1


def test_llama_bench_is_tracked_as_a_child_until_it_exits(bench):
    client, _, _ = bench
    assert client.post("/api/benchmarks/llama-bench/run", json = {}).status_code == 200
    _wait(client)
    assert [kind for kind, _ in client.tracked] == ["adopt", "forget"]
    assert client.tracked[0][1] == client.tracked[1][1]


@pytest.mark.skipif(sys.platform == "win32", reason = "SIGTERM can't be ignored there")
@pytest.mark.parametrize("during_spawn", [False, True])
def test_a_stop_that_terminate_does_not_end_is_killed(bench, tmp_path, monkeypatch, during_spawn):
    client, _, _ = bench
    stubborn = tmp_path / "stubborn.py"
    stubborn.write_text(
        "import signal, sys, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "print('llama-bench: benchmark 1/1: starting', file=sys.stderr, flush=True)\n"
        "time.sleep(60)\n",
        encoding = "utf-8",
    )
    monkeypatch.setattr(llama_bench, "_command", lambda *_: [sys.executable, str(stubborn)])
    monkeypatch.setattr(llama_bench, "KILL_AFTER_SECONDS", 0.5)
    if during_spawn:
        spawn = llama_bench._spawn

        def stopped_meanwhile(cmd, env):
            client.delete("/api/benchmarks/llama-bench/run")
            proc = spawn(cmd, env)
            time.sleep(0.5)  # until it ignores SIGTERM
            return proc

        monkeypatch.setattr(llama_bench, "_spawn", stopped_meanwhile)
    assert client.post("/api/benchmarks/llama-bench/run", json = {}).status_code == 200
    for _ in range(200):
        if client.get("/api/benchmarks/llama-bench/run").json()["job"]["log"]:
            break
        time.sleep(0.05)
    if not during_spawn:
        client.delete("/api/benchmarks/llama-bench/run")
    assert _wait(client)["status"] == "cancelled"


def _server(*flags, **env):
    class Loaded(_Backend):
        _launched_argv = ["llama-server", "-m", "m.gguf", *flags]
        _process_env = (object(), env)

    return Loaded()


def test_the_run_uses_chats_gpus():
    env, flags = llama_bench._placement(_server("--fit", "on", CUDA_VISIBLE_DEVICES = "1"))
    assert env["CUDA_VISIBLE_DEVICES"] == "1" and env["HIP_VISIBLE_DEVICES"] is None
    assert flags == []
    # llama-bench runs a comma list as one test per value.
    _, flags = llama_bench._placement(_server("--device", "Vulkan0,Vulkan1"))
    assert flags == ["-dev", "Vulkan0/Vulkan1"]
    # Pinned to one GPU, or split by hand, in chat's own flags or its environment.
    _, flags = llama_bench._placement(_server("--split-mode", "none", "--main-gpu=1"))
    assert flags == ["-sm", "none", "-mg", "1"]
    _, flags = llama_bench._placement(_server("-ts", "3,1", LLAMA_ARG_MAIN_GPU = "1"))
    assert flags == ["-mg", "1", "-ts", "3/1"]
    unloaded = _server("--device", "Vulkan0")
    unloaded.is_loaded = False
    assert llama_bench._placement(unloaded) == ({}, [])


def test_the_child_gets_chats_gpu_mask(bench, monkeypatch):
    client, _, _ = bench
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(
        inference_routes, "get_llama_cpp_backend", lambda: _server(CUDA_VISIBLE_DEVICES = "1")
    )
    spawned = []
    spawn = llama_bench._spawn
    monkeypatch.setattr(
        llama_bench, "_spawn", lambda cmd, env: spawned.append(env) or spawn(cmd, env)
    )
    assert client.post("/api/benchmarks/llama-bench/run", json = {}).status_code == 200
    _wait(client)
    assert spawned[0]["CUDA_VISIBLE_DEVICES"] == "1" and "HIP_VISIBLE_DEVICES" not in spawned[0]


@pytest.mark.parametrize(
    "busy", ["kept", "image", "decisions", "training", "export", "transformers"]
)
def test_a_run_is_refused_while_something_else_holds_the_gpu(bench, monkeypatch, busy):
    from core.inference import model_slots

    client, _, unloads = bench
    if busy == "kept":
        monkeypatch.setattr(model_slots, "slots", [object()])
    elif busy in ("image", "decisions"):
        owner = gpu_arbiter.DIFFUSION if busy == "image" else gpu_arbiter.DECISIONS
        monkeypatch.setattr(gpu_arbiter, "_owner", owner)
        monkeypatch.setattr(gpu_arbiter, "_residents", {owner: None})
    elif busy == "export":
        from core.export import get_export_backend
        monkeypatch.setattr(get_export_backend(), "current_checkpoint", "/runs/checkpoint")
        monkeypatch.setattr(get_export_backend(), "is_worker_alive", lambda: True)
    elif busy == "training":
        monkeypatch.setattr(inference_routes, "_training_is_active", lambda: True)
    else:
        other = SimpleNamespace(active_model_name = "org/checkpoint")
        monkeypatch.setattr(inference_routes, "_peek_inference_backend", lambda: other)
    assert client.post("/api/benchmarks/llama-bench/run", json = {}).status_code == 409
    assert unloads == [] and benchmarks_routes._lease is None
    assert not gpu_arbiter._benchmark_running
    assert client.get("/api/benchmarks/llama-bench/run").json()["job"] is None


@pytest.mark.parametrize("flag", ["--lora", "--ple"])
def test_weights_beside_the_gguf_are_refused_before_the_unload(bench, monkeypatch, flag):
    client, _, unloads = bench
    argv = ["llama-server", "-m", "base.gguf", flag, "other.gguf"]
    monkeypatch.setattr(_Backend, "_launched_argv", argv, raising = False)
    res = client.post("/api/benchmarks/llama-bench/run", json = {})
    assert res.status_code == 409 and "single GGUF" in res.json()["detail"]
    assert unloads == [] and benchmarks_routes._lease is None


def test_a_run_that_could_not_be_saved_ends_in_an_error_and_keeps_its_rows(bench, monkeypatch):
    client, _, _ = bench

    def full(_run):
        raise OSError("database or disk is full")

    monkeypatch.setattr(llama_bench, "upsert_run", full)
    assert client.post("/api/benchmarks/llama-bench/run", json = {}).status_code == 200
    job = _wait(client)
    assert job["status"] == "error" and job["unsaved"] is True
    assert "disk is full" in job["error"] and len(job["rows"]) == 2


def test_other_gpu_work_is_refused_during_a_run(bench, monkeypatch):
    from fastapi import HTTPException

    from core.export.orchestrator import ExportOrchestrator
    from core.inference import diffusion_segment
    from core.systemone import laya_runtime
    from routes import openai_fine_tuning

    client, slow, _ = bench
    app = client.app
    app.add_api_route("/api/inference/load", lambda: {}, methods = ["POST"])
    app.add_middleware(benchmarks_routes.BenchmarkTrafficMiddleware)
    auth = {"Authorization": "Bearer token"}
    assert client.post("/api/inference/load", headers = auth).status_code == 200
    slow["on"] = True
    assert client.post("/api/benchmarks/llama-bench/run", json = {}).status_code == 200

    assert client.post("/api/inference/load", headers = auth).status_code == 409
    for owner in (gpu_arbiter.CHAT, gpu_arbiter.DIFFUSION, gpu_arbiter.VIDEO):
        with pytest.raises(HTTPException) as refused:
            gpu_arbiter.acquire_for_request(owner, lambda: None)
        assert refused.value.status_code == 409
    with pytest.raises(gpu_arbiter.GpuOwnerBusyError):
        gpu_arbiter.acquire_for(gpu_arbiter.DECISIONS, allow_evict = False)
    # Decision models and image masks place themselves by what is resident.
    assert laya_runtime._gpu_taken()
    assert diffusion_segment._other_owner_on(0) == gpu_arbiter.LLAMA_BENCH

    export = ExportOrchestrator()
    spawned = []
    monkeypatch.setattr(export, "_spawn_subprocess", spawned.append)
    ok, message = export.load_checkpoint("org/checkpoint", load_in_4bit = False)
    assert not ok and message == gpu_arbiter.BenchmarkRunningError.MESSAGE
    assert spawned == [] and not export.is_export_active()

    # What training raises: a queued fine-tuning job waits instead of failing.
    with pytest.raises(gpu_arbiter.BenchmarkRunningError) as busy:
        gpu_arbiter.refuse_during_benchmark()
    assert openai_fine_tuning._transient(HTTPException(409, str(busy.value)))

    client.delete("/api/benchmarks/llama-bench/run")
    _wait(client)
    assert client.post("/api/inference/load", headers = auth).status_code == 200
    gpu_arbiter.refuse_during_benchmark()
