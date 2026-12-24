# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import authenticated_via_api_key, get_current_subject
from routes import benchmarks as benchmarks_routes
from routes import inference as inference_routes
from routes import llama_bench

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
    is_active = False  # read once the unload is done
    gguf_path = "/models/qwen.gguf"
    model_identifier = "unsloth/Qwen3-4B-GGUF"
    hf_variant = "Q4_K_M"


@pytest.fixture
def bench(tmp_path, monkeypatch):
    script = tmp_path / "fake_llama_bench.py"
    script.write_text(FAKE, encoding = "utf-8")
    slow = {"on": False}
    unloads = []
    tracked = []

    async def unload(request, subject):
        unloads.append(request.model_path)

    monkeypatch.setattr(llama_bench, "find_llama_bench", lambda: tmp_path / "llama-bench")
    monkeypatch.setattr(
        llama_bench,
        "_command",
        lambda binary, gguf, request, placement: [sys.executable, str(script)]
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

    app = FastAPI()
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    app.include_router(benchmarks_routes.router, prefix = "/api/benchmarks")
    client = TestClient(app)
    client.tracked = tracked
    return client, slow, unloads


def _wait(client, until = ("done", "error", "cancelled")):
    for _ in range(200):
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
    assert again.json()["detail"] == "A llama-bench run is already going"
    client.delete("/api/benchmarks/llama-bench/run")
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
    # Held until the tab has put chat's model back and lets go.
    assert client.post("/api/benchmarks/lease", json = sweep).status_code == 409
    client.delete("/api/benchmarks/lease", params = {"holder": job["id"]})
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


def test_the_command_leaves_newer_and_default_flags_off():
    request = llama_bench.LlamaBenchRequest(prompt_tokens = [512, 512, 128], gen_tokens = [128])
    cmd = llama_bench._command(Path("llama-bench"), "m.gguf", request)
    assert cmd[cmd.index("-p") + 1] == "128,512"
    assert "-d" not in cmd and "-fa" not in cmd and "-ngl" not in cmd

    request = llama_bench.LlamaBenchRequest(depths = [0, 4096], flash_attn = "on", n_gpu_layers = 20)
    cmd = llama_bench._command(Path("llama-bench"), "m.gguf", request)
    assert cmd[cmd.index("-d") + 1] == "0,4096"
    assert cmd[cmd.index("-fa") + 1] == "1"
    assert cmd[cmd.index("-ngl") + 1] == "20"


def test_managed_accounts_do_not_see_the_owners_model_or_run(bench):
    from utils.account_context import AccountContext, bind_account

    client, _slow, _unloads = bench
    assert client.post("/api/benchmarks/llama-bench/run", json = {}).status_code == 200
    _wait(client)

    async def managed():
        bind_account(AccountContext("acct-bob", "bob", "user"))
        return "bob"

    client.app.dependency_overrides[get_current_subject] = managed
    status = client.get("/api/benchmarks/llama-bench/status").json()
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


def test_the_tab_restores_chat_under_the_runs_lease_then_frees_it(bench, monkeypatch):
    # Loads are refused under a llama-bench lease, and between the run ending and the tab's
    # restore another tab could take a fresh lease: the run's lease outlives it until then.
    client, _, _ = bench
    seen = []
    hand_off = llama_bench._lease_until_restored

    def record(holder):
        seen.append(llama_bench._job.status)
        hand_off(holder)

    monkeypatch.setattr(llama_bench, "_lease_until_restored", record)
    assert client.post("/api/benchmarks/llama-bench/run", json = {}).status_code == 200
    job = _wait(client)
    assert job["status"] == "done" and seen[0] == "running"
    lease = benchmarks_routes._lease
    assert lease["holder"] == job["id"] and lease["expires"] < float("inf")
    sweep = {"holder": "sweep-test-1234", "kind": "sweep"}
    assert client.post("/api/benchmarks/lease", json = sweep).status_code == 409
    assert benchmarks_routes._admit_load(job["id"])  # the restore, with the run's header
    benchmarks_routes._load_done(job["id"])
    assert not benchmarks_routes._admit_load(None)
    client.delete("/api/benchmarks/lease", params = {"holder": job["id"]})
    assert client.post("/api/benchmarks/lease", json = sweep).status_code == 200


def test_a_run_waits_out_a_load_that_passed_the_fence_first(bench, monkeypatch):
    client, _, unloads = bench
    monkeypatch.setattr(benchmarks_routes, "_loads_in_flight", {None: 1})
    res = client.post("/api/benchmarks/llama-bench/run", json = {})
    assert res.status_code == 409 and res.json()["detail"]["error"] == "model_loading"
    assert unloads == [] and benchmarks_routes._lease is None
    monkeypatch.setattr(benchmarks_routes, "_loads_in_flight", {})
    assert client.post("/api/benchmarks/llama-bench/run", json = {}).status_code == 200
    _wait(client)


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
def test_a_stop_that_terminate_does_not_end_is_killed(bench, tmp_path, monkeypatch):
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
    assert client.post("/api/benchmarks/llama-bench/run", json = {}).status_code == 200
    for _ in range(200):
        if client.get("/api/benchmarks/llama-bench/run").json()["job"]["log"]:
            break
        time.sleep(0.05)
    client.delete("/api/benchmarks/llama-bench/run")
    assert _wait(client)["status"] == "cancelled"


def _server(*flags, **env):
    class Loaded(_Backend):
        _launched_argv = ["llama-server", "-m", "m.gguf", *flags]
        _process_env = (object(), env)

    return Loaded()


def test_the_run_uses_the_gpus_and_offload_chats_server_has():
    request = llama_bench.LlamaBenchRequest()
    env, flags = llama_bench._placement(
        _server("-ngl", "-1", "--fit", "off", CUDA_VISIBLE_DEVICES = "1"), request
    )
    assert env["CUDA_VISIBLE_DEVICES"] == "1" and env["HIP_VISIBLE_DEVICES"] is None
    assert flags == []

    # llama-bench runs a comma list as one test per value.
    flags = llama_bench._placement(
        _server("--device", "Vulkan0,Vulkan1", "--tensor-split", "3,1", "--split-mode", "row"),
        request,
    ).flags
    assert flags == ["-dev", "Vulkan0/Vulkan1", "-ts", "3/1", "-sm", "row"]

    # A model that does not fit: chat spills, so the run has to as well.
    assert llama_bench._placement(_server("--fit", "on"), request).flags == ["-fitt", "1024"]
    fitted = _server("--fit", "on", "--fit-target", "512,2048")
    assert llama_bench._placement(fitted, request).flags == ["-fitt", "2048"]
    spilled = _server("-ngl", "-1", "--fit", "off", "-ot", "blk.1.ffn=CPU")
    assert llama_bench._placement(spilled, request).flags == ["-fitt", "1024"]
    manual = _server("--gpu-layers", "20", "--fit", "off", "--n-cpu-moe", "4")
    assert llama_bench._placement(manual, request).flags == ["-ngl", "20", "-ncmoe", "4"]
    experts = _server("--gpu-layers", "20", "--fit", "off", "--cpu-moe", "-nkvo")
    assert llama_bench._placement(experts, request).flags == (
        ["-nkvo", "1", "-ngl", "20", "-ncmoe", "999"]
    )
    dense = _server("--gpu-layers", "20", "--fit", "off", "--n-cpu-ffn", "4")
    assert llama_bench._placement(dense, request).flags == ["-fitt", "1024"]

    # A layer count sent with the run wins.
    asked = llama_bench.LlamaBenchRequest(n_gpu_layers = 5)
    assert llama_bench._placement(manual, asked).flags == []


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


@pytest.mark.parametrize("busy", ["kept", "image", "decisions", "clef", "training", "export"])
def test_a_run_is_refused_while_something_else_holds_the_gpu(bench, monkeypatch, busy):
    from core.inference import gpu_arbiter, model_slots

    client, _, unloads = bench
    if busy == "kept":
        # With one kept, a pick of the kept model would have benchmarked chat's instead.
        monkeypatch.setattr(model_slots, "slots", [object()])
    elif busy == "image":
        monkeypatch.setattr(gpu_arbiter, "holds", lambda kind: kind == gpu_arbiter.DIFFUSION)
    elif busy == "clef":
        # A PyTorch decision model runs in its own worker, outside the arbiter.
        from core.systemone import laya_runtime
        monkeypatch.setattr(laya_runtime, "_device_name", "cuda")
    elif busy == "decisions":
        monkeypatch.setattr(gpu_arbiter, "holds", lambda kind: kind == gpu_arbiter.DECISIONS)
    elif busy == "export":
        from core.export import get_export_backend
        monkeypatch.setattr(get_export_backend(), "current_checkpoint", "/runs/checkpoint")
        monkeypatch.setattr(get_export_backend(), "is_worker_alive", lambda: True)
    else:
        monkeypatch.setattr(inference_routes, "_training_is_active", lambda: True)
    res = client.post("/api/benchmarks/llama-bench/run", json = {})
    assert res.status_code == 409
    says = {"training": "Training", "export": "An export"}.get(busy, "Other models")
    assert says in res.json()["detail"]
    assert unloads == [] and benchmarks_routes._lease is None


@pytest.mark.parametrize("flag, says", [("--lora", "LoRA"), ("--ple", "Engram")])
def test_weights_beside_the_gguf_are_refused_before_the_unload(bench, monkeypatch, flag, says):
    client, _, unloads = bench
    argv = ["llama-server", "-m", "base.gguf", flag, "other.gguf"]
    monkeypatch.setattr(_Backend, "_launched_argv", argv, raising = False)
    res = client.post("/api/benchmarks/llama-bench/run", json = {})
    assert res.status_code == 409 and says in res.json()["detail"]
    assert unloads == [] and benchmarks_routes._lease is None


@pytest.mark.parametrize("backend", ["llama.cpp", "transformers"])
def test_a_model_that_replaced_chats_during_the_unload_stops_the_run(bench, monkeypatch, backend):
    client, _, _ = bench
    if backend == "llama.cpp":
        monkeypatch.setattr(_Backend, "is_active", True)
    else:
        other = SimpleNamespace(active_model_name = "org/checkpoint")
        monkeypatch.setattr(inference_routes, "_peek_inference_backend", lambda: other)
    assert client.post("/api/benchmarks/llama-bench/run", json = {}).status_code == 409
    assert benchmarks_routes._lease is None
    assert client.get("/api/benchmarks/llama-bench/run").json()["job"] is None


def test_a_run_that_could_not_be_saved_ends_in_an_error_and_keeps_its_rows(bench, monkeypatch):
    client, _, _ = bench

    def full(_run):
        raise OSError("database or disk is full")

    monkeypatch.setattr(llama_bench, "upsert_run", full)
    assert client.post("/api/benchmarks/llama-bench/run", json = {}).status_code == 200
    job = _wait(client)
    assert job["status"] == "error" and job["unsaved"] is True
    assert "disk is full" in job["error"] and len(job["rows"]) == 2


def test_the_tab_names_its_run(bench):
    client, _, _ = bench
    run_id = "llama-bench-0123456789ab"
    res = client.post("/api/benchmarks/llama-bench/run", json = {"run_id": run_id})
    assert res.json()["id"] == run_id
    job = _wait(client)
    assert job["id"] == run_id and "run_id" not in job["config"]
    bad = client.post("/api/benchmarks/llama-bench/run", json = {"run_id": "../x"})
    assert bad.status_code == 422


def test_an_export_sees_a_run_that_started_while_it_was_being_checked(monkeypatch):
    from fastapi import HTTPException

    import utils.hardware
    from routes import export

    monkeypatch.setattr(benchmarks_routes, "_lease", None)

    def run_starts_meanwhile():
        benchmarks_routes.claim_lease("llama-bench-0123456789ab", "llama-bench")
        return {"export_supported": True}

    monkeypatch.setattr(utils.hardware, "export_capability", run_starts_meanwhile)
    with pytest.raises(HTTPException) as refused:
        asyncio.run(export._ensure_export_supported())
    assert refused.value.detail == benchmarks_routes.GPU_BUSY_DETAIL


def test_an_export_that_was_reading_metadata_does_not_spawn_beside_a_run(monkeypatch, tmp_path):
    from fastapi import HTTPException

    from core.export.orchestrator import ExportOrchestrator

    monkeypatch.setattr(benchmarks_routes, "_lease", None)

    def run_starts_meanwhile(*_args):
        benchmarks_routes.claim_lease("llama-bench-0123456789ab", "llama-bench")
        return False

    monkeypatch.setattr(
        "utils.models.checkpoints.is_unquantized_full_finetune", run_starts_meanwhile
    )
    export = ExportOrchestrator()
    spawned = []
    monkeypatch.setattr(export, "_spawn_subprocess", spawned.append)
    with pytest.raises(HTTPException) as refused:
        export.load_checkpoint("org/checkpoint", load_in_4bit = None)
    assert refused.value.status_code == 409
    assert spawned == [] and not export.is_export_active()


def test_other_gpu_work_is_refused_during_a_run(bench):
    from fastapi import HTTPException

    from core.inference import stt_sidecar
    from core.rag import conversation_archive
    from routes import export, openai_fine_tuning, video

    client, slow, _ = bench
    # Shared by the load routes, media auto-switch and video restyle.
    guards = (
        inference_routes._guard_diffusion_load_against_training,
        video._guard_video_load_against_training,
    )
    app = client.app
    app.add_api_route("/api/inference/load", lambda: {}, methods = ["POST"])
    app.add_middleware(benchmarks_routes.BenchmarkTrafficMiddleware)
    auth = {"Authorization": "Bearer token"}
    for guard in guards:
        guard()
    assert not openai_fine_tuning._training_busy() and not stt_sidecar._training_active()
    assert not conversation_archive._other_work_busy()
    slow["on"] = True
    assert client.post("/api/benchmarks/llama-bench/run", json = {}).status_code == 200
    mounted = TestClient(app, root_path = "/studio")
    for res in (
        client.post("/api/inference/load", headers = auth),
        mounted.post("/studio/api/inference/load", headers = auth),
    ):
        assert res.status_code == 409
        assert res.json()["detail"] == benchmarks_routes.GPU_BUSY_DETAIL
    for refuse in (*guards, lambda: asyncio.run(export._ensure_export_supported())):
        with pytest.raises(HTTPException) as refused:
            refuse()
        assert refused.value.detail == benchmarks_routes.GPU_BUSY_DETAIL
    # A fine-tuning job sent to the API waits in its queue.
    assert openai_fine_tuning._training_busy()
    # Dictation loads on the CPU, and chats are not indexed in the background.
    assert stt_sidecar._training_active() and conversation_archive._other_work_busy()
    client.delete("/api/benchmarks/llama-bench/run")
    _wait(client)


def test_training_starts_check_the_lease(bench, monkeypatch):
    from fastapi import HTTPException

    from models import TrainingStartRequest
    from routes import training

    monkeypatch.setattr(
        benchmarks_routes,
        "_lease",
        {"holder": "h", "kind": "llama-bench", "expires": float("inf"), "outside": 0},
    )
    request = TrainingStartRequest(
        model_name = "unsloth/Qwen3-0.6B",
        hf_dataset = "org/data",
        training_type = "LoRA/QLoRA",
        format_type = "auto",
    )
    for start in (
        lambda: training.start_training(request, current_subject = "unsloth", via_api_key = False),
        lambda: training.start_diffusion_training(None, current_subject = "u", via_api_key = False),
    ):
        with pytest.raises(HTTPException) as refused:
            asyncio.run(start())
        assert refused.value.status_code == 409
        assert refused.value.detail == benchmarks_routes.GPU_BUSY_DETAIL


def test_an_image_load_that_got_in_first_stops_the_run(bench, monkeypatch):
    from core.inference import gpu_arbiter

    client, _, unloads = bench
    monkeypatch.setattr(gpu_arbiter, "holds", lambda _kind: bool(unloads))
    assert client.post("/api/benchmarks/llama-bench/run", json = {}).status_code == 409
    assert unloads and benchmarks_routes._lease is None
