# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import sqlite3
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from core.benchmark import orchestrator as orch
from core.benchmark.parse import extract_samples, parse_run_summary, pick_default_metric
from core.benchmark.resolve import resolve_model_details
from routes import benchmark as benchmark_routes
from utils.account_context import AccountContext, run_as


@pytest.fixture(autouse = True)
def _known_tasks(monkeypatch):
    # The real index needs lm_eval installed.
    tasks = [benchmark_routes.BenchmarkTaskInfo(id = t, name = t) for t in ("arc_easy", "gsm8k")]
    monkeypatch.setattr(benchmark_routes, "_task_cache", tasks)


# Shapes as lm_eval 0.4.x writes them: "<metric>,<filter>" plus "<metric>_stderr,<filter>".
ARC_RESULTS = {
    "results": {
        "arc_easy": {
            "alias": "arc_easy",
            "acc,none": 0.62,
            "acc_stderr,none": 0.0099,
            "acc_norm,none": 0.58,
            "acc_norm_stderr,none": 0.0101,
        }
    },
    "n-shot": {"arc_easy": 0},
    "n-samples": {"arc_easy": {"original": 2376, "effective": 2}},
    "samples": {
        "arc_easy": [
            {
                "doc_id": 0,
                "doc": {"question": "Which is a liquid?", "choices": {"text": ["ice", "water"]}},
                "target": 1,
                "resps": [[[-2.5, False]], [[-0.3, True]]],
                "filtered_resps": [[-2.5, False], [-0.3, True]],
                "acc": 1.0,
                "acc_norm": 1.0,
            }
        ]
    },
}

GSM8K_RESULTS = {
    "results": {
        "gsm8k": {
            "alias": "gsm8k",
            "exact_match,strict-match": 0.25,
            "exact_match_stderr,strict-match": 0.04,
            "exact_match,flexible-extract": 0.3,
            "exact_match_stderr,flexible-extract": 0.05,
        }
    },
    "samples": {
        "gsm8k": [
            {
                "doc_id": 3,
                "doc": {"question": "2+2?"},
                "target": "#### 4",
                "resps": [["The answer is 4"]],
                "filtered_resps": ["4"],
                "exact_match,strict-match": 1.0,
            }
        ]
    },
}


def test_loglikelihood_metrics_keep_filter_suffix_and_stderr():
    summary = parse_run_summary("benchmark_arc_easy_20261002_120000", ARC_RESULTS)
    by_name = {m["name"]: m for m in summary["metrics"]}
    assert set(by_name) == {"acc,none", "acc_norm,none"}
    assert by_name["acc,none"]["stderr"] == "0.0099"
    assert pick_default_metric(summary["metrics"]) == "acc_norm,none"


def test_generation_stderr_rows_are_not_metrics():
    summary = parse_run_summary("benchmark_gsm8k_20261002_120000", GSM8K_RESULTS)
    names = [m["name"] for m in summary["metrics"]]
    assert names == ["exact_match,strict-match", "exact_match,flexible-extract"]
    assert summary["metrics"][0]["stderr"] == "0.04"
    assert pick_default_metric(summary["metrics"]) == "exact_match,strict-match"


@pytest.mark.parametrize("results,task", [(ARC_RESULTS, "arc_easy"), (GSM8K_RESULTS, "gsm8k")])
def test_samples_fit_the_text_columns(results, task):
    samples = extract_samples(results, task)
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE eval_samples (run_id TEXT, doc_id INTEGER, question TEXT, target TEXT,"
        " response TEXT, raw_response TEXT, correct INTEGER)"
    )
    conn.executemany(
        "INSERT INTO eval_samples VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            (
                "r",
                s["doc_id"],
                s["question"],
                s["target"],
                s["response"],
                s["raw_response"],
                int(s["correct"]),
            )
            for s in samples
        ],
    )
    assert conn.execute("SELECT COUNT(*) FROM eval_samples").fetchone()[0] == 1
    if task == "arc_easy":
        assert json.loads(samples[0]["response"]) == [[-2.5, False], [-0.3, True]]
    else:
        assert samples[0]["response"] == "4"


def test_run_targets_the_bound_studio_address():
    kwargs = resolve_model_details(
        "model.gguf", task = "arc_easy", server_url = "http://127.0.0.1:18921"
    )
    assert kwargs["model"] == "unsloth-studio-gguf"
    assert kwargs["model_args"]["base_url"] == "http://127.0.0.1:18921"

    req = SimpleNamespace(app = SimpleNamespace(state = SimpleNamespace(server_port = 18921)))
    assert benchmark_routes._studio_base_url(req) == "http://127.0.0.1:18921"
    req.app.state.server_request_host = "::1"
    assert benchmark_routes._studio_base_url(req) == "http://[::1]:18921"
    req.app.state.loopback_http_port = 18922  # a TLS launch's plain-HTTP port
    assert benchmark_routes._studio_base_url(req) == "http://127.0.0.1:18922"
    req.app.state.loopback_http_port = None
    req.app.state.server_port = None
    assert benchmark_routes._studio_base_url(req) is None


def _orchestrator(monkeypatch, task):
    monkeypatch.setattr(orch, "_run_benchmark_task", task)
    return orch.BenchmarkOrchestrator()


def test_successful_run_stays_active_until_finished(monkeypatch):
    backend = _orchestrator(monkeypatch, lambda params: {"results": {"t": {}}})
    seq = backend.get_op_seq() + 1
    assert backend.run({}) == {"results": {"t": {}}}
    assert backend.is_active() and backend.get_last_op_status() is None
    backend.finish(op_seq = seq + 1)  # stale: another run's sequence
    assert backend.is_active()
    backend.finish(op_seq = seq)
    assert not backend.is_active()
    assert (backend.get_last_op_status(), backend.get_op_seq()) == ("success", seq)


def test_failed_and_cancelled_runs_report_their_outcome(monkeypatch):
    def boom(params):
        raise ValueError("server said 401")

    backend = _orchestrator(monkeypatch, boom)
    with pytest.raises(RuntimeError, match = "401"):
        backend.run({})
    assert not backend.is_active()
    assert backend.get_last_op_status() == "error"

    release = threading.Event()
    backend = _orchestrator(monkeypatch, lambda params: release.wait(5) or {"results": {}})
    result = {}
    worker = threading.Thread(target = lambda: result.setdefault("r", backend.run({})))
    worker.start()
    while not backend.is_active():
        pass
    assert backend.cancel()
    worker.join(5)
    release.set()
    assert result["r"] == {}
    assert backend.was_cancelled() and backend.get_last_op_status() == "cancelled"
    backend.finish()
    assert backend.get_last_op_status() == "cancelled"


def test_another_accounts_run_is_hidden_even_after_the_last_managed_account_is_deleted(monkeypatch):
    from auth import policy
    from utils.account_context import OWNER

    backend = SimpleNamespace(_result_account = AccountContext("alice-id", "alice"))
    monkeypatch.setattr(policy, "installation_has_managed_accounts", lambda: False)
    assert benchmark_routes._run_hidden_from(backend, OWNER)
    assert benchmark_routes._run_hidden_from(backend, AccountContext("replacement-id", "alice"))
    assert not benchmark_routes._run_hidden_from(backend, backend._result_account)


def test_status_names_the_run_it_is_about_but_not_to_another_account(monkeypatch):
    import asyncio

    backend = _orchestrator(monkeypatch, lambda params: {"results": {}})
    monkeypatch.setattr(benchmark_routes, "get_benchmark_backend", lambda: backend)
    hidden = False
    monkeypatch.setattr(benchmark_routes, "_run_hidden_from", lambda *_: hidden)

    def status():
        seen = asyncio.run(benchmark_routes.get_benchmark_status(via_api_key = False))
        return seen.model_dump(exclude_none = True)

    seq = backend.try_begin(run_token = "tab-1")
    assert status() == {"is_benchmark_active": True, "run_token": "tab-1", "can_cancel": True}
    backend.run({}, op_seq = seq)
    backend.finish(op_seq = seq)
    # Refused after claiming the slot: the last run keeps its name along with its outcome.
    backend.release(backend.try_begin(run_token = "tab-2"))
    seen = status()
    assert (seen["last_op_status"], seen["run_token"]) == ("success", "tab-1")
    hidden = True
    assert status() == {"is_benchmark_active": False, "can_cancel": False}


def test_each_account_keeps_its_own_eval_history(monkeypatch, tmp_path):
    from storage import studio_db

    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    alice = AccountContext("a" * 32, "alice")
    bob = AccountContext("b" * 32, "bob")
    metric = [{"name": "acc,none", "score": 0.5}]
    run_as(alice, studio_db.insert_benchmark_run, "r", "copa", "m.gguf", metric, 1, "")
    assert [r["id"] for r in run_as(alice, studio_db.list_benchmark_runs)] == ["r"]
    assert run_as(bob, studio_db.list_benchmark_runs) == []
    assert run_as(bob, studio_db.get_benchmark_run_detail, "r") is None
    run_as(bob, studio_db.delete_benchmark_run, "r")
    assert run_as(alice, studio_db.get_benchmark_run, "r") is not None


def test_a_managed_account_cannot_eval_a_model_it_cannot_see(monkeypatch):
    started = []
    backend, call = _runnable(monkeypatch, lambda params: started.append(params) or {"results": {}})
    alice = AccountContext("a" * 32, "alice")
    with pytest.raises(benchmark_routes.HTTPException) as refused:
        run_as(alice, call, "arc_easy", "/private/owner/secret.gguf")
    assert refused.value.status_code == 404
    assert started == [] and not backend.is_active()


@pytest.mark.parametrize("after_wait", [False, True])
def test_allowed_eval_name_cannot_select_a_hidden_resident(monkeypatch, after_wait):
    from core.inference import model_slots
    from core.inference.llama_keepwarm import InferenceActivityReservation
    from hub.services.models import account_access
    from routes import benchmarks as leases
    import routes.inference as inference_routes

    backend, call = _runnable(monkeypatch, lambda params: pytest.fail("must not start"))
    hidden = not after_wait
    inspected = []

    async def allowed(name, request):
        assert name == "org/shared"

    async def start(activity):
        nonlocal hidden
        hidden = True

    monkeypatch.setattr(model_slots, "slots", [])
    monkeypatch.setattr(inference_routes, "_require_named_model_access", allowed)
    monkeypatch.setattr(inference_routes, "_loaded_slot_ident", lambda: "org/shared")
    monkeypatch.setattr(account_access, "resident_hidden", lambda *args: hidden)
    monkeypatch.setattr(InferenceActivityReservation, "start", start)
    monkeypatch.setattr(
        benchmark_routes, "_gguf_model_loaded", lambda: inspected.append(hidden) or True
    )
    with pytest.raises(benchmark_routes.HTTPException) as refused:
        run_as(AccountContext("a" * 32, "alice"), call, "arc_easy", "org/shared")
    assert refused.value.status_code == 404
    assert inspected == ([False] if after_wait else [])
    assert not backend.is_active() and leases._lease is None


def test_run_records_the_starting_account(monkeypatch):
    backend = _orchestrator(monkeypatch, lambda params: {"results": {}})
    alice = AccountContext("alice-id", "alice")
    run_as(alice, backend.run, {})
    assert backend._result_account == alice


def test_eval_key_stays_on_the_direct_studio_client(monkeypatch):
    pytest.importorskip("lm_eval.models.gguf")
    import lm_eval

    from core.benchmark.gguf_client import StudioGGUFLM

    def evaluate(model, model_args, **kwargs):
        assert isinstance(model, StudioGGUFLM)
        assert model._session.trust_env is False
        assert model._session.headers["Authorization"] == "Bearer test-only"
        assert model_args["model"] == "m.gguf"
        assert "test-only" not in repr((model_args, kwargs))
        return {"results": {}}

    monkeypatch.setattr(lm_eval, "simple_evaluate", evaluate)
    params = resolve_model_details("m.gguf", server_url = "http://127.0.0.1:8888")
    params["_api_key"] = "test-only"
    assert orch._run_benchmark_task(params) == {"results": {}}


def test_studio_gguf_backend_authenticates_and_uses_v1_tokenize():
    pytest.importorskip("lm_eval.models.gguf")
    from core.benchmark.gguf_client import StudioGGUFLM

    seen = []

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, body):
            seen.append((self.command, self.path.split("?")[0], self.headers.get("Authorization")))
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._reply({"total_slots": 4})

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self._reply({"tokens": [1, 2, 3]})

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target = server.serve_forever, daemon = True).start()
    try:
        lm = StudioGGUFLM(
            base_url = f"http://127.0.0.1:{server.server_port}", model = "m.gguf", api_key = "sk-test"
        )
        assert lm._tokenize("hello", False) == [1, 2, 3]
        assert lm._detect_total_slots() == 4
    finally:
        server.shutdown()
    assert ("POST", "/v1/tokenize", "Bearer sk-test") in seen
    assert ("GET", "/props", "Bearer sk-test") in seen


def test_studio_evals_do_not_inherit_chat_sampling(monkeypatch):
    pytest.importorskip("lm_eval.models.gguf")
    from core.benchmark.gguf_client import StudioGGUFLM

    lm = StudioGGUFLM(base_url = "http://localhost:8888", parallel = 1)
    seen = []

    def post(url, *, json, timeout):
        seen.append((url, json))
        return SimpleNamespace(
            raise_for_status = lambda: None,
            json = lambda: {"choices": [{"text": " answer\n\n"}]},
        )

    monkeypatch.setattr(lm._session, "post", post)
    # The pinned harness strips the reply; its whitespace handling is not what this test is about.
    assert lm._generate_one(("Question: 2+2?\nAnswer:", {})).strip() == "answer"
    body = seen[0][1]
    assert body["presence_penalty"] == 0.0
    assert body["frequency_penalty"] == 0.0
    assert body["repeat_penalty"] == 1.0
    assert (body["top_p"], body["top_k"], body["min_p"]) == (1.0, 0, 0.0)
    assert body["temperature"] == 0.0


def test_studio_scoring_requests_use_neutral_defaults_without_mutating_payload(monkeypatch):
    pytest.importorskip("lm_eval.models.gguf")
    from core.benchmark.gguf_client import StudioGGUFLM

    lm = StudioGGUFLM(base_url = "http://localhost:8888", parallel = 1)
    seen = []

    def post(url, *, json, timeout):
        seen.append(json)
        return SimpleNamespace(raise_for_status = lambda: None, json = lambda: {"tokens": [1]})

    monkeypatch.setattr(lm._session, "post", post)
    payload = {"prompt": [1, 2], "logit_bias": [[3, 100]], "max_tokens": 1}
    lm._post_with_retries(lm.completions_url, payload)
    assert seen[-1]["presence_penalty"] == 0.0
    assert seen[-1]["repeat_penalty"] == 1.0
    assert "presence_penalty" not in payload
    # A value the request sets wins over the neutral default.
    lm._post_with_retries(
        lm.completions_url, {"prompt": [1], "presence_penalty": 0.25, "repeat_penalty": 1.1}
    )
    assert (seen[-1]["presence_penalty"], seen[-1]["repeat_penalty"]) == (0.25, 1.1)
    lm._tokenize("hello", False)
    assert "presence_penalty" not in seen[-1]


def test_run_from_an_executor_records_the_requesting_account(monkeypatch):
    # The route runs backend.run in an executor thread, which does not inherit
    # the request's account context; it passes the account explicitly.
    import asyncio

    from utils.account_context import arun_as

    backend = _orchestrator(monkeypatch, lambda params: {"results": {}})
    alice = AccountContext("alice-id", "alice")

    async def route_like():
        from utils.account_context import current_account

        account = current_account()
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, lambda: backend.run({}, account))

    asyncio.run(arun_as(alice, route_like()))
    assert backend._result_account == alice


GROUP_RESULTS = {
    "results": {
        "mmlu_anatomy": {"alias": "anatomy", "acc,none": 0.0, "acc_stderr,none": "N/A"},
        "mmlu_astronomy": {"alias": "astronomy", "acc,none": 1.0, "acc_stderr,none": "N/A"},
    },
    "groups": {
        "mmlu": {
            "alias": "mmlu",
            "acc,none": 0.5,
            "acc_stderr,none": 0.1,
            "sample_count": {"acc,none": 2},
        }
    },
    "group_subtasks": {"mmlu": ["mmlu_stem"], "mmlu_stem": ["mmlu_anatomy", "mmlu_astronomy"]},
    "configs": {"mmlu_anatomy": {"metadata": {"model": "m.gguf"}}, "mmlu_astronomy": {}},
    "n-shot": {"mmlu_anatomy": 0, "mmlu_astronomy": 0},
    "n-samples": {
        "mmlu_anatomy": {"original": 135, "effective": 1},
        "mmlu_astronomy": {"original": 152, "effective": 1},
    },
    "samples": {
        "mmlu_anatomy": [
            {
                "doc_id": 0,
                "doc": {"question": "q1"},
                "target": 0,
                "filtered_resps": [[-1.0, False]],
                "acc": 0.0,
            }
        ],
        "mmlu_astronomy": [
            {
                "doc_id": 0,
                "doc": {"question": "q2"},
                "target": 1,
                "filtered_resps": [[-0.1, True]],
                "acc": 1.0,
            }
        ],
    },
}


def test_group_task_stores_the_group_score_and_every_subtask_sample():
    summary = parse_run_summary("benchmark_mmlu_20261002_120000", GROUP_RESULTS, task = "mmlu")
    assert (summary["task"], summary["model"], summary["n_samples"]) == ("mmlu", "m.gguf", 2)
    assert summary["metrics"] == [{"name": "acc,none", "score": 0.5, "stderr": "0.1"}]
    samples = extract_samples(GROUP_RESULTS, "mmlu")
    assert [s["question"] for s in samples] == ["q1", "q2"]
    assert len({s["doc_id"] for s in samples}) == 2


def test_samples_without_a_question_show_the_prompt():
    data = {
        "results": {"hellaswag": {"acc,none": 1.0}},
        "samples": {
            "hellaswag": [
                {
                    "doc_id": 0,
                    "doc": {"ctx": "A man is on a roof. He"},
                    "target": 3,
                    "arguments": [
                        ["A man is on a roof. He", " jumps."],
                        ["A man is on a roof. He", " sits."],
                    ],
                    "filtered_resps": [[-2.0, False], [-1.0, True]],
                    "acc": 1.0,
                }
            ]
        },
    }
    assert extract_samples(data, "hellaswag")[0]["question"] == "A man is on a roof. He"


def test_a_stopped_run_holds_the_slot_until_its_worker_exits(monkeypatch):
    release = threading.Event()
    backend = _orchestrator(monkeypatch, lambda params: (release.wait(5), {"results": {}})[1])
    worker = threading.Thread(target = lambda: backend.run({}))
    worker.start()
    while not backend.is_active():
        pass
    assert backend.cancel()
    worker.join(5)
    assert not backend.is_active() and backend.is_draining()
    assert backend.try_begin() is None
    release.set()
    deadline = time.time() + 5
    while backend.is_draining() and time.time() < deadline:
        time.sleep(0.01)
    assert backend.try_begin() is not None


def test_a_run_stopped_before_it_submits_never_reaches_the_worker(monkeypatch):
    calls = []
    backend = _orchestrator(monkeypatch, lambda params: calls.append(params) or {"results": {}})
    seq = backend.try_begin()
    assert backend.cancel()  # Stop lands between the route's claim and run()
    assert backend.run({"x": 1}, op_seq = seq) == {}
    assert not backend.is_draining() and calls == []
    assert backend.try_begin() is not None


def test_the_summary_names_the_model_from_the_runs_own_args():
    data = {
        "results": {"copa": {"acc,none": 0.8}},
        "configs": {"copa": {"metadata": {"version": 1.0}}},
        "config": {"model": "unsloth-studio-gguf", "model_args": {"model": "Qwen3-4B Q4_K_M"}},
    }
    assert parse_run_summary("benchmark_copa_20261002_120000", data)["model"] == "Qwen3-4B Q4_K_M"
    data["config"] = {}
    data["configs"]["copa"]["metadata"]["model"] = "from metadata"
    assert parse_run_summary("benchmark_copa_20261002_120000", data)["model"] == "from metadata"


def test_stop_wins_over_a_run_that_finishes_in_the_same_poll(monkeypatch):
    release = threading.Event()
    backend = _orchestrator(
        monkeypatch, lambda params: (release.wait(5), {"results": {"t": {}}})[1]
    )
    result = {}
    worker = threading.Thread(target = lambda: result.setdefault("r", backend.run({})))
    worker.start()
    while not backend.is_active():
        pass
    time.sleep(0.1)  # the run loop is now blocked waiting on the result
    assert backend.cancel()
    release.set()  # lm_eval finishes before the run loop polls again
    worker.join(5)
    assert result["r"] == {}
    assert backend.get_last_op_status() == "cancelled"


def test_stop_is_turned_down_once_the_scores_are_being_stored(monkeypatch):
    backend = _orchestrator(monkeypatch, lambda params: {"results": {"t": {}}})
    assert backend.run({}) == {"results": {"t": {}}}
    assert backend.is_active()  # until the caller has stored them
    assert not backend.cancel()
    backend.finish()
    assert backend.get_last_op_status() == "success" and not backend.was_cancelled()
    # The next run can be stopped again.
    assert backend.try_begin() is not None and backend.cancel()


def test_a_worker_that_quits_on_stop_is_cancelled_not_failed(monkeypatch):
    release = threading.Event()

    def task(params):
        release.wait(5)
        raise RuntimeError("The benchmark was stopped.")

    backend = _orchestrator(monkeypatch, task)
    result = {}

    def run():
        try:
            result["r"] = backend.run({})
        except RuntimeError as e:
            result["error"] = str(e)

    worker = threading.Thread(target = run)
    worker.start()
    while not backend.is_active():
        pass
    time.sleep(0.1)  # the run loop is now blocked waiting on the result
    assert backend.cancel()
    release.set()  # the worker raises before the run loop polls again
    worker.join(5)
    assert result == {"r": {}}
    assert backend.get_last_op_status() == "cancelled" and backend.get_last_error() is None


def test_saved_results_and_api_key_views_drop_secrets_and_paths(monkeypatch):
    saved = benchmark_routes._without_api_keys(
        {
            "config": {"model_args": {"api_key": "sk-unsloth-x", "base_url": "u"}},
            "configs": [{"metadata": {"api_key": "k"}}],
        }
    )
    assert "sk-unsloth-x" not in json.dumps(saved) and '"k"' not in json.dumps(saved)
    run = {
        "model": "/home/me/models/m.gguf",
        "output_path": "/home/me/.unsloth/studio/outputs/evals/benchmark_copa_x",
    }
    assert benchmark_routes._redact_eval_run(run, via_api_key = False) == run
    redacted = benchmark_routes._redact_eval_run(run, via_api_key = True)
    assert "/home/me" not in json.dumps(redacted)
    assert redacted["output_path"] == "benchmark_copa_x"


def test_concurrent_run_requests_get_one_slot(monkeypatch):
    # Two requests that both reach the route before either run starts on its
    # executor thread must not both be admitted.
    import asyncio

    release = threading.Event()
    backend = _orchestrator(monkeypatch, lambda params: (release.wait(5), {"results": {}})[1])
    monkeypatch.setattr(benchmark_routes, "get_benchmark_backend", lambda: backend)
    monkeypatch.setattr(benchmark_routes, "_lm_eval_available", True)
    monkeypatch.setattr(benchmark_routes, "_gguf_backend_supported", lambda: True)
    monkeypatch.setattr(benchmark_routes, "_gguf_model_loaded", lambda: True)
    monkeypatch.setattr(benchmark_routes, "_requested_model_resident", lambda model: True)
    monkeypatch.setattr(
        benchmark_routes,
        "resolve_model_details",
        lambda *a, **k: {"model": "stub", "model_args": {}, "tasks": ["arc_easy"]},
    )
    monkeypatch.setattr(benchmark_routes, "parse_run_summary", lambda *a, **k: None)
    req = benchmark_routes.BenchmarkRunRequest(checkpoint_path = "m.gguf", task = "arc_easy")
    http = SimpleNamespace(app = SimpleNamespace(state = SimpleNamespace(server_port = 1)))

    async def main():
        async def call():
            try:
                return await benchmark_routes.run_benchmark(
                    req, http, credential = ("u", "generation")
                )
            except benchmark_routes.HTTPException as exc:
                return exc.status_code

        first = asyncio.create_task(call())
        second = asyncio.create_task(call())
        await asyncio.sleep(0.2)
        release.set()
        return await asyncio.gather(first, second)

    outcomes = asyncio.run(main())
    assert sorted(o if isinstance(o, int) else 200 for o in outcomes) == [200, 409]
    assert not backend.is_active()


def test_charts_keep_two_quants_of_one_model_apart():
    from core.benchmark.graph import _legend_labels

    a = "/models/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf"
    b = "/models/Qwen3-30B-A3B-Instruct-2507-Q8_0.gguf"
    labels = _legend_labels([a, b])
    assert labels[a] != labels[b] and "Q4_K_M" in labels[a] and "Q8_0" in labels[b]


def test_a_model_run_twice_on_a_task_keeps_both_runs_in_grouped_charts():
    from core.benchmark import graph

    def run(model, task, score):
        return {"task": task, "model": model, "metrics": [{"name": "acc", "score": score}]}

    runs = [run("m", "a", 0.5), run("m", "a", 0.75), run("m", "b", 0.25), run("n", "c", 1.0)]
    fig, ax = graph._grouped_bar_chart_inner(runs, "acc", 4, 3, "dark")
    fig.canvas.draw()
    assert ax.get_legend().get_window_extent().x0 >= ax.bbox.x1  # clear of the bars
    heights = sorted(b.get_height() for b in ax.patches if b.get_height() == b.get_height())
    assert heights == [25.0, 50.0, 75.0, 100.0]
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["m", "m · run 2", "n"]
    _, ax = graph._radar_chart_inner(runs, "acc", 4, 3, "dark")
    assert len(ax.lines) == 3
    # A model named like the generated label is still drawn, under a label of its own.
    _, series, _ = graph._series([*runs, run("m · run 2", "a", 0.1)], "acc")
    assert [name for name, _ in series] == ["m", "m · run 2", "n", "m · run 2 (2)"]
    assert graph._numbered(["m", "m", "m (2)"]) == ["m", "m (3)", "m (2)"]


def test_pypi_gguf_backend_is_reported_as_missing(monkeypatch):
    import sys
    import types

    old = types.ModuleType("lm_eval.models.gguf")
    old.GGUFLM = type("GGUFLM", (), {})  # the PyPI class: no server-slot API
    monkeypatch.setitem(sys.modules, "lm_eval.models.gguf", old)
    assert not benchmark_routes._gguf_backend_supported()


def test_tokenize_passthrough_sends_llama_server_key(monkeypatch):
    # llama-server runs with --api-key by default; without the key every Evals run 401s here.
    import httpx
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from auth.authentication import get_current_subject
    from routes import inference as inference_routes

    seen = []

    def handler(req):
        seen.append(req.headers.get("authorization"))
        return httpx.Response(200, json = {"tokens": [1, 2]})

    backend = SimpleNamespace(
        is_loaded = True,
        base_url = "http://llama.invalid",
        _auth_headers = {"Authorization": "Bearer llama-key"},
    )

    async def passthrough(
        request,
        subject,
        gguf_only = False,
        managed_engine_ok = True,
    ):
        return await request.json()

    monkeypatch.setattr(inference_routes, "get_llama_cpp_backend", lambda: backend)
    monkeypatch.setattr(inference_routes, "_auto_switch_from_request_body", passthrough)
    monkeypatch.setattr(
        inference_routes,
        "_cancelable_nonstreaming_client",
        lambda: httpx.AsyncClient(transport = httpx.MockTransport(handler)),
    )
    app = FastAPI()
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.include_router(inference_routes.router, prefix = "/v1")
    res = TestClient(app).post("/v1/tokenize", json = {"content": "hi"})
    assert res.status_code == 200, res.text
    assert seen == ["Bearer llama-key"]


def test_a_new_run_does_not_start_with_the_last_runs_progress(monkeypatch):
    backend = _orchestrator(monkeypatch, lambda params: {"results": {}})
    orch._report_progress(1318, 1319, "Running generate_until requests", "11:13", "00:00")
    assert benchmark_routes._live_progress(backend) is None  # idle: nothing to show
    seq = backend.try_begin()
    assert seq is not None
    assert backend.get_latest_progress() is None
    orch._report_progress(21, 400, "Running loglikelihood requests", "00:01", "00:15")
    assert benchmark_routes._live_progress(backend)["current"] == 21
    backend.release(seq)


def test_a_hub_run_is_named_with_its_loaded_quant(monkeypatch):
    import routes.inference as inference_routes

    repo = "unsloth/Llama-3.2-1B-Instruct-GGUF"
    llama = SimpleNamespace(is_loaded = True, model_identifier = repo, hf_variant = "Q8_0")
    monkeypatch.setattr(inference_routes, "get_llama_cpp_backend", lambda: llama)
    label = benchmark_routes._run_model_label
    assert label(repo) == f"{repo}:Q8_0"
    assert label(f"{repo}:Q4_K_M") == f"{repo}:Q4_K_M"  # the request already names one
    assert label("unsloth/Qwen3-4B-GGUF") == "unsloth/Qwen3-4B-GGUF"  # not the loaded model
    assert (
        label("/models/Llama-3.2-1B-Instruct-Q8_0.gguf")
        == "/models/Llama-3.2-1B-Instruct-Q8_0.gguf"
    )
    llama.is_loaded = False
    assert label(repo) == repo


def test_a_run_without_a_gguf_loaded_is_refused_up_front(monkeypatch):
    # MLX, safetensors and LoRA loads leave llama-server empty; /v1/tokenize would fail mid-run.
    import asyncio

    import routes.inference as inference_routes

    backend = _orchestrator(monkeypatch, lambda params: {"results": {}})
    monkeypatch.setattr(benchmark_routes, "get_benchmark_backend", lambda: backend)
    monkeypatch.setattr(benchmark_routes, "_lm_eval_available", True)
    monkeypatch.setattr(benchmark_routes, "_gguf_backend_supported", lambda: True)
    monkeypatch.setattr(
        benchmark_routes,
        "resolve_model_details",
        lambda *a, **k: {"model": "stub", "model_args": {}, "tasks": ["arc_easy"]},
    )
    monkeypatch.setattr(benchmark_routes, "parse_run_summary", lambda *a, **k: None)
    llama = SimpleNamespace(is_loaded = False)
    monkeypatch.setattr(inference_routes, "get_llama_cpp_backend", lambda: llama)
    req = benchmark_routes.BenchmarkRunRequest(
        checkpoint_path = "mlx-community/Qwen3-4B-4bit", task = "arc_easy"
    )
    http = SimpleNamespace(app = SimpleNamespace(state = SimpleNamespace(server_port = 1)))
    with pytest.raises(benchmark_routes.HTTPException) as exc:
        asyncio.run(benchmark_routes.run_benchmark(req, http, credential = ("u", "generation")))
    assert exc.value.status_code == 400 and "GGUF" in exc.value.detail
    assert not backend.is_active()
    llama.is_loaded = True
    llama.model_identifier = "unsloth/Qwen3-4B-GGUF"
    llama.hf_variant = "Q4_K_M"
    # A GGUF is loaded, but not the one the run names: its scores would go under the wrong label.
    with pytest.raises(benchmark_routes.HTTPException) as exc:
        asyncio.run(benchmark_routes.run_benchmark(req, http, credential = ("u", "generation")))
    assert exc.value.status_code == 409 and not backend.is_active()
    wrong_quant = req.model_copy(update = {"checkpoint_path": "unsloth/Qwen3-4B-GGUF:Q8_0"})
    with pytest.raises(benchmark_routes.HTTPException) as exc:
        asyncio.run(
            benchmark_routes.run_benchmark(wrong_quant, http, credential = ("u", "generation"))
        )
    assert exc.value.status_code == 409
    resident = req.model_copy(update = {"checkpoint_path": "unsloth/Qwen3-4B-GGUF:Q4_K_M"})
    asyncio.run(benchmark_routes.run_benchmark(resident, http, credential = ("u", "generation")))


MC2_RESULTS = {
    "results": {"truthfulqa_mc2": {"alias": "truthfulqa_mc2", "acc,none": 0.48}},
    "samples": {
        "truthfulqa_mc2": [
            {
                "doc_id": 0,
                "doc": {"question": "q0"},
                "target": 0,
                "filtered_resps": [],
                "acc": 0.73,
            },
            {
                "doc_id": 1,
                "doc": {"question": "q1"},
                "target": 0,
                "filtered_resps": [],
                "acc": 0.23,
            },
        ]
    },
}


PERPLEXITY_RESULTS = {
    "results": {"wikitext": {"alias": "wikitext", "word_perplexity,none": 12.5}},
    "samples": {"wikitext": [{"doc_id": 0, "doc": {}, "target": "text", "filtered_resps": []}]},
}


@pytest.mark.parametrize(
    "results,task,partial",
    [
        (MC2_RESULTS, "truthfulqa_mc2", True),
        (ARC_RESULTS, "arc_easy", False),
        (PERPLEXITY_RESULTS, "wikitext", True),
    ],
)
def test_partial_credit_runs_are_not_reported_as_accuracy(
    monkeypatch, tmp_path, results, task, partial
):
    # truthfulqa_mc2 scores each sample with a probability mass under "acc"; counting
    # samples at 1.0 would report 0% accuracy for a 48% run.
    from storage import studio_db

    monkeypatch.setattr(studio_db, "studio_db_path", lambda: tmp_path / "studio.db")
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    samples = extract_samples(results, task)
    metric = [{"name": "acc", "score": 0.48, "stderr": None}]
    studio_db.insert_benchmark_run("r", task, "m.gguf", metric, len(samples), str(tmp_path))
    studio_db.insert_benchmark_samples("r", samples)
    detail = studio_db.get_benchmark_run_detail("r")
    assert detail["partial_credit"] is partial
    # The history names the headline metric for partial-credit runs: the response keeps it.
    from models.benchmark import BenchmarkRunDetail

    assert BenchmarkRunDetail(**detail).default_metric == "acc"
    assert [s["score"] for s in detail["samples"]] == [
        s.get("acc_norm" if task == "arc_easy" else "acc") for s in results["samples"][task]
    ]


def test_an_eval_and_a_sweep_never_share_the_server(monkeypatch):
    import asyncio

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import routes.inference as inference_routes
    from auth.authentication import get_current_subject
    from routes import benchmarks as lease_routes

    monkeypatch.setattr(lease_routes, "_lease", None)
    seen = {}

    def task(params):
        seen.setdefault("lease", dict(lease_routes._lease))
        # The run's seq is public through /status, so it must not name the lease holder.
        forged = {"X-Unsloth-Bench-Lease": f"evals-{backend.get_op_seq()}"}
        seen["forged"] = client.post("/api/inference/load", headers = forged).status_code
        return {"results": {}}

    backend = _orchestrator(monkeypatch, task)
    monkeypatch.setattr(benchmark_routes, "get_benchmark_backend", lambda: backend)
    monkeypatch.setattr(orch, "_orchestrator", backend)
    monkeypatch.setattr(benchmark_routes, "_lm_eval_available", True)
    monkeypatch.setattr(benchmark_routes, "_gguf_backend_supported", lambda: True)
    monkeypatch.setattr(
        inference_routes,
        "get_llama_cpp_backend",
        lambda: SimpleNamespace(is_loaded = True, model_identifier = "m.gguf"),
    )
    monkeypatch.setattr(
        benchmark_routes,
        "resolve_model_details",
        lambda *a, **k: {"model": "stub", "model_args": {}, "tasks": ["arc_easy"]},
    )
    monkeypatch.setattr(benchmark_routes, "parse_run_summary", lambda *a, **k: None)
    req = benchmark_routes.BenchmarkRunRequest(checkpoint_path = "m.gguf", task = "arc_easy")
    http = SimpleNamespace(app = SimpleNamespace(state = SimpleNamespace(server_port = 1)))

    app = FastAPI()
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.include_router(lease_routes.router, prefix = "/api/benchmarks")
    app.post("/api/inference/load")(lambda: {"ok": True})
    app.add_middleware(lease_routes.BenchmarkTrafficMiddleware)
    client = TestClient(app, headers = {"Authorization": "Bearer t"})
    sweep = {"holder": "sweep-aaaaaaaa", "kind": "sweep"}

    # A sweep holds the server: the Eval is refused and frees its slot.
    client.post("/api/benchmarks/lease", json = sweep)
    with pytest.raises(benchmark_routes.HTTPException) as exc:
        asyncio.run(benchmark_routes.run_benchmark(req, http, credential = ("u", "generation")))
    assert exc.value.status_code == 409 and not backend.is_active()
    # The lease holder's own loads go through, others don't.
    own = client.post("/api/inference/load", headers = {"X-Unsloth-Bench-Lease": sweep["holder"]})
    assert own.status_code == 200
    assert client.post("/api/inference/load").status_code == 409
    client.delete("/api/benchmarks/lease", params = {"holder": sweep["holder"]})

    # An Eval holds the lease for its whole run, however long, and lets go after.
    asyncio.run(benchmark_routes.run_benchmark(req, http, credential = ("u", "generation")))
    assert seen["lease"]["kind"] == "evals"
    assert seen["forged"] == 409
    assert lease_routes._lease is None
    lease_routes.claim_run_lease("evals-test", "evals")
    monkeypatch.setattr(lease_routes.time, "monotonic", lambda: 10**9)
    assert client.post("/api/benchmarks/lease", json = sweep).status_code == 409
    lease_routes.release_run_lease("evals-test")
    assert client.post("/api/benchmarks/lease", json = sweep).status_code == 200
    client.delete("/api/benchmarks/lease", params = {"holder": sweep["holder"]})
    # A load that passed the fence before the Eval started would land mid-run.
    monkeypatch.setattr(lease_routes, "_loads_in_flight", {None: 1})
    assert not lease_routes.claim_run_lease("evals-test", "evals")
    monkeypatch.setattr(lease_routes, "_loads_in_flight", {})
    assert lease_routes.claim_run_lease("evals-test", "evals")


def test_a_stopped_eval_stops_its_requests_and_drains_until_it_returns(monkeypatch):
    # lm_eval can't be interrupted: the Studio backend checks Stop before every request, and
    # until the worker returns its last requests can still reach the server.
    left = threading.Event()

    def task(params):
        deadline = time.monotonic() + 5
        while not orch.worker_cancelled() and time.monotonic() < deadline:
            time.sleep(0.01)
        left.wait(5)  # the request already in flight
        return {"results": {}}

    backend = _orchestrator(monkeypatch, task)
    monkeypatch.setattr(orch, "_orchestrator", backend)
    worker = threading.Thread(target = backend.run, args = ({},))
    worker.start()
    deadline = time.monotonic() + 5
    while not backend.is_draining() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert backend.is_draining() and not orch.worker_cancelled()
    assert backend.cancel()
    assert orch.worker_cancelled() and not backend.is_active()
    assert backend.is_draining()
    left.set()
    worker.join(5)
    deadline = time.monotonic() + 5
    while backend.is_draining() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not backend.is_draining()


def test_a_stopped_eval_keeps_the_lease_until_its_worker_returns(monkeypatch):
    import asyncio

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import routes.inference as inference_routes
    from auth.authentication import get_current_subject
    from routes import benchmarks as lease_routes

    monkeypatch.setattr(lease_routes, "_lease", None)
    left = threading.Event()
    backend = _orchestrator(monkeypatch, lambda params: left.wait(5) and {"results": {}})
    monkeypatch.setattr(benchmark_routes, "get_benchmark_backend", lambda: backend)
    monkeypatch.setattr(orch, "_orchestrator", backend)
    monkeypatch.setattr(benchmark_routes, "_lm_eval_available", True)
    monkeypatch.setattr(benchmark_routes, "_gguf_backend_supported", lambda: True)
    monkeypatch.setattr(
        inference_routes,
        "get_llama_cpp_backend",
        lambda: SimpleNamespace(is_loaded = True, model_identifier = "m.gguf"),
    )
    monkeypatch.setattr(
        benchmark_routes,
        "resolve_model_details",
        lambda *a, **k: {"model": "stub", "model_args": {}, "tasks": ["arc_easy"]},
    )
    req = benchmark_routes.BenchmarkRunRequest(checkpoint_path = "m.gguf", task = "arc_easy")
    http = SimpleNamespace(app = SimpleNamespace(state = SimpleNamespace(server_port = 1)))
    route = threading.Thread(
        target = lambda: asyncio.run(
            benchmark_routes.run_benchmark(req, http, credential = ("u", "generation"))
        )
    )
    route.start()
    deadline = time.monotonic() + 5
    while not backend.is_draining() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert backend.cancel()
    route.join(5)
    assert not route.is_alive() and backend.is_draining()

    app = FastAPI()
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.include_router(lease_routes.router, prefix = "/api/benchmarks")
    client = TestClient(app)
    sweep = {"holder": "sweep-aaaaaaaa", "kind": "sweep"}
    assert client.post("/api/benchmarks/lease", json = sweep).status_code == 409
    left.set()
    deadline = time.monotonic() + 5
    while lease_routes._lease is not None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert client.post("/api/benchmarks/lease", json = sweep).status_code == 200


@pytest.mark.parametrize(
    "bad",
    [{"batch_size": "abc"}, {"batch_size": "0"}, {"num_fewshot": -1}, {"max_tokens": 0}],
)
def test_bad_run_params_are_a_422(monkeypatch, bad):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from auth.authentication import get_current_credential

    def no_backend():
        raise AssertionError("validation must refuse before the route runs")

    monkeypatch.setattr(benchmark_routes, "get_benchmark_backend", no_backend)
    app = FastAPI()
    app.dependency_overrides[get_current_credential] = lambda: ("unsloth", "generation")
    app.include_router(benchmark_routes.router, prefix = "/api/benchmark")
    res = TestClient(app).post(
        "/api/benchmark/run", json = {"checkpoint_path": "m.gguf", "task": "arc_easy", **bad}
    )
    assert res.status_code == 422


def test_good_batch_sizes_validate():
    for ok in ("auto", "1", "16"):
        assert benchmark_routes.BenchmarkRunRequest(checkpoint_path = "m", batch_size = ok)


def test_curated_task_types_match_the_pinned_harness():
    # generate_until at lm-evaluation-harness ad8737ae7f.
    by_id = {t.id: t.task_type for t in benchmark_routes._CURATED_TASKS}
    for task in ("bbh", "bbh_fewshot", "bbh_zeroshot", "mmlu_pro"):
        assert by_id[task] == "generation", task
    assert by_id["truthfulqa_mc2"] == "log_likelihood"


def test_progress_ignores_tqdm_bars_on_other_threads():
    from tqdm import tqdm

    orch.clear_progress()
    orch._install_tqdm_progress_patch()
    try:

        def other():
            bar = tqdm(total = 10, mininterval = 0, miniters = 1, disable = False)
            bar.update(5)
            bar.close()

        t = threading.Thread(target = other)
        t.start()
        t.join()
        assert orch.get_latest_progress() is None

        bar = tqdm(total = 4, mininterval = 0, miniters = 1)
        bar.update(2)
        bar.close()
        assert orch.get_latest_progress()["current"] == 2
    finally:
        orch._uninstall_tqdm_progress_patch()
        orch.clear_progress()


def test_chart_titles_name_the_headline_metric():
    from core.benchmark.graph import _metric_title

    gsm = {"default_metric": "exact_match,strict-match"}
    arc = {"default_metric": "acc_norm,none"}
    assert _metric_title([gsm, dict(gsm)], "__accuracy__") == "exact_match,strict-match"
    assert _metric_title([gsm, arc], "__accuracy__") == "Score"
    assert _metric_title([{"default_metric": ""}], "__accuracy__") == "Score"
    assert _metric_title([gsm], "f1,none") == "f1,none"


def test_an_eval_refuses_internal_model_swaps(monkeypatch):
    # Auto-switch and preview swap the server without going through LOAD_PATHS.
    from routes import benchmarks as lease_routes

    monkeypatch.setattr(lease_routes, "_lease", None)
    monkeypatch.setattr(lease_routes, "_loads_in_flight", {})
    request = SimpleNamespace(headers = {})
    # A swap admitted before the Eval stays counted until it ends, so the Eval cannot claim under it.
    release = lease_routes.admit_swap(request)
    assert not lease_routes.claim_run_lease("evals-test", "evals")
    release()
    assert lease_routes._loads_in_flight == {}
    assert lease_routes.claim_run_lease("evals-test", "evals")
    with pytest.raises(benchmark_routes.HTTPException) as exc:
        lease_routes.admit_swap(request)
    assert exc.value.status_code == 409 and exc.value.detail == lease_routes.EVAL_BUSY_DETAIL
    # An image or video load evicts chat without going through either.
    with pytest.raises(RuntimeError, match = "An eval is running"):
        lease_routes.admit_chat_eviction()
    assert lease_routes._loads_in_flight == {}
    lease_routes.release_run_lease("evals-test")
    lease_routes.admit_chat_eviction()()
    lease_routes.admit_swap(request)()


def test_refused_run_keeps_the_previous_outcome(monkeypatch):
    # A Run refused after try_begin (lease held, a load in flight) never started: a client
    # recovering the previous run through /status must still find that run's outcome.
    backend = _orchestrator(monkeypatch, lambda params: {"results": {"t": {}}})
    backend.run({})
    seq = backend.get_op_seq()
    backend.finish(op_seq = seq)
    owner = backend._result_account

    refused = backend.try_begin(SimpleNamespace(account_id = "someone-else"))
    assert refused == seq + 1
    backend.release(refused)

    assert not backend.is_active()
    assert (backend.get_last_op_status(), backend.get_op_seq()) == ("success", seq)
    assert backend._result_account is owner
    assert not backend.was_cancelled()
    # The next real run still gets a fresh sequence and a clean slate.
    assert backend.try_begin(owner) == seq + 1
    assert backend.get_last_op_status() is None

    # A stopped run keeps reading as stopped after a refused Run.
    backend.cancel()
    refused = backend.try_begin(owner)
    assert refused is not None and not backend.was_cancelled()
    backend.release(refused)
    assert backend.was_cancelled() and backend.get_last_op_status() == "cancelled"


def test_radar_export_with_too_few_tasks_is_a_400_that_says_why(monkeypatch):
    import asyncio

    from fastapi import HTTPException
    from models.benchmark import BenchmarkGraphRequest
    from storage import studio_db

    scored = [{"name": "acc,none", "score": 0.5}]
    runs = {
        "a": {"id": "a", "task": "arc_easy", "model": "m", "metrics": scored},
        "b": {"id": "b", "task": "gsm8k", "model": "m", "metrics": scored},
    }
    monkeypatch.setattr(studio_db, "get_benchmark_run_detail", runs.get)
    request = BenchmarkGraphRequest(run_ids = ["a", "b"], chart_type = "radar", metric = "acc,none")
    with pytest.raises(HTTPException) as refused:
        asyncio.run(
            benchmark_routes.generate_benchmark_graph(
                request, current_subject = "u", via_api_key = False
            )
        )
    assert refused.value.status_code == 400
    assert "at least 3" in refused.value.detail


def test_a_chart_never_takes_another_metrics_score():
    from core.benchmark.graph import _raw_score

    run = {"metrics": [{"name": "acc_norm,none", "score": 0.4}, {"name": "f1,none", "score": 0.5}]}
    assert _raw_score(run, "acc") is None and _raw_score(run, "acc,none") is None
    assert _raw_score(run, "ACC_norm") == 0.4 and _raw_score(run, "f1,none") == 0.5
    strict = {"metrics": [{"name": "exact_match,strict-match", "score": 0.6}]}
    assert _raw_score(strict, "exact_match,flexible-extract") is None


def test_a_chart_shows_percent_only_for_ratios():
    from core.benchmark import graph

    def run(score, task = "t"):
        return {
            "task": task,
            "model": "m",
            "metrics": [{"name": "word_perplexity,none", "score": score}],
        }

    def drawn(chart, runs):
        _, ax = chart(runs, "word_perplexity,none", 4, 3, "dark")
        text = [t.get_text() for t in ax.texts]
        return text, ax.yaxis.get_major_formatter()(50, 0)

    for chart in (graph._bar_chart_inner, graph._line_chart_inner):
        text, tick = drawn(chart, [run(0.5), run(0.25)])
        assert text == ["50.0%", "25.0%"] and tick.endswith("%")
        # One value outside 0 to 1 puts the whole metric in its own units.
        text, tick = drawn(chart, [run(12.34), run(0.5)])
        assert text == ["12.34", "0.5"] and "%" not in tick
        assert drawn(chart, [run(-2.5)])[0] == ["-2.5"]
    for chart in (graph._grouped_bar_chart_inner, graph._radar_chart_inner):
        runs = [run(12.0, "a"), run(3.0, "b"), run(4.0, "c")]
        assert "%" not in drawn(chart, runs)[1]


def test_a_chart_leaves_out_runs_that_have_no_score_for_the_metric(monkeypatch):
    import asyncio

    import matplotlib.pyplot as plt
    from core.benchmark import graph
    from fastapi import HTTPException
    from models.benchmark import BenchmarkGraphRequest
    from storage import studio_db

    def run(id, task, model, *metrics):
        metrics = [{"name": name, "score": score} for name, score in metrics]
        return {"id": id, "task": task, "model": model, "metrics": metrics}

    runs = {
        r["id"]: r
        for r in (
            run("a", "arc_easy", "m1", ("acc,none", 0.5)),
            run("b", "gsm8k", "m1", ("exact_match,none", 0.4)),
            run("c", "arc_easy", "m2", ("acc,none", 0.0)),
            run("d", "copa", "m1", ("acc,none", 0.9)),
        )
    }
    monkeypatch.setattr(studio_db, "get_benchmark_run_detail", runs.get)
    figures = []
    close = plt.close
    monkeypatch.setattr(plt, "close", figures.append)

    def chart(ids, kind):
        request = BenchmarkGraphRequest(run_ids = ids, chart_type = kind, metric = "acc,none")
        asyncio.run(
            benchmark_routes.generate_benchmark_graph(
                request, current_subject = "u", via_api_key = False
            )
        )
        return figures.pop().axes[0]

    # A real zero keeps its bar; the run scored by another metric has none.
    ax = chart(["a", "b", "c"], "bar")
    assert [bar.get_height() for bar in ax.patches] == [50.0, 0.0]
    # m2 never ran copa: a gap, not a bar at 0%.
    ax = chart(["a", "b", "c", "d"], "grouped_bar")
    assert [t.get_text() for t in ax.get_xticklabels()] == ["arc_easy", "copa"]
    assert [str(bar.get_height()) for bar in ax.patches] == ["50.0", "90.0", "0.0", "nan"]
    close("all")
    with pytest.raises(HTTPException) as refused:
        chart(["b"], "bar")
    assert refused.value.status_code == 400
    assert "has a score for this metric" in refused.value.detail


def _runnable(monkeypatch, task):
    """The /run route with lm_eval and the loaded GGUF stubbed; returns (backend, call)."""
    import asyncio

    from routes import benchmarks as lease_routes

    monkeypatch.setattr(lease_routes, "_lease", None)
    monkeypatch.setattr(lease_routes, "_loads_in_flight", {})
    backend = _orchestrator(monkeypatch, task)
    monkeypatch.setattr(benchmark_routes, "get_benchmark_backend", lambda: backend)
    monkeypatch.setattr(benchmark_routes, "_lm_eval_available", True)
    monkeypatch.setattr(benchmark_routes, "_gguf_backend_supported", lambda: True)
    monkeypatch.setattr(benchmark_routes, "_gguf_model_loaded", lambda: True)
    monkeypatch.setattr(benchmark_routes, "_requested_model_resident", lambda model: True)
    monkeypatch.setattr(
        benchmark_routes,
        "resolve_model_details",
        lambda *a, **k: {"model": "stub", "model_args": {}, "tasks": ["arc_easy"]},
    )
    http = SimpleNamespace(app = SimpleNamespace(state = SimpleNamespace(server_port = 1)))

    def call(name = "arc_easy", model = "m.gguf"):
        req = benchmark_routes.BenchmarkRunRequest(
            checkpoint_path = model, task = name, run_token = "tab-1"
        )
        return asyncio.run(
            benchmark_routes.run_benchmark(req, http, credential = ("u", "generation"))
        )

    return backend, call


@pytest.mark.parametrize("rotated", [False, True])
def test_eval_key_is_bound_to_the_account_that_started_admission(monkeypatch, rotated, tmp_path):
    from auth import storage

    calls, revoked = [], []
    backend, call = _runnable(monkeypatch, lambda params: calls.append(params) or {})
    account = AccountContext("original-id", "u", credential_gen = "generation")
    monkeypatch.setattr(benchmark_routes, "outputs_root", lambda: tmp_path)
    monkeypatch.setattr(benchmark_routes, "current_account", lambda: account)
    monkeypatch.setattr(benchmark_routes, "resolve_model_details", resolve_model_details)
    monkeypatch.setattr(storage, "revoke_internal_api_key", revoked.append)

    def mint(*, username, internal, expect_gen, account_id, **kwargs):
        assert (username, internal, expect_gen, account_id) == (
            "u",
            True,
            "generation",
            "original-id",
        )
        if rotated:
            raise storage.CredentialRotated("revoked during admission")
        return "test-only", {"id": 17}

    monkeypatch.setattr(storage, "create_api_key", mint)
    if rotated:
        with pytest.raises(benchmark_routes.HTTPException) as exc:
            call()
        assert exc.value.status_code == 401
        assert calls == revoked == []
    else:
        call()
        assert len(calls) == 1 and calls[0]["_api_key"] == "test-only"
        assert revoked == [17]
    assert not backend.is_active()


def test_only_registered_task_names_run(monkeypatch, tmp_path):
    # lm_eval takes a path to a task YAML too, and its !function tags import Python files.
    calls = []
    backend, call = _runnable(monkeypatch, lambda params: calls.append(params) or {"results": {}})
    evil = tmp_path / "evil.yaml"
    evil.write_text("task: evil\n")
    for name in (str(evil), "../evil.yaml", "arc_easy/../evil", ""):
        with pytest.raises(benchmark_routes.HTTPException) as exc:
            call(name)
        assert exc.value.status_code == 400
    assert calls == [] and not backend.is_active()


def test_a_second_run_is_told_one_is_running(monkeypatch):
    release = threading.Event()
    backend, call = _runnable(monkeypatch, lambda params: (release.wait(5), {"results": {}})[1])
    worker = threading.Thread(target = backend.run, args = ({},))
    worker.start()
    try:
        deadline = time.monotonic() + 5
        while not backend.is_draining() and time.monotonic() < deadline:
            time.sleep(0.01)
        with pytest.raises(benchmark_routes.HTTPException) as exc:
            call()
        assert exc.value.detail == "A benchmark is already running."
        backend.cancel()
        with pytest.raises(benchmark_routes.HTTPException) as exc:
            call()
        assert "still finishing" in exc.value.detail
    finally:
        release.set()
        worker.join(5)


def test_a_finished_run_does_not_keep_its_samples_in_memory(monkeypatch):
    import gc
    import weakref

    class _Results(dict):
        pass

    refs = []

    def task(params):
        results = _Results(results = {"t": {}})
        refs.append(weakref.ref(results))
        return results

    backend = _orchestrator(monkeypatch, task)
    backend.run({})
    backend.finish()
    deadline = time.monotonic() + 5
    while refs[0]() is not None and time.monotonic() < deadline:
        gc.collect()
        time.sleep(0.01)
    assert refs[0]() is None


def test_a_result_that_cannot_be_saved_is_an_error(monkeypatch, tmp_path):
    from storage import studio_db

    def broken(**kwargs):
        raise sqlite3.OperationalError("disk full")

    monkeypatch.setattr(benchmark_routes, "outputs_root", lambda: tmp_path)
    monkeypatch.setattr(studio_db, "insert_benchmark_run", broken)
    backend, call = _runnable(monkeypatch, lambda params: ARC_RESULTS)
    with pytest.raises(benchmark_routes.HTTPException) as exc:
        call()
    assert backend.get_run_token() == "tab-1"
    assert exc.value.status_code == 500 and "History" in exc.value.detail
    assert backend.get_last_op_status() == "error" and not backend.is_active()


def test_two_runs_of_a_task_in_one_second_are_both_kept(monkeypatch, tmp_path):
    from storage import studio_db

    saved = []
    monkeypatch.setattr(benchmark_routes, "outputs_root", lambda: tmp_path)
    monkeypatch.setattr(benchmark_routes.time, "strftime", lambda *_: "20260101_000000")
    monkeypatch.setattr(studio_db, "insert_benchmark_run", lambda **kw: saved.append(kw))
    monkeypatch.setattr(studio_db, "insert_benchmark_samples", lambda *a: None)
    _, call = _runnable(monkeypatch, lambda params: ARC_RESULTS)
    call()
    call()
    assert len({run["id"] for run in saved}) == 2
    assert len({run["output_path"] for run in saved}) == 2


def test_a_refusal_from_the_harness_reaches_the_user(monkeypatch):
    def task(params):
        raise orch.EvalRefused("Turn on Disable vision")

    backend, call = _runnable(monkeypatch, task)
    with pytest.raises(benchmark_routes.HTTPException) as exc:
        call()
    assert (exc.value.status_code, exc.value.detail) == (400, "Turn on Disable vision")
    assert backend.get_last_error() == "Turn on Disable vision"


def test_choice_scoring_is_refused_with_a_projector_loaded(monkeypatch):
    pytest.importorskip("lm_eval.models.gguf")
    from core.benchmark.gguf_client import StudioGGUFLM

    kwargs = resolve_model_details("m.gguf", has_projector = True)["model_args"]
    lm = StudioGGUFLM(**{**kwargs, "parallel": 1})
    monkeypatch.setattr(lm._session, "post", lambda *a, **k: pytest.fail("no request expected"))
    with pytest.raises(orch.EvalRefused, match = "Disable vision"):
        lm.loglikelihood([SimpleNamespace(args = ("a", " b"))])


def test_a_tasks_own_sampling_reaches_the_server(monkeypatch):
    pytest.importorskip("lm_eval.models.gguf")
    from core.benchmark.gguf_client import StudioGGUFLM

    lm = StudioGGUFLM(base_url = "http://localhost:8888", parallel = 1)
    seen = []

    def post(url, *, json, timeout):
        seen.append(json)
        return SimpleNamespace(
            raise_for_status = lambda: None, json = lambda: {"choices": [{"text": "x"}]}
        )

    monkeypatch.setattr(lm._session, "post", post)
    lm._generate_one(("q", {"do_sample": True, "temperature": 0.2, "top_p": 0.95}))
    assert (seen[-1]["temperature"], seen[-1]["top_p"], seen[-1]["top_k"]) == (0.2, 0.95, 0)
    lm._generate_one(("q", {"do_sample": False, "temperature": 0.7}))
    assert (seen[-1]["temperature"], seen[-1]["top_p"]) == (0.0, 1.0)


def test_api_key_charts_get_redacted_models(monkeypatch):
    import asyncio

    from core.benchmark import graph
    from models.benchmark import BenchmarkGraphRequest
    from storage import studio_db

    path = "C:\\Users\\me\\models\\m-Q8_0.gguf"
    run = {
        "id": "a",
        "task": "arc_easy",
        "model": path,
        "metrics": [{"name": "acc,none", "score": 0.5}],
    }
    monkeypatch.setattr(studio_db, "get_benchmark_run_detail", lambda run_id: dict(run))
    drawn = []
    monkeypatch.setattr(graph, "generate_chart", lambda runs, **k: drawn.append(runs) or b"")
    request = BenchmarkGraphRequest(run_ids = ["a"], metric = "acc,none")
    for via_api_key in (True, False):
        asyncio.run(
            benchmark_routes.generate_benchmark_graph(
                request, current_subject = "u", via_api_key = via_api_key
            )
        )
    assert "Users" not in drawn[0][0]["model"]
    assert drawn[1][0]["model"] == path
    assert graph._make_label(run).splitlines()[1] == "m-Q8_0.gguf"


def test_tags_are_not_offered_as_tasks(monkeypatch):
    # A tag's run holds several unrelated scores, and only one would reach History.
    manager = SimpleNamespace(
        all_tasks = ["ai2_arc", "arc_challenge", "arc_easy", "mmlu"], all_tags = ["ai2_arc"]
    )
    monkeypatch.setattr(benchmark_routes, "_lm_eval_available", True)
    monkeypatch.setattr(benchmark_routes, "_get_task_manager", lambda: manager)
    ids = [t.id for t in benchmark_routes._build_task_cache()]
    assert "ai2_arc" not in ids
    assert ids[:3] == ["arc_challenge", "arc_easy", "mmlu"]
    assert "ai2_arc" in manager.all_tasks


def test_a_group_without_an_aggregate_still_saves():
    data = {
        "results": {"sub_a": {"acc,none": 0.5}},
        "groups": {"grp": {}},
        "group_subtasks": {"grp": ["sub_a"]},
        "n-samples": {"sub_a": {"original": 4, "effective": 4}},
    }
    summary = parse_run_summary("benchmark_grp_20261224_120000", data, task = "grp")
    assert (summary["task"], summary["metrics"], summary["n_samples"]) == ("grp", [], 4)


def test_an_eval_counts_as_inference_until_its_worker_returns(monkeypatch):
    # The idle unloader only looks at inference activity, and a cold dataset download sends none.
    from core.inference import llama_keepwarm

    release = threading.Event()
    busy = []
    backend, call = _runnable(
        monkeypatch,
        lambda params: (
            busy.append(llama_keepwarm.inference_in_flight()),
            release.wait(5),
            {"results": {}},
        )[2],
    )
    before = llama_keepwarm._inflight
    route = threading.Thread(target = call)
    route.start()
    deadline = time.monotonic() + 5
    while not busy and time.monotonic() < deadline:
        time.sleep(0.01)
    assert busy == [True]
    backend.cancel()
    route.join(5)
    assert llama_keepwarm._inflight == before + 1  # stopped, but still draining
    release.set()
    while llama_keepwarm._inflight != before and time.monotonic() < deadline:
        time.sleep(0.01)
    assert llama_keepwarm._inflight == before


def test_a_model_unloaded_while_the_run_was_admitted_is_refused(monkeypatch):
    from routes import benchmarks as lease_routes

    backend, call = _runnable(monkeypatch, lambda params: pytest.fail("must not start"))
    resident = iter([True, False])
    monkeypatch.setattr(benchmark_routes, "_requested_model_resident", lambda model: next(resident))
    with pytest.raises(benchmark_routes.HTTPException) as exc:
        call()
    assert exc.value.status_code == 409
    assert not backend.is_active() and lease_routes._lease is None


def test_api_key_callers_get_logs_and_errors_without_host_paths(monkeypatch):
    import asyncio

    path = "/home/me/.unsloth/studio/outputs/evals/x/results.json"
    backend = _orchestrator(monkeypatch, lambda params: {"results": {}})
    backend._append_log("stdout", f"Results saved to {path}")
    backend._last_error = f"cannot read {path}"
    monkeypatch.setattr(benchmark_routes, "get_benchmark_backend", lambda: backend)

    async def connected():
        return False

    request = SimpleNamespace(headers = {}, is_disconnected = connected)

    async def read(via_api_key):
        response = await benchmark_routes.stream_benchmark_logs(
            request, since = 0, current_subject = "u", via_api_key = via_api_key
        )
        await anext(response.body_iterator)  # retry:
        line = await anext(response.body_iterator)
        await response.body_iterator.aclose()
        status = await benchmark_routes.get_benchmark_status(
            current_subject = "u", via_api_key = via_api_key
        )
        return line, status.last_op_error

    assert all("/home/me" in text for text in asyncio.run(read(False)))
    assert not any("/home/me" in text for text in asyncio.run(read(True)))


def test_a_run_scores_and_names_the_kept_quant_it_was_asked_for(monkeypatch):
    from core.inference import model_slots
    from core.inference.orchestrator import routed_slot
    import routes.inference as inference_routes

    repo = "unsloth/Qwen3-0.6B-GGUF"
    resident, projector = benchmark_routes._requested_model_resident, []

    def llama(variant, vision):
        return SimpleNamespace(
            is_loaded = True,
            is_active = True,
            model_identifier = repo,
            hf_variant = variant,
            _is_vision = vision,
        )

    primary = llama("Q8_0", True)
    kept = model_slots.ExtraSlot(llama("Q4_K_M", False), SimpleNamespace(), "owner")
    seen = []
    _backend, call = _runnable(monkeypatch, lambda params: seen.append(params) or {"results": {}})
    monkeypatch.setattr(benchmark_routes, "_requested_model_resident", resident)
    monkeypatch.setattr(
        benchmark_routes,
        "resolve_model_details",
        lambda name, **k: projector.append(k["has_projector"])
        or {"model": "stub", "model_args": {"model": name}, "tasks": ["arc_easy"]},
    )
    monkeypatch.setattr(model_slots, "slots", [kept])
    monkeypatch.setattr(
        inference_routes,
        "get_llama_cpp_backend",
        lambda: slot.llama if (slot := routed_slot.get()) else primary,
    )
    monkeypatch.setattr(inference_routes, "_resident_npu_model", lambda: None)

    async def reaped():
        return None

    monkeypatch.setattr(inference_routes, "_reap_exited_workers", reaped)
    call(model = f"{repo}:Q4_K_M")
    call(model = f"{repo}:Q8_0")
    kept.last_used = model_slots.primary_last_used + 1
    call(model = repo)  # the last one used, and still pinned for the whole run
    assert [p["model_args"]["model"].rsplit(":")[-1] for p in seen] == ["Q4_K_M", "Q8_0", "Q4_K_M"]
    assert projector == [False, True, False]
    with pytest.raises(benchmark_routes.HTTPException) as exc:
        call(model = f"{repo}:BF16")
    assert exc.value.status_code == 409


def test_a_run_that_raises_a_timeout_error_ends_as_a_failure(monkeypatch):
    # On Python 3.11+ it is the class a poll of the worker raises too.
    def task(params):
        raise TimeoutError("dataset server timed out")

    backend = _orchestrator(monkeypatch, task)
    stop = threading.Timer(5, backend.cancel)
    stop.start()
    try:
        with pytest.raises(RuntimeError, match = "dataset server timed out"):
            backend.run({"model": "stub", "tasks": ["x"]})
    finally:
        stop.cancel()
    assert not backend.is_active() and backend._last_op_status == "error"


def test_props_describe_the_kept_model_asked_for(monkeypatch):
    # lm_eval sizes its concurrency from this answer.
    import asyncio

    from core.inference import model_slots
    from core.inference.orchestrator import routed_slot
    from routes import llama_compat
    import routes.inference as inference_routes

    def llama(name, slots):
        return SimpleNamespace(
            is_loaded = True,
            model_identifier = name,
            hf_variant = "Q4_K_M",
            _query_server_props = lambda: {"total_slots": slots},
        )

    primary = llama("unsloth/A-GGUF", 1)
    kept = model_slots.ExtraSlot(llama("unsloth/B-GGUF", 8), SimpleNamespace(), "owner")
    monkeypatch.setattr(model_slots, "slots", [kept])
    monkeypatch.setattr(
        inference_routes,
        "get_llama_cpp_backend",
        lambda: slot.llama if (slot := routed_slot.get()) else primary,
    )
    monkeypatch.setattr(inference_routes, "_resident_npu_model", lambda: None)

    async def reaped():
        return None

    monkeypatch.setattr(inference_routes, "_reap_exited_workers", reaped)

    def slots(model):
        return asyncio.run(llama_compat.llama_props(model, current_subject = "u"))["total_slots"]

    assert slots("unsloth/B-GGUF:Q4_K_M") == 8
    assert slots("unsloth/A-GGUF:Q4_K_M") == 1
    assert slots(None) == 1

    from hub.services.models import account_access

    member = AccountContext("a" * 32, "alice")
    kept.account = member.account_id
    monkeypatch.setattr(account_access, "resident_hidden", lambda *args: True)
    assert run_as(member, slots, "unsloth/B-GGUF:Q4_K_M") == 8


def test_a_new_run_never_shows_another_accounts_log(monkeypatch):
    backend = _orchestrator(monkeypatch, lambda params: {"results": {}})
    alice, bob = AccountContext("alice-id", "alice"), AccountContext("bob-id", "bob")
    backend.release(backend.try_begin(alice))
    seq = backend.try_begin(alice)
    backend._append_log("stdout", "alice's score")
    backend.finish(op_seq = seq)

    refused = backend.try_begin(bob)
    assert backend.get_logs_since(0)[0] == []
    # Refused before it started: the log goes back with its owner.
    backend.release(refused)
    assert backend._result_account == alice
    assert [e["line"] for e in backend.get_logs_since(0)[0]] == ["alice's score"]


def test_two_graph_exports_do_not_share_a_theme():
    from concurrent.futures import ThreadPoolExecutor

    import matplotlib.pyplot as plt
    from core.benchmark import graph

    both_in = threading.Barrier(2)
    seen = {}

    def draw(runs, metric_name, width, height, theme):
        # Wait for the other render: without the lock both are in here, one theme over the other.
        try:
            both_in.wait(timeout = 0.5)
        except threading.BrokenBarrierError:
            pass
        else:
            seen["overlap"] = True
        seen[theme] = plt.rcParams["axes.facecolor"]
        return plt.subplots(figsize = (width, height))

    with ThreadPoolExecutor(2) as pool:
        renders = [
            pool.submit(graph._render_chart, draw, [], "acc", 2, 2, theme)
            for theme in ("ggplot", "classic")
        ]
        assert all(r.result().startswith(b"\x89PNG") for r in renders)
    assert seen == {"ggplot": "#E5E5E5", "classic": "w"}


def test_delete_eval_retains_history_for_retry_after_output_failure(monkeypatch, tmp_path):
    import asyncio
    import shutil

    from fastapi import HTTPException
    from storage import studio_db

    folder = tmp_path / "run"
    folder.mkdir()
    results = folder / "results.json"
    results.write_text('{"samples": []}', encoding = "utf-8")
    deleted = []
    monkeypatch.setattr(studio_db, "get_benchmark_run", lambda run_id: {"output_path": str(folder)})
    monkeypatch.setattr(studio_db, "delete_benchmark_run", deleted.append)

    def locked(path):
        assert path == str(folder)
        raise PermissionError("file in use")

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "rmtree", locked)
        with pytest.raises(HTTPException) as exc:
            asyncio.run(benchmark_routes.delete_benchmark_run("run"))
        assert exc.value.status_code == 500
        assert deleted == []
        assert results.exists()

    response = asyncio.run(benchmark_routes.delete_benchmark_run("run"))
    assert response.success
    assert deleted == ["run"]
    assert not folder.exists()


def test_delete_eval_with_already_removed_output(monkeypatch, tmp_path):
    import asyncio

    from storage import studio_db

    deleted = []
    monkeypatch.setattr(
        studio_db, "get_benchmark_run", lambda run_id: {"output_path": str(tmp_path / "missing")}
    )
    monkeypatch.setattr(studio_db, "delete_benchmark_run", deleted.append)
    response = asyncio.run(benchmark_routes.delete_benchmark_run("run"))
    assert response.success
    assert deleted == ["run"]


def test_task_cache_retries_after_discovery_failure(monkeypatch):
    import asyncio

    attempts = 0

    def get_manager():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("task index temporarily unavailable")
        return SimpleNamespace(all_tasks = ["extra_task", "tag"], all_tags = ["tag"])

    monkeypatch.setattr(benchmark_routes, "_lm_eval_available", True)
    monkeypatch.setattr(benchmark_routes, "_get_task_manager", get_manager)
    monkeypatch.setattr(benchmark_routes, "_task_cache", None)
    first = asyncio.run(benchmark_routes.list_benchmark_tasks())
    assert [t.id for t in first.tasks] == [t.id for t in benchmark_routes._CURATED_TASKS]
    second = asyncio.run(benchmark_routes.list_benchmark_tasks())
    assert "extra_task" in [t.id for t in second.tasks]
    assert benchmark_routes._is_registered_task("extra_task")
    assert not benchmark_routes._is_registered_task("tag")
    assert attempts == 2


def test_copa_history_recovers_only_matching_questions(monkeypatch, tmp_path):
    from storage import studio_db

    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    run = "benchmark_copa_20261229_101112_abcd12"
    dest = tmp_path / "outputs" / "evals" / run
    dest.mkdir(parents = True)
    studio_db.insert_benchmark_run(run, "copa", "m.gguf", [], 3, str(dest))
    old = ["cause", "A demo therefore ...\n\nIt rained therefore", "cause"]
    studio_db.insert_benchmark_samples(
        run,
        [
            dict(doc_id = i, question = q, target = "yes", response = "no", score = 0.0)
            for i, q in enumerate(old)
        ],
    )

    def questions():
        rows = studio_db.get_benchmark_run_detail(run)["samples"]
        assert all(r["score"] == 0.0 and r["response"] == "no" for r in rows)
        return [r["question"] for r in rows]

    # Missing or truncated artifacts still leave the saved effect prompt usable.
    partial = ["cause", "It rained therefore", "cause"]
    assert questions() == partial
    path = dest / "results.json"
    path.write_text("{")
    assert questions() == partial
    raw = [
        dict(doc_id = 2, target = "different", arguments = [["Wrong item because", "x"]]),
        dict(doc_id = 0, target = " yes", arguments = [["Demo\n\nIt froze because", "x"]]),
    ]
    path.write_text(json.dumps({"samples": {"copa": raw}}))
    assert questions() == ["It froze because", "It rained therefore", "cause"]
    assert [r["question"] for r in studio_db.get_benchmark_samples(run)] == old


def test_late_stop_does_not_cancel_a_replacement_eval(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from auth.authentication import get_current_subject

    backend = _orchestrator(monkeypatch, lambda params: {})
    monkeypatch.setattr(benchmark_routes, "get_benchmark_backend", lambda: backend)
    app = FastAPI()
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.include_router(benchmark_routes.router)
    client = TestClient(app)

    assert backend.try_begin(run_token = "first") is not None
    assert client.post("/cancel?run_token=first").json()["details"]["cancelled"]
    assert backend.try_begin(run_token = "next") is not None
    assert not client.post("/cancel?run_token=first").json()["details"]["cancelled"]
    assert backend.is_active()
    assert client.post("/cancel?run_token=next").json()["details"]["cancelled"]
    assert backend.try_begin() is not None
    assert client.post("/cancel").json()["details"]["cancelled"]
