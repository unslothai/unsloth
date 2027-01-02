# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import time
from types import SimpleNamespace

import httpx
import pytest

from core.rag import reranker
from routes import settings as settings_routes
from storage import studio_db
from utils import hf_cache_settings, reranker_settings


@pytest.fixture(autouse = True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    monkeypatch.setattr(hf_cache_settings, "active_hf_hub_cache", lambda: str(tmp_path / "hub"))
    monkeypatch.setattr(settings_routes, "_llama_runtime_available", lambda: True)
    reranker.release()
    yield
    reranker.release()


@pytest.fixture
def model(tmp_path):
    repo = tmp_path / "hub" / f"models--{reranker.RERANK_REPO.replace('/', '--')}"
    snapshot = repo / "snapshots" / "abc"
    snapshot.mkdir(parents = True)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text("abc")
    path = snapshot / reranker.model_file()
    path.write_bytes(b"GGUF")
    return path


class _Server:
    def __init__(self, monkeypatch):
        self.score = len
        self.alive = False
        self.starts = 0
        self.kills = 0
        self.ranked: list[dict] = []
        cls = reranker._RerankServer
        monkeypatch.setattr(cls, "_current", lambda s, model_name = None: self.alive)
        monkeypatch.setattr(cls, "_process_alive", lambda s: self.alive)
        monkeypatch.setattr(cls, "_spawn", lambda s, model_name = None: self._start())
        monkeypatch.setattr(cls, "_kill_process", lambda s: self._kill())
        monkeypatch.setattr(cls, "_server_exited", lambda s: not self.alive)
        real_init = cls.__init__

        def init(backend):
            real_init(backend)
            backend._client = httpx.Client(transport = httpx.MockTransport(self._handle))
            backend._port = 1

        monkeypatch.setattr(cls, "__init__", init)

    def _start(self):
        self.starts += 1
        self.alive = True

    def _kill(self):
        self.kills += self.alive
        self.alive = False

    def _handle(self, request):
        body = json.loads(request.content)
        if request.url.path == "/tokenize":
            return httpx.Response(200, json = {"tokens": [ord(c) for c in body["content"]]})
        if request.url.path == "/detokenize":
            return httpx.Response(200, json = {"content": "".join(map(chr, body["tokens"]))})
        self.ranked.append(body)
        results = [
            {"index": i, "relevance_score": self.score(text)}
            for i, text in enumerate(body["documents"])
        ]
        results.sort(key = lambda r: r["relevance_score"], reverse = True)
        return httpx.Response(200, json = {"results": results})


@pytest.fixture
def server(monkeypatch, model):
    reranker_settings.set_reranker_enabled(True)
    return _Server(monkeypatch)


def _put(enabled):
    return settings_routes.update_reranker(
        settings_routes.RerankerPayload(enabled = enabled), current_subject = "owner"
    )


def test_its_file_is_not_offered_for_chat():
    from utils.hidden_models import is_hidden_model
    assert is_hidden_model(reranker.RERANK_REPO)


def test_it_loads_only_when_on_and_downloaded(monkeypatch):
    server = _Server(monkeypatch)
    assert reranker.rerank("q", ["a"]) is None
    response = _put(True)
    assert (response.enabled, response.downloaded) == (True, False)
    assert reranker.rerank("q", ["a"]) is None
    assert server.starts == 0


def test_long_texts_are_clipped_and_scores_keep_the_order_of_the_texts(server):
    assert reranker.rerank("x" * 5000 + "?", ["aa", "y" * 5000, "a"]) == [
        2,
        reranker._TEXT_TOKENS,
        1,
    ]
    assert server.ranked[0]["query"].endswith("?")
    assert len(server.ranked[0]["query"]) == reranker._QUERY_TOKENS
    _put(False)
    assert not server.alive


def test_a_slow_machine_scores_the_first_passages_and_keeps_the_rest_below(monkeypatch, server):
    clock = [time.monotonic()]
    fake = SimpleNamespace(monotonic = lambda: clock[0], sleep = time.sleep)
    monkeypatch.setattr(reranker, "time", fake)

    def slow(text):
        clock[0] += 1.0
        return len(text)

    server.score = slow
    scores = reranker.rerank("q", ["a" * n for n in range(1, 21)])
    scored = sum(len(r["documents"]) for r in server.ranked)
    assert scored == 8
    assert scores[:8] == [float(n) for n in range(1, 9)]
    assert scores[8:] == sorted(scores[8:], reverse = True) and max(scores[8:]) < min(scores[:8])


def test_reranker_reuses_its_resolved_model_on_cpu_retry(monkeypatch, model, request):
    backend = reranker._RerankServer()
    request.addfinalizer(backend._shutdown)
    monkeypatch.setattr(backend, "_resolve_binary", lambda: "llama-server")
    monkeypatch.setattr(backend, "_use_gpu", lambda: not backend._force_cpu)
    monkeypatch.setattr(reranker.config, "embed_device_requires_gpu", lambda: False)
    starts = []

    def start(self, use_gpu, binary, model_path):
        starts.append((use_gpu, model_path))
        self._on_gpu = use_gpu
        if use_gpu:
            raise RuntimeError("GPU start failed")

    monkeypatch.setattr(reranker.LlamaServerBackend, "_spawn_once", start)
    backend._spawn()
    backend._spawn()
    assert starts == [(True, str(model)), (False, str(model)), (False, str(model))]


def test_a_dead_server_is_restarted_then_moved_to_the_cpu(monkeypatch, server):
    crashes = iter([True, True, False])

    def crash(text):
        if next(crashes):
            server.alive = False
            raise httpx.ReadError("gone")
        return 1.0

    server.score = crash
    fell_back = []
    monkeypatch.setattr(
        reranker._RerankServer, "_fall_back_to_cpu", lambda s: fell_back.append(1) or True
    )
    assert reranker.rerank("q", ["a"]) == [1.0]
    assert (server.starts, fell_back) == (3, [1])


def test_a_failed_start_pauses_instead_of_delaying_every_question(monkeypatch, server):
    starts = []

    def fail(backend, model_name = None):
        starts.append(1)
        raise RuntimeError("no")

    monkeypatch.setattr(reranker._RerankServer, "_spawn", fail)
    assert reranker.rerank("q", ["a"]) is None
    assert reranker.rerank("q", ["a"]) is None
    assert starts == [1]


def test_a_request_past_the_limit_stops_the_server_and_pauses(server):
    assert reranker.rerank("q", ["a"]) == [1.0]

    def hang(text):
        raise httpx.ReadTimeout("slow")

    server.score = hang
    assert reranker.rerank("q", ["b"]) is None
    assert server.kills == 1
    server.score = len
    assert reranker.rerank("q", ["b"]) is None


def test_a_request_given_up_on_stays_counted_as_work_on_the_card(monkeypatch, server):
    noted = []
    monkeypatch.setattr(reranker.gpu_stop, "begin_work", lambda pid: noted.append("begin"))
    monkeypatch.setattr(reranker.gpu_stop, "end_work", lambda pid: noted.append("end"))
    assert reranker.rerank("q", ["a"]) == [1.0]
    assert noted == ["begin", "end"]

    def hang(text):
        raise httpx.ReadTimeout("slow")

    server.score = hang
    assert reranker.rerank("q", ["b"]) is None
    assert noted == ["begin", "end", "begin"]


def test_a_failed_pass_is_not_followed_by_another(monkeypatch):
    from core.rag import retrieval, tool

    asked = []
    monkeypatch.setattr(reranker, "enabled", lambda: True)
    monkeypatch.setattr(reranker, "rerank", lambda q, texts, share = 1.0: asked.append(q))
    monkeypatch.setattr(tool, "store_rows", lambda conn, hits: {})
    hits = [retrieval.Hit("a", 1.0), retrieval.Hit("b", 0.5)]
    assert tool._reranked(None, "how long?", hits, ["the kettle"]) is hits
    assert asked == ["how long?"]


def test_idle_unloads_and_the_next_question_reloads(monkeypatch, server):
    monkeypatch.setattr(reranker, "IDLE_S", 0.05)
    reranker.rerank("q", ["a"])
    deadline = time.monotonic() + 5
    while server.alive and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not server.alive
    monkeypatch.setattr(reranker, "IDLE_S", 300)
    assert reranker.rerank("q", ["b"]) == [1.0]
    assert server.starts == 2
