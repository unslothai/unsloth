# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Optional reranker for document search: off by default, cache-only, bounded, and None on every failure."""

import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import httpx
import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from fastapi import HTTPException

from core.rag import config, reranker
from core.rag.embed_llama_server import LlamaServerBackend
from routes import settings as settings_routes
from storage import studio_db
from utils import hf_cache_settings
from utils import reranker_settings as rs
from utils.account_context import AccountContext, bind_account, reset_account

ALICE = AccountContext("a" * 32, "alice")


@pytest.fixture(autouse = True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    monkeypatch.setattr(hf_cache_settings, "active_hf_hub_cache", lambda: str(tmp_path / "hub"))
    monkeypatch.setattr(settings_routes, "_llama_runtime_available", lambda: True)
    rs.forget_cached_reranker_enabled()
    reranker.release()
    yield
    reranker.release()
    rs.forget_cached_reranker_enabled()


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
    """Stands in for llama-server behind the reranker's HTTP client."""

    def __init__(
        self,
        monkeypatch,
        score = len,
    ):
        self.score = score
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
    rs.set_reranker_enabled(True)
    return _Server(monkeypatch)


def _put(enabled):
    return settings_routes.update_reranker(
        settings_routes.RerankerPayload(enabled = enabled), current_subject = "owner"
    )


def test_its_file_is_managed_in_the_hub_but_never_offered_for_chat():
    from routes.models import hidden_model_matchers
    from utils.hidden_models import is_hidden_model, is_selected_embedder

    assert is_hidden_model(reranker.RERANK_REPO)
    assert is_hidden_model(f"/hub/models--{reranker.RERANK_REPO.replace('/', '--')}/snapshots/abc")
    assert is_selected_embedder(reranker.RERANK_REPO)
    assert reranker.RERANK_REPO.lower() in hidden_model_matchers()[1]
    assert not is_hidden_model("someone/bge-reranker-v2-m3-chat-GGUF")


def test_off_by_default_and_never_loads(monkeypatch, model):
    server = _Server(monkeypatch)
    assert reranker.enabled() is False
    assert reranker.rerank("q", ["a", "b"]) is None
    assert server.starts == 0


def test_on_without_the_file_stays_off_and_never_downloads(monkeypatch):
    server = _Server(monkeypatch)
    response = _put(True)
    assert (response.enabled, response.downloaded) == (True, False)
    assert response.file == "bge-reranker-v2-m3-Q4_K_M.gguf"
    assert response.size_bytes == 438376864
    assert reranker.enabled() is False
    assert reranker.rerank("q", ["a"]) is None
    assert server.starts == 0


def test_a_finished_download_turns_it_on(model):
    response = _put(True)
    assert (response.enabled, response.downloaded) == (True, True)
    assert reranker.enabled() is True


def test_the_choice_is_installation_wide(model):
    _put(True)
    token = bind_account(ALICE)
    try:
        assert reranker.enabled() is True
    finally:
        reset_account(token)


def test_turning_on_needs_llama_cpp(monkeypatch, model):
    monkeypatch.setattr(settings_routes, "_llama_runtime_available", lambda: False)
    with pytest.raises(HTTPException) as exc:
        _put(True)
    assert exc.value.status_code == 409
    assert reranker.enabled() is False


def test_scores_come_back_in_the_order_of_the_texts(server):
    assert reranker.rerank("q", ["aa", "aaaa", "a"]) == [2.0, 4.0, 1.0]
    assert reranker.rerank("q", []) == []
    assert server.starts == 1


def test_turning_it_off_unloads(server):
    reranker.rerank("q", ["a"])
    assert reranker.loaded() is True
    _put(False)
    assert server.kills == 1
    assert reranker.loaded() is False
    assert reranker.rerank("q", ["a"]) is None
    assert server.starts == 1


def test_long_texts_are_clipped_keeping_the_end_of_the_query(server):
    reranker.rerank("x" * 5000 + "?", ["y" * 5000, "short"])
    sent = server.ranked[0]
    assert len(sent["query"]) == reranker._QUERY_TOKENS and sent["query"].endswith("?")
    assert [len(d) for d in sent["documents"]] == [reranker._TEXT_TOKENS, 5]
    assert reranker._QUERY_TOKENS + reranker._TEXT_TOKENS < reranker._SLOT_TOKENS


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


@pytest.mark.parametrize("bad", ["nan", None])
def test_a_useless_score_keeps_the_search_order(server, bad):
    server.score = lambda text: bad
    assert reranker.rerank("q", ["a", "b"]) is None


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
    _put(False)
    _put(True)
    assert reranker.rerank("q", ["a"]) is None
    assert starts == [1, 1]


def test_a_refused_input_does_not_pause(monkeypatch, server):
    def refuse(text):
        raise httpx.HTTPStatusError(
            "400", request = httpx.Request("POST", "http://x"), response = httpx.Response(400)
        )

    server.score = refuse
    assert reranker.rerank("q", ["a"]) is None
    server.score = len
    assert reranker.rerank("q", ["a"]) == [1.0]


def test_a_slow_load_returns_in_time_and_serves_the_next_question(monkeypatch, server):
    ready = threading.Event()

    def slow_start(backend, model_name = None):
        ready.wait(10)
        server._start()

    monkeypatch.setattr(reranker._RerankServer, "_spawn", slow_start)
    monkeypatch.setattr(reranker, "TIME_LIMIT_S", 0.2)
    began = time.monotonic()
    assert reranker.rerank("q", ["a"]) is None
    assert time.monotonic() - began < 5
    ready.set()
    monkeypatch.setattr(reranker, "TIME_LIMIT_S", 10)
    assert reranker.rerank("q", ["a"]) == [1.0]
    assert server.starts == 1


def test_a_request_past_the_limit_stops_the_server_and_pauses(server):
    assert reranker.rerank("q", ["a"]) == [1.0]

    def hang(text):
        raise httpx.ReadTimeout("slow")

    server.score = hang
    assert reranker.rerank("q", ["b"]) is None
    assert server.kills == 1
    server.score = len
    assert reranker.rerank("q", ["b"]) is None


def test_concurrent_chats_share_one_server(server):
    out = []
    threads = [
        threading.Thread(target = lambda n = n: out.append((n, reranker.rerank("q", ["a" * n]))))
        for n in range(1, 9)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(out) == [(n, [float(n)]) for n in range(1, 9)]
    assert server.starts == 1


def test_idle_unloads_and_the_next_question_reloads(monkeypatch, server):
    monkeypatch.setattr(reranker, "IDLE_S", 0.05)
    reranker.rerank("q", ["a"])
    deadline = time.monotonic() + 5
    while server.alive and time.monotonic() < deadline:
        time.sleep(0.01)
    assert reranker.loaded() is False
    monkeypatch.setattr(reranker, "IDLE_S", 300)
    assert reranker.rerank("q", ["b"]) == [1.0]
    assert server.starts == 2


def test_searching_twice_for_one_question_scores_it_once(server):
    for _ in range(2):
        assert reranker.rerank("q", ["a", "bb"]) == [1.0, 2.0]
    assert len(server.ranked) == 1
    reranker.rerank("other", ["a", "bb"])
    assert len(server.ranked) == 2


def test_the_command_line_fits_the_clipped_pairs(monkeypatch):
    backend = reranker._RerankServer()
    cmd = backend._build_cmd("llama-server", "m.gguf", 9, use_gpu = False)
    value = lambda flag: int(cmd[cmd.index(flag) + 1])
    assert "--reranking" in cmd and "--embedding" not in cmd
    assert value("-c") == value("-np") * reranker._SLOT_TOKENS
    assert value("-ub") >= reranker._SLOT_TOKENS
    assert value("-ngl") == 0
    # The embedder's fixed port is taken while it runs.
    monkeypatch.setattr(config, "EMBED_PORT", 4321)
    monkeypatch.setattr(LlamaServerBackend, "_find_free_port", staticmethod(lambda: 5555))
    assert backend._pick_port() == 5555
    assert LlamaServerBackend()._pick_port() == 4321
