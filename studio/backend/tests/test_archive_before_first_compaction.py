# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A chat close to its first compaction has its turns embedded in the idle gap before it, not in front of the answer."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_conversation_archive import _save_thread, _turn  # noqa: E402
from test_length_truncated_reasoning_continuation import (  # noqa: E402
    _WEB_SEARCH_TOOL,
    _done,
    _finish,
    _make_backend,
    _sse,
)

from core.rag import conversation_archive as archive  # noqa: E402
from core.rag import embeddings, store  # noqa: E402

WINDOW = 4096
LINE = WINDOW * 3 // 4


def _words(messages) -> int:
    return sum(len(str(m.get("content") or "").split()) for m in messages)


@pytest.fixture
def conn(rag_home, rag_conn, stub_embeddings, monkeypatch):
    monkeypatch.setattr(archive, "_EARLY_SETTLE_S", 0.0, raising = False)
    monkeypatch.setattr(embeddings, "warm_if_cheap", lambda *_args: True, raising = False)
    archive._noted_branches.clear()
    archive._vector_cache.clear()
    yield rag_conn
    archive._noted_branches.clear()
    _end_gap()
    archive._vector_cache.clear()


@pytest.fixture
def encoded(monkeypatch):
    """Every text sent to the embedder, with the thread that sent it."""
    seen: list[tuple[str, str]] = []
    real = embeddings.encode_with_identity

    def encode(texts, **kwargs):
        seen.extend((threading.current_thread().name, text) for text in texts)
        return real(texts, **kwargs)

    monkeypatch.setattr(embeddings, "encode_with_identity", encode)
    return seen


def _end_gap():
    worker = archive._prewarm_worker
    if worker is not None:
        worker.join(20)
        assert not worker.is_alive()


def _chat(words: int) -> list[dict]:
    """Whole turns of about 200 words."""
    turns = []
    for index in range(words // 200):
        answer = " ".join(f"fact{index}x{n}" for n in range(190))
        turns += _turn(f"question {index} about part {index} of the plan", answer)
    return turns


def _ask(
    monkeypatch,
    thread_id,
    messages,
    tools = False,
    posted = None,
    **kwargs,
):
    """One request through the real llama.cpp path; ``posted`` runs when llama-server gets it."""
    stream = [_sse({"content": "Noted."}), _finish("stop"), _done()]
    backend = _make_backend(monkeypatch, [stream], [])
    backend._effective_context_length = WINDOW
    monkeypatch.setattr(
        backend, "_count_prompt", lambda messages, *_args, **_kwargs: _words(messages)
    )
    inner = backend._stream_with_retry

    def stream_with_retry(*args, **kw):
        if posted is not None:
            posted()
        return inner(*args, **kw)

    monkeypatch.setattr(backend, "_stream_with_retry", stream_with_retry)
    kwargs = {"context_overflow": "truncate_oldest", "thread_id": thread_id, **kwargs}
    if tools:
        run = backend.generate_chat_completion_with_tools(
            messages = messages, tools = [_WEB_SEARCH_TOOL], max_tool_iterations = 3, **kwargs
        )
    else:
        run = backend.generate_chat_completion(messages = messages, **kwargs)
    events = list(run)
    return [e for e in events if isinstance(e, dict) and e.get("type") == "context_truncated"]


def _next_question(turns, text = "And what comes after all of that?"):
    return [*turns, {"role": "user", "content": text}]


def _rows(conn, thread_id):
    scope = store.conversation_archive_scope(thread_id)
    documents = conn.execute(
        "SELECT sha256, archive_ordinal, archive_messages, embedding_model FROM documents"
        " WHERE scope = ? ORDER BY archive_ordinal, sha256",
        (scope,),
    ).fetchall()
    chunks = conn.execute(
        "SELECT chunk_index, text FROM chunks WHERE document_id IN"
        " (SELECT id FROM documents WHERE scope = ?) ORDER BY text, chunk_index",
        (scope,),
    ).fetchall()
    return [tuple(row) for row in documents], [tuple(row) for row in chunks]


@pytest.mark.parametrize("tools", [False, True])
def test_the_first_compaction_embeds_almost_nothing_after_an_idle_gap(
    conn, encoded, monkeypatch, tools
):
    thread_id = f"near-{tools}"
    turns = _chat(LINE)
    near = turns[: -2 * 3]
    _save_thread(thread_id, turns)
    assert LINE * 3 // 4 < _words(_next_question(near)) < LINE

    assert _ask(monkeypatch, thread_id, _next_question(near), tools) == []
    _end_gap()
    assert encoded and {name for name, _ in encoded} == {"archive-prewarm"}
    encoded.clear()

    before_post: list = []
    cut = _ask(
        monkeypatch,
        thread_id,
        _next_question(turns + _chat(400)),
        tools,
        posted = lambda: before_post.extend(encoded),
    )
    assert cut and cut[0]["archived_messages"] > 0
    ahead = {f"fact{index}x0" for index in range(len(near) // 2)}
    late = [text for _, text in before_post if any(word in text.split() for word in ahead)]
    assert late == []


def test_a_warmed_first_compaction_archives_and_recalls_the_same(conn, encoded, monkeypatch):
    turns = _chat(LINE)
    question = _next_question(turns + _chat(400), "What was fact3x7 about?")
    for thread_id, warmed in (("cold", False), ("warm", True)):
        _save_thread(thread_id, turns)
        archive._vector_cache.clear()
        if warmed:
            assert _ask(monkeypatch, thread_id, _next_question(turns[:-6])) == []
            _end_gap()
        encoded.clear()
        _ask(monkeypatch, thread_id, question)
        assert any(name != "archive-prewarm" for name, _ in encoded)
        _end_gap()
    assert _rows(conn, "cold") == _rows(conn, "warm")
    assert _rows(conn, "cold")[0]
    cold, warm = (
        archive.recall(thread_id, "fact3x7", branch_messages = question)
        for thread_id in ("cold", "warm")
    )
    assert cold[0] and cold[0] == warm[0]


@pytest.mark.parametrize("tools", [False, True])
@pytest.mark.parametrize("case", ["far", "unsaved", "no thread", "no compaction"])
def test_other_chats_never_touch_the_embedder(conn, monkeypatch, tools, case):
    touched = []
    for name in (
        "encode_with_identity",
        "encode",
        "token_counter",
        "chunk_tokens",
        "warm",
        "warm_if_cheap",
    ):
        monkeypatch.setattr(
            embeddings, name, lambda *_a, _n = name, **_k: touched.append(_n), raising = False
        )
    turns = _chat(LINE // 2 if case == "far" else LINE - 600)
    if case != "unsaved":
        _save_thread("other", turns)
    kwargs = {"context_overflow": None} if case == "no compaction" else {}
    thread_id = None if case == "no thread" else "other"
    assert _ask(monkeypatch, thread_id, _next_question(turns), tools, **kwargs) == []
    assert not archive._noted_branches
    _end_gap()
    assert touched == []


def test_the_note_follows_the_users_own_compaction_point(conn, monkeypatch):
    turns = _chat(LINE // 2)
    _save_thread("percent", turns)
    noted = []
    monkeypatch.setattr(archive, "note_branch", lambda *args, **_k: noted.append(args[0]))
    assert _ask(monkeypatch, "percent", _next_question(turns)) == []
    assert noted == []
    assert _ask(monkeypatch, "percent", _next_question(turns), compaction_percent = 45) == []
    assert noted == ["percent"]


def test_a_quick_tool_call_is_not_an_idle_gap(conn, encoded, monkeypatch):
    """Between two rounds of a tool loop the early worker has not started to embed yet."""
    monkeypatch.setattr(archive, "_EARLY_SETTLE_S", 5.0)
    turns = _chat(LINE - 600)
    _save_thread("loop", turns)
    archive.note_branch("loop", turns, early = True)
    with archive.inference_running():
        pass
    started = time.monotonic()
    with archive.inference_running():
        assert time.monotonic() - started < 2.0
        assert encoded == []
        # Still queued for a real gap.
        assert [key[1] for key in archive._noted_branches] == ["loop"]
        archive._noted_branches.clear()


def test_nobody_waits_for_the_embedder_to_load(conn, encoded, monkeypatch):
    loading, loaded = threading.Event(), threading.Event()

    def slow_load(*_args):
        loading.set()
        return loaded.wait(20)

    monkeypatch.setattr(embeddings, "warm_if_cheap", slow_load)
    turns = _chat(LINE - 600)
    _save_thread("loads", turns)
    archive.note_branch("loads", turns, early = True)
    archive._start_prewarm()
    assert loading.wait(20)
    started = time.monotonic()
    with archive.inference_running():
        waited = time.monotonic() - started
        loaded.set()
        _end_gap()
        # The load ended during the reply: nothing is embedded beside it.
        assert encoded == []
        archive._noted_branches.clear()
    assert waited < 5.0


def test_an_embedder_that_costs_the_user_something_waits_for_the_compaction(
    conn, encoded, monkeypatch
):
    monkeypatch.setattr(embeddings, "warm_if_cheap", lambda *_args: False)
    turns = _chat(LINE - 600)
    _save_thread("costly", turns)
    archive.note_branch("costly", turns, early = True)
    archive._start_prewarm()
    _end_gap()
    assert encoded == [] and not archive._noted_branches
    # Turns a compaction already evicted are embedded as before.
    archive.note_branch("costly", turns)
    archive._start_prewarm()
    _end_gap()
    assert encoded


def test_an_early_note_does_not_replace_the_note_of_a_compaction(conn):
    turns = _chat(LINE - 600)
    archive.note_branch("both", turns)
    archive.note_branch("both", turns[-2:], early = True)
    assert [len(job[2]) for job in archive._noted_branches.values()] == [len(turns)]
    archive.note_branch("both", turns[-4:])
    assert [len(job[2]) for job in archive._noted_branches.values()] == [4]


@pytest.fixture
def cold_embedder(tmp_path, monkeypatch):
    """A local sentence-transformers model on CPU that nothing has loaded; records its loads."""
    from core.rag import config
    from utils import host_memory

    folder = tmp_path / "embedder"
    folder.mkdir()
    (folder / "model.safetensors").write_bytes(b"x")
    loads = []
    monkeypatch.setattr(config, "effective_embedding_model", lambda: str(folder))
    monkeypatch.setattr(config, "embed_device_preference", lambda: "auto")
    monkeypatch.setattr(host_memory, "usable_host_ram_mib", lambda: 8192)
    monkeypatch.setattr(embeddings, "backend_is_loaded", lambda model_name = None: False)
    monkeypatch.setattr(embeddings, "_identity_backend_is_llama", lambda name: False)
    monkeypatch.setattr(embeddings, "find_spec", lambda name: object())
    monkeypatch.setattr(embeddings, "_import_st_in_background", lambda _cancelled: True)
    monkeypatch.setattr(embeddings, "warm", loads.append)
    return loads


def test_a_cold_embedder_is_loaded_early_when_it_is_cheap(cold_embedder):
    from core.rag import config
    assert embeddings.warm_if_cheap() is True
    assert cold_embedder == [config.effective_embedding_model()]


@pytest.mark.parametrize(
    "case",
    [
        "little RAM",
        "unknown RAM",
        "on the GPU",
        "not downloaded",
        "remote",
        "lost import",
        "llama GPU",
    ],
)
def test_a_cold_embedder_is_left_alone_when_it_is_not(cold_embedder, monkeypatch, case):
    from core.rag import config
    from core.rag.embed_llama_server import LlamaServerBackend
    from utils import hardware, host_memory

    if case in ("little RAM", "unknown RAM"):
        free = 3000 if case == "little RAM" else None
        monkeypatch.setattr(host_memory, "usable_host_ram_mib", lambda: free)
    elif case == "on the GPU":
        monkeypatch.setattr(config, "embed_device_preference", lambda: "gpu")
    elif case == "not downloaded":
        monkeypatch.setattr(config, "effective_embedding_model", lambda: "unsloth/never-downloaded")
    elif case == "remote":
        remote = f"{config.CONNECTION_MODEL_PREFIX}openai/embedder"
        monkeypatch.setattr(config, "effective_embedding_model", lambda: remote)
        monkeypatch.setattr(embeddings, "backend_is_loaded", lambda model_name = None: True)
    elif case == "lost import":
        monkeypatch.setattr(embeddings, "_import_st_in_background", lambda _cancelled: False)
    else:
        weights = config.effective_embedding_model() + "/model.safetensors"
        monkeypatch.setattr(embeddings, "_identity_backend_is_llama", lambda name: True)
        monkeypatch.setattr(
            LlamaServerBackend, "cached_model_path", staticmethod(lambda m: weights)
        )
        monkeypatch.setattr(LlamaServerBackend, "_gpu_available", staticmethod(lambda: False))
        monkeypatch.setattr(hardware, "is_apple_silicon", lambda: False)
        assert embeddings.warm_if_cheap() is True
        cold_embedder.clear()
        monkeypatch.setattr(LlamaServerBackend, "_gpu_available", staticmethod(lambda: True))
    assert embeddings.warm_if_cheap() is False
    assert cold_embedder == []


@pytest.mark.parametrize("stop_at", [None, "transformers.modeling_utils"])
def test_the_early_import_ends_at_the_next_step(monkeypatch, stop_at):
    """The user came back during the import: only the step in flight is finished."""
    from utils import torch_warmup

    monkeypatch.setattr(torch_warmup, "_media_import_claimed", False)
    monkeypatch.setattr(torch_warmup, "_heal_kernels_conflict", lambda _log: None)
    monkeypatch.setattr(torch_warmup, "join_background_warm", lambda timeout = None: True)
    monkeypatch.setattr(torch_warmup, "gate_torch_stack_import", lambda *_args: True)
    monkeypatch.setattr(embeddings, "_install_torchao_stub_once", lambda: None)
    imported = []

    def import_module(name):
        # A diffusers load waits on this lock.
        assert torch_warmup._media_import_lock.locked()
        imported.append(name)

    monkeypatch.setattr(embeddings, "import_module", import_module)
    done = embeddings._import_st_in_background(lambda: stop_at in imported)
    assert done is (stop_at is None)
    assert len(imported) == (2 if stop_at is None else 1)
    assert not torch_warmup._media_import_lock.locked()
