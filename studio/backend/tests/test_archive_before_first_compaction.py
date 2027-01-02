# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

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
    monkeypatch.setattr(embeddings, "warm_if_cheap", lambda *_a, **_k: True, raising = False)
    archive._noted_branches.clear()
    archive._vector_cache.clear()
    yield rag_conn
    archive._noted_branches.clear()
    _end_gap()
    archive._vector_cache.clear()


@pytest.fixture
def encoded(monkeypatch):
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
    near = turns = _chat(LINE)
    _save_thread(thread_id, turns)
    assert _words(_next_question(near)) < LINE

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


@pytest.mark.parametrize("tools", [False, True])
def test_a_finished_run_of_the_agent_warms_nothing_up(conn, encoded, monkeypatch, tools):
    from storage import studio_db

    turns = _chat(LINE)
    _save_thread("run", turns)
    studio_db.update_chat_thread("run", {"archived": True})
    assert _ask(monkeypatch, "run", _next_question(turns), tools) == []
    assert not archive._noted_branches
    _end_gap()
    assert encoded == []


def test_a_warmed_first_compaction_archives_and_recalls_the_same(conn, encoded, monkeypatch):
    turns = _chat(LINE)
    question = _next_question(turns + _chat(400), "What was fact3x7 about?")
    for thread_id, warmed in (("cold", False), ("warm", True)):
        _save_thread(thread_id, turns)
        archive._vector_cache.clear()
        if warmed:
            assert _ask(monkeypatch, thread_id, _next_question(turns)) == []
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


@pytest.mark.parametrize(
    "sizes, wanted",
    [
        ([200] * 12, False),
        ([200] * 15, True),
        ([200] * 9 + [700], True),
        ([1600] + [100] * 9, False),
        ([700] + [200] * 9, False),
        ([400, 400, 900], False),
    ],
    ids = [
        "small steps, room for more",
        "small steps, the next one crosses",
        "a large step",
        "a long text first, then short questions",
        "the large step is long ago",
        "large steps, but far away",
    ],
)
@pytest.mark.parametrize("tools", [False, True])
def test_the_work_starts_when_one_more_message_would_cross_the_line(
    conn, monkeypatch, tools, sizes, wanted
):
    turns = []
    for index, size in enumerate(sizes):
        turns += _turn(f"question {index}", " ".join(f"fact{index}x{n}" for n in range(size - 10)))
    _save_thread("grows", turns)
    noted = []
    monkeypatch.setattr(archive, "note_branch", lambda *args, **_k: noted.append(args[0]))
    assert _ask(monkeypatch, "grows", _next_question(turns), tools) == []
    assert noted == (["grows"] if wanted else [])


def test_the_note_follows_the_users_own_compaction_point(conn, monkeypatch):
    turns = _chat(1800)
    _save_thread("percent", turns)
    noted = []
    monkeypatch.setattr(archive, "note_branch", lambda *args, **_k: noted.append(args[0]))
    assert _ask(monkeypatch, "percent", _next_question(turns)) == []
    assert noted == []
    assert _ask(monkeypatch, "percent", _next_question(turns), compaction_percent = 45) == []
    assert noted == ["percent"]


def test_a_quick_tool_call_is_not_an_idle_gap(conn, encoded, monkeypatch):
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
        assert [key[1] for key in archive._noted_branches] == ["loop"]
        archive._noted_branches.clear()


def test_nobody_waits_for_the_embedder_to_load(conn, encoded, monkeypatch):
    loading, loaded = threading.Event(), threading.Event()

    def slow_load(*_args, **_kwargs):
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
        assert encoded == []
        archive._noted_branches.clear()
    assert waited < 5.0


def test_nobody_waits_for_the_load_after_a_compaction_with_little_memory(
    conn, encoded, monkeypatch
):
    loading, loaded = threading.Event(), threading.Event()

    def load(
        *_args,
        any_memory = False,
        **_kwargs,
    ):
        if any_memory:
            loading.set()
            loaded.wait(20)
        return any_memory and not archive._gap_closed()

    monkeypatch.setattr(embeddings, "backend_is_loaded", lambda model_name = None: False)
    monkeypatch.setattr(embeddings, "warm_if_cheap", load)
    turns = _chat(800)
    _save_thread("loads", turns)
    archive.note_branch("loads", turns, evicted = (turns, None, None))
    archive._start_prewarm()
    assert loading.wait(5)
    started = time.monotonic()
    with archive.inference_running():
        waited = time.monotonic() - started
        loaded.set()
        _end_gap()
        assert encoded == []
        assert [key[1] for key in archive._noted_branches] == ["loads"]
    _end_gap()
    assert waited < 5.0 and encoded


def test_a_gap_that_opens_while_the_stopped_worker_still_loads_is_used(conn, encoded, monkeypatch):
    loading, loaded = threading.Event(), threading.Event()

    def slow_load(*_args, **_kwargs):
        loading.set()
        return loaded.wait(20)

    monkeypatch.setattr(embeddings, "warm_if_cheap", slow_load)
    turns = _chat(LINE - 600)
    _save_thread("quick", turns)
    archive.note_branch("quick", turns, early = True)
    archive._start_prewarm()
    assert loading.wait(20)
    first = archive._prewarm_worker
    with archive.inference_running():
        pass
    assert archive._prewarm_worker is first
    loaded.set()
    first.join(20)
    _end_gap()
    assert archive._prewarm_worker is not first
    assert encoded and not archive._noted_branches


@pytest.mark.parametrize("when", ["settle", "load", "batch"])
def test_a_chat_deleted_before_its_batch_is_not_embedded(conn, encoded, monkeypatch, when):
    from storage import studio_db

    turns = _chat(LINE - 600)
    _save_thread("deleted", turns)

    def delete(*_args):
        studio_db.delete_chat_threads(["deleted"])
        return True

    if when == "settle":
        archive.note_branch("deleted", turns, early = True)
        delete()
    elif when == "load":
        monkeypatch.setattr(embeddings, "warm_if_cheap", delete)
    else:
        encode = embeddings.encode_with_identity
        monkeypatch.setattr(
            embeddings, "encode_with_identity", lambda *a, **k: (encode(*a, **k), delete())[0]
        )
    archive.note_branch("deleted", turns, early = True)
    archive._start_prewarm()
    _end_gap()
    assert len(encoded) == (1 if when == "batch" else 0)
    assert not archive._noted_branches
    assert _rows(conn, "deleted") == ([], [])


@pytest.mark.parametrize(
    "seconds, early, chunks",
    [(0.05, True, 12), (0.5, False, 12), (0.5, True, 2)],
    ids = ["quick", "slow, after a compaction", "slow, before the first one"],
)
def test_a_new_message_waits_for_one_chunk_at_most(conn, monkeypatch, seconds, early, chunks):
    """Too slow for that: as without the early start."""
    spent, batches = [0.0], []
    clock = SimpleNamespace(monotonic = lambda: time.monotonic() + spent[0], sleep = time.sleep)
    real = embeddings.encode_with_identity

    def encode(texts, **kwargs):
        batches.append(len(texts))
        spent[0] += seconds
        return real(texts, **kwargs)

    monkeypatch.setattr(embeddings, "encode_with_identity", encode)
    monkeypatch.setattr(archive, "time", clock)
    turns = _chat(2400)
    _save_thread("sized", turns)
    archive.note_branch("sized", turns, early = early)
    archive._start_prewarm()
    _end_gap()
    assert batches == [1] * chunks


def test_a_remote_embedder_gets_as_few_requests_as_before(conn, monkeypatch):
    from core.rag import config

    batches = []
    real = embeddings.encode_with_identity
    monkeypatch.setattr(
        embeddings,
        "encode_with_identity",
        lambda texts, **kwargs: (batches.append(len(texts)), real(texts, **kwargs))[1],
    )
    monkeypatch.setattr(config, "is_connection_model", lambda name: True)
    turns = _chat(4000)
    _save_thread("remote", turns)
    archive.note_branch("remote", turns)
    archive._start_prewarm()
    _end_gap()
    assert batches == [16, 4]


def test_the_chat_belongs_to_the_account_that_noted_it(conn, monkeypatch):
    """The worker's thread has no account of its own, and another one may be signed in by then."""
    from utils.account_context import AccountContext, current_account, run_as

    asked = []
    monkeypatch.setattr(archive, "can_archive", lambda _thread: asked.append(current_account()))
    other = AccountContext(account_id = "other", username = "other")
    run_as(other, archive.note_branch, "shared-id", _chat(400), early = True)
    archive._start_prewarm()
    _end_gap()
    assert asked == [other]


def test_an_embedder_that_costs_the_user_something_waits_for_the_compaction(
    conn, encoded, monkeypatch
):
    monkeypatch.setattr(embeddings, "warm_if_cheap", lambda *_a, **_k: False)
    turns = _chat(LINE - 600)
    _save_thread("costly", turns)
    archive.note_branch("costly", turns, early = True)
    archive._start_prewarm()
    _end_gap()
    assert encoded == [] and not archive._noted_branches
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
    from core.rag import config
    from utils import host_memory

    folder = tmp_path / "embedder"
    folder.mkdir()
    (folder / "model.safetensors").write_bytes(b"x")
    loads = []
    monkeypatch.setattr(config, "effective_embedding_model", lambda: str(folder))
    monkeypatch.setattr(config, "embed_device_preference", lambda: "auto")
    monkeypatch.setattr(host_memory, "usable_host_ram_mib", lambda: 8192)
    monkeypatch.setattr(host_memory, "system_available_mib", lambda: 8192)
    monkeypatch.setattr(host_memory, "windows_commit_mib", lambda: (8192, 16384))
    monkeypatch.setattr(embeddings, "backend_is_loaded", lambda model_name = None: False)
    monkeypatch.setattr(embeddings, "_identity_backend_is_llama", lambda name: False)
    monkeypatch.setattr(embeddings, "find_spec", lambda name: object())
    monkeypatch.setattr(embeddings, "_import_st_in_background", lambda _cancelled: True)
    monkeypatch.setattr(embeddings, "warm", loads.append)
    monkeypatch.setattr(
        embeddings, "_st_encode", lambda _texts, *, model_name: loads.append(model_name)
    )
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
        "only the container's RAM known",
        "Windows commit limit",
        "Windows commit unknown",
        "on the GPU",
        "not downloaded",
        "remote",
        "lost import",
        "failed load",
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
    elif case == "only the container's RAM known":
        monkeypatch.setattr(host_memory, "system_available_mib", lambda: None)
    elif case.startswith("Windows"):
        commit = (3000, 16384) if case.endswith("limit") else None
        monkeypatch.setattr(host_memory, "windows_commit_mib", lambda: commit)
        monkeypatch.setattr(embeddings, "sys", SimpleNamespace(platform = "win32"))
    elif case == "failed load":

        def fail(_texts, *, model_name):
            raise RuntimeError("broken weights")

        monkeypatch.setattr(embeddings, "_st_encode", fail)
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
    memory = "RAM" in case or case.startswith("Windows")
    assert embeddings.warm_if_cheap(any_memory = True) is memory
    assert len(cold_embedder) == memory


def test_every_part_of_a_split_gguf_counts(cold_embedder, monkeypatch, tmp_path):
    from core.rag import config
    from core.rag.embed_llama_server import LlamaServerBackend

    from utils import host_memory

    parts = [tmp_path / f"model-0000{index}-of-00002.gguf" for index in (1, 2)]
    parts[0].write_bytes(b"x")
    parts[1].write_bytes(bytes(4 << 20))
    room = embeddings._CHEAP_LOAD_FREE_MIB + 4
    monkeypatch.setattr(host_memory, "usable_host_ram_mib", lambda: room)
    monkeypatch.setattr(config, "embed_device_preference", lambda: "cpu")
    monkeypatch.setattr(embeddings, "_identity_backend_is_llama", lambda name: True)
    monkeypatch.setattr(
        LlamaServerBackend, "cached_model_path", staticmethod(lambda m: str(parts[0]))
    )
    assert embeddings.warm_if_cheap() is False
    parts[1].write_bytes(b"x")
    assert embeddings.warm_if_cheap() is True
    parts[1].unlink()
    assert embeddings.warm_if_cheap() is False


@pytest.mark.parametrize("llama", [False, True])
def test_nothing_is_loaded_after_the_stop(cold_embedder, monkeypatch, llama):
    from core.rag import config
    from core.rag.embed_llama_server import LlamaServerBackend

    if llama:
        weights = config.effective_embedding_model() + "/model.safetensors"
        monkeypatch.setattr(config, "embed_device_preference", lambda: "cpu")
        monkeypatch.setattr(embeddings, "_identity_backend_is_llama", lambda name: True)
        monkeypatch.setattr(
            LlamaServerBackend, "cached_model_path", staticmethod(lambda m: weights)
        )
    assert embeddings.warm_if_cheap(None, lambda: True) is False
    assert cold_embedder == []
    assert embeddings.warm_if_cheap() is True


@pytest.mark.parametrize("policy", ["checkpoint", "rolling"])
@pytest.mark.parametrize("percent", [None, 45, 90])
@pytest.mark.parametrize("sticky", [0, 4])
def test_the_last_count_of_a_fit_that_drops_nothing_is_the_whole_prompt(policy, percent, sticky):
    from core.inference import llama_cpp

    kept = 0
    for words in range(400, WINDOW, 200):
        messages = _next_question(_chat(words))
        count = llama_cpp._LastCount(_words)
        fitted, truncation = llama_cpp._fit_with_instruction_pins(
            messages,
            context_length = WINDOW,
            max_tokens = None,
            count_tokens = count,
            can_reset = True,
            archive_health = {"degraded": False},
            sticky_dropped = sticky,
            keeps_boundary = True,
            context_policy = policy,
            compaction_percent = percent,
        )
        if truncation is None:
            kept += 1
            assert fitted == messages
            assert count.tokens == _words(messages)
    assert kept


@pytest.mark.parametrize("stop_at", [None, "transformers.modeling_utils"])
def test_the_early_import_ends_at_the_next_step(monkeypatch, stop_at):
    from utils import torch_warmup

    monkeypatch.setattr(torch_warmup, "_media_import_claimed", False)
    monkeypatch.setattr(torch_warmup, "_heal_kernels_conflict", lambda _log: None)
    monkeypatch.setattr(torch_warmup, "join_background_warm", lambda timeout = None: True)
    monkeypatch.setattr(torch_warmup, "gate_torch_stack_import", lambda *_args: True)
    monkeypatch.setattr(embeddings, "_install_torchao_stub_once", lambda: None)
    imported = []

    def import_module(name):
        assert torch_warmup._media_import_lock.locked()
        imported.append(name)

    monkeypatch.setattr(embeddings, "import_module", import_module)
    done = embeddings._import_st_in_background(lambda: stop_at in imported)
    assert done is (stop_at is None)
    steps = ["torch", "transformers.modeling_utils", "sentence_transformers"]
    assert imported == (steps if stop_at is None else steps[:2])
    assert not torch_warmup._media_import_lock.locked()


@pytest.fixture
def cold(conn, monkeypatch):
    loads: list[str] = []

    def loading(name):
        real = getattr(embeddings, name)

        def use(*args, **kwargs):
            if not loads:
                loads.append(threading.current_thread().name)
            return real(*args, **kwargs)

        monkeypatch.setattr(embeddings, name, use)

    for name in ("encode_with_identity", "encode", "token_counter", "max_tokens"):
        loading(name)
    monkeypatch.setattr(embeddings, "backend_is_loaded", lambda model_name = None: bool(loads))
    monkeypatch.setattr(embeddings, "warm_if_cheap", lambda *_a, **_k: False)
    return loads


def _vectors(conn, thread_id):
    return [
        name
        for name in store.embedding_models(conn, store.conversation_archive_scope(thread_id))
        if name != archive.LEXICAL_ONLY_IDENTITY
    ]


def test_a_question_its_words_answer_leaves_the_load_to_the_pause(conn, cold, monkeypatch):
    turns = _chat(LINE + 800)
    _save_thread("cold", turns)
    asked_at = []
    cut = _ask(
        monkeypatch,
        "cold",
        _next_question(turns, "What was fact2x7 about?"),
        posted = lambda: asked_at.append((list(cold), _vectors(conn, "cold"))),
    )

    assert cut and cut[-1]["recalled_chunks"]
    assert asked_at[0] == ([], [])
    _end_gap()
    assert cold == ["archive-prewarm"]
    assert _vectors(conn, "cold")


def test_a_question_in_other_words_waits_for_the_embedder_while_few_turns_went(
    conn, cold, monkeypatch
):
    turns = _chat(LINE + 800)
    _save_thread("cold", turns)
    asked_at = []
    _ask(
        monkeypatch,
        "cold",
        _next_question(turns, "Please repeat zebra xylophone."),
        posted = lambda: asked_at.append((list(cold), _vectors(conn, "cold"))),
    )

    (loads, vectors), *_ = asked_at
    assert loads == [threading.current_thread().name] and vectors


def test_a_word_that_stands_in_every_turn_does_not_answer_the_question(conn, cold, monkeypatch):
    turns = [m for n in range(60) for m in _turn(f"point {n} of the plan", f"item{n} " * 70)]
    _save_thread("cold", turns)
    asked_at = []
    cut = _ask(
        monkeypatch,
        "cold",
        _next_question(turns, "Does the plan mention a zebra xylophone?"),
        posted = lambda: asked_at.append((list(cold), _vectors(conn, "cold"))),
    )

    (loads, vectors), *_ = asked_at
    assert cut and loads == [threading.current_thread().name] and vectors


def test_a_question_does_not_wait_for_vectors_that_are_not_there(conn, cold, monkeypatch):
    turns = [m for n in range(400) for m in _turn(f"point {n}", f"item{n} " * 12)]
    _save_thread("cold", turns)
    asked_at = []
    cut = _ask(
        monkeypatch,
        "cold",
        _next_question(turns, "Please repeat zebra xylophone."),
        posted = lambda: asked_at.append(list(cold)),
    )

    assert cut and asked_at[0] == []
    _end_gap()
    assert cold == ["archive-prewarm"] and _vectors(conn, "cold")


def test_an_archive_with_vectors_is_searched_by_meaning_after_a_restart(conn, cold):
    _save_thread("cold", _chat(800))
    archive.archive_turns("cold", _chat(800))
    assert _vectors(conn, "cold")

    cold.clear()
    archive.recall("cold", "What was fact2x7 about?", top_k = 4)
    assert cold == []
    archive.recall("cold", "Please repeat zebra xylophone.", top_k = 4)
    assert cold


def test_the_archive_check_loads_nothing_until_a_load_has_failed(conn, cold, monkeypatch):
    monkeypatch.setattr(archive, "_UNREACHABLE", False)
    assert archive.reachable() and cold == []

    def broken(*_args, **_kwargs):
        raise RuntimeError("unknown model architecture")

    monkeypatch.setattr(embeddings, "token_counter", broken)
    turns = _chat(800)
    _save_thread("cold", turns)
    archive.note_branch("cold", turns, evicted = (turns, None, None))
    archive._start_prewarm()
    _end_gap()
    assert archive.known_degraded() and not archive.reachable()


def test_an_archive_that_cannot_be_written_is_refused_without_a_load(conn, cold, monkeypatch):
    from storage import rag_db

    class ReadOnly:
        def execute(self, statement, *_args):
            raise RuntimeError("attempt to write a readonly database")

        def rollback(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(archive, "_UNREACHABLE", False)
    monkeypatch.setattr(rag_db, "get_connection", ReadOnly)
    assert not archive.reachable() and cold == []


def test_vectors_given_between_two_queries_show_no_turn_twice(conn, cold):
    turns = _chat(800)
    _save_thread("cold", turns)
    evicted = (turns, None, None)
    archive.note_branch("cold", turns, evicted = evicted)
    archive.archive_turns("cold", *evicted, rest_later = True)

    _, sources = archive.recall(
        "cold", "question zebra", extra_queries = ["What was fact2x7 about?"], top_k = 8
    )
    texts = [source["text"] for source in sources]
    assert cold and len(texts) == len(set(texts))


def test_a_failed_copy_by_words_is_remembered(conn, cold, monkeypatch):
    def full(*_args, **_kwargs):
        raise RuntimeError("database or disk is full")

    monkeypatch.setattr(archive, "_INGEST_FAILED", False)
    monkeypatch.setattr(store, "add_lexical_chunks", full)
    turns = _chat(800)
    _save_thread("cold", turns)
    assert archive.archive_turns("cold", turns, rest_later = True) == 0
    assert archive.degraded() and cold == []


def test_new_turns_of_a_long_archive_with_vectors_get_theirs_for_a_question(conn, cold):
    turns = [m for n in range(80) for m in _turn(f"point {n}", f"item{n} " * 12)]
    _save_thread("cold", turns)
    archive.archive_turns("cold", turns[:-4])
    cold.clear()
    evicted = (turns, None, None)
    archive.note_branch("cold", turns, evicted = evicted)
    archive.archive_turns("cold", *evicted, rest_later = True)
    assert cold == [] and archive.LEXICAL_ONLY_IDENTITY in store.embedding_models(
        conn, store.conversation_archive_scope("cold")
    )

    archive.recall("cold", "Please repeat zebra xylophone.", top_k = 4)
    assert archive.LEXICAL_ONLY_IDENTITY not in store.embedding_models(
        conn, store.conversation_archive_scope("cold")
    )


def test_a_resting_embedder_is_not_loaded_for_a_question(conn, cold, monkeypatch):
    turns = _chat(800)
    _save_thread("cold", turns)
    evicted = (turns, None, None)
    archive.note_branch("cold", turns, evicted = evicted)
    archive.archive_turns("cold", *evicted, rest_later = True)
    monkeypatch.setattr(archive, "_resting", lambda: True)
    archive.recall("cold", "Please repeat zebra xylophone.", top_k = 4)
    assert cold == []


@pytest.mark.parametrize("early", [True, False])
def test_a_later_step_keeps_the_turns_of_an_interrupted_load(conn, monkeypatch, early):
    loading, loaded = threading.Event(), threading.Event()

    def load(*_args, **_kwargs):
        loading.set()
        loaded.wait(20)
        return not archive._gap_closed()

    monkeypatch.setattr(embeddings, "backend_is_loaded", lambda model_name = None: False)
    monkeypatch.setattr(embeddings, "warm_if_cheap", load)
    turns = _chat(1600)
    _save_thread("steps", turns)
    first, rest = (turns[:8], turns[8:], turns), turns[8:]
    second = None if early else (rest[:2], rest[2:], turns)
    with archive.inference_running():
        archive.note_branch("steps", turns, evicted = first)
        archive.archive_turns("steps", *first, rest_later = True)
    assert loading.wait(5)
    with archive.inference_running():
        archive.note_branch("steps", rest, early = early, evicted = second)
        if second:
            archive.archive_turns("steps", *second, rest_later = True)
        loaded.set()
        _end_gap()
    _end_gap()
    assert archive.LEXICAL_ONLY_IDENTITY not in store.embedding_models(
        conn, store.conversation_archive_scope("steps")
    )


def test_vectors_are_searched_when_only_encoding_loads_the_embedder(conn, monkeypatch):
    turns = [m for n in range(60) for m in _turn(f"point {n} of the plan", f"item{n} " * 70)]
    _save_thread("server", turns)
    archive.archive_turns("server", turns)
    loads = []
    monkeypatch.setattr(embeddings, "warm", lambda *_args: loads.append(1))
    monkeypatch.setattr(embeddings, "backend_is_loaded", lambda model_name = None: bool(loads))
    archive.note_branch("server", turns, evicted = (turns, None, None))
    archive.recall("server", "Does the plan mention a zebra xylophone?", top_k = 4)
    assert loads
