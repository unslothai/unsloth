# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Prompt reuse for models whose KV cache cannot be rewound: a sliding window (gpt-oss, Gemma 3)
or recurrent state (LFM2, Qwen3-Next). Real mlx-lm model classes with tiny random weights, on any MLX device.

Run as a script it prints the reused token counts and prefill times of one long chat."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from mlx_lm.models import cache as mlx_cache  # noqa: E402

from core.inference import mlx_inference  # noqa: E402
from core.inference.mlx_inference import (  # noqa: E402
    MLXInferenceBackend,
    _MLXPromptCacheHistory,
    _TextBatchSession,
    cache_entries_nbytes,
)

VOCAB = 256
STEP = 128
WINDOW = 64


def _model(kind):
    shared = dict(
        vocab_size = VOCAB,
        hidden_size = 32,
        num_attention_heads = 2,
        num_key_value_heads = 1,
    )
    if kind == "gpt_oss":
        from mlx_lm.models import gpt_oss as module
        args = module.ModelArgs(
            num_hidden_layers = 4,
            num_local_experts = 2,
            num_experts_per_tok = 1,
            intermediate_size = 32,
            head_dim = 16,
            sliding_window = WINDOW,
            **shared,
        )
    elif kind == "gemma3":
        from mlx_lm.models import gemma3_text as module
        args = module.ModelArgs(
            model_type = "gemma3_text",
            num_hidden_layers = 4,
            intermediate_size = 32,
            head_dim = 16,
            sliding_window = WINDOW,
            sliding_window_pattern = 2,
            query_pre_attn_scalar = 16,
            **shared,
        )
    elif kind == "lfm2":
        from mlx_lm.models import lfm2 as module
        args = module.ModelArgs(
            model_type = "lfm2",
            num_hidden_layers = 4,
            max_position_embeddings = 8192,
            norm_eps = 1e-5,
            conv_bias = False,
            conv_L_cache = 3,
            block_dim = 32,
            block_ff_dim = 32,
            block_multiple_of = 8,
            block_ffn_dim_multiplier = 1.0,
            block_auto_adjust_ff_dim = False,
            rope_theta = 1e6,
            layer_types = ["conv", "full_attention"] * 2,
            **shared,
        )
    elif kind == "qwen3_next":
        from mlx_lm.models import qwen3_next as module
        args = module.ModelArgs(
            model_type = "qwen3_next",
            num_hidden_layers = 4,
            intermediate_size = 32,
            linear_num_value_heads = 2,
            linear_num_key_heads = 2,
            linear_key_head_dim = 16,
            linear_value_head_dim = 16,
            linear_conv_kernel_dim = 4,
            num_experts = 2,
            num_experts_per_tok = 1,
            decoder_sparse_step = 1,
            shared_expert_intermediate_size = 32,
            mlp_only_layers = [],
            moe_intermediate_size = 32,
            rms_norm_eps = 1e-5,
            rope_theta = 1e4,
            partial_rotary_factor = 0.25,
            max_position_embeddings = 8192,
            head_dim = 16,
            full_attention_interval = 2,
            **shared,
        )
    else:
        from mlx_lm.models import llama as module
        args = module.ModelArgs(
            model_type = "llama",
            num_hidden_layers = 2,
            intermediate_size = 32,
            rms_norm_eps = 1e-5,
            **shared,
        )
    mx.random.seed(0)
    model = module.Model(args)
    mx.eval(model.parameters())
    return model


def _tokenizer():
    """Token ids are the text."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = Tokenizer(models.WordLevel({str(token): token for token in range(VOCAB)}, "0"))
    words.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(tokenizer_object = words)


def _backend(
    kind,
    budget = 1 << 30,
    step = STEP,
):
    backend = MLXInferenceBackend()
    backend._model = _model(kind)
    backend._tokenizer = _tokenizer()
    backend.active_model_name = kind
    backend.models[kind] = {}
    backend._served_context = 100_000
    backend._prefill_step = step
    backend._prompt_cache_history = _MLXPromptCacheHistory(6, budget)
    return backend


def _alone(
    backend,
    prompt,
    n = 12,
    stop_after = None,
):
    """(reply ids, reused prompt tokens) through the single-reply route."""
    stream = backend.generate_completion(prompt, temperature = 0.0, max_new_tokens = n)
    text = ""
    for count, snapshot in enumerate(stream, 1):
        text = snapshot
        if count == stop_after:
            stream.close()
            break
    return [int(token) for token in text.split()], backend.last_generation_stats["timings"][
        "cache_n"
    ]


def _batched(
    backend,
    prompt,
    n = 12,
    stop_after = None,
):
    """The same through the resident batch, which a chat takes by default."""
    session, text, stats, steps = _TextBatchSession(backend, width = 2, owns_model = True), "", None, 0
    try:
        session.admit({"prompt_ids": prompt, "temperature": 0.0, "max_new_tokens": n}, "row")
        while session.rows_in_flight:
            events = list(session.step())
            if text and stop_after is not None and steps >= stop_after:
                events += session.withdraw(["row"])
            for _handle, snapshot in events:
                assert not isinstance(snapshot, BaseException), snapshot
                if snapshot is None:
                    stats = session.take_stats("row")
                else:
                    text, steps = snapshot, steps + 1
    finally:
        session._held.close()
    return [int(token) for token in text.split()], stats["timings"]["cache_n"]


@pytest.fixture(params = [_alone, _batched], ids = ["alone", "batched"])
def turn(request, monkeypatch):
    # Not what is under test, and the optional zoo hooks only warn without it.
    monkeypatch.setattr(
        MLXInferenceBackend, "_generation_scopes", lambda *_a, **_k: mlx_inference.nullcontext()
    )
    return request.param


def _ids(n, seed):
    import random
    draw = random.Random(seed)
    return [draw.randrange(1, VOCAB) for _ in range(n)]


STUCK = ["gpt_oss", "gemma3", "lfm2", "qwen3_next"]


@pytest.mark.parametrize("kind", STUCK)
def test_a_chat_keeps_the_prompt_it_read(kind, turn):
    backend = _backend(kind)

    def check(prompt, reused, **options):
        reply, cached = turn(backend, prompt, **options)
        assert reply == _alone(_backend(kind), prompt, **options)[0]
        assert cached == reused, (kind, len(prompt))
        return reply

    first = _ids(500, 1)
    reply = check(first, 0)
    # The template renders the reply differently: thinking dropped, a tool call reformatted.
    second = first + _ids(9, 2) + _ids(20, 3)
    check(second, 499)
    check(second, len(second) - 1)  # regenerated
    check(second[:-10] + _ids(12, 4), 499)  # the last message edited
    check(first + reply + _ids(5, 5), 512)  # rendered as sampled
    third = second + _ids(300, 6)
    check(third, len(second) - 1)
    check(second + _ids(30, 7), len(second) - 1)  # back on the older branch
    # What opened the reply is rendered differently too: the last whole chunk clear of it serves.
    check(third[:-3] + _ids(40, 8), len(second) - 1 + STEP)
    check(_ids(40, 9), 0)


@pytest.mark.parametrize("kind", ["gpt_oss", "gemma3"])
def test_a_chat_that_outgrows_its_window_is_still_served(kind, turn):
    backend = _backend(kind)
    prompt = _ids(WINDOW - 20, 1)
    reply, _ = turn(backend, prompt, n = 40)
    follow_up = prompt + _ids(30, 2)
    again, cached = turn(backend, follow_up)
    assert cached == len(prompt) - 1
    assert again == _alone(_backend(kind), follow_up)[0]


@pytest.mark.parametrize("kind", STUCK)
def test_a_stopped_reply_keeps_its_prompt(kind, turn):
    backend = _backend(kind)
    prompt = _ids(400, 1)
    turn(backend, prompt, n = 40, stop_after = 3)
    follow_up = prompt + _ids(20, 2)
    reply, cached = turn(backend, follow_up)
    assert cached == len(prompt) - 1
    assert reply == _alone(_backend(kind), follow_up)[0]


@pytest.mark.parametrize("kind", [*STUCK, "llama"])
def test_resumed_logits_are_those_of_the_same_chunks_read_cold(kind):
    backend = _backend(kind)
    prompt, tail = _ids(500, 1), _ids(30, 2)
    _alone(backend, prompt, n = 100)
    warm, rest = backend._prompt_cache_history.fetch(backend._model, f"{kind}|None", prompt + tail)
    covered = len(prompt) + len(tail) - len(rest)
    assert covered == (len(prompt) if kind == "llama" else len(prompt) - 1)

    cold = mlx_cache.make_prompt_cache(backend._model)
    # The last prompt token is a step of its own. Metal rounds by chunk size, so read it alone too.
    ends = [*range(STEP, len(prompt) - 1, STEP), len(prompt) - 1, len(prompt)]
    for start, end in zip([0, *ends], ends):
        if end <= covered:
            backend._model(mx.array([prompt[start:end]]), cache = cold)
            mx.eval([entry.state for entry in cold])
    ids = mx.array([rest])
    assert mx.array_equal(backend._model(ids, cache = warm), backend._model(ids, cache = cold)).item()


@pytest.mark.parametrize("budget", [1 << 30, 100_000], ids = ["room", "tight"])
def test_replies_decoded_together_each_keep_their_prompt(monkeypatch, budget):
    monkeypatch.setattr(
        MLXInferenceBackend, "_generation_scopes", lambda *_a, **_k: mlx_inference.nullcontext()
    )
    for kind in STUCK:
        backend = _backend(kind, budget)
        history = backend._prompt_cache_history
        prompts = {"a": _ids(700, 1), "b": _ids(90, 2), "c": _ids(310, 3)}
        session = _TextBatchSession(backend, width = 3, owns_model = True)
        try:
            for handle, prompt in prompts.items():
                session.admit(
                    {"prompt_ids": prompt, "temperature": 0.0, "max_new_tokens": 20}, handle
                )
            while session.rows_in_flight:
                list(session.step())
                recording = sum(recorder.nbytes for recorder in history._recording)
                assert history._lru.nbytes + history._snapshots.nbytes + recording <= budget
        finally:
            session._held.close()
        for prompt in prompts.values():
            follow_up = prompt + _ids(15, 4)
            reply, cached = _alone(backend, follow_up)
            assert cached == len(prompt) - 1 or budget < 1 << 30
            assert reply == _alone(_backend(kind), follow_up)[0]


def test_a_cache_that_rewinds_records_nothing(turn, monkeypatch):
    def unused(*_args, **_kwargs):
        raise AssertionError("a plain KV cache took a snapshot")

    monkeypatch.setattr(mlx_inference, "kv_skeleton", unused)
    monkeypatch.setattr(mlx_inference, "_PromptBoundaries", unused)
    backend = _backend("llama")
    prompt = _ids(500, 1)
    turn(backend, prompt)
    assert turn(backend, prompt + _ids(20, 2))[1] == len(prompt)
    # A chat its window still holds whole rewinds as before.
    backend = _backend("gpt_oss")
    turn(backend, prompt[:40], n = 5)
    assert turn(backend, prompt[:30] + _ids(5, 2), n = 5)[1] == 30
    assert not len(backend._prompt_cache_history._snapshots)


def test_a_window_the_load_pinned_is_still_refused():
    """``max_kv_size`` drops rows a cold prefill keeps, where the model's own window does not."""
    history = _MLXPromptCacheHistory(6, 1 << 30, WINDOW)

    def ring(window):
        entry = mlx_cache.RotatingKVCache(max_size = window, keep = 4)
        for _ in range(3):
            rows = mx.zeros((1, 1, 30, 4))
            entry.update_and_fetch(rows, rows)
        return [entry]

    ids = _ids(90, 1)
    assert history.record(ring(WINDOW), 0, 100) is None
    history.insert("k", ids, ring(WINDOW))
    assert not len(history._snapshots) and not len(history._lru)
    history.insert("k", ids, ring(WINDOW // 2))
    assert len(history._snapshots) == 1 and not len(history._lru)


def test_a_prompt_stopped_inside_the_window_still_rewinds():
    """What the cache holds decides, not the longer prompt it was meant to read."""
    history = _MLXPromptCacheHistory(6, 1 << 30)
    ring, rows = mlx_cache.RotatingKVCache(max_size = WINDOW), mx.zeros((1, 1, 40, 4))
    ring.update_and_fetch(rows, rows)
    ids = _ids(300, 1)
    history.insert("k", ids, [ring])
    assert len(history._lru) == 1 and not len(history._snapshots)
    assert len(history.fetch(object(), "k", ids[:25] + _ids(5, 2))[1]) == 5


@pytest.mark.parametrize("route", ["alone", "batched"])
def test_a_reply_that_fails_gives_its_share_of_the_budget_back(route, monkeypatch):
    import gc

    monkeypatch.setattr(
        MLXInferenceBackend, "_generation_scopes", lambda *_a, **_k: mlx_inference.nullcontext()
    )
    backend = _backend("gpt_oss")
    history, seen = backend._prompt_cache_history, []

    def failing(tokens, logits):
        seen.append(sum(recorder.nbytes for recorder in history._recording))
        if len(seen) == 3:
            raise ValueError("no such token")
        return logits

    monkeypatch.setattr(mlx_inference, "_mlx_sampling_processors", lambda **_k: [failing])
    gc.collect()
    gc.disable()  # Freed as the reply ends, not whenever a collection comes round.
    try:
        if route == "alone":
            with pytest.raises(ValueError):
                _alone(backend, _ids(500, 1))
        else:
            session = _TextBatchSession(backend, width = 2, owns_model = True)
            try:
                session.admit(
                    {"prompt_ids": _ids(500, 1), "temperature": 0.0, "max_new_tokens": 12}, "row"
                )
                events = []
                while session.rows_in_flight:
                    events += session.step()
                assert isinstance(events[-1][1], ValueError)
            finally:
                session._held.close()
            del events
        assert max(seen) > 0
        assert not sum(recorder.nbytes for recorder in history._recording)
    finally:
        gc.enable()


@pytest.mark.parametrize("kind", STUCK)
def test_snapshots_stay_inside_the_prompt_cache_budget(kind, turn, monkeypatch):
    whole = _backend(kind)
    prompt = _ids(600, 1)
    turn(whole, prompt)
    one_chat = whole._prompt_cache_history._snapshots.nbytes

    budget = one_chat * 5 // 2
    backend = _backend(kind, budget)
    history = backend._prompt_cache_history
    used = []
    publish = mlx_inference.publish_skeletons

    def held():
        recording = sum(recorder.nbytes for recorder in history._recording)
        used.append(history._lru.nbytes + history._snapshots.nbytes + recording)

    room = history.make_room
    history.make_room = lambda nbytes: room(nbytes) and (held() or used[-1] + nbytes <= budget)
    monkeypatch.setattr(mlx_inference, "publish_skeletons", lambda *a: held() or publish(*a))
    for chat in range(8):
        turn(backend, _ids(600, chat))
        held()
    assert 0 < max(used) <= budget
    # The newest chat is served, the oldest was evicted.
    assert turn(backend, _ids(600, 7) + _ids(9, 50))[1] == 599
    assert turn(backend, _ids(600, 0) + _ids(9, 50))[1] == 0

    # A prompt over the whole budget is held for its next turn only.
    backend = _backend(kind, one_chat // 2)
    turn(backend, prompt)
    assert backend._prompt_cache_history._snapshots.nbytes <= one_chat // 2
    follow_up = prompt + _ids(9, 50)
    reply, cached = turn(backend, follow_up)
    assert cached == 599 and reply == _alone(_backend(kind), follow_up)[0]
    turn(backend, _ids(10, 51))
    assert not backend._prompt_cache_history._snapshots._held


@pytest.mark.parametrize("chats", [1, 2, 4])
@pytest.mark.parametrize("kind", ["gpt_oss", "lfm2"])
def test_a_large_state_keeps_fewer_snapshots_but_every_live_chat(kind, chats, monkeypatch):
    monkeypatch.setattr(
        MLXInferenceBackend, "_generation_scopes", lambda *_a, **_k: mlx_inference.nullcontext()
    )

    def held(state_budget, opening):
        """Snapshots left after chats that answer together; ``opening`` tokens end each prompt and
        are rendered differently once the reply is history."""
        monkeypatch.setattr(mlx_inference, "PROMPT_SNAPSHOT_STATE_BYTES", state_budget)
        backend = _backend(kind)
        prompts, last = [_ids(500, chat) for chat in range(chats)], [0] * chats
        for step in range(5):
            session = _TextBatchSession(backend, width = chats, owns_model = True)
            try:
                for chat, prompt in enumerate(prompts):
                    request = {"prompt_ids": prompt, "temperature": 0.0, "max_new_tokens": 8 + chat}
                    session.admit(request, chat)
                while session.rows_in_flight:
                    list(session.step())
                for chat, prompt in enumerate(prompts):
                    assert session.take_stats(chat)["timings"]["cache_n"] >= last[chat]
                    last[chat] = (
                        len(prompt) - 1 if not opening else (len(prompt) - 65) // STEP * STEP
                    )
                    prompts[chat] = prompt[: len(prompt) - opening] + _ids(200, 100 * chat + step)
            finally:
                session._held.close()
        return len(backend._prompt_cache_history._snapshots)

    # One byte: every state is larger than its share.
    assert held(1, 0) <= 4 * chats and held(1, 4) <= 4 * chats
    assert held(1 << 30, 0) > 4 * chats or chats == 4


@pytest.mark.parametrize("rewritten", [False, True], ids = ["as_sampled", "rewritten"])
@pytest.mark.parametrize("kind", ["lfm2", "qwen3_next"])
def test_chats_that_take_turns_are_served_as_often_as_before(kind, rewritten, turn, monkeypatch):
    """With room for six large states, as for Granite 4 H Micro: a chat's older snapshots go before
    another chat does, so as many chats are served as by the six whole caches kept before."""
    system = _ids(300, 99)
    cold = mlx_cache.make_prompt_cache(_model(kind))
    _model(kind)(mx.array([_ids(500, 0)]), cache = cold)
    state = cache_entries_nbytes([e for e in cold if type(e) is not mlx_cache.KVCache])
    monkeypatch.setattr(mlx_inference, "PROMPT_SNAPSHOT_STATE_BYTES", 7 * state - 1)
    # Whole caches served no rewritten reply at all.
    expected = {1: 1, 2: 2, 3: 3, 6: 0, 8: 0} if rewritten else {1: 1, 2: 2, 3: 3, 6: 6, 8: 0}
    for chats, count in expected.items():
        backend = _backend(kind)
        prompts = [system + _ids(200, chat) for chat in range(chats)]
        for step in range(3):
            served = 0
            for chat, prompt in enumerate(prompts):
                reply, cached = turn(backend, prompt)
                assert len(backend._prompt_cache_history._snapshots) <= 6
                served += cached >= len(prompt) - 100
                prompts[chat] = prompt + ([] if rewritten else reply) + _ids(30, 10 * chat + step)
            assert not step or served == count, (chats, step)


def _long_chat(turn, backend, chat, rewrites):
    """[(turn, prompt, reused)] of one chat: four turns with a tool round, a regenerate, an edit of
    the second message and a new first message. ``rewrites``: every reply loses its beginning."""
    turns = []

    def ask(name, prompt):
        reply, cached = turn(backend, prompt)
        turns.append((name, prompt, cached))
        return prompt + (reply[-3:] if rewrites else reply)

    def user(i, n = 40):
        return _ids(n, 100 + 10 * chat + i)

    first = history = ask("1", _ids(1500, chat))
    history = ask("2", history + user(1))
    history = ask("3", history + user(2))
    if not rewrites:
        history = history[:-12] + user(9, 12)  # The template writes the tool call its own way.
    history = ask("tool", history + user(3)) + user(4)
    ask("4", history)
    ask("4 again", history)
    ask("edited next", ask("edited", first + user(5)) + user(6))
    ask("new", _ids(1500, 50 + chat))
    return turns


def test_an_edit_reuses_what_whole_caches_did(turn, monkeypatch):
    """Room for six large states, as for Granite 4 H Micro. ``before`` is what the six whole caches
    kept without snapshots reused."""
    backend = _backend("lfm2")
    cold = mlx_cache.make_prompt_cache(backend._model)
    backend._model(mx.array([_ids(500, 0)]), cache = cold)
    state = cache_entries_nbytes([e for e in cold if type(e) is not mlx_cache.KVCache])
    monkeypatch.setattr(mlx_inference, "PROMPT_SNAPSHOT_STATE_BYTES", 7 * state - 1)
    before = [0, 1512, 1564, 1564, 1668, 1668, 1512, 1564, 0]
    for chat in range(2):
        for (name, _prompt, cached), least in zip(_long_chat(turn, backend, chat, False), before):
            assert cached >= least, (chat, name)


@pytest.mark.parametrize("kind", ["gpt_oss", "gemma3"])
def test_a_long_chat_leaves_no_copy_of_its_rows_per_turn(kind, turn, monkeypatch):
    """Where the window slides nothing was kept before, so what stays between turns is bounded: the
    last chat, and beside it ``PROMPT_SNAPSHOT_STATE_BYTES`` with its KV rows."""
    backend = _backend(kind)
    turn(backend, _ids(1600, 0))
    history = backend._prompt_cache_history
    one_chat = history._snapshots.nbytes
    share = 2 * one_chat
    monkeypatch.setattr(mlx_inference, "PROMPT_SNAPSHOT_STATE_BYTES", share)
    held, insert = [], history.insert

    def inserted(*args, **kwargs):
        insert(*args, **kwargs)
        held.append(history._snapshots.nbytes)

    monkeypatch.setattr(history, "insert", inserted)
    for chat in range(1, 3):
        turns = _long_chat(turn, backend, chat, True)
        for name, prompt, cached in turns:
            # All but what is new since the prompt it goes on from.
            assert cached >= (0 if name in ("1", "new") else len(prompt) - 45), (chat, name)
    assert max(held) <= share + 1.2 * one_chat


@pytest.mark.parametrize("grows", [True, False], ids = ["next_turns", "same_length"])
def test_notes_on_a_chat_do_not_grow_with_its_turns(grows):
    """No limit on the snapshots covers them: a long tool loop left one more token list per turn."""
    import pickle

    history, ids = _MLXPromptCacheHistory(6, 1 << 30), _ids(400, 1)
    for step in range(60):
        ring, rows = mlx_cache.RotatingKVCache(max_size = WINDOW), mx.zeros((1, 1, len(ids), 4))
        ring.update_and_fetch(rows, rows)
        history.insert("k", ids, [ring])
        ids = (ids if grows else ids[:-20]) + _ids(20, step)
    assert len(history._chats) == 1
    # Its own tokens and a few numbers for each turn.
    assert len(pickle.dumps(history._chats)) < 4 * len(ids) + 60 * 40


@pytest.mark.parametrize("kind", STUCK)
def test_keeping_the_cache_neither_delays_the_reply_nor_counts_as_writing(kind, monkeypatch):
    monkeypatch.setattr(
        MLXInferenceBackend, "_generation_scopes", lambda *_a, **_k: mlx_inference.nullcontext()
    )
    backend = _backend(kind)
    history, order = backend._prompt_cache_history, []
    insert, copied = history.insert, []

    def slow(*args, **kwargs):
        order.append("kept")
        time.sleep(0.5)
        insert(*args, **kwargs)

    monkeypatch.setattr(history, "insert", slow)
    publish = mlx_inference.publish_skeletons

    def published(
        banked,
        final,
        owned = False,
    ):
        rows = [entry.keys for entry in final if type(entry) is mlx_cache.KVCache]
        kept = publish(banked, final, owned)
        whole = max(kept, key = lambda item: item[0])[1]
        copied.append(
            [e.keys.shape for e in whole if type(e) is mlx_cache.KVCache] == [r.shape for r in rows]
        )
        return kept

    monkeypatch.setattr(mlx_inference, "publish_skeletons", published)
    prompt = _ids(300, 1)
    session, stats = _TextBatchSession(backend, width = 2, owns_model = True), None
    try:
        session.admit({"prompt_ids": prompt, "temperature": 0.0, "max_new_tokens": 6}, "row")
        while session.rows_in_flight:
            for _handle, snapshot in session.step():
                if snapshot is None:
                    order.append("told")
                    stats = session.take_stats("row")["timings"]
    finally:
        session._held.close()
    assert order == ["told", "kept"] and copied == [True]
    assert stats["predicted_ms"] < 500
    follow_up = prompt + _ids(9, 2)
    reply, cached = _batched(backend, follow_up)
    assert cached == len(prompt) - 1 and reply == _alone(_backend(kind), follow_up)[0]


def test_a_saved_chat_restores_its_turn_and_a_prompt_boundary(tmp_path):
    from core.inference.mlx_inference import load_resume_cache, save_resume_cache
    for kind in STUCK:
        backend = _backend(kind)
        prompt = _ids(500, 1)
        reply, _ = _alone(backend, prompt)
        restored = backend
        # Unloaded twice with no turn between: the second save must not lose what the first kept.
        for _unload in range(2):
            saved = restored._prompt_cache_history.resume_entries()
            assert sorted(len(ids) for _key, ids, _entries, _replay in saved) == [3 * STEP, 512]
            restored = _backend(kind)
            for key, ids, entries, _replay in saved:
                path = str(tmp_path / "cache.safetensors")
                save_resume_cache(path, key, ids, entries)
                restored._prompt_cache_history.insert(*load_resume_cache(path))
        rewritten = prompt + _ids(20, 2)
        again, cached = _alone(restored, rewritten)
        assert cached == 3 * STEP and again == _alone(_backend(kind), rewritten)[0]
        as_sampled = prompt + reply + _ids(20, 3)
        assert _alone(restored, as_sampled)[1] == 512


def main(prompt_tokens = 12_000):
    MLXInferenceBackend._generation_scopes = lambda *_a, **_k: mlx_inference.nullcontext()
    print(f"device={mx.default_device()} prompt={prompt_tokens} tokens")
    failed = False
    for kind in ["llama", *STUCK]:
        for name, turn in (("alone", _alone), ("batched", _batched)):
            backend, prompt = _backend(kind, step = 2048), _ids(prompt_tokens, 1)
            figures = []
            for extra in ([], _ids(40, 2), _ids(40, 2) + _ids(40, 3)):
                started = time.perf_counter()
                reply, cached = turn(backend, prompt + extra)
                seconds = time.perf_counter() - started
                same = reply == _alone(_backend(kind, step = 2048), prompt + extra)[0]
                figures.append(f"reused={cached} {seconds:.2f}s same={same}")
            served = cached >= prompt_tokens - 1 and same
            failed = failed or not served
            store = getattr(backend._prompt_cache_history, "_snapshots", None)
            print(
                f"{kind:8s} {name:8s} {'OK  ' if served else 'FAIL'} "
                + " | ".join(figures)
                + (f" | snapshots={store.nbytes >> 10} KiB" if store is not None else "")
            )
    print("RESULT:", "FAIL" if failed else "PASS")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(*map(int, sys.argv[1:])))
