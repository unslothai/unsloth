# SPDX-License-Identifier: AGPL-3.0-only

"""Replies of real models on Apple Silicon, through the installed unsloth_zoo and no stand-in for it."""

import importlib
import json
import sys
import threading
from types import ModuleType, SimpleNamespace

import pytest

try:
    import mlx.core as _mx
    _METAL = _mx.metal.is_available()
except Exception:
    _METAL = False

metal_only = pytest.mark.skipif(not _METAL, reason = "requires Apple Silicon Metal")

BATCH_MODEL = "mlx-community/SmolLM2-135M-Instruct"
BATCH_PROMPT = [{"role": "user", "content": "Name a colour and explain why."}]
BATCH_VLM_MODEL = "mlx-community/Qwen3.5-0.8B-4bit"


def _kept_from_a_stand_in():
    """Zoo modules imported while test_mlx_inference_backend.py had its stand-in for zoo's inference.py up."""
    return sorted(
        name
        for name, module in list(sys.modules.items())
        if name.startswith("unsloth_zoo.mlx.")
        and any(
            str(getattr(value, "__module__", "")).endswith("test_mlx_inference_backend")
            for value in list(vars(module).values())
        )
    )


@pytest.fixture(scope = "module")
def real_zoo():
    """Those modules go on calling the stand-in, and zoo patches mlx-vlm once per process, so importing
    them again would leave mlx-vlm with the classes of the first import."""
    stale = _kept_from_a_stand_in()
    if stale:
        pytest.fail(f"{stale} still call a stand-in: run this file in a pytest process of its own")
    importlib.import_module("unsloth_zoo.mlx.inference")
    return SimpleNamespace(speculative = importlib.import_module("unsloth_zoo.mlx.speculative"))


@pytest.fixture(scope = "module")
def batch_backend(real_zoo, allow_outbound_network):
    from core.inference.mlx_inference import MLXInferenceBackend

    loaded = MLXInferenceBackend()
    with allow_outbound_network():
        loaded.load_model(BATCH_MODEL)
    return loaded


@pytest.fixture(scope = "module")
def batch_vlm_backend(real_zoo, allow_outbound_network):
    from core.inference.mlx_inference import MLXInferenceBackend

    loaded = MLXInferenceBackend()
    with allow_outbound_network():
        loaded.load_model(SimpleNamespace(identifier = BATCH_VLM_MODEL, is_vision = True))
    return loaded


def _batch_request(**overrides):
    base = dict(messages = BATCH_PROMPT, max_new_tokens = 24, temperature = 0.9)
    base.update(overrides)
    return base


def _drain_batch(backend, requests, **kwargs):
    replies: dict[int, list[str]] = {row: [] for row in range(len(requests))}
    finished = []
    for row, snapshot in backend.generate_chat_batch(requests, **kwargs):
        if snapshot is None:
            finished.append(row)
        else:
            replies[row].append(snapshot)
    assert sorted(finished) == sorted(replies), "every row must report completion once"
    return replies, list(backend.last_batch_generation_stats)


@metal_only
def test_a_batch_costs_one_forward_per_token_not_one_per_reply(batch_backend):
    model = batch_backend._model
    original = type(model).__call__
    calls = {"n": 0}

    def counted(self, *args, **kwargs):
        calls["n"] += 1
        return original(self, *args, **kwargs)

    type(model).__call__ = counted
    try:
        _replies, stats = _drain_batch(
            batch_backend, [_batch_request(seed = 200 + i) for i in range(4)]
        )
    finally:
        type(model).__call__ = original

    generated = sum(entry["usage"]["completion_tokens"] for entry in stats)
    assert generated >= 4 * 20
    assert (
        calls["n"] < generated / 2
    ), f"{calls['n']} forwards for {generated} tokens across 4 replies"


@metal_only
def test_an_out_of_range_logit_bias_id_cannot_corrupt_a_batch(batch_backend):
    """MLX does no bounds checking on the gather these processors do."""
    plain = _batch_request(seed = 21)
    stray = _batch_request(seed = 21, logit_bias = {10**9: 5.0, -4: 3.0})
    _first, _ = _drain_batch(batch_backend, [plain, plain])
    opener = batch_backend._tokenizer.encode(_first[0][-1])[0]
    real = _batch_request(seed = 21, logit_bias = {int(opener): -100.0})

    replies, stats = _drain_batch(batch_backend, [plain, stray, stray, real])
    assert all(entry["usage"]["completion_tokens"] > 0 for entry in stats)
    assert replies[1] == replies[0]
    assert replies[2] == replies[0]
    assert replies[3] != replies[0]


DRAFTING_MODEL = "Qwen/Qwen3.5-0.8B"
CITY_SCHEMA = {
    "type": "object",
    "properties": {
        "city": {"type": "string"},
        "country": {"type": "string"},
        "landmarks": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["city", "country", "landmarks"],
    "additionalProperties": False,
}


@pytest.fixture(scope = "module")
def drafting_backend(real_zoo, allow_outbound_network):
    from core.inference.mlx_inference import MLXInferenceBackend

    loaded = MLXInferenceBackend()
    with allow_outbound_network():
        # A set depth always drafts; without one zoo times each round and a slow runner decodes plainly.
        loaded.load_model(DRAFTING_MODEL, speculative_type = "mtp", spec_draft_n_max = 2)
    assert loaded._speculative_draft is not None and loaded._speculative_draft.drafter is not None
    assert loaded._speculative_draft.controller.fixed_depth
    return loaded


def _drafted_reply(backend, drafted, **request):
    held = backend._speculative_draft
    backend._speculative_draft = held if drafted else None
    # A drafted reply resumed from a snapshot can round a tie differently, so prefill each.
    backend._release_vlm_snapshots()
    try:
        text = ""
        for text in backend.generate_chat_response(**request):
            pass
    finally:
        backend._speculative_draft = held
    return text, backend.last_generation_stats["timings"]


def _is_city(text):
    city = json.loads(text)
    return (
        set(city) == set(CITY_SCHEMA["properties"])
        and isinstance(city["city"], str)
        and isinstance(city["country"], str)
        and isinstance(city["landmarks"], list)
        and all(isinstance(landmark, str) for landmark in city["landmarks"])
    )


@metal_only
def test_a_drafted_constrained_reply_is_the_plain_constrained_reply(real_zoo, drafting_backend):
    if not hasattr(real_zoo.speculative._Row, "settle"):
        pytest.skip("this unsloth-zoo decodes a constrained reply without drafting")
    request = dict(
        messages = [
            {"role": "user", "content": "Describe Paris as JSON with three famous landmarks."}
        ],
        response_format = {"type": "json_schema", "schema": CITY_SCHEMA},
        enable_thinking = False,
        max_new_tokens = 96,
    )
    greedy = dict(request, temperature = 0.0, top_p = 1.0, top_k = 0)
    drafted, timings = _drafted_reply(drafting_backend, True, **greedy)
    plain, plain_timings = _drafted_reply(drafting_backend, False, **greedy)
    assert timings["draft_n_accepted"] > 0
    assert drafted == plain and timings["predicted_n"] == plain_timings["predicted_n"]
    assert _is_city(drafted)
    for seed in (1, 2):
        sampled, timings = _drafted_reply(
            drafting_backend, True, **request, temperature = 0.8, top_p = 0.95, top_k = 0, seed = seed
        )
        assert timings["draft_n_accepted"] > 0 and _is_city(sampled)


@metal_only
def test_a_loaded_vision_model_says_a_batch_would_leave_its_window_behind(batch_vlm_backend):
    stored = batch_vlm_backend.models[batch_vlm_backend.active_model_name]

    assert stored["context_unbounded_when_batched"] is True


@metal_only
def test_a_vision_reply_stopped_partway_reports_the_tokens_it_actually_used(batch_vlm_backend):
    from PIL import Image

    def rows():
        return [
            dict(
                messages = [{"role": "user", "content": "Describe this in detail."}],
                image = Image.new("RGB", (64, 64), (12, 200, 60)),
                max_new_tokens = 64,
                temperature = 0.0,
            )
            for _ in range(2)
        ]

    _replies, whole = _drain_batch(batch_vlm_backend, rows())

    cancel = threading.Event()
    delivered: dict[int, list[str]] = {0: [], 1: []}
    for row, snapshot in batch_vlm_backend.generate_chat_batch(rows(), cancel_event = cancel):
        if snapshot is not None:
            delivered[row].append(snapshot)
            if all(len(seen) >= 3 for seen in delivered.values()):
                cancel.set()

    cut_short = batch_vlm_backend.last_batch_generation_stats
    assert all(delivered.values()), "nothing was delivered before the batch was cancelled"
    for row, seen in delivered.items():
        usage, entire = cut_short[row]["usage"], whole[row]["usage"]
        assert (
            usage["prompt_tokens"] == entire["prompt_tokens"]
        ), "a stopped row read a different prompt than the same row read whole"
        assert len(seen) <= usage["completion_tokens"] < entire["completion_tokens"], (
            f"row {row} delivered {len(seen)} snapshots and reported "
            f"{usage['completion_tokens']} of {entire['completion_tokens']} tokens"
        )


def test_a_zoo_module_that_kept_a_stand_in_is_named(monkeypatch):
    zoo = ModuleType("unsloth_zoo.mlx.drafts_for_this_test")
    monkeypatch.setitem(sys.modules, zoo.__name__, zoo)
    assert zoo.__name__ not in _kept_from_a_stand_in()

    def commit_verified(): ...

    commit_verified.__module__ = "tests.test_mlx_inference_backend"
    zoo.commit_verified = commit_verified
    assert zoo.__name__ in _kept_from_a_stand_in()
