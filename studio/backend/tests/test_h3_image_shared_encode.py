# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Requests that wait behind a MiniMax-H3-Image render have their prompts read in its pass over the text encoder."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("diffusers")
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen3VLForConditionalGeneration"):
    pytest.skip("needs Qwen3-VL", allow_module_level = True)
sys.path.insert(0, str(Path(__file__).parent))

SIZE = dict(width = 256, height = 256, steps = 2, guidance = 1.0)
LAYERS = 50


@pytest.fixture(scope = "module")
def backend(tmp_path_factory):
    import _minimax_h3_image_tiny as tiny

    from core.inference import diffusion_attention
    from core.inference import diffusion_minimax_h3_image as h3i
    from core.inference.diffusion import DiffusionBackend

    patch = pytest.MonkeyPatch()
    # a real CPU load memoizes the SDPA probe process-wide
    patch.setattr(diffusion_attention, "_SDPA_PROBE_CACHE", {})
    patch.setenv(h3i.ALLOW_ANY_DEVICE_ENV, "1")
    root = tmp_path_factory.mktemp("h3img_shared")
    ref = tiny.make_tiny_release(root)
    tiny.make_text_encoder(ref["tokenizer"]).save_pretrained(str(root / "text_encoder"))
    engine = DiffusionBackend()
    engine.load_pipeline(str(root), model_kind = "pipeline")
    yield engine
    engine.unload()
    patch.undo()


@pytest.fixture
def pipe(backend, monkeypatch):
    """The loaded pipe with its encoder streamed layer by layer, as on every card that cannot hold it."""
    from core.inference import diffusion_minimax_h3_image as h3i
    from core.inference import diffusion_prompt_cache as prompt_cache

    monkeypatch.delenv("UNSLOTH_H3_IMAGE_SHARED_ENCODE", raising = False)
    pipe = backend._state.pipe
    layers = pipe.text_encoder.model.language_model.layers
    streamer = h3i.ModuleListStreamer(layers, "cpu", 0)
    streamer._unsloth_role = "text_encoder"
    pipe._unsloth_h3_streamers.append(streamer)
    uploads = [0]
    handle = layers[0].register_forward_pre_hook(lambda *_: uploads.__setitem__(0, uploads[0] + 1))
    pipe.uploads = uploads
    prompt_cache.cache_for(pipe).clear()
    yield pipe
    handle.remove()
    streamer.remove()
    pipe._unsloth_h3_streamers.remove(streamer)
    prompt_cache.cache_for(pipe).clear()


def _pixels(result):
    return [i.get("b64") if isinstance(i, dict) else i for i in result["images"]]


def _three_users(backend, pipe, prompts, monkeypatch):
    """The first request renders while the others already wait in the line; returns the pictures by prompt."""
    out, errors = {}, {}
    queued = threading.Event()
    render = type(pipe)._render_setup

    def setup(self, prompt, *args, **kwargs):
        # The first render reaches its encode once the others are in the line.
        assert queued.wait(60)
        return render(self, prompt, *args, **kwargs)

    monkeypatch.setattr(type(pipe), "_render_setup", setup)

    def run(prompt, seed):
        try:
            out[prompt] = _pixels(backend.generate(prompt = prompt, seed = seed, **SIZE))
        except Exception as exc:  # noqa: BLE001 - read by the test
            errors[prompt] = str(exc)

    threads = []
    for seed, prompt in enumerate(prompts):
        threads.append(threading.Thread(target = run, args = (prompt, seed)))
        threads[-1].start()
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and (
            not backend._generate_lock.locked() or len(backend._slot_turns) < seed
        ):
            time.sleep(0.01)
    queued.set()
    for thread in threads:
        thread.join(120)
    return out, errors


def _peers(pipe):
    from core.inference import diffusion_minimax_h3_image_shared_encode as shared

    encode = shared.SharedEncode(pipe, "mine")
    encode._collect()
    return [p.prompt for p in encode.peers]


def _assert_no_prompt_kept(pipe):
    from core.inference import diffusion_minimax_h3_image_shared_encode as shared
    assert not shared._WAITING and shared.CALL_PROMPTS_ATTR not in pipe.__dict__


PROMPTS = ["a red cat on a chair", "two dogs", "the old harbour at night with many small boats"]


def test_waiting_requests_share_the_pass_and_keep_their_pictures(backend, pipe, monkeypatch):
    alone = {}
    for seed, prompt in enumerate(PROMPTS):
        alone[prompt] = _pixels(backend.generate(prompt = prompt, seed = seed, **SIZE))
    assert pipe.uploads[0] == 3, "one pass per prompt when nobody waits"
    from core.inference import diffusion_prompt_cache as prompt_cache

    prompt_cache.cache_for(pipe).clear()
    pipe.uploads[0] = 0
    together, errors = _three_users(backend, pipe, PROMPTS, monkeypatch)
    assert not errors
    assert together == alone
    assert pipe.uploads[0] == 1, "the waiting prompts are read in the first request's pass"
    _assert_no_prompt_kept(pipe)


def test_the_off_switch_keeps_one_pass_per_prompt(backend, pipe, monkeypatch):
    monkeypatch.setenv("UNSLOTH_H3_IMAGE_SHARED_ENCODE", "0")
    together, errors = _three_users(backend, pipe, PROMPTS, monkeypatch)
    assert not errors and len(together) == 3
    assert pipe.uploads[0] == 3


def test_a_prompt_list_reads_the_encoder_once(backend, pipe):
    result = backend.generate(prompt = PROMPTS[0], prompts = PROMPTS, seed = 5, **SIZE)
    assert len(result["images"]) == 3
    assert pipe.uploads[0] == 1


def test_a_stopped_waiter_is_not_read(backend, pipe, monkeypatch):
    from core.inference import diffusion_minimax_h3_image_shared_encode as shared

    cancel = threading.Event()
    shared.announce(cancel, ("a stopped prompt",))
    shared.announce(other := threading.Event(), ("a live prompt",))
    try:
        cancel.set()
        assert _peers(pipe) == ["a live prompt"]
    finally:
        shared.withdraw(cancel)
        shared.withdraw(other)
    assert not _peers(pipe)


def test_a_request_that_fails_before_its_slot_leaves_no_prompt(backend, pipe, monkeypatch):
    from contextlib import contextmanager

    from core.inference import diffusion_minimax_h3_image_shared_encode as shared

    seen = []

    @contextmanager
    def no_slot(*_args, **_kwargs):
        seen.append(shared._waiting_prompts())
        raise TimeoutError("no slot")
        yield

    monkeypatch.setattr(backend, "_generation_slot", no_slot)
    with pytest.raises(TimeoutError) as failure:  # kept, as a log or a task keeps it
        backend.generate(prompt = "a lost prompt", seed = 1, **SIZE)
    assert failure.value and seen == [["a lost prompt"]]
    _assert_no_prompt_kept(pipe)


def test_a_waiter_stopped_during_the_pass_is_not_stored(backend, pipe):
    from core.inference import diffusion_minimax_h3_image_shared_encode as shared

    stopped, live = threading.Event(), threading.Event()
    handle = pipe.text_encoder.model.language_model.layers[9].register_forward_hook(
        lambda *_: stopped.set()
    )
    try:
        with shared.waiting(stopped, (PROMPTS[1],)), shared.waiting(live, (PROMPTS[2],)):
            pipe.encode_prompt(PROMPTS[0], [])
    finally:
        handle.remove()
    assert not pipe.encode_prompt.is_cached(PROMPTS[1], [])
    assert pipe.encode_prompt.is_cached(PROMPTS[2], [])


def test_no_room_to_keep_the_others_leaves_this_render_alone(backend, pipe, monkeypatch):
    from core.inference import diffusion_minimax_h3_image_shared_encode as shared

    want, _ = pipe.encode_prompt(PROMPTS[0], [])
    from core.inference import diffusion_prompt_cache as prompt_cache

    prompt_cache.cache_for(pipe).clear()

    def full(*_args, **_kwargs):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(pipe.encode_prompt, "store", full)
    with shared.waiting(threading.Event(), (PROMPTS[1],)):
        got, _ = pipe.encode_prompt(PROMPTS[0], [])
    assert torch.equal(got, want)


def test_nothing_is_shared_while_the_encoder_stays_on_the_card(backend, pipe):
    from core.inference import diffusion_minimax_h3_image_shared_encode as shared

    waiting = threading.Event()
    shared.announce(waiting, ("a live prompt",))
    streamers = list(pipe._unsloth_h3_streamers)
    try:
        pipe._unsloth_h3_streamers.clear()
        assert not shared.encoder_moves(pipe)
        assert not _peers(pipe)
    finally:
        pipe._unsloth_h3_streamers.extend(streamers)
        shared.withdraw(waiting)


def test_out_of_memory_for_the_others_leaves_this_render_alone(backend, pipe):
    from core.inference import diffusion_minimax_h3_image_shared_encode as shared

    want, _ = pipe.encode_prompt(PROMPTS[0], [])
    from core.inference import diffusion_prompt_cache as prompt_cache

    cache = prompt_cache.cache_for(pipe)
    cache.clear()
    layer = pipe.text_encoder.model.language_model.layers[7]
    real, calls = layer.forward, [0]

    def forward(*args, **kwargs):
        calls[0] += 1
        if calls[0] == 2:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return real(*args, **kwargs)

    waiting = threading.Event()
    shared.announce(waiting, (PROMPTS[1],))
    layer.forward = forward
    try:
        got, _ = pipe.encode_prompt(PROMPTS[0], [])
    finally:
        del layer.forward
        shared.withdraw(waiting)
    assert calls[0] == 2
    assert torch.equal(got, want)
    assert not pipe.encode_prompt.is_cached(PROMPTS[1], [])


def test_a_user_who_comes_back_while_the_encoder_loads_is_read_too(backend, pipe, monkeypatch):
    """A PC that cannot keep the encoder in RAM loads it for each prompt; the line fills up again meanwhile."""
    import _minimax_h3_image_tiny as tiny

    from core.inference import diffusion_minimax_h3_image_shared_encode as shared
    from core.inference import diffusion_prompt_cache as prompt_cache

    back = threading.Event()
    streamers = list(pipe._unsloth_h3_streamers)

    def load():
        shared.announce(back, (PROMPTS[1],))
        return tiny.make_text_encoder(pipe.tokenizer)

    monkeypatch.setattr(pipe, "text_encoder", None)
    monkeypatch.setattr(pipe, "_unsloth_h3_te_loader", load)
    pipe._unsloth_h3_streamers.clear()
    try:
        pipe.encode_prompt(PROMPTS[0], [])
        assert pipe.encode_prompt.is_cached(PROMPTS[1], [])
        shared_pass = pipe.encode_prompt(PROMPTS[1], [])
        prompt_cache.cache_for(pipe).clear()
        shared.withdraw(back)
        monkeypatch.setattr(
            pipe, "_unsloth_h3_te_loader", lambda: tiny.make_text_encoder(pipe.tokenizer)
        )
        own_pass = pipe.encode_prompt(PROMPTS[1], [])
    finally:
        shared.withdraw(back)
        pipe._unsloth_h3_streamers.extend(streamers)
    assert torch.equal(shared_pass[0], own_pass[0]) and torch.equal(shared_pass[1], own_pass[1])


def test_waiting_prompts_that_fill_the_card_are_dropped_and_this_one_runs_again(backend, pipe):
    """The render's own forward fails with the others beside it: it runs once more alone, and its result is the same."""
    from core.inference import diffusion_minimax_h3_image_shared_encode as shared
    from core.inference import diffusion_prompt_cache as prompt_cache

    want, _ = pipe.encode_prompt(PROMPTS[0], [])
    prompt_cache.cache_for(pipe).clear()
    layer = pipe.text_encoder.model.language_model.layers[7]
    real, calls = layer.forward, [0]

    def forward(*args, **kwargs):
        calls[0] += 1
        if calls[0] == 1:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return real(*args, **kwargs)

    waiting = threading.Event()
    shared.announce(waiting, (PROMPTS[1],))
    layer.forward = forward
    try:
        got, _ = pipe.encode_prompt(PROMPTS[0], [])
        assert calls[0] == 2 and torch.equal(got, want)
        assert not pipe.encode_prompt.is_cached(PROMPTS[1], [])
        shared.withdraw(waiting)
        calls[0] = 0
        with pytest.raises(torch.OutOfMemoryError):
            pipe.encode_prompt(PROMPTS[2], [])  # nobody waits: the error is this prompt's own
    finally:
        del layer.forward
        shared.withdraw(waiting)


def test_an_encoder_on_a_second_card_reads_the_waiting_prompts_too(tmp_path_factory, monkeypatch):
    import test_h3_image_encoder_card as two
    from core.inference import diffusion_minimax_h3_image_shared_encode as shared
    from core.inference import diffusion_prompt_cache as prompt_cache

    release = two.release.__wrapped__(tmp_path_factory)
    pipe, built = two._load(release, monkeypatch, card = True)
    monkeypatch.setattr(prompt_cache, "budget_bytes", lambda: 1 << 28)
    assert prompt_cache.install(pipe, identity = {"load": "h3"})
    alone = {}
    for prompt in PROMPTS:
        alone[prompt] = pipe.encode_prompt(prompt, [])[0].clone()
        prompt_cache.cache_for(pipe).clear()
    waiting = threading.Event()
    shared.announce(waiting, PROMPTS[1:])
    real, calls = two.h3i.qwen3vl_hidden_state, []
    monkeypatch.setattr(
        two.h3i, "qwen3vl_hidden_state", lambda *a, **k: calls.append(1) or real(*a, **k)
    )
    try:
        got = {p: pipe.encode_prompt(p, [])[0] for p in PROMPTS}
        # the first call reads its own prompt and prepares the inputs of the two others; the others read nothing
        assert len(calls) == 3 and len(built) == 1
        assert all(torch.equal(got[p], alone[p]) for p in PROMPTS)
        # a second card that holds the whole encoder copies nothing per prompt, so nothing is shared
        assert shared.encoder_moves(pipe)
        pipe._unsloth_h3_plan.te_resident_layers = shared.ENCODER_LAYERS
        assert not shared.encoder_moves(pipe)
    finally:
        shared.withdraw(waiting)
        pipe.release()


def test_the_others_never_cost_the_second_card_its_layers(tmp_path_factory, monkeypatch):
    import test_h3_image_encoder_card as two
    from core.inference import diffusion_minimax_h3_image_shared_encode as shared
    from core.inference import diffusion_prompt_cache as prompt_cache

    pipe, built = two._load(two.release.__wrapped__(tmp_path_factory), monkeypatch, card = True)
    monkeypatch.setattr(prompt_cache, "budget_bytes", lambda: 1 << 28)
    assert prompt_cache.install(pipe, identity = {"load": "h3"})
    want = pipe.encode_prompt(PROMPTS[0], [])[0].clone()
    prompt_cache.cache_for(pipe).clear()
    before = (pipe._unsloth_h3_plan.te_card, pipe._unsloth_h3_plan.te_resident_layers)
    real, calls = two.h3i.qwen3vl_hidden_state, []

    def hidden(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:  # after the waiting prompt's inputs: this prompt's own forward
            raise torch.OutOfMemoryError("CUDA out of memory")
        return real(*args, **kwargs)

    monkeypatch.setattr(two.h3i, "qwen3vl_hidden_state", hidden)
    try:
        with shared.waiting(threading.Event(), (PROMPTS[1],)):
            got = pipe.encode_prompt(PROMPTS[0], [])[0]
        plan = pipe._unsloth_h3_plan
        assert torch.equal(got, want) and len(calls) == 3 and len(built) == 1
        assert (plan.te_card, plan.te_resident_layers) == before
    finally:
        pipe.release()


def test_stop_of_the_first_user_leaves_the_waiting_prompts_to_themselves(backend, pipe):
    from core.inference import diffusion_minimax_h3_image_shared_encode as shared
    from core.inference import diffusion_prompt_cache as prompt_cache

    want, _ = pipe.encode_prompt(PROMPTS[1], [])
    prompt_cache.cache_for(pipe).clear()
    layer = pipe.text_encoder.model.language_model.layers[7]

    class Stopped(BaseException):
        pass

    def forward(*args, **kwargs):
        raise Stopped

    waiting = threading.Event()
    shared.announce(waiting, (PROMPTS[1],))
    layer.forward = forward
    try:
        with pytest.raises(Stopped):
            pipe.encode_prompt(PROMPTS[0], [])
    finally:
        del layer.forward
        shared.withdraw(waiting)
    assert not any(pipe.encode_prompt.is_cached(p, []) for p in PROMPTS[:2])
    got, _ = pipe.encode_prompt(PROMPTS[1], [])
    assert torch.equal(got, want)
