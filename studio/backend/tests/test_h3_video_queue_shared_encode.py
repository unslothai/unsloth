# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The video queue's waiting prompts are read in the running MiniMax-H3 clip's pass over the text encoder. The queue, the
routes, the engine, diffusers' leaf offloading and a tiny random MiniMax-H3 are real; the copy stream is a stand-in."""

from __future__ import annotations

import asyncio
import contextlib
import sys
import threading
import time
import types
from pathlib import Path

import pytest

pytest.importorskip("diffusers", minversion = "0.42")
torch = pytest.importorskip("torch")

_TESTS = Path(__file__).resolve().parent
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))

import routes.video as video_routes  # noqa: E402
from core.inference import diffusion_prompt_cache as prompt_cache  # noqa: E402
from core.inference import video as video_module  # noqa: E402
from core.inference.video_minimax_h3_te import h3_te_stop_scope  # noqa: E402
from models.inference import VideoGenerateRequest, VideoJobCreateRequest  # noqa: E402
from test_h3_te_stop import _all_groups_offloaded, _FakeBackend, _FakeStream  # noqa: E402
from test_openai_videos_route import (  # noqa: E402,F401 -- fixtures are found by name
    _healthy_diffusers,
    backend,
    client,
)
from test_video_h3_portrait_canvas import H3, _picture, tiny_pipe  # noqa: E402,F401

PAGE = "/api/inference/video/generate"
PROMPTS = ["a cat", "the dog runs", "a dog sings the cat runs"]
CLIP = dict(width = 480, height = 864, num_frames = 124, steps = 1, live_preview = False)


class _Encoder:
    """The tiny pipe with its encoder streamed leaf by leaf, as on every card that cannot hold it."""

    def __init__(self, pipe, groups) -> None:
        self.pipe, self.groups, self.uploaded = pipe, groups, 0

    def encode(self, prompt):
        from diffusers.modular_pipelines.minimax_h3 import encoders
        ids = self.pipe.tokenizer(prompt, add_special_tokens = False)["input_ids"]
        with torch.no_grad():
            return encoders.get_qwen3vl_prompt_embeds(
                self.pipe.text_encoder,
                self.pipe.processor,
                ids,
                {},
                50,
                torch.device("cpu"),
                torch.float32,
            )

    def forget(self):
        prompt_cache.cache_for(self.pipe).clear()
        self.uploaded = 0


@pytest.fixture
def encoder(tiny_pipe, monkeypatch):  # noqa: F811
    from diffusers.hooks import group_offloading as go

    from core.inference import diffusion_memory as dm
    from core.inference.video_minimax_h3_te import h3_trim_read_layers_, keep_h3_embedding_on_host

    if not hasattr(getattr(tiny_pipe, "processor", None), "create_mm_token_type_ids"):
        pytest.skip("this transformers' Qwen3VLProcessor has no create_mm_token_type_ids")
    model = tiny_pipe.text_encoder.model
    dm.install_group_offload_buffer_restore()
    state = _Encoder(tiny_pipe, [])

    @contextlib.contextmanager
    def upload(self):
        copies = {param: tensor.clone() for param, tensor in self.cpu_param_dict.items()}
        state.uploaded += sum(t.numel() * t.element_size() for t in copies.values())
        yield copies

    monkeypatch.setattr(go.ModuleGroup, "_pinned_memory_tensors", upload)
    stream = _FakeStream()
    monkeypatch.setattr(go, "TorchDeviceBackend", lambda _device: _FakeBackend(stream))
    h3_trim_read_layers_(
        tiny_pipe.text_encoder
    )  # 50 layers and an empty one, as the hosted INT8 encoder
    tiny_pipe.text_encoder.requires_grad_(False)
    go._apply_group_offloading(
        model,
        go.GroupOffloadingConfig(
            onload_device = torch.device("cpu"),
            offload_device = torch.device("cpu"),
            offload_type = go.GroupOffloadingType.LEAF_LEVEL,
            non_blocking = True,
            record_stream = False,
            low_cpu_mem_usage = True,
            stream = stream,
        ),
    )
    keep_h3_embedding_on_host(model)
    state.groups = dm._offload_groups(model)
    prompt_cache.install(tiny_pipe, identity = {"family": "minimax-h3"})
    state.forget()
    yield state
    prompt_cache.cache_for(tiny_pipe).clear()
    dm._remove_group_offload_hooks(model)


@pytest.fixture
def waiting(monkeypatch):
    from core.inference import video_minimax_h3_shared_encode as shared

    prompts = []
    monkeypatch.setattr(shared, "_queued", lambda: list(prompts))
    return prompts


def test_one_pass_reads_the_waiting_prompts_and_keeps_every_embedding(encoder, waiting):
    alone = {
        p: encoder.encode(p) for p in PROMPTS
    }  # the first forward also records the prefetch order
    encoder.forget()
    encoder.encode(PROMPTS[0])
    one_pass = encoder.uploaded
    encoder.forget()

    waiting += PROMPTS[1:]
    assert torch.equal(encoder.encode(PROMPTS[0]), alone[PROMPTS[0]])
    assert encoder.uploaded <= one_pass * 1.05
    assert _all_groups_offloaded(encoder.groups)
    shared_pass = encoder.uploaded
    for prompt in PROMPTS[1:]:
        assert torch.equal(encoder.encode(prompt), alone[prompt])
    assert encoder.uploaded == shared_pass, "the waiting prompts come from the cache"


def test_the_first_encode_after_a_load_records_the_same_prefetch_order(encoder, waiting):
    def followers():
        hooks = [
            m._diffusers_hook.get_hook("group_offloading")
            for m in encoder.pipe.text_encoder.model.modules()
            if hasattr(m, "_diffusers_hook")
        ]
        place = {id(g): i for i, g in enumerate(encoder.groups)}
        return [place.get(id(h.next_group)) for h in hooks if h is not None]

    waiting += PROMPTS[1:]
    shared = {p: encoder.encode(p) for p in PROMPTS}
    lazy = encoder.pipe.text_encoder.model._diffusers_hook.hooks
    assert "lazy_prefetch_group_offloading" not in lazy
    chain = [n for n in followers() if n is not None]
    assert len(set(chain)) == len(chain), "no weight is prefetched from two places"
    waiting.clear()
    encoder.forget()
    for prompt in PROMPTS:
        assert torch.equal(encoder.encode(prompt), shared[prompt])


@pytest.mark.parametrize("resident", ["every layer", "half"])
def test_an_encoder_kept_on_the_card(encoder, waiting, resident):
    from core.inference.video_minimax_h3_te import H3TeDeviceShare

    alone = {p: encoder.encode(p) for p in PROMPTS}
    encoder.forget()
    share = H3TeDeviceShare(encoder.pipe.text_encoder, "cpu")
    count = len(share.groups) // (1 if resident == "every layer" else 2)
    share.grow(count)
    waiting += PROMPTS[1:]
    assert torch.equal(encoder.encode(PROMPTS[0]), alone[PROMPTS[0]])
    cached = len(prompt_cache.cache_for(encoder.pipe))
    assert cached == (1 if resident == "every layer" else 3), "read only where a layer is copied"
    assert all(torch.equal(encoder.encode(p), alone[p]) for p in PROMPTS[1:])
    assert share.resident_count() == count
    share.shrink(0)
    assert _all_groups_offloaded(encoder.groups)


def test_a_stop_in_the_pass_puts_every_weight_back(encoder, waiting):
    expected = encoder.encode(PROMPTS[0])
    encoder.forget()
    waiting += PROMPTS[1:]
    seen = []

    def stop():
        seen.append(1)
        if len(seen) > 20:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt), h3_te_stop_scope(encoder.pipe, stop):
        encoder.encode(PROMPTS[0])
    assert _all_groups_offloaded(encoder.groups)
    assert len(prompt_cache.cache_for(encoder.pipe)) == 0
    assert torch.equal(encoder.encode(PROMPTS[0]), expected)


@pytest.mark.parametrize("whose", ["the waiting prompt", "the clip"])
def test_out_of_memory_leaves_the_clip_alone(encoder, waiting, whose, monkeypatch):
    expected = encoder.encode(PROMPTS[0])
    encoder.forget()
    waiting += PROMPTS[1:]
    layer = encoder.pipe.text_encoder.model.language_model.layers[7]
    real, calls = layer.forward, []

    def forward(*args, **kwargs):
        calls.append(1)
        if len(calls) == (1 if whose == "the clip" else 2):
            raise torch.OutOfMemoryError("full")
        return real(*args, **kwargs)

    monkeypatch.setattr(layer, "forward", forward)
    assert torch.equal(encoder.encode(PROMPTS[0]), expected)
    assert _all_groups_offloaded(encoder.groups)


def test_a_clip_removed_during_the_pass_is_not_kept_and_no_prompt_is_logged(
    encoder, monkeypatch, caplog
):
    from core.inference import video_minimax_h3_shared_encode as shared

    left = [PROMPTS[1:], PROMPTS[2:]]
    monkeypatch.setattr(shared, "_queued", lambda: left.pop(0))
    lines = []
    monkeypatch.setattr(
        shared,
        "logger",
        types.SimpleNamespace(
            info = lambda text, *a: lines.append(text % a),
            warning = lambda text, *a: lines.append(text % a),
        ),
    )
    encoder.encode(PROMPTS[0])
    assert len(prompt_cache.cache_for(encoder.pipe)) == 2 and not left
    encoder.forget()

    def refuse(_ids):
        raise ValueError(PROMPTS[1])  # a message that quotes the prompt

    monkeypatch.setattr(shared, "_queued", lambda: PROMPTS[1:])
    real = shared._QueuedPrompts.__init__
    monkeypatch.setattr(
        shared._QueuedPrompts,
        "__init__",
        lambda self, tokenizer, _known: real(self, tokenizer, refuse),
    )
    encoder.encode(PROMPTS[0])
    assert len(prompt_cache.cache_for(encoder.pipe)) == 1
    assert len(lines) == 2 and "ValueError" in lines[1]
    assert not any(prompt in line for prompt in PROMPTS for line in (*lines, caplog.text))


@pytest.fixture
def studio(client, encoder, monkeypatch):  # noqa: F811
    """``run(bodies, drop)``: queue the clips while the first one renders, before its encode; how many finished."""
    engine = video_module.VideoBackend()
    engine._state = video_module._VideoLoadState(
        pipe = encoder.pipe,
        family = H3,
        repo_id = "MiniMaxAI/MiniMax-H3",
        base_repo = H3.base_repo,
        device = "cpu",
        dtype = "float32",
        kind = "pipeline",
        h3_task = "fl2va",
    )
    monkeypatch.setattr(video_module, "get_video_backend", lambda: engine)
    # The pictures are not looked at: black frames decode and export fast.
    monkeypatch.setattr(
        encoder.pipe.vae,
        "decode",
        lambda _latents, **_kw: (
            torch.zeros(1, 3, CLIP["num_frames"], CLIP["height"], CLIP["width"]),
        ),
    )
    started, full = threading.Event(), threading.Event()
    real = engine.generate

    def generate(**kwargs):
        started.set()
        assert full.wait(60)
        return real(**kwargs)

    monkeypatch.setattr(engine, "generate", generate)

    def run(bodies, drop = None):
        ids = []
        for number, body in enumerate(bodies):
            answer = client.post(PAGE, json = {**CLIP, "seed": number, **body})
            assert answer.status_code == 200, answer.text
            ids.append(answer.json()["video_id"])
            if number == 0:
                assert started.wait(60)
        if drop is not None:
            gone = client.post(f"{PAGE}/cancel", json = {"video_id": ids.pop(drop)})
            assert gone.status_code == 200, gone.text
        full.set()
        for clip in ids:
            for _ in range(6000):
                asyncio.run(video_routes._drain_video_queue_once())
                state = client.get(f"{PAGE}-progress", params = {"video_id": clip}).json()
                if state.get("phase") in ("completed", "failed", "cancelled"):
                    break
                time.sleep(0.02)
            assert state["phase"] == "completed", state

    return run


def test_queued_clips_share_one_pass_over_the_encoder(studio, encoder, monkeypatch):
    from core.inference import video_minimax_h3_shared_encode as shared

    encoder.encode("a")
    one_pass = encoder.uploaded
    encoder.forget()
    picture = _picture(CLIP["width"], CLIP["height"])
    clips = [
        {"prompt": "sings", "first_frame": picture},
        *({"prompt": p} for p in (*PROMPTS[1:], "a dog")),
    ]
    studio(clips, drop = 3)
    assert encoder.uploaded < one_pass * 1.5, "the queued prompts are read in the first clip's pass"
    assert len(prompt_cache.cache_for(encoder.pipe)) == 3, "a clip taken off the queue is not read"

    def kept():
        before = encoder.uploaded
        embeddings = [encoder.encode(p) for p in PROMPTS[1:]]
        assert encoder.uploaded == before, "read from the cache"
        return embeddings

    together = kept()
    encoder.forget()
    # Against each clip's own encode in a render, not one made here: a render can run with more CPU threads than this
    # thread (4 against 2 on GitHub's Ubuntu runner), which changes the last bit of a matrix product.
    monkeypatch.setenv(shared.ENV, "0")
    studio(clips[:-1])
    assert encoder.uploaded > one_pass * 2.5, "every clip encodes for itself"
    assert all(torch.equal(a, b) for a, b in zip(together, kept(), strict = True))


def test_only_prompts_the_loaded_model_encodes_as_typed(monkeypatch):
    resident, other = ("MiniMaxAI/MiniMax-H3", "a"), ("MiniMaxAI/MiniMax-H3", "b")
    state = types.SimpleNamespace(family = types.SimpleNamespace(name = "minimax-h3"))
    engine = types.SimpleNamespace(generation_snapshot = lambda: ({}, state))
    monkeypatch.setattr(video_module, "get_video_backend", lambda: engine)
    monkeypatch.setattr(video_routes, "_resident_identity", lambda _status, _state: resident)

    def clip(
        prompt,
        page = True,
        **fields,
    ):
        given = {"pinned_model" if page else "batch_target": fields.pop("model", resident)}
        request = (VideoGenerateRequest if page else VideoJobCreateRequest)(prompt = prompt, **fields)
        return video_routes._QueuedVideo(
            id = prompt,
            account = types.SimpleNamespace(account_id = "a"),
            subject = "a",
            hf_token = None,
            body = None if page else request,
            reference = None,
            inputs = None,
            seed = 1,
            created_at = 0,
            model = "h3",
            size = "auto",
            seconds = "5",
            page = request if page else None,
            prompt = prompt if page else None,
            **given,
        )

    from_picture = clip("from a picture", page = False)
    from_picture.reference = "data"
    jobs = [
        clip("one"),
        clip("two", page = False),
        clip("another model", model = other),
        clip("no model yet", model = None),
        clip("start frame", first_frame = "data"),
        clip("end frame", page = False, last_frame = "data"),
        clip("references", reference_images = ["data"]),
        from_picture,
    ]
    monkeypatch.setattr(video_routes, "_VIDEO_QUEUE", jobs)
    assert video_routes._queued_h3_prompts() == ["one", "two"]
    state.family.name = "ltx-2.5"
    assert video_routes._queued_h3_prompts() == []


def test_a_queue_that_cannot_be_read_and_the_switch_leave_the_encode_alone(
    encoder, waiting, monkeypatch
):
    from core.inference import video_minimax_h3_shared_encode as shared

    expected = encoder.encode(PROMPTS[0])
    encoder.forget()
    waiting += PROMPTS[1:]
    monkeypatch.setenv(shared.ENV, "0")
    assert torch.equal(encoder.encode(PROMPTS[0]), expected)
    assert len(prompt_cache.cache_for(encoder.pipe)) == 1
    monkeypatch.delenv(shared.ENV)
    encoder.forget()
    monkeypatch.setattr(shared, "_queued", lambda: 1 / 0)
    assert torch.equal(encoder.encode(PROMPTS[0]), expected)
