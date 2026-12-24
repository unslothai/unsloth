# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Queued Wan clips that share one denoise (video_batch): every clip is its own solo render, a neighbour
never changes it, each clip decodes alone, a Stop is its own clip's, an out-of-memory batch renders its
clips one at a time, and the queue hands over only the compatible clips right behind its head.

The numeric tests run a tiny real Diffusers Wan pipeline on the CPU (random weights, a word tokenizer),
through the real VideoBackend; they skip where this Diffusers has no Wan pipeline."""

from __future__ import annotations

import asyncio
import dataclasses
import gc
import pickle
import threading
import time
import types
import weakref

import pytest

import core.inference.video as video_module
from core.inference import video_batch, video_gallery
from core.inference.video_families import (
    VIDEO_CANCELLED_MSG,
    VIDEO_GENERATION_BUSY_MSG,
    detect_video_family,
)

_SHAPE = dict(width = 32, height = 32, num_frames = 5, steps = 3, guidance = 4.0, fps = 16)


def _wan_classes():
    try:
        import torch  # noqa: F401
        from diffusers import (
            AutoencoderKLWan,
            UniPCMultistepScheduler,
            WanPipeline,
            WanTransformer3DModel,
        )
        from transformers import T5Config, T5EncoderModel
    except Exception as exc:  # noqa: BLE001 -- an old or broken Diffusers: no Wan pipeline to run
        pytest.skip(f"no Diffusers Wan pipeline here ({type(exc).__name__})")
    return (
        AutoencoderKLWan,
        UniPCMultistepScheduler,
        WanPipeline,
        WanTransformer3DModel,
        T5Config,
        T5EncoderModel,
    )


class _WordTokenizer:
    """Enough of a tokenizer for WanPipeline: one id per word, right-padded to ``max_length``."""

    model_max_length = 512

    def __call__(
        self,
        texts,
        *,
        padding = None,
        max_length = 16,
        **_kwargs,
    ):
        import torch

        texts = [texts] if isinstance(texts, str) else list(texts)
        ids = torch.zeros(len(texts), max_length, dtype = torch.long)
        mask = torch.zeros(len(texts), max_length, dtype = torch.long)
        for row, text in enumerate(texts):
            words = [sum(map(ord, word)) % 90 + 5 for word in text.split()][: max_length - 1] + [1]
            ids[row, : len(words)] = torch.tensor(words)
            mask[row, : len(words)] = 1
        return types.SimpleNamespace(input_ids = ids, attention_mask = mask)


def _tiny_wan(two_experts: bool = False):
    import torch

    (
        AutoencoderKLWan,
        UniPCMultistepScheduler,
        WanPipeline,
        WanTransformer3DModel,
        T5Config,
        T5EncoderModel,
    ) = _wan_classes()

    def transformer(seed):
        torch.manual_seed(seed)
        return WanTransformer3DModel(
            patch_size = (1, 2, 2),
            num_attention_heads = 2,
            attention_head_dim = 12,
            in_channels = 16,
            out_channels = 16,
            text_dim = 32,
            freq_dim = 256,
            ffn_dim = 32,
            num_layers = 2,
            cross_attn_norm = True,
            qk_norm = "rms_norm_across_heads",
            rope_max_seq_len = 32,
        ).eval()

    torch.manual_seed(0)
    vae = AutoencoderKLWan(
        base_dim = 3,
        z_dim = 16,
        dim_mult = [1, 1, 1, 1],
        num_res_blocks = 1,
        temperal_downsample = [False, True, True],
    ).eval()
    torch.manual_seed(0)
    text_encoder = T5EncoderModel(
        T5Config(
            vocab_size = 100,
            d_model = 32,
            d_kv = 8,
            d_ff = 37,
            num_layers = 2,
            num_heads = 4,
            relative_attention_num_buckets = 8,
        )
    ).eval()
    scheduler = UniPCMultistepScheduler(
        prediction_type = "flow_prediction", use_flow_sigmas = True, flow_shift = 3.0
    )
    extra = {}
    if two_experts:
        # The first step (t = 1000) is high noise, the rest low noise.
        extra = {"transformer_2": transformer(1), "boundary_ratio": 0.95}
    return WanPipeline(
        transformer = transformer(0),
        vae = vae,
        scheduler = scheduler,
        text_encoder = text_encoder,
        tokenizer = _WordTokenizer(),
        **extra,
    )


@pytest.fixture
def saved(monkeypatch):
    """Clips the backend saved, by id: (frames, recipe)."""
    clips: dict = {}

    def _save(
        mp4,
        meta,
        video_id = None,
    ):
        clips[video_id] = (pickle.loads(mp4), dict(meta))
        return {"id": video_id}

    monkeypatch.setattr(video_gallery, "save", _save)
    monkeypatch.setattr(video_gallery, "record_job_outcome", lambda *a, **k: None)
    return clips


def _backend(
    monkeypatch,
    *,
    two_experts = False,
    family = "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
):
    monkeypatch.setenv(video_batch.ENV, "force")
    from core.inference import diffusion_attention

    # The real CPU SDPA probe answers are this test's own: a later fake-torch test would read them back.
    monkeypatch.setattr(diffusion_attention, "_SDPA_PROBE_CACHE", {})
    # The tiny canvas is far below the trained sizes the shape check enforces.
    monkeypatch.setattr(video_module, "validate_video_request_shape", lambda *a, **k: None)
    backend = video_module.VideoBackend()
    pipe = _tiny_wan(two_experts)
    backend._state = video_module._VideoLoadState(
        pipe = pipe,
        family = detect_video_family(family),
        repo_id = "tiny/wan",
        base_repo = "tiny/wan",
        device = "cpu",
        dtype = "float32",
        kind = "pipeline",
    )
    # The frames themselves stand in for the mp4, so a comparison is exact.
    backend._encode_mp4 = lambda frames, fps, audio, pipe, **kw: pickle.dumps(frames)
    return backend


def _wait_idle(backend, timeout = 120.0) -> None:
    deadline = time.monotonic() + timeout
    # A single clip hands its slot on before its encode (_hand_off_encode); it is saved once its tail ends.
    while backend._generate_job_active or backend._encode_tail is not None:
        assert time.monotonic() < deadline, backend._gen
        time.sleep(0.02)


def _solo(backend, prompt, seed, video_id, **extra):
    backend.begin_generate(prompt = prompt, seed = seed, video_id = video_id, **_SHAPE, **extra)
    _wait_idle(backend)


def _batch(backend, rows, **extra):
    """rows: (prompt, seed, video_id); the first starts the job, the rest join it."""
    (prompt, seed, video_id), *rest = rows
    backend.begin_generate(
        prompt = prompt, seed = seed, video_id = video_id, batch_open = True, **_SHAPE, **extra
    )
    for prompt, seed, video_id in rest:
        backend.begin_generate(
            prompt = prompt, seed = seed, video_id = video_id, join = True, **_SHAPE, **extra
        )
    assert backend.seal_batch() == len(rows)
    _wait_idle(backend)


def _frames(saved, video_id):
    import numpy as np
    return np.asarray(saved[video_id][0])


# ---- numerics on a tiny real pipeline ----------------------------------------------------------


def _frames_are_exact_here() -> bool:
    """arm64 torch rounds float32 GEMMs by batch size, so a batched clip's final frames can differ from its solo
    render in the last bits there; x86 gives the same bytes."""
    import platform
    return platform.machine().lower() in ("x86_64", "amd64")


def test_each_batched_clip_is_byte_identical_to_its_solo_render(monkeypatch, saved):
    import torch

    backend = _backend(monkeypatch)
    first_inputs: dict = {}
    real_forward = type(backend._state.pipe.transformer).forward
    render = [None]

    def _record(self, hidden_states, *args, **kwargs):
        # The first denoiser call's latents and prompt embeddings come from the seed and the unbatched text
        # encoder, before any batched GEMM: they must match a solo render bit for bit on every CPU.
        first_inputs.setdefault(
            render[0],
            (hidden_states.detach().clone(), kwargs["encoder_hidden_states"].detach().clone()),
        )
        return real_forward(self, hidden_states, *args, **kwargs)

    monkeypatch.setattr(type(backend._state.pipe.transformer), "forward", _record)
    render[0] = "solo-cat"
    _solo(backend, "a cat on a sofa", 11, "solo-cat")
    render[0] = "solo-dog"
    _solo(backend, "a dog in the snow", 22, "solo-dog")
    render[0] = "batch"
    decodes: list = []
    vae = backend._state.pipe.vae
    real_decode = type(vae).decode

    def _decode(self, z, *args, **kwargs):
        decodes.append(int(z.shape[0]))
        return real_decode(self, z, *args, **kwargs)

    monkeypatch.setattr(type(vae), "decode", _decode)
    rows_seen: list = []

    def _forward(self, hidden_states, *args, **kwargs):
        rows_seen.append(int(hidden_states.shape[0]))
        return _record(self, hidden_states, *args, **kwargs)

    monkeypatch.setattr(type(backend._state.pipe.transformer), "forward", _forward)
    encoder_rows: list = []
    backend._state.pipe.text_encoder.register_forward_pre_hook(
        lambda module, args: encoder_rows.append(int(args[0].shape[0]))
    )
    _batch(backend, [("a cat on a sofa", 11, "b-cat"), ("a dog in the snow", 22, "b-dog")])
    # The text encoder saw one prompt per call (each clip's prompt and negative prompt), as in a solo render.
    assert encoder_rows == [1, 1, 1, 1]

    batch_latents, batch_prompts = first_inputs["batch"]
    for row, solo in enumerate(("solo-cat", "solo-dog")):
        solo_latents, solo_prompts = first_inputs[solo]
        assert torch.equal(
            batch_latents[row : row + 1], solo_latents
        ), f"{solo}: seed noise differs"
        assert torch.equal(
            batch_prompts[row : row + 1], solo_prompts
        ), f"{solo}: prompt embedding differs"
    assert (_frames(saved, "solo-cat") != _frames(saved, "solo-dog")).any()
    if _frames_are_exact_here():
        assert (_frames(saved, "b-cat") == _frames(saved, "solo-cat")).all()
        assert (_frames(saved, "b-dog") == _frames(saved, "solo-dog")).all()
    # One denoiser call per step and guidance branch holds both clips; each clip decodes alone.
    assert rows_seen and set(rows_seen) == {2}
    assert decodes == [1, 1]
    assert saved["b-dog"][1]["prompt"] == "a dog in the snow"
    assert saved["b-dog"][1]["seed"] == 22
    assert backend.generate_outcome("b-dog", video_module.current_account_id())["phase"] == (
        "completed"
    )


@pytest.mark.parametrize("target_row", [0, 1, 2])
def test_a_neighbours_prompt_and_seed_never_change_a_clip(monkeypatch, saved, target_row):
    """Fixed execution shape (three rows); only the neighbours change."""
    backend = _backend(monkeypatch)
    target = ("a red kite over a beach", 7)

    def rows(tag, neighbours):
        out = list(neighbours)
        out.insert(target_row, target)
        return [(prompt, seed, f"{tag}-{i}") for i, (prompt, seed) in enumerate(out)]

    _batch(backend, rows("x", [("a cat", 1), ("a dog", 2)]))
    _batch(backend, rows("y", [("a long winding mountain road at dusk", 99), ("rain", 3)]))
    assert (_frames(saved, f"x-{target_row}") == _frames(saved, f"y-{target_row}")).all()


def test_two_experts_switch_together_and_each_clip_matches_its_solo_render(monkeypatch, saved):
    backend = _backend(monkeypatch, two_experts = True, family = "Wan-AI/Wan2.2-T2V-A14B-Diffusers")
    pipe = backend._state.pipe
    seen: list = []
    for name in ("transformer", "transformer_2"):
        module = getattr(pipe, name)
        real = module.forward

        def _forward(
            hidden_states,
            *args,
            _real = real,
            _name = name,
            **kwargs,
        ):
            seen.append((_name, int(hidden_states.shape[0])))
            return _real(hidden_states, *args, **kwargs)

        module.forward = _forward
    _solo(backend, "a cat", 5, "solo-a", guidance_2 = 3.0)
    _solo(backend, "a dog", 6, "solo-b", guidance_2 = 3.0)
    seen.clear()
    _batch(backend, [("a cat", 5, "b-a"), ("a dog", 6, "b-b")], guidance_2 = 3.0)
    experts = [name for name, _ in seen]
    # Both experts ran, the high-noise one first, and every call held both clips.
    assert "transformer" in experts and "transformer_2" in experts
    assert experts.index("transformer_2") > experts.index("transformer")
    assert experts[experts.index("transformer_2") :].count("transformer") == 0
    assert {rows for _, rows in seen} == {2}
    assert (_frames(saved, "b-a") == _frames(saved, "solo-a")).all()
    assert (_frames(saved, "b-b") == _frames(saved, "solo-b")).all()


def test_an_out_of_memory_batch_renders_its_clips_one_at_a_time(monkeypatch, saved):
    backend = _backend(monkeypatch)
    _solo(backend, "a cat", 1, "solo-cat")
    _solo(backend, "a dog", 2, "solo-dog")
    pipe_cls = type(backend._state.pipe)
    real_call = pipe_cls.__call__
    calls: list = []

    def _call(self, *args, **kwargs):
        prompt = kwargs.get("prompt")
        calls.append(prompt)
        if isinstance(prompt, list) and len(prompt) > 1:
            raise RuntimeError("CUDA out of memory. Tried to allocate 9.00 GiB")
        return real_call(self, *args, **kwargs)

    monkeypatch.setattr(pipe_cls, "__call__", _call)
    _batch(backend, [("a cat", 1, "b-cat"), ("a dog", None, "b-dog")])
    assert calls[0] == ["a cat", "a dog"] and calls[1:] == ["a cat", "a dog"]
    assert (_frames(saved, "b-cat") == _frames(saved, "solo-cat")).all()
    # Unseeded: the rerun replays the seed drawn for the batch, and the recipe returns it.
    assert set(saved) == {"solo-cat", "solo-dog", "b-cat", "b-dog"}
    assert isinstance(saved["b-dog"][1]["seed"], int)


def test_an_oom_retry_after_streaming_redraws_every_clips_own_noise(monkeypatch, saved):
    """A batch whose first attempt drew its noise and then ran out of memory is retried streamed: every row's
    generator is reseeded to its own clip's seed, so the retry still renders each clip's solo noise."""
    import torch
    from core.inference import video_stream_residency

    backend = _backend(monkeypatch)
    _solo(backend, "a cat", 1, "solo-cat")
    _solo(backend, "a dog", 2, "solo-dog")
    monkeypatch.setattr(video_stream_residency, "may_stream_after_oom", lambda pipe: True)
    streamed: list = []
    monkeypatch.setattr(
        video_stream_residency,
        "stream_after_oom",
        lambda pipe, logger = None: streamed.append(1) or True,
    )
    pipe_cls = type(backend._state.pipe)
    real_call = pipe_cls.__call__
    calls: list = []

    def _call(self, *args, **kwargs):
        calls.append(kwargs.get("prompt"))
        generator = kwargs.get("generator")
        if len(calls) == 1 and isinstance(generator, list):
            # The failed attempt consumed noise from every row's generator before running out of memory.
            for row_generator in generator:
                torch.randn(64, generator = row_generator)
            raise RuntimeError("CUDA out of memory. Tried to allocate 9.00 GiB")
        return real_call(self, *args, **kwargs)

    monkeypatch.setattr(pipe_cls, "__call__", _call)
    _batch(backend, [("a cat", 1, "b-cat"), ("a dog", 2, "b-dog")])
    # Retried once as the same batch, not split into solo renders.
    assert calls == [["a cat", "a dog"], ["a cat", "a dog"]] and streamed == [1]
    assert (_frames(saved, "b-cat") == _frames(saved, "solo-cat")).all()
    assert (_frames(saved, "b-dog") == _frames(saved, "solo-dog")).all()
    assert saved["b-dog"][1]["seed"] == 2


@pytest.mark.parametrize("path", ["batch", "serial", "failed"])
def test_a_rider_from_another_account_is_persisted_as_that_account(monkeypatch, saved, path):
    """The job's worker thread acts for the job's account; a rider queued by another account has its clip,
    recipe and job outcome written to its own account's storage on every path: the shared batch, the
    one at a time rerun after an out of memory batch, and a batch that failed."""
    from utils.account_context import AccountContext, bind_account, reset_account

    saved_as: dict = {}
    outcomes_as: dict = {}
    real_save = video_gallery.save

    def _save(
        mp4,
        meta,
        video_id = None,
    ):
        saved_as[video_id] = video_module.current_account_id()
        return real_save(mp4, meta, video_id = video_id)

    def _record(
        video_id,
        *,
        completed_at,
        error = None,
    ):
        outcomes_as[video_id] = (video_module.current_account_id(), error)

    monkeypatch.setattr(video_gallery, "save", _save)
    monkeypatch.setattr(video_gallery, "record_job_outcome", _record)
    backend = _backend(monkeypatch)
    if path != "batch":
        pipe_cls = type(backend._state.pipe)
        real_call = pipe_cls.__call__

        def _call(self, *args, **kwargs):
            prompt = kwargs.get("prompt")
            if isinstance(prompt, list) and len(prompt) > 1:
                if path == "serial":
                    raise RuntimeError("CUDA out of memory. Tried to allocate 9.00 GiB")
                raise RuntimeError("the denoiser broke")
            return real_call(self, *args, **kwargs)

        monkeypatch.setattr(pipe_cls, "__call__", _call)
    leader = video_module.current_account_id()
    backend.begin_generate(prompt = "a cat", seed = 1, video_id = "lead", batch_open = True, **_SHAPE)
    token = bind_account(AccountContext("acct-bob", "bob"))
    try:
        backend.begin_generate(prompt = "a dog", seed = 2, video_id = "ride", join = True, **_SHAPE)
    finally:
        reset_account(token)
    assert backend.seal_batch() == 2
    _wait_idle(backend)
    assert leader != "acct-bob"
    if path == "failed":
        assert set(saved_as) == set()
        assert outcomes_as["ride"][0] == "acct-bob" and outcomes_as["ride"][1]
        assert outcomes_as["lead"][0] == leader
        return
    assert saved_as == {"lead": leader, "ride": "acct-bob"}
    assert outcomes_as == {"lead": (leader, None), "ride": ("acct-bob", None)}
    assert backend.generate_outcome("ride", "acct-bob")["phase"] == "completed"


def test_a_forced_batch_on_a_compiled_and_graphed_wan_load_renders_each_clip_alone(
    monkeypatch, saved
):
    pytest.importorskip("torch")
    backend = _backend(monkeypatch)
    pipe = backend._state.pipe
    compiles: list = []

    def _backend_fn(gm, example_inputs):
        compiles.append(len(example_inputs))
        return gm.forward

    for block in pipe.transformer.blocks:
        block.compile(backend = _backend_fn)

    class _Graphs:
        bypassed = False
        seen: list = []

        def set_bypass(self, on):
            self.bypassed = bool(on)
            self.seen.append(bool(on))
            return self

    graphs = _Graphs()
    pipe._unsloth_cuda_graphs = (graphs,)
    _solo(backend, "a cat", 1, "solo-cat")
    _solo(backend, "a dog", 2, "solo-dog")
    compiled_before = len(compiles)
    assert compiled_before > 0
    rows: list = []
    pipe.transformer.register_forward_pre_hook(
        lambda module, args, kwargs: rows.append(
            int(kwargs.get("hidden_states", args[0] if args else None).shape[0])
        ),
        with_kwargs = True,
    )
    backend.begin_generate(prompt = "a cat", seed = 1, video_id = "b-cat", batch_open = True, **_SHAPE)
    with pytest.raises(RuntimeError, match = VIDEO_GENERATION_BUSY_MSG):
        backend.begin_generate(prompt = "a dog", seed = 2, video_id = "b-dog", join = True, **_SHAPE)
    _wait_idle(backend)
    _solo(backend, "a dog", 2, "b-dog")
    assert set(rows) == {1}
    assert len(compiles) == compiled_before
    assert True not in graphs.seen and graphs.bypassed is False
    assert (_frames(saved, "b-cat") == _frames(saved, "solo-cat")).all()
    assert (_frames(saved, "b-dog") == _frames(saved, "solo-dog")).all()


def test_auto_batches_a_guided_clip_on_a_low_vram_load(monkeypatch, saved):
    """Auto at the Wan default guidance (CFG above 1): the measured placement (Low VRAM, eager) batches."""
    backend = _backend(monkeypatch)
    monkeypatch.delenv(video_batch.ENV)
    # The tiny load renders on the CPU; this is the measured card's path.
    monkeypatch.setattr(video_batch, "auto_card_decline", lambda state: None)
    # ... and its measured shape (the tiny one stands in for 960x544x33 at 12 steps).
    tiny = (_SHAPE["width"], _SHAPE["height"], _SHAPE["num_frames"], _SHAPE["steps"])
    monkeypatch.setitem(video_batch.AUTO_SHAPES, "wan2.2-ti2v-5b", frozenset({tiny}))
    object.__setattr__(backend._state, "memory_mode", "low_vram")
    object.__setattr__(backend._state, "offload_policy", "group")
    backend.begin_generate(prompt = "a cat", seed = 1, video_id = "l2", batch_open = True, **_SHAPE)
    backend.begin_generate(prompt = "a dog", seed = 2, video_id = "r2", join = True, **_SHAPE)
    assert backend.seal_batch() == 2
    _wait_idle(backend)
    assert {"l2", "r2"} <= set(saved)


def test_auto_step_cache_judges_a_blank_step_count_on_the_load_default(monkeypatch, saved):
    backend = _backend(monkeypatch)
    monkeypatch.setattr(video_module, "maybe_toggle_step_cache", lambda view, **kw: None)
    monkeypatch.setattr(
        "core.inference.diffusion_autoopt.runtime.auto_cache_steps",
        lambda base, runner, steps: (steps, None),
    )
    monkeypatch.setattr(backend, "_reset_step_cache", lambda pipe: None)
    monkeypatch.setattr(video_module, "_generation_defaults", lambda state: (3, 4.0), raising = False)
    object.__setattr__(backend._state, "cache_auto", True)
    object.__setattr__(
        backend._state, "family", dataclasses.replace(backend._state.family, default_steps = 50)
    )
    blank = {k: v for k, v in _SHAPE.items() if k != "steps"}
    reached, release = _hold_steps(monkeypatch, backend)
    backend.begin_generate(prompt = "a", seed = 1, video_id = "lead", batch_open = True, **blank)
    backend.begin_generate(prompt = "b", seed = 2, video_id = "ride", join = True, **_SHAPE)
    assert backend.seal_batch() == 2
    release.set()
    _wait_idle(backend)
    assert set(saved) == {"lead", "ride"}


def test_auto_step_cache_keeps_clips_apart(monkeypatch, saved):
    """FBCache's residual test spans the whole batch: Auto's cache refuses a join at its step count, and a cache
    that engages anyway renders the clips one at a time, each its own solo render."""
    backend = _backend(monkeypatch)
    engaged = {"mode": None}
    monkeypatch.setattr(video_module, "maybe_toggle_step_cache", lambda view, **kw: engaged["mode"])
    monkeypatch.setattr(
        "core.inference.diffusion_autoopt.runtime.auto_cache_steps",
        lambda base, runner, steps: (steps, None),
    )
    monkeypatch.setattr(backend, "_reset_step_cache", lambda pipe: None)
    object.__setattr__(backend._state, "cache_auto", True)
    reached, release = _hold_steps(monkeypatch, backend)
    long = {**_SHAPE, "steps": 20}
    backend.begin_generate(prompt = "a cat", seed = 1, video_id = "lead", batch_open = True, **long)
    with pytest.raises(RuntimeError, match = VIDEO_GENERATION_BUSY_MSG):
        backend.begin_generate(prompt = "a dog", seed = 2, video_id = "ride", join = True, **long)
    backend.seal_batch()
    release.set()
    _wait_idle(backend)
    _solo(backend, "a cat", 1, "solo-cat")
    _solo(backend, "a dog", 2, "solo-dog")
    # Below Auto's step count the clips join, then the request-time toggle engages a cache anyway.
    engaged["mode"] = "fbcache"
    calls: list = []
    pipe_cls = type(backend._state.pipe)
    real_call = pipe_cls.__call__

    def _call(self, *args, **kwargs):
        calls.append(kwargs.get("prompt"))
        return real_call(self, *args, **kwargs)

    monkeypatch.setattr(pipe_cls, "__call__", _call)
    _batch(backend, [("a cat", 1, "b-cat"), ("a dog", 2, "b-dog")])
    # No batched denoise ran: the clips rendered one at a time.
    assert calls == ["a cat", "a dog"]
    assert (_frames(saved, "b-cat") == _frames(saved, "solo-cat")).all()
    assert (_frames(saved, "b-dog") == _frames(saved, "solo-dog")).all()


# ---- one clip's Stop, progress and outcome -------------------------------------------------------


def _hold_steps(monkeypatch, backend):
    """Pause the shared denoise after its first step until released."""
    release = threading.Event()
    reached = threading.Event()
    pipe = backend._state.pipe
    real = pipe.scheduler.step

    def _step(*args, **kwargs):
        out = real(*args, **kwargs)
        reached.set()
        release.wait(30)
        return out

    monkeypatch.setattr(pipe.scheduler, "step", _step)
    return reached, release


def _start_pair(backend):
    backend.begin_generate(prompt = "a cat", seed = 1, video_id = "lead", batch_open = True, **_SHAPE)
    backend.begin_generate(prompt = "a dog", seed = 2, video_id = "ride", join = True, **_SHAPE)
    backend.seal_batch()


def test_a_riders_stop_settles_only_its_clip_at_once(monkeypatch, saved):
    backend = _backend(monkeypatch)
    reached, release = _hold_steps(monkeypatch, backend)
    _start_pair(backend)
    assert reached.wait(60)
    account = video_module.current_account_id()
    live = backend.member_progress("ride", account)
    assert live["active"] is True and live["video_id"] == "ride" and "preview" not in live
    assert backend.cancel_generate(expected_video_id = "ride", expected_account = account)
    # Settled before the shared denoise ends.
    assert backend.generate_outcome("ride", account)["error"] == VIDEO_CANCELLED_MSG
    assert backend._generate_job_active
    release.set()
    _wait_idle(backend)
    assert set(saved) == {"lead"}
    assert backend.generate_outcome("lead", account)["phase"] == "completed"


def test_the_jobs_own_stop_keeps_its_riders_rendering(monkeypatch, saved):
    backend = _backend(monkeypatch)
    reached, release = _hold_steps(monkeypatch, backend)
    _start_pair(backend)
    assert reached.wait(60)
    account = video_module.current_account_id()
    assert backend.cancel_generate(expected_video_id = "lead", expected_account = account)
    assert backend.progress_for_video("lead")["error"] == VIDEO_CANCELLED_MSG
    release.set()
    _wait_idle(backend)
    assert set(saved) == {"ride"}
    assert backend.generate_outcome("lead", account)["error"] == VIDEO_CANCELLED_MSG


def test_the_jobs_own_stop_before_the_seal_keeps_its_rider_and_refuses_new_ones(monkeypatch, saved):
    backend = _backend(monkeypatch)
    account = video_module.current_account_id()
    backend.begin_generate(prompt = "a cat", seed = 1, video_id = "lead", batch_open = True, **_SHAPE)
    backend.begin_generate(prompt = "a dog", seed = 2, video_id = "ride", join = True, **_SHAPE)
    assert backend.cancel_generate(expected_video_id = "lead", expected_account = account)
    with pytest.raises(RuntimeError, match = VIDEO_GENERATION_BUSY_MSG):
        backend.begin_generate(prompt = "a bird", seed = 3, video_id = "late", join = True, **_SHAPE)
    backend.seal_batch()
    _wait_idle(backend)
    assert set(saved) == {"ride"}
    assert backend.generate_outcome("ride", account)["phase"] == "completed"
    assert backend.generate_outcome("lead", account)["error"] == VIDEO_CANCELLED_MSG


def test_everyone_stopping_stops_the_denoise(monkeypatch, saved):
    backend = _backend(monkeypatch)
    reached, release = _hold_steps(monkeypatch, backend)
    _start_pair(backend)
    assert reached.wait(60)
    account = video_module.current_account_id()
    assert backend.cancel_generate(expected_video_id = "ride", expected_account = account)
    assert backend.cancel_generate(expected_video_id = "lead", expected_account = account)
    release.set()
    _wait_idle(backend)
    assert saved == {}
    assert backend._gen.get("error") == VIDEO_CANCELLED_MSG


@pytest.mark.parametrize(
    "stops, kept, exported",
    [
        (["ride"], {"lead"}, [1, 3]),
        (["lead"], {"ride"}, [3, 3]),
        (["ride", "lead"], set(), [1, 0]),
    ],
)
def test_a_stop_during_a_shared_export_ends_only_the_stopped_clips(
    monkeypatch, saved, stops, kept, exported
):
    from core.inference.stop_pacing import check_export_stop

    backend = _backend(monkeypatch)
    account = video_module.current_account_id()
    written = []

    def _encode(frames, *_args, **_kwargs):
        written.append(0)
        for _ in range(3):
            check_export_stop()
            written[-1] += 1
            if written == [1]:
                for vid in stops:
                    assert backend.cancel_generate(expected_video_id = vid, expected_account = account)
        return pickle.dumps(frames)

    backend._encode_mp4 = _encode
    _start_pair(backend)
    _wait_idle(backend)
    assert written == exported and set(saved) == kept
    for vid in stops:
        assert backend.generate_outcome(vid, account)["error"] == VIDEO_CANCELLED_MSG


class _DecodeCalls:
    """Counts the VAE decoder calls and runs ``then`` after the first one."""

    def __init__(self, backend, then):
        self.count = 0
        self.decoder = backend._state.pipe.vae.decoder
        self.then = then

    def __enter__(self):
        def done(*_):
            self.count += 1
            if self.count == 1:
                self.then()

        self.handle = self.decoder.register_forward_hook(done)
        return self

    def __exit__(self, *_exc):
        self.handle.remove()


_FIVE_LATENT_FRAMES = dict(_SHAPE, num_frames = 17, width = 64, height = 64)


@pytest.mark.parametrize("enabled, tiled", [(True, False), (True, True), (False, False)])
@pytest.mark.parametrize(
    "family", ["Wan-AI/Wan2.2-TI2V-5B-Diffusers", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"]
)
def test_a_stop_during_the_wan_decode_skips_its_remaining_calls(
    monkeypatch, enabled, tiled, family
):
    monkeypatch.setenv("UNSLOTH_VIDEO_STOP", "1" if enabled else "0")
    backend = _backend(monkeypatch, family = family)
    vae = backend._state.pipe.vae
    if tiled:
        from core.inference.diffusion_vae_fused import install_wan_tile_batch
        vae.enable_tiling(
            tile_sample_min_height = 48,
            tile_sample_min_width = 48,
            tile_sample_stride_height = 32,
            tile_sample_stride_width = 32,
        )
        if not install_wan_tile_batch(vae):
            pytest.skip("unrecognised diffusers tile loop")
    args = dict(_FIVE_LATENT_FRAMES, prompt = "a fox", seed = 17)
    whole = pickle.loads(backend.generate(**args)["mp4_bytes"])
    hooks = tuple(vae.decoder._forward_pre_hooks)
    with _DecodeCalls(backend, backend.cancel_generate) as calls:
        with pytest.raises(RuntimeError) as error:
            backend.generate(**args)
    assert str(error.value) == VIDEO_CANCELLED_MSG
    assert calls.count == (1 if enabled else 5)
    # The Stop is not a failure of the batched tiles, and leaves no feature cache or hook behind.
    assert not getattr(vae, "_unsloth_vae_fused_failed", False)
    assert all(value is None for value in vae._feat_map)
    assert tuple(vae.decoder._forward_pre_hooks) == hooks
    again = pickle.loads(backend.generate(**args)["mp4_bytes"])
    assert (again == whole).all()


def test_a_compiled_wan_decode_gets_no_hook(monkeypatch):
    backend = _backend(monkeypatch)
    state = backend._state
    decoder = state.pipe.vae.decoder
    before = len(decoder._forward_pre_hooks)
    for value, added in ((None, 1), (True, 0)):
        state.pipe.vae._unsloth_compiled_decode = value
        with video_module._video_stop(state.pipe, state.family, lambda: None):
            assert len(decoder._forward_pre_hooks) == before + added


def _lend_a_second_card(
    monkeypatch,
    pipe,
    split = True,
):
    """Both halves of the split decode run on the CPU, on the two threads they have on two cards."""
    import torch
    from core.inference import video_vae_multigpu as vm

    pipe.vae.enable_tiling(
        tile_sample_min_height = 48,
        tile_sample_min_width = 48,
        tile_sample_stride_height = 32,
        tile_sample_stride_width = 32,
    )
    assert vm.install(pipe, 1)
    if split:
        cpu = torch.device("cpu")
        monkeypatch.setattr(
            vm, "_try_split", lambda vae, z, *_: (vm.split_tiled_decode(vae, z, cpu), "split")
        )
    return vm


class _TwoCardCalls:
    """Counts the decoder calls of each card. Both finish one, ``then`` runs on ``where``, and both go on."""

    def __init__(self, monkeypatch, decoder, then, where, cards):
        self.count = dict.fromkeys(cards, 0)
        self.together = threading.Barrier(len(cards), timeout = 60)
        forward = type(decoder).forward

        def counted(module, *args, **kwargs):
            out = forward(module, *args, **kwargs)
            card = "partner" if threading.current_thread().name == "unsloth-vae-split" else "load"
            self.count[card] += 1
            if self.count[card] == 1:
                if card == where:
                    then()
                self.together.wait()
            return out

        monkeypatch.setattr(type(decoder), "forward", counted)


@pytest.mark.parametrize(
    "where, split, tiled, all_calls",
    [
        ("load", True, True, {"load": 10, "partner": 10}),
        ("partner", True, True, {"load": 10, "partner": 10}),
        ("load", False, True, {"load": 20}),
        ("load", False, False, {"load": 5}),
    ],
    ids = ["split-load-card", "split-partner-card", "one-card", "untiled"],
)
@pytest.mark.parametrize("enabled", [True, False])
def test_a_stop_during_a_wan_decode_with_a_lent_card(
    monkeypatch, enabled, where, split, tiled, all_calls
):
    monkeypatch.setenv("UNSLOTH_VIDEO_STOP", "1" if enabled else "0")
    backend = _backend(monkeypatch)
    pipe = backend._state.pipe
    vae = pipe.vae
    vm = _lend_a_second_card(monkeypatch, pipe, split)
    vae.use_tiling = tiled
    args = dict(_FIVE_LATENT_FRAMES, prompt = "a fox", seed = 17)
    whole = pickle.loads(backend.generate(**args)["mp4_bytes"])
    hooks, before = tuple(vae.decoder._forward_pre_hooks), vm.stats(pipe)
    with monkeypatch.context() as patched:
        calls = _TwoCardCalls(patched, vae.decoder, backend.cancel_generate, where, all_calls)
        with pytest.raises(RuntimeError) as error:
            backend.generate(**args)
    assert str(error.value) == VIDEO_CANCELLED_MSG
    assert calls.count == (dict.fromkeys(all_calls, 1) if enabled else all_calls)
    if split and enabled:
        assert vm.stats(pipe) == before  # neither a finished split nor a one-card retry
    # Nothing is left of the stopped decode: no thread, feature cache, hook or cancel check.
    assert not [t for t in threading.enumerate() if t.name == "unsloth-vae-split"]
    assert all(value is None for value in vae._feat_map)
    assert tuple(vae.decoder._forward_pre_hooks) == hooks
    assert getattr(vae, vm._ATTR).get("check_cancel") is None
    again = pickle.loads(backend.generate(**args)["mp4_bytes"])
    assert (again == whole).all()


@pytest.mark.parametrize("stopped", [("lead",), ("lead", "ride")])
def test_a_stop_during_a_batched_split_decode_spares_the_other_clip(monkeypatch, saved, stopped):
    backend = _backend(monkeypatch)
    pipe = backend._state.pipe
    account = video_module.current_account_id()
    _lend_a_second_card(monkeypatch, pipe)

    def render(then):
        saved.clear()
        with monkeypatch.context() as patched:
            calls = _TwoCardCalls(
                patched, pipe.vae.decoder, then, "load", {"load": 0, "partner": 0}
            )
            for prompt, seed, video_id, extra in (
                ("a cat", 1, "lead", {"batch_open": True}),
                ("a dog", 2, "ride", {"join": True}),
            ):
                backend.begin_generate(
                    prompt = prompt, seed = seed, video_id = video_id, **_FIVE_LATENT_FRAMES, **extra
                )
            assert backend.seal_batch() == 2
            _wait_idle(backend)
        return calls.count

    def stop():
        for video_id in stopped:
            assert backend.cancel_generate(expected_video_id = video_id, expected_account = account)

    full = render(lambda: None)
    whole = {video_id: _frames(saved, video_id) for video_id in saved}
    assert full["load"] == full["partner"] > 1 and set(whole) == {"lead", "ride"}
    assert render(stop) == ({"load": 1, "partner": 1} if len(stopped) == 2 else full)
    assert set(saved) == set(whole) - set(stopped)
    for video_id in saved:
        assert (_frames(saved, video_id) == whole[video_id]).all()


@pytest.mark.parametrize("stopped", [("lead",), ("ride",), ("lead", "ride")])
def test_a_stop_during_a_batched_decode_spares_the_other_clip(monkeypatch, saved, stopped):
    backend = _backend(monkeypatch)
    account = video_module.current_account_id()

    def render(then):
        saved.clear()
        with _DecodeCalls(backend, then) as calls:
            for prompt, seed, video_id, extra in (
                ("a cat", 1, "lead", {"batch_open": True}),
                ("a dog", 2, "ride", {"join": True}),
            ):
                backend.begin_generate(
                    prompt = prompt, seed = seed, video_id = video_id, **_FIVE_LATENT_FRAMES, **extra
                )
            assert backend.seal_batch() == 2
            _wait_idle(backend)
        return calls.count

    def stop():
        for video_id in stopped:
            assert backend.cancel_generate(expected_video_id = video_id, expected_account = account)

    assert render(lambda: None) == 10
    whole = {video_id: _frames(saved, video_id) for video_id in saved}
    # Both clips decode while either is still wanted.
    assert render(stop) == (1 if len(stopped) == 2 else 10)
    assert set(saved) == set(whole) - set(stopped)
    for video_id in saved:
        assert (_frames(saved, video_id) == whole[video_id]).all()


# ---- who may join ---------------------------------------------------------------------------------


def test_join_is_refused_without_a_gathering_batch_or_with_another_shape(monkeypatch, saved):
    backend = _backend(monkeypatch)
    with pytest.raises(RuntimeError, match = VIDEO_GENERATION_BUSY_MSG):
        backend.begin_generate(prompt = "x", video_id = "j0", join = True, **_SHAPE)
    reached, release = _hold_steps(monkeypatch, backend)
    backend.begin_generate(prompt = "a", seed = 1, video_id = "lead", batch_open = True, **_SHAPE)
    for change in ({"num_frames": 9}, {"steps": 4}, {"guidance": 2.0}, {"width": 64}):
        with pytest.raises(RuntimeError, match = VIDEO_GENERATION_BUSY_MSG):
            backend.begin_generate(prompt = "b", video_id = "j1", join = True, **{**_SHAPE, **change})
    backend.seal_batch()
    with pytest.raises(RuntimeError, match = VIDEO_GENERATION_BUSY_MSG):
        backend.begin_generate(prompt = "c", video_id = "j2", join = True, **_SHAPE)
    release.set()
    _wait_idle(backend)
    assert set(saved) == {"lead"}


@pytest.mark.parametrize("lead_blank", [False, True])
def test_a_blank_guidance_joins_a_batch_at_its_explicit_default(monkeypatch, saved, lead_blank):
    backend = _backend(monkeypatch)
    default = float(backend.status()["defaults"]["guidance"])
    explicit = {**_SHAPE, "guidance": default}
    blank = {k: v for k, v in _SHAPE.items() if k != "guidance"}
    lead, ride = (blank, explicit) if lead_blank else (explicit, blank)
    reached, release = _hold_steps(monkeypatch, backend)
    backend.begin_generate(prompt = "a", seed = 1, video_id = "lead", batch_open = True, **lead)
    with pytest.raises(RuntimeError, match = VIDEO_GENERATION_BUSY_MSG):
        backend.begin_generate(
            prompt = "c", video_id = "other", join = True, **{**_SHAPE, "guidance": default + 1.0}
        )
    backend.begin_generate(prompt = "b", seed = 2, video_id = "ride", join = True, **ride)
    assert backend.seal_batch() == 2
    release.set()
    _wait_idle(backend)
    assert set(saved) == {"lead", "ride"}
    assert saved["lead"][1]["guidance"] == saved["ride"][1]["guidance"] == default


def test_a_single_clip_never_waits_or_forms_a_batch(monkeypatch, saved):
    backend = _backend(monkeypatch)
    sealed: list = []
    monkeypatch.setattr(backend, "_seal_batch_rows", lambda *a, **k: sealed.append(a) or [])
    started = time.monotonic()
    _solo(backend, "a cat", 1, "solo")
    assert sealed == [] and backend._forming is None
    assert time.monotonic() - started < video_batch.SEAL_TIMEOUT_S


def test_a_gathering_batch_nobody_joined_renders_the_single_clip(monkeypatch, saved):
    backend = _backend(monkeypatch)
    _solo(backend, "a cat", 1, "solo")
    backend.begin_generate(prompt = "a cat", seed = 1, video_id = "alone", batch_open = True, **_SHAPE)
    assert backend.seal_batch() == 1
    _wait_idle(backend)
    assert (_frames(saved, "alone") == _frames(saved, "solo")).all()


# ---- the job slot around the encode (#19817's handoff) ---------------------------------------------


def _watch_encodes(backend, monkeypatch):
    """Record, per encode, whether the generate lock and the job slot were held, and every slot handoff."""
    encodes: list = []
    handoffs: list = []
    inner = backend._encode_mp4

    def _encode(frames, fps, audio, pipe, **kw):
        encodes.append(
            {
                "locked": backend._generate_lock.locked(),
                "slot_busy": backend._generate_job_active,
                "tail": backend._encode_tail is not None,
            }
        )
        return inner(frames, fps, audio, pipe, **kw)

    backend._encode_mp4 = _encode
    real_hand_off = backend._hand_off_encode

    def _hand_off(*args, **kwargs):
        handed = real_hand_off(*args, **kwargs)
        handoffs.append(handed)
        return handed

    monkeypatch.setattr(backend, "_hand_off_encode", _hand_off)
    monkeypatch.delenv("UNSLOTH_VIDEO_ENCODE_OUTSIDE_LOCK", raising = False)
    return encodes, handoffs


def test_a_batched_job_keeps_its_slot_until_every_clip_is_saved(monkeypatch, saved):
    backend = _backend(monkeypatch)
    encodes, handoffs = _watch_encodes(backend, monkeypatch)
    _batch(backend, [("a cat", 1, "lead"), ("a dog", 2, "ride")])
    assert set(saved) == {"lead", "ride"}
    assert saved["lead"][1]["seed"] == 1 and saved["ride"][1]["seed"] == 2
    # Never handed on: the next queued clip starts only after both clips are saved and settled.
    assert handoffs == [] and backend._encode_tail is None
    # A shared denoise encodes every clip in the job, under the lock, as before #19817.
    assert encodes == [{"locked": True, "slot_busy": True, "tail": False}] * 2
    account = video_module.current_account_id()
    assert backend.generate_outcome("lead", account)["phase"] == "completed"
    assert backend.generate_outcome("ride", account)["phase"] == "completed"
    assert backend._forming is None


def test_a_gathering_batch_nobody_joined_hands_its_slot_on_like_a_single_clip(monkeypatch, saved):
    backend = _backend(monkeypatch)
    encodes, handoffs = _watch_encodes(backend, monkeypatch)
    backend.begin_generate(prompt = "a cat", seed = 1, video_id = "alone", batch_open = True, **_SHAPE)
    assert backend.seal_batch() == 1
    _wait_idle(backend)
    assert set(saved) == {"alone"}
    assert handoffs == [True]
    # The encode ran after the lock, with the slot already free for the next clip.
    assert encodes == [{"locked": False, "slot_busy": False, "tail": True}]
    assert backend._forming is None and backend._job_cancel is None
    assert (
        backend.generate_outcome("alone", video_module.current_account_id())["phase"] == "completed"
    )


def test_a_job_whose_rider_stopped_before_the_seal_keeps_its_slot_and_records_the_rider(
    monkeypatch, saved
):
    backend = _backend(monkeypatch)
    encodes, handoffs = _watch_encodes(backend, monkeypatch)
    recorded: list = []
    persisted = threading.Event()

    def record(video_id, **kw):
        recorded.append((video_id, kw))
        if video_id == "ride":
            persisted.set()

    monkeypatch.setattr(video_gallery, "record_job_outcome", record)
    account = video_module.current_account_id()
    backend.begin_generate(prompt = "a cat", seed = 1, video_id = "lead", batch_open = True, **_SHAPE)
    backend.begin_generate(prompt = "a dog", seed = 2, video_id = "ride", join = True, **_SHAPE)
    assert backend.cancel_generate(expected_video_id = "ride", expected_account = account)
    backend.seal_batch()
    _wait_idle(backend)
    assert set(saved) == {"lead"}
    # The leader renders alone and encodes after the lock, but the job keeps its slot, so its end
    # settles and persists the stopped rider.
    assert handoffs == [] and encodes == [{"locked": False, "slot_busy": True, "tail": False}]
    # The worker marks the job idle before recording stopped riders outside the lock.
    assert persisted.wait(10)
    assert [video_id for video_id, kw in recorded if kw.get("error") == VIDEO_CANCELLED_MSG] == [
        "ride"
    ]
    assert backend.generate_outcome("ride", account)["error"] == VIDEO_CANCELLED_MSG


def test_an_oom_batch_encodes_each_clip_after_the_lock_without_handing_off(monkeypatch, saved):
    backend = _backend(monkeypatch)
    encodes, handoffs = _watch_encodes(backend, monkeypatch)
    pipe_cls = type(backend._state.pipe)
    real_call = pipe_cls.__call__

    def _call(self, *args, **kwargs):
        prompt = kwargs.get("prompt")
        if isinstance(prompt, list) and len(prompt) > 1:
            raise RuntimeError("CUDA out of memory. Tried to allocate 9.00 GiB")
        return real_call(self, *args, **kwargs)

    monkeypatch.setattr(pipe_cls, "__call__", _call)
    _batch(backend, [("a cat", 1, "lead"), ("a dog", 2, "ride")])
    assert set(saved) == {"lead", "ride"}
    assert saved["ride"][1]["seed"] == 2
    assert handoffs == []
    assert encodes == [{"locked": False, "slot_busy": True, "tail": False}] * 2


# ---- which loads batch ------------------------------------------------------------------------------


def _state(**fields):
    base = dict(
        family = detect_video_family("Wan-AI/Wan2.2-TI2V-5B-Diffusers"),
        engine = "diffusers",
        transformer_cache = None,
        vram_split_cards = None,
        offload_policy = "group",
        memory_mode = "low_vram",
        denoiser_streamed = False,
        pipe = types.SimpleNamespace(),
    )
    base.update(fields)
    return types.SimpleNamespace(**base)


def test_auto_batches_a_streamed_wan_load_and_keeps_the_rest_serial(monkeypatch):
    monkeypatch.delenv(video_batch.ENV, raising = False)
    # On a measured card (test_video_batch_first_frame covers the card rule).
    monkeypatch.setattr(video_batch, "auto_card_decline", lambda state: None)
    assert video_batch.load_decline_reason(_state()) is None
    assert "Low VRAM" in video_batch.load_decline_reason(
        _state(offload_policy = "none", memory_mode = "auto")
    )
    # The default group offload keeps most groups on the card: measured no faster batched.
    assert "Low VRAM" in video_batch.load_decline_reason(_state(memory_mode = "auto"))
    # Unmeasured tiers stay serial.
    assert "Low VRAM" in video_batch.load_decline_reason(
        _state(memory_mode = "auto", offload_policy = "streaming")
    )
    assert "step cache" in video_batch.load_decline_reason(_state(transformer_cache = "fbcache"))
    assert "family" in video_batch.load_decline_reason(
        _state(family = detect_video_family("Lightricks/LTX-2"))
    )
    monkeypatch.setattr(video_batch, "eager_batch_available", lambda: False)
    assert "CUDA graphs" in video_batch.load_decline_reason(
        _state(pipe = types.SimpleNamespace(_unsloth_cuda_graphs = (object(),)))
    )
    monkeypatch.setattr(video_batch, "eager_batch_available", lambda: True)
    # Auto keeps a graph-captured load serial (measured faster); force batches it eager.
    assert "CUDA graphs" in video_batch.load_decline_reason(
        _state(pipe = types.SimpleNamespace(_unsloth_cuda_graphs = (object(),)))
    )
    monkeypatch.setenv(video_batch.ENV, "force")
    assert (
        video_batch.load_decline_reason(
            _state(pipe = types.SimpleNamespace(_unsloth_cuda_graphs = (object(),)))
        )
        is None
    )
    monkeypatch.delenv(video_batch.ENV)
    monkeypatch.setenv(video_batch.ENV, "off")
    assert video_batch.load_decline_reason(_state()) == f"{video_batch.ENV}=off"
    monkeypatch.setenv(video_batch.ENV, "force")
    assert video_batch.load_decline_reason(_state(offload_policy = "none")) is None


def test_a_compiled_denoiser_or_whole_call_activation_scales_render_alone(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setenv(video_batch.ENV, "force")
    compiled = torch.nn.Linear(2, 2)
    compiled.compile()
    monkeypatch.setattr(video_batch, "eager_batch_available", lambda: False)
    assert "compiled" in video_batch.load_decline_reason(
        _state(pipe = types.SimpleNamespace(transformer = compiled))
    )
    monkeypatch.setattr(video_batch, "eager_batch_available", lambda: True)
    # Forced: compiled Wan stays serial, compiled LTX-2.5 batches eager.
    assert "compiled" in video_batch.load_decline_reason(
        _state(pipe = types.SimpleNamespace(transformer = compiled))
    )
    assert (
        video_batch.load_decline_reason(
            _state(family = _LTX25, pipe = types.SimpleNamespace(transformer = compiled))
        )
        is None
    )
    monkeypatch.delenv(video_batch.ENV)
    assert "compiled" in video_batch.load_decline_reason(
        _state(pipe = types.SimpleNamespace(transformer = compiled))
    )

    class DynamicNVFP4Linear(torch.nn.Linear):
        pass

    holder = torch.nn.Sequential(DynamicNVFP4Linear(2, 2))
    assert "activation scales" in video_batch.load_decline_reason(
        _state(pipe = types.SimpleNamespace(transformer = holder))
    )


def test_a_sampler_that_renoises_every_step_renders_alone(monkeypatch):
    monkeypatch.setenv(video_batch.ENV, "force")

    class EulerAncestralDiscreteScheduler:
        config = {}

    class FlowMatchEulerDiscreteScheduler:
        def __init__(self, stochastic):
            self.config = {"stochastic_sampling": stochastic}

    class DPMSolverMultistepScheduler:
        config = {"algorithm_type": "sde-dpmsolver++"}

    for scheduler in (
        EulerAncestralDiscreteScheduler(),
        FlowMatchEulerDiscreteScheduler(True),
        DPMSolverMultistepScheduler(),
    ):
        assert "fresh noise" in video_batch.load_decline_reason(
            _state(pipe = types.SimpleNamespace(scheduler = scheduler))
        )
    assert (
        video_batch.load_decline_reason(
            _state(pipe = types.SimpleNamespace(scheduler = FlowMatchEulerDiscreteScheduler(False)))
        )
        is None
    )


def test_conditioned_requests_render_alone():
    assert video_batch.request_decline_reason(first_frame = object()) is not None
    assert video_batch.request_decline_reason(references = [object()]) is not None
    assert video_batch.request_decline_reason(continuation = (object(), 1)) is not None
    assert video_batch.request_decline_reason() is None


def test_the_batch_denoise_price_is_per_row_and_never_below_one_clip():
    from core.inference import video_stream_residency as vsr

    key = vsr.calibration_key("wan2.2-ti2v-5b", "r", "group", "cuda:0", probe = "batch-price")
    assert vsr.batch_denoise_mib(key, 100, 3, 4096) == 3 * 4096
    vsr._PRE_DECODE[key] = {100: 6000}
    try:
        assert vsr.batch_denoise_mib(key, 100, 2, 4096) == 12000
        assert vsr.batch_denoise_mib(key, 50, 1, 4096) == 6000
    finally:
        vsr._PRE_DECODE.pop(key, None)


# ---- the queue hands over the compatible clips right behind its head -------------------------------


def _entry(
    name,
    account = "a",
    *,
    frames = 121,
    steps = 30,
    kind = "page",
    **page,
):
    from routes import video as video_routes

    request = types.SimpleNamespace(
        first_frame = None,
        last_frame = None,
        reference_images = None,
        reference_videos = None,
        reference_audios = None,
        continuation_video = None,
        draft_decode = None,
        guidance = 5.0,
        guidance_2 = None,
        flow_shift = None,
        fps = 24,
        model = None,
    )
    for key, value in page.items():
        setattr(request, key, value)
    return types.SimpleNamespace(
        id = name,
        account = types.SimpleNamespace(account_id = account),
        kind = kind,
        page = request,
        body = None,
        inputs = None,
        reference = None,
        clip_key = ("wan2.2-ti2v-5b", 1280, 704, frames),
        steps = steps,
        pinned_model = ("wan",),
        batch_target = ("wan",),
        starting = False,
        arrival = 0,
    ), video_routes


def test_batch_mates_are_the_compatible_clips_right_behind_the_head(monkeypatch):
    monkeypatch.delenv(video_batch.ENV, raising = False)
    head, routes = _entry("h")
    same, _ = _entry("s1", "b")
    other_shape, _ = _entry("x", "c", frames = 81)
    later_same, _ = _entry("s2", "d")
    ordered = [head, same, other_shape, later_same]
    # Contiguous only: the clip behind an incompatible one is never started ahead of it.
    assert routes._batch_mates(head, ordered) == [same]
    image, _ = _entry("i", "b", first_frame = "data:image/png;base64,AA")
    assert routes._batch_mates(head, [head, image, same]) == []
    monkeypatch.setenv(video_batch.MAX_ENV, "2")
    assert routes._batch_mates(head, [head, same, later_same]) == [same]
    monkeypatch.setenv(video_batch.ENV, "off")
    assert routes._batch_mates(head, ordered) == []
    ltx, _ = _entry("l")
    ltx.clip_key = ("ltx-2.5", 1280, 704, 121)
    assert routes._batch_mates(ltx, [ltx, same]) == []


_CFG = types.SimpleNamespace(supports_cfg = True, default_guidance = 4.0)
_NO_CFG = types.SimpleNamespace(supports_cfg = False, default_guidance = 1.0)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "fam, a, b, together",
    [
        (_CFG, None, 5.0, True),
        (_CFG, None, None, True),
        (_CFG, 5.0, 5.0, True),
        (_CFG, None, 3.0, False),
        (_NO_CFG, None, 3.0, True),
    ],
    ids = ["blank_vs_default", "both_blank", "both_explicit", "blank_vs_other", "guidance_free"],
)
def test_batch_mates_key_on_the_guidance_the_clip_runs(
    monkeypatch, fam, a, b, together, reverse, kind
):
    monkeypatch.delenv(video_batch.ENV, raising = False)
    defaults = {"steps": 30, "guidance": 5.0}
    entries = []
    for name, guidance in (("h", a), ("m", b)):
        entry, routes = _entry(name, name, kind = kind, guidance = guidance)
        if kind == "api":
            entry.body = types.SimpleNamespace(
                last_frame = None, reference_images = None, guidance = guidance, fps = 24, model = None
            )
            entry.inputs = types.SimpleNamespace(reference_audios = None, decoded_images = None)
        resolve = getattr(routes, "_queued_guidance", None)
        if resolve is not None:
            entry.batch_guidance = resolve(fam, defaults, guidance)
        entries.append(entry)
    head, mate = entries[::-1] if reverse else entries
    assert routes._batch_mates(head, [head, mate]) == ([mate] if together else [])


@pytest.fixture(params = ["page", "api"])
def kind(request):
    return request.param


_RESIDENT = ("Lightricks/LTX-2.5", "pipeline", None, None, "ltx-2.5", ())
_LTX25 = detect_video_family("Lightricks/LTX-2.5-Diffusers")
_A14B = detect_video_family("Wan-AI/Wan2.2-T2V-A14B-Diffusers")
# A stand-in: no batch family ships a flow-shift control yet (the request validator refuses one).
_SHIFTED = dataclasses.replace(_LTX25, default_flow_shift = 12.0, default_audio_flow_shift = 3.0)


def _admitted(
    name,
    kind,
    fam = _LTX25,
    target = _RESIDENT,
    **fields,
):
    entry, routes = _entry(name, name, kind = kind)
    entry.clip_key = (fam.name, 768, 512, 121)
    page = entry.page
    for key, value in fields.items():
        setattr(page, key, value)
    if kind == "page":
        page.model = fields.get("model")
        entry.pinned_model = target
        shifts = (page.guidance_2, page.flow_shift, getattr(page, "audio_flow_shift", None))
    else:
        entry.page = None
        entry.pinned_model = None
        entry.batch_target = target
        entry.body = types.SimpleNamespace(
            last_frame = None,
            reference_images = None,
            guidance = None,
            fps = None,
            model = fields.get("model"),
        )
        entry.inputs = types.SimpleNamespace(reference_audios = None, decoded_images = None)
        shifts = (None, None, None)
    entry.batch_guidance = routes._queued_guidance(fam, {"guidance": fam.default_guidance}, None)
    entry.batch_fps = 24
    entry.batch_shifts = routes._queued_batch_shifts(fam, *shifts)
    return entry, routes


@pytest.mark.parametrize("other", ["api", "chat"])
@pytest.mark.parametrize("page_first", [True, False])
def test_a_page_clip_and_an_api_clip_on_one_resident_share_a_denoise(
    monkeypatch, other, page_first
):
    monkeypatch.delenv(video_batch.ENV, raising = False)
    page, routes = _admitted("p", "page")
    api, _ = _admitted("a", other, model = "ltx-2.5")
    head, mate = (page, api) if page_first else (api, page)
    assert routes._batch_shape(head) == routes._batch_shape(mate)
    assert routes._batch_mates(head, [head, mate]) == [mate]


@pytest.mark.parametrize(
    "fam, page_fields, api_target, together",
    [
        (_LTX25, {}, _RESIDENT, True),
        (_LTX25, {"model": "Lightricks/LTX-2.5"}, _RESIDENT, True),
        (_LTX25, {"guidance_2": 2.0}, _RESIDENT, True),
        (_LTX25, {}, ("Lightricks/LTX-2.5", "gguf", "Q4_K_M", None, "ltx-2.5", ()), False),
        (_LTX25, {}, ("switch", "Lightricks/LTX-2.5", None, "pipeline", None), False),
        (_LTX25, {}, None, False),
        (_SHIFTED, {"flow_shift": 12.0, "audio_flow_shift": 3.0}, _RESIDENT, True),
        (_SHIFTED, {"flow_shift": 9.0}, _RESIDENT, False),
        (_SHIFTED, {"audio_flow_shift": 2.0}, _RESIDENT, False),
        (_A14B, {"guidance_2": 2.0}, _RESIDENT, False),
        (_A14B, {}, _RESIDENT, True),
    ],
    ids = [
        "same_resident",
        "page_names_the_resident",
        "guidance_2_unread",
        "another_build",
        "a_switch",
        "no_known_build",
        "released_shifts_spelled_out",
        "flow_shift",
        "audio_flow_shift",
        "guidance_2_second_expert",
        "wan_same_resident",
    ],
)
def test_page_and_api_clips_split_on_the_build_and_shifts_they_run(
    monkeypatch, fam, page_fields, api_target, together
):
    monkeypatch.delenv(video_batch.ENV, raising = False)
    page, routes = _admitted("p", "page", fam, **page_fields)
    api, _ = _admitted("a", "api", fam, target = api_target)
    assert routes._batch_mates(page, [page, api]) == ([api] if together else [])
    assert routes._batch_mates(api, [api, page]) == ([page] if together else [])


def test_a_page_clip_pinned_to_another_resident_never_rides_with_an_api_clip(monkeypatch):
    monkeypatch.delenv(video_batch.ENV, raising = False)
    page, routes = _admitted(
        "p", "page", target = ("Lightricks/LTX-2.5", "gguf", "Q8_0", None, "ltx-2.5", ())
    )
    api, _ = _admitted("a", "api")
    chat, _ = _admitted("c", "chat")
    assert routes._batch_mates(api, [api, chat, page]) == [chat]
    assert routes._batch_mates(page, [page, api, chat]) == []


def test_a_lone_clip_has_no_mates_from_any_entry_point(monkeypatch):
    monkeypatch.delenv(video_batch.ENV, raising = False)
    for kind in ("page", "api", "chat"):
        entry, routes = _admitted("x", kind)
        assert routes._batch_shape(entry) is not None
        assert routes._batch_mates(entry, [entry]) == []
    page, _ = _admitted("p", "page")
    api, _ = _admitted("a", "api")
    monkeypatch.setenv(video_batch.ENV, "off")
    assert routes._batch_mates(page, [page, api]) == []


def test_the_engine_key_ignores_guidance_2_a_family_never_reads():
    assert video_batch.batch_guidance_2(_LTX25, 2.0) is None
    assert video_batch.batch_guidance_2(_A14B, 2.0) == 2.0
    assert video_batch.batch_guidance_2(_A14B, None) is None


def test_the_drainer_opens_a_batch_hands_over_its_mates_and_seals(monkeypatch):
    head, routes = _entry("h")
    mate, _ = _entry("m", "b")
    blocked, _ = _entry("z", "c", frames = 81)
    calls: list = []

    async def _start(entry, batch = None):
        calls.append((entry.id, batch))
        routes._VIDEO_QUEUE.remove(entry)
        return routes._QUEUE_MOVED

    sealed: list = []
    fake = types.SimpleNamespace(
        forming_batch = lambda: len(sealed) == 0,
        seal_batch = lambda: sealed.append(True) or 2,
    )
    monkeypatch.setattr(video_module, "get_video_backend", lambda: fake)
    monkeypatch.setattr(routes, "_VIDEO_QUEUE", [head, mate, blocked])
    monkeypatch.setattr(routes, "_ordered_queue", lambda: list(routes._VIDEO_QUEUE))
    monkeypatch.setattr(routes, "_start_queued_video", _start)
    assert asyncio.run(routes._drain_video_queue_once()) is True
    assert calls == [("h", "open"), ("m", "join")]
    assert sealed and routes._VIDEO_QUEUE == [blocked]


def test_a_refused_seat_keeps_the_clip_queued_and_still_seals(monkeypatch):
    head, routes = _entry("h")
    mate, _ = _entry("m", "b")
    calls: list = []

    async def _start(entry, batch = None):
        calls.append((entry.id, batch))
        if batch == "join":
            return routes._QUEUE_WAIT
        routes._VIDEO_QUEUE.remove(entry)
        return routes._QUEUE_MOVED

    sealed: list = []
    fake = types.SimpleNamespace(
        forming_batch = lambda: True, seal_batch = lambda: sealed.append(True) or 1
    )
    monkeypatch.setattr(video_module, "get_video_backend", lambda: fake)
    monkeypatch.setattr(routes, "_VIDEO_QUEUE", [head, mate])
    monkeypatch.setattr(routes, "_ordered_queue", lambda: list(routes._VIDEO_QUEUE))
    monkeypatch.setattr(routes, "_start_queued_video", _start)
    asyncio.run(routes._drain_video_queue_once())
    assert calls == [("h", "open"), ("m", "join")]
    assert sealed and routes._VIDEO_QUEUE == [mate]


def _burst(
    monkeypatch,
    entries,
    arrivals = None,
    family = "wan2.2-ti2v-5b",
):
    """Returns the denoise groups in start order; ``arrivals`` maps a group index to clips queued while it renders."""
    from core.inference import video_queue

    _, routes = _entry("probe")
    order = video_queue.FairOrder()
    monkeypatch.setattr(video_queue, "order", order)
    monkeypatch.setattr(routes, "_VIDEO_QUEUE", [])
    for entry in entries:
        order.joined(entry.account.account_id, routes._VIDEO_QUEUE, routes._entry_account_id)
        routes._VIDEO_QUEUE.append(entry)
    groups: list = []
    forming: list = []
    opened: list = []

    async def _start(entry, batch = None):
        if batch == "join":
            if not forming:
                return routes._QUEUE_WAIT
            groups[-1].append(entry.id)
        else:
            assert batch in (None, "open")
            opened.append(entry.id)
            groups.append([entry.id])
            forming[:] = [True] if batch == "open" else []
        routes._VIDEO_QUEUE.remove(entry)
        order.started(entry.account.account_id)
        return routes._QUEUE_MOVED

    def _seal():
        forming.clear()
        state = types.SimpleNamespace(family = types.SimpleNamespace(name = family))
        if video_batch.auto_size_decline(state, len(groups[-1])):
            groups[-1:] = [[clip] for clip in groups[-1]]
        return len(groups[-1])

    fake = types.SimpleNamespace(forming_batch = lambda: bool(forming), seal_batch = _seal)
    monkeypatch.setattr(video_module, "get_video_backend", lambda: fake)
    monkeypatch.setattr(routes, "_start_queued_video", _start)
    heads = []
    while routes._VIDEO_QUEUE:
        heads.append(routes._ordered_queue()[0].id)
        assert asyncio.run(routes._drain_video_queue_once()) is True
        for entry in (arrivals or {}).get(len(groups) - 1, []):
            order.joined(entry.account.account_id, routes._VIDEO_QUEUE, routes._entry_account_id)
            routes._VIDEO_QUEUE.append(entry)
    # Each group opens with the fair-order head: no clip is passed over.
    assert opened == heads
    return groups


def _clips(count, accounts = "abcdefgh"):
    return [_entry(f"c{i}", accounts[i % len(accounts)])[0] for i in range(count)]


def test_auto_splits_a_count_it_does_not_batch_into_the_sizes_it_does_largest_first():
    for waiting, rows in {1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 4, 8: 4}.items():
        assert video_batch.admitted_rows("wan2.2-ti2v-5b", waiting) == rows, waiting


def test_three_waiting_clips_render_as_a_pair_then_the_third_alone(monkeypatch):
    monkeypatch.delenv(video_batch.ENV, raising = False)
    monkeypatch.delenv("UNSLOTH_VIDEO_BATCH_SPLIT", raising = False)
    assert _burst(monkeypatch, _clips(3)) == [["c0", "c1"], ["c2"]]


@pytest.mark.parametrize(
    "count, groups",
    [
        (1, [["c0"]]),
        (2, [["c0", "c1"]]),
        (4, [["c0", "c1", "c2", "c3"]]),
        (5, [["c0", "c1", "c2", "c3"], ["c4"]]),
        (7, [["c0", "c1", "c2", "c3"], ["c4", "c5"], ["c6"]]),
    ],
)
def test_any_waiting_count_splits_largest_first_in_fair_order(monkeypatch, count, groups):
    monkeypatch.delenv(video_batch.ENV, raising = False)
    monkeypatch.delenv("UNSLOTH_VIDEO_BATCH_SPLIT", raising = False)
    assert _burst(monkeypatch, _clips(count)) == groups


def test_the_split_follows_the_fair_order_across_accounts(monkeypatch):
    monkeypatch.delenv(video_batch.ENV, raising = False)
    # Round robin over accounts gives a0, b, c, a1, a2.
    a0, a1, a2 = (_entry(f"a{i}", "a")[0] for i in range(3))
    b, c = _entry("b", "b")[0], _entry("c", "c")[0]
    assert _burst(monkeypatch, [a0, a1, a2, b, c]) == [["a0", "b", "c", "a1"], ["a2"]]
    a0, a1 = (_entry(f"a{i}", "a")[0] for i in range(2))
    b = _entry("b", "b")[0]
    assert _burst(monkeypatch, [a0, a1, b]) == [["a0", "b"], ["a1"]]


def test_the_clip_left_over_starts_next_and_pairs_with_a_clip_that_arrived_meanwhile(monkeypatch):
    monkeypatch.delenv(video_batch.ENV, raising = False)
    late = _entry("late", "z")[0]
    groups = _burst(monkeypatch, _clips(3), arrivals = {0: [late]})
    assert groups == [["c0", "c1"], ["c2", "late"]]


def test_an_incompatible_clip_still_ends_the_batch_before_the_split(monkeypatch):
    monkeypatch.delenv(video_batch.ENV, raising = False)
    c0, c1, c2 = _clips(3)
    other = _entry("x", "x", frames = 81)[0]
    assert _burst(monkeypatch, [c0, c1, other, c2]) == [["c0", "c1"], ["x"], ["c2"]]
    c0, c1, c2 = _clips(3)
    other = _entry("x", "x", frames = 81)[0]
    assert _burst(monkeypatch, [c0, other, c1, c2]) == [["c0"], ["x"], ["c1", "c2"]]


def test_force_the_kill_switch_and_unsplit_families_keep_todays_batches(monkeypatch):
    head, routes = _entry("h")
    mates = [_entry(f"m{i}", "b")[0] for i in range(2)]
    ordered = [head, *mates]
    monkeypatch.delenv(video_batch.ENV, raising = False)
    assert routes._batch_mates(head, ordered) == mates[:1]
    monkeypatch.setenv(video_batch.SPLIT_ENV, "off")
    assert routes._batch_mates(head, ordered) == mates
    monkeypatch.delenv(video_batch.SPLIT_ENV)
    monkeypatch.setenv(video_batch.ENV, "force")
    assert routes._batch_mates(head, ordered) == mates
    monkeypatch.delenv(video_batch.ENV)
    monkeypatch.setattr(
        routes, "_batch_shape", lambda entry: (("wan2.2-t2v-a14b", 1280, 720, 81), 40, (), False)
    )
    assert routes._batch_mates(head, ordered) == mates
    assert video_batch.admitted_rows("wan2.2-t2v-a14b", 3) == 3
    monkeypatch.setenv(video_batch.MAX_ENV, "3")
    monkeypatch.setattr(
        routes, "_batch_shape", lambda entry: (("wan2.2-ti2v-5b", 960, 544, 33), 12, (), False)
    )
    assert routes._batch_mates(head, [*ordered, _entry("m9", "c")[0]]) == mates[:1]


def test_a_split_pair_is_still_declined_on_a_card_auto_has_not_admitted(monkeypatch):
    monkeypatch.delenv(video_batch.ENV, raising = False)
    state = _state(family = types.SimpleNamespace(name = "wan2.2-ti2v-5b"))
    assert (
        video_batch.auto_size_decline(state, video_batch.admitted_rows("wan2.2-ti2v-5b", 3)) is None
    )
    assert video_batch.auto_size_decline(state, 3) is not None
    monkeypatch.setattr(video_batch, "AUTO_SIZES", {"wan2.2-ti2v-5b": frozenset({4})})
    assert video_batch.admitted_rows("wan2.2-ti2v-5b", 3) == 1
    assert video_batch.admitted_rows("wan2.2-ti2v-5b", 5) == 4


def _ltx_clips(count, accounts = "abcdefgh"):
    clips = _clips(count, accounts)
    for clip in clips:
        clip.clip_key = ("ltx-2.5", 768, 512, 49)
        clip.steps = 8
    return clips


@pytest.mark.parametrize(
    "count, groups",
    [
        (1, [["c0"]]),
        (2, [["c0", "c1"]]),
        (3, [["c0", "c1"], ["c2"]]),
        (4, [["c0", "c1", "c2", "c3"]]),
        (7, [["c0", "c1", "c2", "c3"], ["c4", "c5"], ["c6"]]),
    ],
)
def test_ltx25_waiting_clips_split_into_the_sizes_auto_batches(monkeypatch, count, groups):
    """LTX-2.5 batches 2 or 4 clips on Auto: 3 waiting run as the pair Auto already admits plus one, not 1, 1, 1."""
    monkeypatch.delenv(video_batch.ENV, raising = False)
    monkeypatch.delenv(video_batch.SPLIT_ENV, raising = False)
    assert _burst(monkeypatch, _ltx_clips(count), family = "ltx-2.5") == groups


def test_ltx25_admits_only_the_sizes_its_quality_gate_passed(monkeypatch):
    monkeypatch.delenv(video_batch.ENV, raising = False)
    monkeypatch.delenv(video_batch.SPLIT_ENV, raising = False)
    for waiting, rows in {1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 7: 4}.items():
        assert video_batch.admitted_rows("ltx-2.5", waiting) == rows, waiting


def test_ltx25_clip_left_over_pairs_with_a_late_arrival_and_the_kill_switch_keeps_todays_rule(
    monkeypatch,
):
    monkeypatch.delenv(video_batch.ENV, raising = False)
    monkeypatch.delenv(video_batch.SPLIT_ENV, raising = False)
    late = _ltx_clips(1, "z")[0]
    late.id = "late"
    groups = _burst(monkeypatch, _ltx_clips(3), arrivals = {0: [late]}, family = "ltx-2.5")
    assert groups == [["c0", "c1"], ["c2", "late"]]
    # Off: all 3 go to one job, whose size 3 Auto declines, so they render one at a time.
    monkeypatch.setenv(video_batch.SPLIT_ENV, "off")
    assert video_batch.admitted_rows("ltx-2.5", 3) == 3
    assert _burst(monkeypatch, _ltx_clips(3), family = "ltx-2.5") == [["c0"], ["c1"], ["c2"]]
    monkeypatch.delenv(video_batch.SPLIT_ENV)
    monkeypatch.setenv(video_batch.ENV, "force")
    assert video_batch.admitted_rows("ltx-2.5", 3) == 3


def _small_defaults(backend):
    """The tiny load's family with the test canvas's frame count and fps as its defaults."""
    object.__setattr__(
        backend._state,
        "family",
        dataclasses.replace(backend._state.family, default_num_frames = 5, default_fps = 16),
    )


@pytest.mark.parametrize("lead_first", [False, True])
@pytest.mark.parametrize(
    "lead, ride",
    [
        ({"num_frames": None}, {"num_frames": 5}),
        ({"fps": None}, {"fps": 16}),
        ({"num_frames": 6}, {"num_frames": 5}),
    ],
    ids = ["blank_vs_default_frames", "blank_vs_default_fps", "unsnapped_vs_snapped"],
)
def test_a_clip_joins_a_batch_on_the_frames_and_fps_it_renders(
    monkeypatch, saved, lead, ride, lead_first
):
    backend = _backend(monkeypatch)
    _small_defaults(backend)
    a, b = ({**_SHAPE, **lead}, {**_SHAPE, **ride})
    if not lead_first:
        a, b = b, a
    a = {k: v for k, v in a.items() if v is not None}
    b = {k: v for k, v in b.items() if v is not None}
    reached, release = _hold_steps(monkeypatch, backend)
    backend.begin_generate(prompt = "a", seed = 1, video_id = "lead", batch_open = True, **a)
    backend.begin_generate(prompt = "b", seed = 2, video_id = "ride", join = True, **b)
    assert backend.seal_batch() == 2
    release.set()
    _wait_idle(backend)
    assert set(saved) == {"lead", "ride"}
    assert len(saved["lead"][0]) == len(saved["ride"][0]) == 5


@pytest.mark.parametrize(
    "other",
    [{"num_frames": 9}, {"fps": 24}, {"num_frames": None, "fps": None, "steps": 2}],
    ids = ["more_frames", "other_fps", "other_steps"],
)
def test_clips_that_render_differently_still_never_share_a_batch(monkeypatch, saved, other):
    backend = _backend(monkeypatch)
    _small_defaults(backend)
    reached, release = _hold_steps(monkeypatch, backend)
    backend.begin_generate(prompt = "a", seed = 1, video_id = "lead", batch_open = True, **_SHAPE)
    ride = {k: v for k, v in {**_SHAPE, **other}.items() if v is not None}
    with pytest.raises(RuntimeError, match = VIDEO_GENERATION_BUSY_MSG):
        backend.begin_generate(prompt = "b", video_id = "ride", join = True, **ride)
    assert backend.seal_batch() == 1
    release.set()
    _wait_idle(backend)
    assert set(saved) == {"lead"}


def test_resolved_frames_fps_matches_the_render():
    wan = detect_video_family("Wan-AI/Wan2.2-TI2V-5B-Diffusers")
    h3 = detect_video_family("MiniMaxAI/MiniMax-H3")
    resolve = video_batch.resolved_frames_fps
    assert resolve(wan, None, None) == resolve(wan, 121, 24) == (121, 24)
    assert resolve(wan, 34, 16) == resolve(wan, 33, 16) == (33, 16)
    assert resolve(wan, 37, None) != resolve(wan, 33, None)
    # H3 renders its own fps whatever the request sends.
    assert resolve(h3, None, 30) == resolve(h3, None, None) == (124, h3.default_fps)
    assert resolve(None, 7, None) == (7, None)


def test_auto_shape_judges_a_blank_or_unsnapped_count_on_the_frames_it_renders(monkeypatch):
    monkeypatch.delenv(video_batch.ENV, raising = False)
    wan = dataclasses.replace(
        detect_video_family("Wan-AI/Wan2.2-TI2V-5B-Diffusers"), default_num_frames = 33
    )
    for frames in (None, 33, 34):
        assert (
            video_batch.auto_shape_decline(wan, width = 960, height = 544, num_frames = frames, steps = 12)
            is None
        ), frames
    assert video_batch.auto_shape_decline(wan, width = 960, height = 544, num_frames = 37, steps = 12)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "a, b, together",
    [
        ((None, None), (121, 24), True),
        ((122, 24), (121, 24), True),
        ((None, 24), (None, None), True),
        ((None, None), (81, 24), False),
        ((None, None), (121, 16), False),
    ],
    ids = ["blank_vs_default", "unsnapped_vs_snapped", "blank_fps", "other_frames", "other_fps"],
)
def test_batch_mates_key_on_the_frames_and_fps_the_clip_renders(
    monkeypatch, a, b, together, reverse, kind
):
    monkeypatch.delenv(video_batch.ENV, raising = False)
    fam = detect_video_family("Wan-AI/Wan2.2-TI2V-5B-Diffusers")
    entries = []
    for name, (frames, fps) in (("h", a), ("m", b)):
        entry, routes = _entry(name, name, kind = kind, fps = fps)
        if kind == "api":
            entry.body = types.SimpleNamespace(
                last_frame = None, reference_images = None, guidance = 5.0, fps = fps, model = None
            )
            entry.inputs = types.SimpleNamespace(reference_audios = None, decoded_images = None)
        resolve = getattr(routes, "_queued_frames_fps", None)
        key_frames, key_fps = (
            resolve(fam, frames or fam.default_num_frames, fps) if resolve else (frames, None)
        )
        entry.clip_key = (fam.name, 1280, 704, key_frames)
        entry.batch_fps = key_fps
        entries.append(entry)
    head, mate = entries[::-1] if reverse else entries
    assert routes._batch_mates(head, [head, mate]) == ([mate] if together else [])


@pytest.mark.parametrize("step", [1, 3])
def test_unload_during_a_clip_frees_both_wan_experts(monkeypatch, step):
    """The stopped job writes its outcome to disk while its error still holds the render's frames."""
    backend = _backend(monkeypatch, two_experts = True, family = "Wan-AI/Wan2.2-T2V-A14B-Diffusers")
    torn_down = threading.Event()
    monkeypatch.setattr(video_gallery, "record_job_outcome", lambda *_a, **_k: torn_down.wait(60))
    in_step, go_on, steps = threading.Event(), threading.Event(), []

    def at_a_step(_module, _args):
        steps.append(1)
        if len(steps) == step:
            in_step.set()
            assert go_on.wait(60)

    pipe = backend._state.pipe
    held = {}
    for name in ("transformer", "transformer_2", "vae", "text_encoder"):
        held[name] = weakref.ref(next(getattr(pipe, name).parameters()))
    for name in ("transformer", "transformer_2"):
        getattr(pipe, name).register_forward_pre_hook(at_a_step)
    del pipe
    gc.collect()
    gc.disable()
    try:
        clip = dict(width = 32, height = 32, num_frames = 5, steps = 4, guidance = 1.0, seed = 1)
        backend.begin_generate(prompt = "a boat", video_id = "clip", **clip)
        assert in_step.wait(60)
        unload = threading.Thread(target = backend.unload)
        unload.start()
        while not backend._active_generate_cancel.is_set():
            time.sleep(0.001)
        go_on.set()
        unload.join(60)
        assert not unload.is_alive()
        torn_down.set()
        _wait_idle(backend)
        assert [name for name, ref in held.items() if ref() is not None] == []
    finally:
        go_on.set()
        torn_down.set()
        gc.enable()
