# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Unload during a picture gives the model's memory back at once, not at some later garbage collection."""

import gc
import threading
import time
import warnings
import weakref

import pytest
import torch

from core.inference import diffusion as dmod
from core.inference.diffusion_failed_load_cleanup import forget_exception_frames


class _Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(32, 32)
        self.dtype, self.device = torch.float32, torch.device("cpu")


class _Tokenizer:
    def encode(self, _text):
        return [10]

    def __call__(self, _text):
        return {"input_ids": [1, 2, 3]}


class _Processor:
    tokenizer = _Tokenizer()

    def apply_chat_template(self, *_args, **_kwargs):
        return [[1, 2, 3]]


def _classes():
    # On its own: the first import keeps the frame that asked for it, with all its variables.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        diffusers = pytest.importorskip("diffusers")
        names = ("QwenImage21Pipeline", "QwenImage21Transformer2DModel", "AutoencoderKLQwenImage21")
        found = [getattr(diffusers, name, None) for name in names]
        if None in found:
            pytest.skip(reason = "this diffusers release has no Qwen-Image-2.1 classes")
        return *found, diffusers.FlowMatchEulerDiscreteScheduler


def _pipeline(classes, at_a_step):
    """A real Qwen-Image-2.1 pipeline of a few thousand weights; ``at_a_step`` runs before each cached step."""
    pipeline, denoiser, autoencoder, scheduler = classes
    dit = denoiser(
        patch_size = 1,
        in_channels = 64,
        out_channels = 64,
        num_layers = 2,
        attention_head_dim = 16,
        num_attention_heads = 2,
        context_in_dim = 32,
        axes_dims_rope = (4, 6, 6),
    ).eval()
    vae = autoencoder(
        base_dim = 16,
        z_dim = 16,
        dim_mult = [1, 1],
        num_res_blocks = 1,
        temperal_downsample = [False],
        latents_mean = [0.0] * 16,
        latents_std = [1.0] * 16,
    ).eval()
    pipe = pipeline(
        scheduler = scheduler(),
        vae = vae,
        text_encoder = _Encoder(),
        processor = _Processor(),
        transformer = dit,
    )
    pipe.encode_prompt = lambda **_kw: (
        torch.zeros(1, 4, 32),
        torch.ones(1, 4, dtype = torch.long),
        torch.zeros(1, 4, dtype = torch.bool),
    )
    pipe._unpack_latents = lambda *_a: torch.zeros(1, 16, 1, 8, 8)
    dit.register_forward_pre_hook(
        lambda _m, _a, kw: at_a_step() if kw.get("kv_cache_mode") == "cached" else None,
        with_kwargs = True,
    )
    return pipe


@pytest.fixture
def no_collection():
    gc.collect()
    gc.disable()
    yield
    gc.enable()


@pytest.fixture
def loaded(monkeypatch):
    from core.inference import diffusion_qwenimage21 as q21
    from core.inference.diffusion_families import detect_family

    in_step, go_on = threading.Event(), threading.Event()

    def at_a_step():
        in_step.set()
        assert go_on.wait(60)

    backend = dmod.DiffusionBackend()
    monkeypatch.setattr(backend, "_pick_device_and_dtype", lambda: ("cpu", torch.float32))
    pipe = _pipeline(_classes(), at_a_step)
    q21.install_for_pipe(pipe)
    assert dmod.prompt_cache.install(pipe)
    backend._state = dmod._LoadState(
        pipe = pipe,
        family = detect_family("Qwen/Qwen-Image-2.1"),
        repo_id = "Qwen/Qwen-Image-2.1",
        base_repo = "Qwen/Qwen-Image-2.1",
        device = "cpu",
        dtype = "float32",
        cpu_offload = False,
        kind = "pipeline",
    )
    refs = {
        "pipeline": weakref.ref(pipe),
        "denoiser weight": weakref.ref(pipe.transformer.img_in.weight),
        "vae": weakref.ref(pipe.vae),
        "text encoder": weakref.ref(pipe.text_encoder),
    }
    del pipe
    yield backend, refs, in_step, go_on
    go_on.set()
    q21.uninstall()


def test_unload_during_a_picture_frees_the_model(loaded, no_collection):
    backend, refs, in_step, go_on = loaded
    ended = []

    def picture():
        try:
            backend.generate(prompt = "a boat", width = 256, height = 256, steps = 4, seed = 1)
            ended.append("rendered")
        except Exception as exc:  # noqa: BLE001 - the route shows this text
            ended.append(str(exc))

    render = threading.Thread(target = picture)
    render.start()
    assert in_step.wait(60)
    unload = threading.Thread(target = backend.unload)
    unload.start()
    while not (backend._active_generate_cancel and backend._active_generate_cancel.is_set()):
        time.sleep(0.001)
    go_on.set()
    unload.join(60)
    render.join(60)
    assert not unload.is_alive() and not render.is_alive()
    assert ended == [dmod.DIFFUSION_CANCELLED_MSG]
    assert not backend.status()["loaded"]
    assert [name for name, ref in refs.items() if ref() is not None] == []


class _Weights:
    def __init__(self):
        self.me = self  # a pipeline is part of reference cycles


def _stopped_call(refs):
    weights = _Weights()
    refs.append(weakref.ref(weights))

    def chunk():
        if weights:
            raise RuntimeError("stopped")

    return (lambda: chunk())()


def test_a_dropped_traceback_frees_what_inner_functions_captured(no_collection):
    refs = []
    try:
        _stopped_call(refs)
    except RuntimeError as exc:
        try:
            raise ValueError("reported") from exc
        except ValueError as outer:
            forget_exception_frames(outer)
        gc.collect()
        assert refs[0]() is None
        assert str(exc) == "stopped"
    else:
        raise AssertionError("did not stop")


def test_a_failed_image_load_frees_what_inner_functions_captured(no_collection, monkeypatch):
    backend, refs, freed = dmod.DiffusionBackend(), [], []
    monkeypatch.setattr(dmod, "_resolve_base_repo", lambda *_a, **_k: "Tongyi-MAI/Z-Image-Turbo")
    monkeypatch.setattr(backend, "_te_prequant_plan_files", lambda *_a, **_k: {})
    monkeypatch.setattr(backend, "_prefetch_files", lambda *_a, **_k: None)
    monkeypatch.setattr(backend, "_estimate_download_bytes", lambda *_a, **_k: (0, []))
    monkeypatch.setattr(backend, "load_pipeline", lambda **_kw: _stopped_call(refs))
    monkeypatch.setattr(
        dmod, "clear_gpu_cache", lambda: (gc.collect(), freed.append(refs[0]() is None))
    )
    backend._loading = dmod._LoadingState(repo_id = "unsloth/Z-Image-Turbo-GGUF", base_repo = None)
    backend._run_load(
        _load_token = backend._load_token,
        repo_id = "unsloth/Z-Image-Turbo-GGUF",
        gguf_filename = "z-image-turbo-Q8_0.gguf",
        model_kind = "gguf",
    )
    assert backend._loading.error == "stopped"
    assert freed == [True]


def test_a_collection_skipped_beside_another_threads_runs_after_it(no_collection, monkeypatch):
    from utils.hardware import hardware as hw

    monkeypatch.setattr(hw, "get_device", lambda: hw.DeviceType.CPU)
    collecting, go_on = threading.Event(), threading.Event()
    first = _Weights()
    # Runs inside the other thread's collection.
    seen = weakref.ref(first, lambda _r: (collecting.set(), go_on.wait(30)))
    del first
    held = [_Weights()]
    late = weakref.ref(held[0])
    other = threading.Thread(target = gc.collect)
    other.start()
    assert collecting.wait(30)
    held.clear()
    clear = threading.Thread(target = hw.clear_gpu_cache)
    clear.start()
    time.sleep(0.05)
    go_on.set()
    other.join(30)
    clear.join(30)
    assert not other.is_alive() and not clear.is_alive()
    assert seen() is None and late() is None


def test_a_finalizer_that_needs_the_callers_lock_does_not_deadlock(no_collection, monkeypatch):
    from utils.hardware import hardware as hw

    monkeypatch.setattr(hw, "get_device", lambda: hw.DeviceType.CPU)
    monkeypatch.setattr(hw, "_COLLECT_WAIT_S", 0.1)
    monkeypatch.setattr(hw.time, "sleep", lambda _s: None)
    held_by_caller, collecting = threading.Lock(), threading.Event()
    got = []
    dying = _Weights()
    seen = weakref.ref(
        dying, lambda _r: (collecting.set(), got.append(held_by_caller.acquire(timeout = 30)))
    )
    del dying
    other = threading.Thread(target = hw.clear_gpu_cache)
    with held_by_caller:
        other.start()
        assert collecting.wait(30)
        hw.clear_gpu_cache()
    other.join(30)
    assert got == [True] and seen() is None


def test_one_call_collects_once(monkeypatch):
    from utils.hardware import hardware as hw

    monkeypatch.setattr(hw, "get_device", lambda: hw.DeviceType.CPU)
    gc.collect()
    before = gc.get_stats()[2]["collections"]
    gc.disable()
    try:
        hw.clear_gpu_cache()
    finally:
        gc.enable()
    assert gc.get_stats()[2]["collections"] == before + 1
