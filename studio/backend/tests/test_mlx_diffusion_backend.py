# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import pytest

from core.inference import mlx_diffusion_backend as mb
from core.inference.diffusion_families import (
    DIFFUSION_CANCELLED_MSG,
    DIFFUSION_NOT_LOADED_MSG,
    _FAMILIES,
    DiffusionModelReplacedError,
    load_identity,
)

ZIMAGE = next(f for f in _FAMILIES if f.name == "z-image")

REPO = "unsloth/Z-Image-Turbo-GGUF"
GGUF = "z-image-turbo-Q4_0.gguf"
_REAL_RESOLVE_VARIANT_BASE = getattr(mb, "resolve_variant_base", None)
BASE = "Tongyi-MAI/Z-Image-Turbo"


class FakeRuntime:
    def __init__(self):
        self.builds = []
        self.generates = []
        self.lora_calls = []
        self.lora_error: Exception | None = None
        self.freed = 0
        self.step_gate: threading.Event | None = None
        self.in_step = threading.Event()

    def build(
        self,
        model_path,
        *,
        model_config,
        precision,
        te_bits,
        cancel_event = None,
    ):
        self.builds.append(
            dict(
                model_path = model_path,
                model_config = model_config,
                precision = precision,
                te_bits = te_bits,
            )
        )
        return {"model": model_config}

    def cache_text_encodings(self, model):
        model["cached"] = True

    def supports_guidance(self, model):
        return model["model"] == "z-image"

    def generate(
        self, model, *, prompt, negative_prompt, seed, steps, width, height, guidance, on_step
    ):
        from PIL import Image

        self.generates.append(
            dict(
                prompt = prompt, seed = seed, steps = steps, width = width, height = height, guidance = guidance
            )
        )
        for t in range(steps):
            if self.step_gate is not None:
                self.in_step.set()
                self.step_gate.wait(5)
            on_step(t + 1)
        return Image.new("RGB", (width, height), (seed % 255, 0, 0))

    def apply_loras(self, model, loras):
        self.lora_calls.append(list(loras))
        if self.lora_error is not None:
            model["loras"] = []
            raise self.lora_error
        model["loras"] = list(loras)

    def free(self):
        self.freed += 1


@pytest.fixture
def env(monkeypatch, tmp_path):
    gguf_path = tmp_path / "hub" / "snapshots" / "abc123" / GGUF
    gguf_path.parent.mkdir(parents = True)
    gguf_path.write_bytes(b"GGUF" + b"\0" * 64)
    base_dir = tmp_path / "base"
    for sub in ("text_encoder", "tokenizer", "vae"):
        (base_dir / sub).mkdir(parents = True)
    calls = {"convert": 0, "fetch_gguf": [], "fetch_base": []}

    def _fetch_gguf(repo_id, gguf_filename, hf_token, *, cancel_event, local_files_only):
        calls["fetch_gguf"].append((repo_id, gguf_filename, local_files_only))
        return str(gguf_path)

    def _fetch_base(
        base_repo,
        hf_token,
        *,
        local_files_only,
        cancel_event = None,
    ):
        calls["fetch_base"].append((base_repo, local_files_only))
        return str(base_dir)

    def _convert(
        gguf,
        out_dir,
        *,
        dense_bits,
        cancel_event = None,
        progress = None,
        **_,
    ):
        calls["convert"] += 1
        calls["dense_bits"] = dense_bits
        out = Path(out_dir) / "transformer"
        out.mkdir(parents = True, exist_ok = True)
        (out / "0.safetensors").write_bytes(b"x" * 8)
        (out / "unsloth_mlx_convert.json").write_text(
            json.dumps({"source": {"size": Path(gguf).stat().st_size}, "bytes": 8})
        )
        if progress:
            progress(1, 1)
        return {"n_out_tensors": 1}

    monkeypatch.setattr(mb, "fetch_gguf", _fetch_gguf)
    monkeypatch.setattr(mb, "fetch_base_snapshot", _fetch_base)
    # No card lookup in unit tests: the family default stands unless a test says otherwise.
    monkeypatch.setattr(
        mb, "resolve_variant_base", lambda *a, fallback, **k: fallback, raising = False
    )
    monkeypatch.setattr(mb.convert, "convert_gguf_to_mflux", _convert)
    monkeypatch.setattr(
        mb.convert,
        "conversion_complete",
        lambda d, **_k: (Path(d) / "transformer" / "0.safetensors").exists(),
    )
    monkeypatch.setattr(
        mb.convert,
        "cache_dir_for",
        lambda repo, rev, fn, *, dense_bits, **_: tmp_path / "cache" / f"{rev}-{fn}-d{dense_bits}",
    )
    monkeypatch.setenv("UNSLOTH_DIFFUSION_MLX_PRECISION", "fp16")
    monkeypatch.setenv("UNSLOTH_DIFFUSION_MLX_TE_BITS", "4")
    monkeypatch.setenv("UNSLOTH_DIFFUSION_MLX_DENSE_BITS", "4")
    runtime = FakeRuntime()
    backend = mb.MlxDiffusionBackend(runtime_factory = lambda: runtime)
    return backend, runtime, calls


def _wait_loaded(backend, timeout = 10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        progress = backend.load_progress()
        if progress["phase"] in ("ready", "error"):
            return progress
        time.sleep(0.01)
    raise AssertionError(f"load did not finish: {backend.load_progress()}")


def _load(backend, **kw):
    backend.begin_load(REPO, gguf_filename = GGUF, model_kind = "gguf", **kw)
    return _wait_loaded(backend)


def test_surface_matches_the_other_engines():
    from core.inference.sd_cpp_backend import SdCppDiffusionBackend

    shared = {
        "begin_load",
        "generate",
        "cancel_generate",
        "unload",
        "status",
        "load_progress",
        "generate_progress",
        "loading_repo_ids",
        "loaded_repo_ids",
        "download_plan",
        "preflight_base_access",
        "is_loaded",
    }
    for name in shared:
        assert hasattr(SdCppDiffusionBackend, name)
        assert hasattr(mb.MlxDiffusionBackend, name), name
    import inspect

    sd_params = set(inspect.signature(SdCppDiffusionBackend.begin_load).parameters)
    mlx_params = inspect.signature(mb.MlxDiffusionBackend.begin_load).parameters
    # The route's extra component kwargs land in **_ignored.
    assert sd_params <= set(mlx_params)
    assert any(p.kind is p.VAR_KEYWORD for p in mlx_params.values())
    assert set(inspect.signature(SdCppDiffusionBackend.generate).parameters) <= set(
        inspect.signature(mb.MlxDiffusionBackend.generate).parameters
    )


def test_load_then_status_and_guards(env):
    backend, runtime, calls = env
    assert backend.status()["loaded"] is False
    assert backend.status()["engine"] == "mlx"
    assert _load(backend)["phase"] == "ready"
    status = backend.status()
    assert status["loaded"] and status["engine"] == "mlx"
    assert (
        status["repo_id"] == REPO and status["base_repo"] == BASE and status["family"] == "z-image"
    )
    assert status["gguf_filename"] == GGUF and status["model_kind"] == "gguf"
    assert status["workflows"] == ["txt2img"]
    assert status["mlx"]["precision"] == "float16" and status["mlx"]["text_encoder_bits"] == 4
    assert status["supports_lora"] is True
    assert status["lora_unavailable_reason"] is None
    assert runtime.builds[0]["model_config"] == "z-image-turbo"
    model_dir = Path(runtime.builds[0]["model_path"])
    for sub in ("text_encoder", "tokenizer", "vae"):
        assert (model_dir / sub).is_symlink()
    assert backend.loaded_repo_ids() == (REPO, BASE)
    assert backend.loading_repo_ids() == ()
    assert calls["dense_bits"] == 4


@pytest.mark.parametrize("guided, threshold", [(False, None), (True, 1.0)])
def test_status_reports_the_guidance_controls(env, monkeypatch, guided, threshold):
    from models.inference import DiffusionStatusResponse

    backend, runtime, _calls = env
    monkeypatch.setattr(runtime, "supports_guidance", lambda model: guided)
    _load(backend)
    status = DiffusionStatusResponse(**backend.status())
    assert status.supports_guidance is guided and status.supports_negative_prompt is guided
    # generate() only passes a negative prompt above guidance 1.
    assert status.negative_prompt_min_guidance == threshold
    assert status.supports_live_preview is False


def test_a_guided_request_gets_the_models_text_unless_it_names_one(env, monkeypatch):
    from dataclasses import replace

    backend, runtime, _calls = env
    monkeypatch.setattr(runtime, "supports_guidance", lambda model: True)
    _load(backend)
    backend._state.family = replace(backend._state.family, default_negative_prompt = "smudges")
    assert backend.status()["default_negative_prompt"] == "smudges"
    size = dict(prompt = "x", width = 256, height = 256, steps = 1, seed = 1)
    for asked, kept in (
        (dict(guidance = 4.0), "smudges"),
        (dict(guidance = 4.0, negative_prompt = "rain"), "rain"),
        (dict(guidance = 4.0, negative_prompt = ""), None),
        (dict(guidance = 1.0), None),
    ):
        assert backend.generate(**size, **asked)["negative_prompt"] == kept


def test_conversion_is_cached_across_loads(env):
    backend, runtime, calls = env
    _load(backend)
    backend.unload()
    _load(backend)
    assert calls["convert"] == 1
    assert backend.status()["mlx"]["timings"]["convert_cached"] is True


def test_local_files_only_reaches_every_fetch(env):
    backend, _rt, calls = env
    _load(backend, local_files_only = True)
    assert calls["fetch_gguf"][-1][2] is True
    assert calls["fetch_base"][-1] == (BASE, True)


@pytest.mark.parametrize(
    "kwargs, needle",
    [
        ({"gguf_filename": None}, "gguf_filename is required"),
        ({"gguf_filename": "z-image-turbo-Q3_K_M.gguf"}, "Q3_K_M"),
        ({"gguf_filename": GGUF, "model_kind": "pipeline"}, "GGUF"),
        ({"gguf_filename": "sdxl-Q4_0.gguf", "family_override": "sdxl"}, "no MLX implementation"),
    ],
)
def test_begin_load_refuses_what_it_cannot_run(env, kwargs, needle):
    backend, _rt, _calls = env
    repo = "unsloth/SDXL-GGUF" if "sdxl" in str(kwargs.get("gguf_filename")) else REPO
    with pytest.raises(ValueError, match = needle):
        backend.begin_load(repo, **kwargs)
    assert backend.loading_repo_ids() == ()


def test_load_failure_surfaces_in_load_progress(env, monkeypatch):
    backend, _rt, _calls = env

    def _boom(*_a, **_k):
        raise RuntimeError("converter exploded")

    monkeypatch.setattr(mb.convert, "convert_gguf_to_mflux", _boom)
    progress = _load(backend)
    assert progress["phase"] == "error" and "converter exploded" in progress["error"]
    assert backend.status()["loaded"] is False


def test_generate_batch_seeds_and_progress(env):
    backend, runtime, _calls = env
    _load(backend)
    seen = []
    runtime_generate = runtime.generate

    def _spy(*a, **k):
        inner = k["on_step"]

        def _on_step(n):
            inner(n)
            seen.append(backend.generate_progress())

        k["on_step"] = _on_step
        return runtime_generate(*a, **k)

    runtime.generate = _spy
    result = backend.generate(
        prompt = "a fox",
        width = 280,
        height = 270,
        steps = 3,
        seed = 7,
        batch_size = 2,
        sampler = "default",
        schedule_type = "automatic",
        live_preview = True,
    )
    assert result["seeds"] == [7, 8] and result["seed"] == 7
    assert len(result["images"]) == 2
    assert result["images"][0].size == (272, 256)  # rounded down to multiples of 16
    assert (
        result["model_kind"] == "gguf"
        and result["gguf_filename"] == GGUF
        and result["workflow"] == "txt2img"
    )
    assert [p["step"] for p in seen] == [1, 2, 3, 4, 5, 6]
    assert all(p["active"] and p["total_steps"] == 6 for p in seen)
    assert backend.generate_progress()["active"] is False
    assert runtime.generates[0]["guidance"] is None
    assert backend.last_timings["images"][0]["s_per_step"] >= 0
    assert mb.generation_in_flight() is False


@pytest.mark.parametrize(
    "kwargs",
    [{"sampler": "euler"}, {"schedule_type": "karras"}],
)
def test_generate_refuses_unsupported_sampler_choices(env, kwargs):
    """MLX must not silently generate with a sampler or schedule it cannot apply."""
    backend, runtime, _calls = env
    with pytest.raises(ValueError, match = "sampler.*not supported on the MLX engine"):
        backend.generate(prompt = "x", **kwargs)
    assert runtime.generates == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"init_image": "data:"},
        {"mask_image": "data:"},
        {"reference_images": ["data:"]},
        {"workflow": "edit"},
        {"upscale": 2.0},
        {"prompts": ["a", "b"]},
        {"seeds": [1, 2]},
        {"controlnet": ("c", "img", "canny", 1.0, 0.0, 1.0)},
    ],
)
def test_generate_refuses_unsupported_workflows(env, kwargs):
    backend, _rt, _calls = env
    _load(backend)
    with pytest.raises(ValueError):
        backend.generate(prompt = "x", steps = 1, **kwargs)


def test_generate_without_a_model_and_with_a_replaced_model(env):
    backend, _rt, _calls = env
    with pytest.raises(RuntimeError, match = DIFFUSION_NOT_LOADED_MSG):
        backend.generate(prompt = "x", steps = 1)
    _load(backend)
    stale = load_identity("someone/else", BASE, "z-image")
    with pytest.raises(DiffusionModelReplacedError):
        backend.generate(prompt = "x", steps = 1, expected_load = stale)
    ok = load_identity(REPO, BASE, "z-image")
    assert backend.generate(prompt = "x", steps = 1, seed = 1, width = 256, height = 256, expected_load = ok)[
        "images"
    ]


def test_cancel_stops_at_the_next_step(env):
    backend, runtime, _calls = env
    _load(backend)
    assert backend.cancel_generate() is False
    runtime.step_gate = threading.Event()
    errors = []

    def _run():
        try:
            backend.generate(prompt = "x", steps = 4, seed = 1, width = 256, height = 256)
        except RuntimeError as exc:
            errors.append(str(exc))

    worker = threading.Thread(target = _run)
    worker.start()
    assert runtime.in_step.wait(5)
    assert mb.generation_in_flight() is False  # the module singleton is not this instance
    assert backend.generate_progress()["active"] is True
    assert backend.cancel_generate() is True
    runtime.step_gate.set()
    worker.join(5)
    assert errors == [DIFFUSION_CANCELLED_MSG]
    assert backend.generate_progress()["active"] is False
    assert backend.cancel_generate() is False


def test_unload_frees_and_cancels(env):
    backend, runtime, _calls = env
    _load(backend)
    status = backend.unload()
    assert status["loaded"] is False and status["engine"] == "mlx"
    assert runtime.freed == 1
    assert backend.loaded_repo_ids() == ()
    with pytest.raises(RuntimeError, match = DIFFUSION_NOT_LOADED_MSG):
        backend.generate(prompt = "x", steps = 1)


@pytest.mark.parametrize("stop_at", ["construct", "slice", None])
def test_unload_stops_between_mlx_weight_slices(env, monkeypatch, stop_at):
    import sys
    from types import SimpleNamespace

    backend, _fake, _calls = env
    runtime = mb.MfluxRuntime()
    backend.runtime_factory = lambda: runtime
    entered, resume = threading.Event(), threading.Event()
    evaluated, freed, ready = [], [], []

    def pause(where):
        if where == stop_at and not entered.is_set():
            entered.set()
            assert resume.wait(10)

    def evaluate(weights):
        evaluated.append(len(weights))
        pause("slice")

    def component(count):
        return SimpleNamespace(parameters = lambda: list(range(count)))

    def construct(**kwargs):
        pause("construct")
        return SimpleNamespace(
            transformer = component(65),
            vae = component(33),
            text_encoder = component(47),
            parameters = lambda: [0],
            _encode_prompts = lambda **kw: None,
        )

    mx = SimpleNamespace(eval = evaluate, float16 = object())
    nn = SimpleNamespace(quantize = lambda *a, **k: None)
    modules = {
        "mlx": SimpleNamespace(core = mx, nn = nn),
        "mlx.core": mx,
        "mlx.nn": nn,
        "mlx.utils": SimpleNamespace(tree_flatten = enumerate),
        "mflux.models.common.config.model_config": SimpleNamespace(
            ModelConfig = SimpleNamespace(z_image_turbo = lambda: object())
        ),
        "mflux.models.z_image": SimpleNamespace(ZImage = construct),
        "mflux.models.z_image.model.z_image_text_encoder.text_encoder": SimpleNamespace(),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(runtime, "free", lambda: freed.append(True))
    monkeypatch.setenv(mb.INT8_PREFILL_ENV, "off")
    backend.begin_load(REPO, gguf_filename = GGUF, model_kind = "gguf", on_load_ready = ready.append)
    if stop_at is None:
        assert _wait_loaded(backend)["phase"] == "ready"
        assert len(ready) == 1
        assert evaluated == [32, 32, 1, 32, 1, 32, 15, 1]
        backend.unload()
    else:
        assert entered.wait(5), backend.load_progress()
        worker = threading.Thread(target = backend.unload)
        worker.start()
        try:
            assert backend._cancel_event.wait(5)
            assert worker.is_alive() and not freed
        finally:
            resume.set()
            worker.join(10)
        assert not worker.is_alive()
        assert not ready
        assert evaluated == ([] if stop_at == "construct" else [32])
    assert freed == [True]
    assert not backend.status()["loaded"]
    assert backend.load_progress()["phase"] is None


def test_stop_between_slices_returns_real_mlx_memory_and_the_next_load_works(env, monkeypatch):
    import sys
    import weakref
    from types import SimpleNamespace

    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    backend, _fake, _calls = env
    backend.runtime_factory = mb.MfluxRuntime
    entered, resume = threading.Event(), threading.Event()
    models, held = [], []
    real_eval = mx.eval

    class Weights(nn.Module):
        def __init__(self, count):
            super().__init__()
            self.w = [mx.random.normal((128, 128)) for _ in range(count)]

    class Model(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.transformer, self.vae, self.text_encoder = Weights(96), Weights(4), Weights(4)
            self.itself = lambda: self
            models.append(weakref.ref(self))

        def _encode_prompts(self, **kwargs):
            return None

    def evaluate(*arrays):
        real_eval(*arrays)
        if not entered.is_set():
            held.append(mx.get_active_memory())
            entered.set()
            assert resume.wait(10)

    config = SimpleNamespace(ModelConfig = SimpleNamespace(z_image_turbo = lambda: None))
    monkeypatch.setitem(sys.modules, "mflux.models.common.config.model_config", config)
    monkeypatch.setitem(sys.modules, "mflux.models.z_image", SimpleNamespace(ZImage = Model))
    monkeypatch.setenv(mb.INT8_PREFILL_ENV, "off")
    monkeypatch.setattr(mx, "eval", evaluate)
    mb.release_buffer_cache(mx)
    before = mx.get_active_memory()

    backend.begin_load(REPO, gguf_filename = GGUF, model_kind = "gguf")
    assert entered.wait(10), backend.load_progress()
    stop = threading.Thread(target = backend.unload)
    stop.start()
    assert backend._cancel_event.wait(5)
    resume.set()
    stop.join(10)
    assert not stop.is_alive()
    assert held[0] - before >= 32 * 128 * 128 * 4
    assert models[0]() is None
    assert mx.get_active_memory() - before < 4096
    assert mx.get_cache_memory() < 4096
    assert backend.load_progress()["phase"] is None

    backend.begin_load(REPO, gguf_filename = GGUF, model_kind = "gguf")
    assert _wait_loaded(backend)["phase"] == "ready"
    assert mx.get_active_memory() - before >= 104 * 128 * 128 * 4
    backend.unload()


def test_unload_during_load_waits_for_the_build_and_discards_it(env, monkeypatch):
    # unload() must wait for the superseded build: the router treats its return as memory freed.
    backend, runtime, _calls = env
    gate = threading.Event()
    started = threading.Event()
    real_build = runtime.build

    def _slow_build(*a, **k):
        started.set()
        gate.wait(10)
        return real_build(*a, **k)

    runtime.build = _slow_build
    backend.begin_load(REPO, gguf_filename = GGUF, model_kind = "gguf")
    assert started.wait(5)
    assert backend.loading_repo_ids() == (REPO, BASE, "unsloth/Z-Image-Turbo")
    with pytest.raises(RuntimeError, match = "already in progress"):
        backend.begin_load(REPO, gguf_filename = GGUF, model_kind = "gguf")
    done = threading.Event()
    unloader = threading.Thread(target = lambda: (backend.unload(), done.set()))
    unloader.start()
    assert not done.wait(0.5), "unload() returned while the superseded build was still running"
    freed_before = runtime.freed
    gate.set()
    assert done.wait(5)
    unloader.join(5)
    assert runtime.freed == freed_before + 1
    assert backend.status()["loaded"] is False
    assert backend.load_progress()["phase"] is None


def test_a_load_racing_unload_waits_until_the_superseded_build_is_gone(env):
    backend, runtime, _calls = env
    gate = threading.Event()
    started = threading.Event()
    real_build = runtime.build

    def _slow_build(*a, **k):
        started.set()
        gate.wait(10)
        return real_build(*a, **k)

    runtime.build = _slow_build
    backend.begin_load(REPO, gguf_filename = GGUF, model_kind = "gguf")
    assert started.wait(5)
    unloader = threading.Thread(target = backend.unload)
    unloader.start()
    deadline = time.time() + 5
    while backend.loading_repo_ids() and time.time() < deadline:
        time.sleep(0.01)
    try:
        with pytest.raises(RuntimeError, match = "unload is in progress"):
            backend.begin_load(REPO, gguf_filename = GGUF, model_kind = "gguf")
        assert len(runtime.builds) == 0
    finally:
        gate.set()
        unloader.join(5)
    assert len(runtime.builds) == 1
    runtime.build = real_build
    assert _load(backend)["phase"] == "ready"
    assert len(runtime.builds) == 2


def test_a_cache_only_load_resolves_the_variant_without_the_hub(env, monkeypatch):
    import core.inference.diffusion as diffusion
    import hub.utils.companion_assets as companion

    backend, runtime, calls = env
    monkeypatch.setattr(mb, "resolve_variant_base", _REAL_RESOLVE_VARIANT_BASE, raising = False)

    def _no_hub(*_a, **_k):
        raise AssertionError("a cache-only load read the model card")

    monkeypatch.setattr(diffusion, "_hf_base_model", _no_hub)
    links = {REPO.lower(): ["Tongyi-MAI/Z-Image-Turbo", "Tongyi-MAI/Z-Image", "Qwen/Qwen3-4B"]}
    monkeypatch.setattr(companion, "read_companion_links", lambda: links)
    _load(backend, local_files_only = True)
    assert calls["fetch_base"][-1] == ("Tongyi-MAI/Z-Image", True)
    assert runtime.builds[-1]["model_config"] == "z-image"
    backend.unload()
    links.clear()
    _load(backend, local_files_only = True)
    assert calls["fetch_base"][-1] == (BASE, True)


def test_a_cache_only_undistilled_pick_with_no_record_builds_the_base_config(env, monkeypatch):
    import hub.utils.companion_assets as companion

    backend, runtime, calls = env
    monkeypatch.setattr(mb, "resolve_variant_base", _REAL_RESOLVE_VARIANT_BASE, raising = False)
    monkeypatch.setattr(companion, "read_companion_links", lambda: {})
    backend.begin_load(
        "unsloth/Z-Image-GGUF",
        gguf_filename = "z-image-Q4_0.gguf",
        model_kind = "gguf",
        local_files_only = True,
    )
    assert _wait_loaded(backend)["phase"] == "ready"
    assert calls["fetch_base"][-1] == ("Tongyi-MAI/Z-Image", True)
    assert runtime.builds[-1]["model_config"] == "z-image"


@pytest.mark.parametrize(
    "repo_id, gguf_filename, expected",
    [
        ("unsloth/Z-Image-GGUF", "z-image-Q4_K_M.gguf", "Tongyi-MAI/Z-Image"),
        ("unsloth/Z-Image-GGUF", "z-image-BF16.gguf", "Tongyi-MAI/Z-Image"),
        ("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf", BASE),
        ("unsloth/Z-Image-GGUF", "z-image-turbo-Q4_0.gguf", BASE),
        ("unsloth/Z-Image-Turbo-GGUF", "z-image-Q4_0.gguf", BASE),
        ("leejet/Z-Image-Turbo-GGUF", "z_image_turbo-Q4_K.gguf", BASE),
        ("someone/my-gguf-models", "model-Q4_K_M.gguf", BASE),
        ("someone/Z-Image-GGUF", "model-Q4_K_M.gguf", "Tongyi-MAI/Z-Image"),
        ("someone/z-image-turbo", "model-Q4_K_M.gguf", BASE),
    ],
)
def test_the_name_resolves_the_z_image_variant_offline(
    monkeypatch, repo_id, gguf_filename, expected
):
    import hub.utils.companion_assets as companion

    fam = ZIMAGE
    monkeypatch.setattr(companion, "read_companion_links", lambda: {})
    assert mb._cached_variant_base(repo_id, fam, gguf_filename, BASE) == expected
    assert mb.mlx_model_config_for(fam, expected) == (
        "z-image" if expected != BASE else "z-image-turbo"
    )


def test_a_recorded_default_does_not_overrule_an_undistilled_name(monkeypatch):
    import hub.utils.companion_assets as companion

    fam = ZIMAGE
    links = {"unsloth/z-image-gguf": [BASE]}
    monkeypatch.setattr(companion, "read_companion_links", lambda: links)
    assert mb._cached_variant_base("unsloth/Z-Image-GGUF", fam, "z-image-Q4_K_M.gguf", BASE) == (
        "Tongyi-MAI/Z-Image"
    )
    links["unsloth/z-image-turbo-gguf"] = ["Tongyi-MAI/Z-Image"]
    assert (
        mb._cached_variant_base("unsloth/Z-Image-Turbo-GGUF", fam, "z-image-turbo-Q4_0.gguf", BASE)
        == "Tongyi-MAI/Z-Image"
    )


def test_a_local_undistilled_gguf_resolves_without_the_hub(tmp_path, monkeypatch):
    import core.inference.diffusion as diffusion

    fam = ZIMAGE
    monkeypatch.setattr(diffusion, "_remember_companion_base", lambda *a: None)
    (tmp_path / "z-image-Q4_K_M.gguf").write_bytes(b"x")
    (tmp_path / "z-image-turbo-Q4_K_M.gguf").write_bytes(b"x")
    resolve = _REAL_RESOLVE_VARIANT_BASE
    assert resolve(str(tmp_path), fam, None, "z-image-Q4_K_M.gguf", fallback = BASE) == (
        "Tongyi-MAI/Z-Image"
    )
    assert resolve(str(tmp_path), fam, None, "z-image-turbo-Q4_K_M.gguf", fallback = BASE) == BASE


GIB = 1024**3
# Header sizes of real files: Z-Image-Turbo Q4_0 at dense_bits 0/8/4, bf16 text encoder and VAE.
ZIMAGE_Q4_0 = {0: int(4.51 * GIB), 8: int(3.90 * GIB), 4: int(3.58 * GIB)}
ZIMAGE_TE_BF16 = int(7.5 * GIB)
ZIMAGE_VAE = int(0.16 * GIB)


def _clear_quant_env(monkeypatch):
    for name in ("UNSLOTH_DIFFUSION_MLX_TE_BITS", "UNSLOTH_DIFFUSION_MLX_DENSE_BITS"):
        monkeypatch.delenv(name, raising = False)


@pytest.mark.parametrize(
    "budget, expected, fits",
    [
        # 32 GB and 16 GB Macs (Metal working set 21.3 / 10.67 GiB).
        (int(21.3 * GIB), (8, 0), True),
        (int(10.67 * GIB), (8, 0), True),
        # Tighter budgets quantize the dense tensors first, the text encoder last.
        (int(10.2 * GIB), (8, 8), True),
        (int(9.8 * GIB), (8, 4), True),
        (int(9.0 * GIB), (4, 0), True),
        (int(8.5 * GIB), (4, 8), True),
        (int(8.0 * GIB), (4, 4), True),
        # 8 GB Mac: nothing fits, so the smallest build is picked.
        (int(5.33 * GIB), (4, 4), False),
    ],
)
def test_quant_plan_takes_the_most_accurate_build_that_fits(monkeypatch, budget, expected, fits):
    _clear_quant_env(monkeypatch)
    plan = mb.plan_quantization(
        budget_bytes = budget,
        transformer_bytes = ZIMAGE_Q4_0,
        text_encoder_bf16_bytes = ZIMAGE_TE_BF16,
        vae_bytes = ZIMAGE_VAE,
    )
    assert (plan.te_bits, plan.dense_bits) == expected
    assert plan.fits is fits and plan.budget_bytes == budget
    if fits:
        assert plan.planned_bytes <= budget


def test_quant_plan_shrinks_monotonically_with_the_budget(monkeypatch):
    _clear_quant_env(monkeypatch)
    previous = None
    seen = set()
    for tenth in range(220, 40, -1):
        plan = mb.plan_quantization(
            budget_bytes = int(tenth / 10 * GIB),
            transformer_bytes = ZIMAGE_Q4_0,
            text_encoder_bf16_bytes = ZIMAGE_TE_BF16,
            vae_bytes = ZIMAGE_VAE,
        )
        if previous is not None:
            assert plan.planned_bytes <= previous
        previous = plan.planned_bytes
        seen.add((plan.te_bits, plan.dense_bits))
    assert seen == {(8, 0), (8, 8), (8, 4), (4, 0), (4, 8), (4, 4)}


def test_dense_bit_ladder_per_config(monkeypatch):
    _clear_quant_env(monkeypatch)
    assert ZIMAGE.mlx_min_dense_bits == (("z-image", 8),)
    assert mb.dense_bit_options(ZIMAGE, "z-image-turbo") == (0, 8, 4)
    assert mb.dense_bit_options(None, "z-image") == (0, 8, 4)
    assert mb.dense_bit_options(ZIMAGE, "z-image") == (0, 8)
    base = mb.dense_bit_options(ZIMAGE, "z-image")
    seen = set()
    for tenth in range(220, 40, -1):
        plan = mb.plan_quantization(
            budget_bytes = int(tenth / 10 * GIB),
            transformer_bytes = ZIMAGE_Q4_0,
            text_encoder_bf16_bytes = ZIMAGE_TE_BF16,
            vae_bytes = ZIMAGE_VAE,
            dense_options = base,
        )
        seen.add((plan.te_bits, plan.dense_bits))
    assert seen == {(8, 0), (8, 8), (4, 0), (4, 8)}
    assert mb.dense_bits(8 * GIB) == 4 and mb.dense_bits(8 * GIB, options = base) == 8
    assert mb.dense_bits(64 * GIB, options = base) == 0
    monkeypatch.setenv("UNSLOTH_DIFFUSION_MLX_DENSE_BITS", "4")
    assert mb.dense_bits(8 * GIB, options = base) == 4
    plan = mb.plan_quantization(
        budget_bytes = int(5.33 * GIB),
        transformer_bytes = ZIMAGE_Q4_0,
        text_encoder_bf16_bytes = ZIMAGE_TE_BF16,
        dense_options = base,
    )
    assert plan.dense_bits == 4


@pytest.mark.parametrize(
    "base_repo, dense",
    [("Tongyi-MAI/Z-Image-Turbo", 4), ("Tongyi-MAI/Z-Image", 8)],
)
def test_load_keeps_base_dense_tensors_above_4_bits(env, monkeypatch, base_repo, dense):
    backend, runtime, calls = env
    monkeypatch.delenv("UNSLOTH_DIFFUSION_MLX_DENSE_BITS", raising = False)
    monkeypatch.setattr(mb, "_total_ram_bytes", lambda: 8 * GIB)
    assert _load(backend, base_repo = base_repo)["phase"] == "ready"
    assert calls["dense_bits"] == dense
    assert backend.status()["mlx"]["dense_bits"] == dense


def test_quant_plan_env_pins_one_axis(monkeypatch):
    _clear_quant_env(monkeypatch)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_MLX_TE_BITS", "16")
    plan = mb.plan_quantization(
        budget_bytes = int(10.67 * GIB),
        transformer_bytes = ZIMAGE_Q4_0,
        text_encoder_bf16_bytes = ZIMAGE_TE_BF16,
        vae_bytes = ZIMAGE_VAE,
    )
    assert plan.te_bits is None and plan.dense_bits == 4 and not plan.fits
    monkeypatch.setenv("UNSLOTH_DIFFUSION_MLX_TE_BITS", "4")
    monkeypatch.setenv("UNSLOTH_DIFFUSION_MLX_DENSE_BITS", "0")
    plan = mb.plan_quantization(
        budget_bytes = int(64 * GIB),
        transformer_bytes = ZIMAGE_Q4_0,
        text_encoder_bf16_bytes = ZIMAGE_TE_BF16,
    )
    assert (plan.te_bits, plan.dense_bits) == (4, 0)


def _header_only_safetensors(path, shapes):
    import struct

    header = {"__metadata__": {"format": "pt"}}
    offset = 0
    for name, shape in shapes.items():
        size = 2
        for dim in shape:
            size *= dim
        header[name] = {
            "dtype": "BF16",
            "shape": list(shape),
            "data_offsets": [offset, offset + size],
        }
        offset += size
    blob = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(blob)) + blob)


def test_a_16gb_mac_loads_z_image_q4_0_with_an_8bit_text_encoder(env, monkeypatch, tmp_path):
    backend, runtime, calls = env
    _clear_quant_env(monkeypatch)
    base_dir = tmp_path / "base"
    # 3.75 Gi bf16 elements = the 7.5 GiB text encoder; 80 Mi = the VAE.
    _header_only_safetensors(
        base_dir / "text_encoder" / "model.safetensors", {"w": (3 * 1024, 1024, 1280)}
    )
    _header_only_safetensors(base_dir / "vae" / "model.safetensors", {"w": (80, 1024, 1024)})
    monkeypatch.setattr(mb.convert, "planned_output_bytes", lambda path, *a, **k: dict(ZIMAGE_Q4_0))
    monkeypatch.setattr(mb, "_total_ram_bytes", lambda: 16 * GIB)
    monkeypatch.setattr(mb, "working_set_bytes", lambda ram_bytes = None: int(10.67 * GIB))
    monkeypatch.delenv("UNSLOTH_DIFFUSION_MLX_VAE_TILING", raising = False)
    # This runtime tiles a decode that would not fit, so the tiled decode peak is reserved.
    monkeypatch.setattr(runtime, "vae_tiled", lambda: False, raising = False)
    assert _load(backend)["phase"] == "ready"
    assert runtime.builds[-1]["te_bits"] == 8
    assert calls["dense_bits"] == 0
    status = backend.status()
    assert status["text_encoder_quant"] == "mlx_int8"
    plan = status["mlx"]["timings"]["quant_plan"]
    assert plan["source"] == "plan" and plan["fits"] is True
    assert plan["planned_bytes"] <= plan["budget_bytes"] == int(10.67 * GIB)


def test_a_runtime_without_tiled_decode_reserves_the_untiled_decode_peak(
    env, monkeypatch, tmp_path
):
    """The untiled 1024x1024 decode needs 6.64 GiB above the weights, so nothing fits on a 16 GB Mac."""
    backend, runtime, calls = env
    _clear_quant_env(monkeypatch)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_MLX_VAE_TILING", raising = False)
    assert not hasattr(runtime, "vae_tiled")
    base_dir = tmp_path / "base"
    _header_only_safetensors(
        base_dir / "text_encoder" / "model.safetensors", {"w": (3 * 1024, 1024, 1280)}
    )
    _header_only_safetensors(base_dir / "vae" / "model.safetensors", {"w": (80, 1024, 1024)})
    monkeypatch.setattr(mb.convert, "planned_output_bytes", lambda path, *a, **k: dict(ZIMAGE_Q4_0))
    monkeypatch.setattr(mb, "working_set_bytes", lambda ram_bytes = None: int(10.67 * GIB))
    assert _load(backend)["phase"] == "ready"
    plan = backend.status()["mlx"]["timings"]["quant_plan"]
    assert (plan["te_bits"], plan["dense_bits"]) == (4, 4) and plan["fits"] is False
    assert runtime.builds[-1]["te_bits"] == 4 and calls["dense_bits"] == 4


def test_decode_headroom_follows_the_decode_path(monkeypatch):
    class _Tiles:
        def vae_tiled(self):
            return False

    monkeypatch.delenv("UNSLOTH_DIFFUSION_MLX_VAE_TILING", raising = False)
    assert mb.decode_headroom_bytes(object()) == mb.UNTILED_DECODE_HEADROOM_BYTES
    assert mb.decode_headroom_bytes(_Tiles()) == mb.ACTIVATION_HEADROOM_BYTES
    monkeypatch.setenv("UNSLOTH_DIFFUSION_MLX_VAE_TILING", "0")
    assert mb.decode_headroom_bytes(_Tiles()) == mb.UNTILED_DECODE_HEADROOM_BYTES


def test_decode_headroom_with_strip_decode_forced_off_reserves_the_whole_image_block_decode(
    monkeypatch,
):
    class _Strips:
        def vae_tiled(self):
            return False

        def decodes_in_strips(self):
            return True

    monkeypatch.setenv("UNSLOTH_DIFFUSION_MLX_VAE_TILING", "0")
    expected = max(mb.ACTIVATION_HEADROOM_BYTES, mb.full_decode_bytes(1024, 1024))
    assert mb.decode_headroom_bytes(_Strips()) == expected
    monkeypatch.delenv("UNSLOTH_DIFFUSION_MLX_VAE_TILING")
    assert mb.decode_headroom_bytes(_Strips()) == mb.ACTIVATION_HEADROOM_BYTES


def test_unquantizable_text_encoder_tensors_stay_full_size(monkeypatch, tmp_path):
    _clear_quant_env(monkeypatch)
    folder = tmp_path / "text_encoder"
    folder.mkdir()
    _header_only_safetensors(
        folder / "model.safetensors",
        {"q.weight": (256, 128), "q.bias": (256,), "norm.weight": (128,), "odd.weight": (64, 100)},
    )
    quantizable, retained = mb._safetensors_numel_split(folder)
    assert quantizable == 256 * 128 and retained == 256 + 128 + 64 * 100
    assert mb._safetensors_numel(folder) == quantizable + retained
    # Half retained tensors: the 8-bit rung must not count those at 8 bits.
    half = int(2 * GIB)
    assert (
        mb.text_encoder_resident_bytes(half, 8, half)
        == mb.text_encoder_resident_bytes(half, 8) + half
    )
    budget = (
        ZIMAGE_Q4_0[0] + mb.text_encoder_resident_bytes(2 * half, 8) + mb.ACTIVATION_HEADROOM_BYTES
    )
    all_quantized = mb.plan_quantization(
        budget_bytes = budget, transformer_bytes = ZIMAGE_Q4_0, text_encoder_bf16_bytes = 2 * half
    )
    split = mb.plan_quantization(
        budget_bytes = budget,
        transformer_bytes = ZIMAGE_Q4_0,
        text_encoder_bf16_bytes = half,
        text_encoder_retained_bytes = half,
    )
    assert (all_quantized.te_bits, all_quantized.dense_bits) == (8, 0)
    assert (split.te_bits, split.dense_bits) != (8, 0)
    assert split.planned_bytes <= budget


def test_an_unreadable_gguf_keeps_the_ram_rule(env, monkeypatch):
    backend, runtime, calls = env
    _clear_quant_env(monkeypatch)
    monkeypatch.setattr(mb, "_total_ram_bytes", lambda: 16 * GIB)
    assert _load(backend)["phase"] == "ready"
    assert runtime.builds[-1]["te_bits"] == 4 and calls["dense_bits"] == 4
    assert backend.status()["mlx"]["timings"]["quant_plan"]["source"] == "ram_rule"


def test_working_set_falls_back_to_two_thirds_of_ram(monkeypatch):
    import utils.hardware.hardware as hw

    monkeypatch.setattr(hw, "_metal_recommended_working_set_bytes", lambda *, allow_import = True: 0)
    assert mb.working_set_bytes(12 * GIB) == 8 * GIB
    monkeypatch.setattr(
        hw, "_metal_recommended_working_set_bytes", lambda *, allow_import = True: 11 * GIB
    )
    assert mb.working_set_bytes(12 * GIB) == 11 * GIB


def test_policy_helpers(monkeypatch):
    for name in (
        "UNSLOTH_DIFFUSION_MLX_TE_BITS",
        "UNSLOTH_DIFFUSION_MLX_DENSE_BITS",
        "UNSLOTH_DIFFUSION_MLX_PRECISION",
    ):
        monkeypatch.delenv(name, raising = False)
    gib = 1024**3
    assert mb.text_encoder_bits(8 * gib) == 4 and mb.text_encoder_bits(16 * gib) == 4
    assert mb.text_encoder_bits(32 * gib) == 8
    assert mb.dense_bits(7 * gib) == 4 and mb.dense_bits(64 * gib) == 0
    monkeypatch.setenv("UNSLOTH_DIFFUSION_MLX_TE_BITS", "16")
    assert mb.text_encoder_bits(8 * gib) is None
    monkeypatch.setenv("UNSLOTH_DIFFUSION_MLX_DENSE_BITS", "3")  # not allowed: ignored
    assert mb.dense_bits(64 * gib) == 0
    assert mb.compute_precision_name("Apple M1 (Virtual)") == "float16"
    assert mb.compute_precision_name("Apple M2 Max") == "float16"
    assert mb.compute_precision_name("Apple M3 Pro") == "bfloat16"
    monkeypatch.setenv("UNSLOTH_DIFFUSION_MLX_PRECISION", "bf16")
    assert mb.compute_precision_name("Apple M1") == "bfloat16"


@pytest.mark.parametrize(
    "chip, model_config, expected",
    [
        # Turbo keeps M1 / M2 float16; the undistilled base overflows float16.
        ("Apple M1 (Virtual)", "z-image-turbo", "float16"),
        ("Apple M2 Max", "z-image-turbo", "float16"),
        ("Apple M1 (Virtual)", "z-image", "bfloat16"),
        ("Apple M2 Max", "z-image", "bfloat16"),
        ("Apple M3 Pro", "z-image", "bfloat16"),
        ("Apple M4", "z-image-turbo", "bfloat16"),
    ],
)
def test_precision_honours_fp16_incompatible(monkeypatch, chip, model_config, expected):
    monkeypatch.delenv("UNSLOTH_DIFFUSION_MLX_PRECISION", raising = False)
    assert ZIMAGE.fp16_incompatible and ZIMAGE.mlx_fp16_configs == ("z-image-turbo",)
    assert mb.compute_precision_name(chip, ZIMAGE, model_config) == expected


def test_precision_fp16_flag_scope(monkeypatch):
    import dataclasses

    monkeypatch.delenv("UNSLOTH_DIFFUSION_MLX_PRECISION", raising = False)
    assert mb.compute_precision_name("Apple M1") == "float16"
    plain = dataclasses.replace(ZIMAGE, fp16_incompatible = False, mlx_fp16_configs = ())
    assert mb.compute_precision_name("Apple M1", plain, "z-image") == "float16"
    strict = dataclasses.replace(ZIMAGE, mlx_fp16_configs = ())
    assert mb.compute_precision_name("Apple M2", strict, "z-image-turbo") == "bfloat16"
    monkeypatch.setenv("UNSLOTH_DIFFUSION_MLX_PRECISION", "fp16")
    assert mb.compute_precision_name("Apple M1", ZIMAGE, "z-image") == "float16"
    monkeypatch.setenv("UNSLOTH_DIFFUSION_MLX_PRECISION", "bf16")
    assert mb.compute_precision_name("Apple M1", ZIMAGE, "z-image-turbo") == "bfloat16"


@pytest.mark.parametrize(
    "base_repo, config, precision",
    [
        ("Tongyi-MAI/Z-Image-Turbo", "z-image-turbo", "float16"),
        ("Tongyi-MAI/Z-Image", "z-image", "bfloat16"),
    ],
)
def test_load_picks_precision_per_config_on_m1(env, monkeypatch, base_repo, config, precision):
    backend, runtime, _calls = env
    monkeypatch.delenv("UNSLOTH_DIFFUSION_MLX_PRECISION", raising = False)
    monkeypatch.setattr(mb, "_chip_name", lambda: "Apple M1 (Virtual)")
    assert _load(backend, base_repo = base_repo)["phase"] == "ready"
    assert runtime.builds[-1]["model_config"] == config
    assert runtime.builds[-1]["precision"] == precision
    assert backend.status()["mlx"]["precision"] == precision


_GIB = 1024**3


@pytest.mark.parametrize(
    "side, free_gib, tiled",
    [
        # 16 GB Mac (10.67 GiB working set) holding 8.65 GiB of weights: 2 GiB left.
        (1024, 2.0, True),
        (512, 2.0, False),
        # 64 GB Mac: the untiled 1024 decode fits, so it stays untiled.
        (1024, 38.0, False),
        (2048, 38.0, False),
        (2048, 20.0, True),
    ],
)
def test_vae_tiling_engages_only_when_the_untiled_decode_does_not_fit(
    monkeypatch, side, free_gib, tiled
):
    monkeypatch.delenv(mb.VAE_TILING_ENV, raising = False)
    assert mb.vae_tiling_needed(side, side, int(free_gib * _GIB)) is tiled


def test_vae_tiling_env_and_unknown_budget(monkeypatch):
    monkeypatch.delenv(mb.VAE_TILING_ENV, raising = False)
    assert mb.vae_tiling_needed(4096, 4096, None) is False
    monkeypatch.setenv(mb.VAE_TILING_ENV, "1")
    assert mb.vae_tiling_needed(256, 256, 64 * _GIB) is True
    monkeypatch.setenv(mb.VAE_TILING_ENV, "0")
    assert mb.vae_tiling_needed(4096, 4096, 0) is False


def test_untiled_decode_estimate_matches_the_metal_measurements():
    # mflux Z-Image VAE, bf16, Metal: GiB above the weights.
    assert abs(mb.untiled_decode_bytes(512, 512) / _GIB - 1.99) < 0.05
    assert abs(mb.untiled_decode_bytes(1024, 1024) / _GIB - 6.64) < 0.05


@pytest.mark.parametrize(
    "free_gib, implicit, expected", [(2.0, True, True), (40.0, True, False), (2.0, False, False)]
)
def test_the_runtime_sets_mfluxs_tiling_config_per_generation(
    monkeypatch, free_gib, implicit, expected
):
    pytest.importorskip("mlx.core")
    tiling = pytest.importorskip("mflux.models.common.vae.tiling_config")
    pytest.importorskip("mflux.utils.exceptions")
    monkeypatch.delenv(mb.VAE_TILING_ENV, raising = False)

    seen = {}

    class _Registry:
        def __init__(self):
            self.in_loop = []

        def register(self, callback):
            self.in_loop.append(callback)

    class _Vae:
        supports_implicit_tiling = implicit

    class _Model:
        callbacks = _Registry()
        vae = _Vae()
        tiling_config = None

        def generate_image(self, **kwargs):
            seen["tiling_config"] = self.tiling_config
            return type("R", (), {"image": "png"})()

    runtime = mb.MfluxRuntime()
    monkeypatch.setattr(runtime, "free_working_set_bytes", lambda: int(free_gib * _GIB))
    model = _Model()
    image = runtime.generate(
        model,
        prompt = "p",
        negative_prompt = None,
        seed = 1,
        steps = 1,
        width = 1024,
        height = 1024,
        guidance = None,
        on_step = lambda done: None,
    )
    assert image == "png"
    assert isinstance(seen["tiling_config"], tiling.TilingConfig) is expected
    assert runtime.vae_tiled() is expected


def test_a_new_load_does_not_report_the_previous_models_tiled_decode(env):
    backend, runtime, _calls = env
    assert _load(backend)["phase"] == "ready"
    runtime.last_vae_tiled = True
    assert backend.status()["vae_tiling"] is True
    backend.unload()
    assert _load(backend)["phase"] == "ready"
    assert backend.status()["vae_tiling"] is False


def test_importing_the_engine_does_not_import_mlx():
    import subprocess
    import sys

    code = (
        "import sys; import core.inference.mlx_diffusion_backend as m; "
        "print(any(k == 'mlx' or k.startswith(('mlx.', 'mflux')) for k in sys.modules))"
    )
    backend_root = Path(__file__).resolve().parent.parent
    out = subprocess.run(
        [sys.executable, "-c", code], cwd = backend_root, capture_output = True, text = True, timeout = 300
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == "False"


def test_a_replacing_load_frees_the_old_model_first(env):
    backend, runtime, _calls = env
    _load(backend)
    freed_before = runtime.freed
    seen = []
    real_build = runtime.build

    def _build(*a, **k):
        seen.append(backend.status()["loaded"])
        return real_build(*a, **k)

    runtime.build = _build
    _load(backend)
    assert seen == [False]
    assert runtime.freed == freed_before + 1
    assert backend.status()["loaded"] is True


def test_a_cancelled_run_releases_its_frames():
    # Clearing the frames a cancel unwinds through is what lets unload() free the model.
    import gc
    import weakref

    class Model:
        pass

    def _inner(model):
        raise mb.MlxCancelled("stop")

    model = Model()
    ref = weakref.ref(model)
    try:
        _inner(model)
    except mb.MlxCancelled as exc:
        kept = exc
        mb.drop_exception_frames(exc)
    del model
    gc.collect()
    assert ref() is None
    assert kept.__traceback__ is None


def test_a_cached_exception_below_the_load_does_not_pin_the_model(env, monkeypatch):
    # Hub helpers memoize import failures, whose traceback keeps the load worker's frames and locals alive.
    import gc
    import weakref

    backend, runtime, _calls = env
    cache = {}
    real_fetch = mb.fetch_gguf

    def _fetch(*a, **k):
        try:
            raise ModuleNotFoundError("No module named 'unsloth_zoo'")
        except ModuleNotFoundError as exc:
            cache["error"] = exc  # what hf_xet_fallback._load_shared does
        return real_fetch(*a, **k)

    class Model(dict):
        pass

    monkeypatch.setattr(mb, "fetch_gguf", _fetch)
    real_build = runtime.build
    runtime.build = lambda *a, **k: Model(real_build(*a, **k))
    _load(backend)
    ref = weakref.ref(backend._state.model)
    backend.unload()
    gc.collect()
    assert "error" in cache
    assert ref() is None


def test_generate_rejects_sizes_beyond_the_family_limits(env):
    backend, runtime, _calls = env
    _load(backend)
    with pytest.raises(ValueError):
        backend.generate(prompt = "x", steps = 1, width = 4096, height = 4096)
    assert runtime.generates == []


def test_a_failed_generation_does_not_pin_the_model(env):
    import gc
    import weakref

    backend, runtime, _calls = env

    class Model(dict):
        pass

    real_build = runtime.build
    runtime.build = lambda *a, **k: Model(real_build(*a, **k))

    def _boom(model, **_k):
        raise RuntimeError("metal failure")

    runtime.generate = _boom
    _load(backend)
    ref = weakref.ref(backend._state.model)
    with pytest.raises(RuntimeError, match = "metal failure") as info:
        backend.generate(prompt = "x", steps = 1, width = 256, height = 256)
    kept = info.value  # what an error handler or log record would hold
    backend.unload()
    gc.collect()
    assert ref() is None
    assert kept.__traceback__ is not None


def test_generated_images_record_the_mlx_build(env):
    backend, _rt, _calls = env
    _load(backend)
    result = backend.generate(prompt = "x", steps = 1, width = 256, height = 256, seed = 1)
    assert result["text_encoder_quant"] == "mlx_int4"
    assert result["transformer_quant"] == "mlx_int4_dense"


def test_an_undistilled_base_tag_selects_the_base_config_and_companions(env, monkeypatch):
    # No explicit base_repo, as for a normal Hub pick: the repo's base_model card tag decides.
    monkeypatch.setattr("core.inference.hub_reachability.offline_mode", lambda: False)
    import core.inference.diffusion as diffusion

    backend, runtime, calls = env
    monkeypatch.setattr(mb, "resolve_variant_base", _REAL_RESOLVE_VARIANT_BASE, raising = False)
    monkeypatch.setattr(diffusion, "_hf_base_model", lambda repo_id, token: "Tongyi-MAI/Z-Image")
    _load(backend)
    assert calls["fetch_base"][-1][0] == "Tongyi-MAI/Z-Image"
    assert runtime.builds[-1]["model_config"] == "z-image"
    assert backend.status()["base_repo"] == "Tongyi-MAI/Z-Image"


@pytest.mark.parametrize(
    "card_tag, expected_base, expected_config",
    [
        (None, "Tongyi-MAI/Z-Image", "z-image"),
        ("Tongyi-MAI/Z-Image-Turbo", BASE, "z-image-turbo"),
    ],
)
def test_an_online_undistilled_pick_without_a_card_tag_keeps_the_named_variant(
    env, monkeypatch, card_tag, expected_base, expected_config
):
    # A failed card read returns no tag: the name still decides, a real tag still wins.
    monkeypatch.setattr("core.inference.hub_reachability.offline_mode", lambda: False)
    import core.inference.diffusion as diffusion

    backend, runtime, calls = env
    monkeypatch.setattr(mb, "resolve_variant_base", _REAL_RESOLVE_VARIANT_BASE, raising = False)
    monkeypatch.setattr(diffusion, "_hf_base_model", lambda repo_id, token: card_tag)
    monkeypatch.setattr(diffusion, "_remember_companion_base", lambda *a: None)
    backend.begin_load("unsloth/Z-Image-GGUF", gguf_filename = "z-image-Q4_0.gguf", model_kind = "gguf")
    assert _wait_loaded(backend)["phase"] == "ready"
    assert calls["fetch_base"][-1] == (expected_base, False)
    assert runtime.builds[-1]["model_config"] == expected_config


def test_a_resolver_error_keeps_the_named_variant(monkeypatch):
    monkeypatch.setattr("core.inference.hub_reachability.offline_mode", lambda: False)
    import core.inference.diffusion as diffusion

    def _boom(*_a, **_k):
        raise RuntimeError("hub down")

    monkeypatch.setattr(diffusion, "_hf_base_model", _boom)
    out = mb.resolve_variant_base(
        "unsloth/Z-Image-GGUF", ZIMAGE, None, "z-image-Q4_0.gguf", fallback = BASE
    )
    assert out == "Tongyi-MAI/Z-Image"


@pytest.mark.parametrize(
    "folder, expected", [("Z-Image", "z-image"), ("Z-Image-Turbo", "z-image-turbo")]
)
def test_an_explicit_local_base_selects_the_config_its_name_spells(env, tmp_path, folder, expected):
    backend, runtime, calls = env
    local_base = tmp_path / "models" / folder
    local_base.mkdir(parents = True)
    _load(backend, base_repo = str(local_base))
    assert calls["fetch_base"][-1][0] == str(local_base)
    assert runtime.builds[-1]["model_config"] == expected
    assert backend.status()["base_repo"] == str(local_base)


def test_base_fetch_is_cancellable_between_files(monkeypatch):
    import huggingface_hub
    import utils.hf_xet_fallback as xet

    files = [
        "text_encoder/a.safetensors",
        "text_encoder/b.safetensors",
        "vae/c.safetensors",
        "README.md",
    ]
    info = type(
        "Info", (), {"sha": "abc", "siblings": [type("S", (), {"rfilename": f}) for f in files]}
    )
    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", lambda self, *a, **k: info)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_DOWNLOAD_WORKERS", "1")
    cancel = threading.Event()
    fetched = []

    def _download(
        repo,
        filename,
        token,
        *,
        cancel_event = None,
        **_k,
    ):
        assert cancel_event is cancel
        fetched.append(filename)
        cancel.set()  # an unload lands during the first file
        return f"/hub/models--x/snapshots/abc/{filename}"

    monkeypatch.setattr(xet, "hf_hub_download_with_xet_fallback", _download)
    with pytest.raises(mb.MlxCancelled):
        mb.fetch_base_snapshot(
            "Tongyi-MAI/Z-Image-Turbo", None, local_files_only = False, cancel_event = cancel
        )
    assert fetched == ["text_encoder/a.safetensors"]
    cancel.clear()
    fetched.clear()
    monkeypatch.setattr(
        xet,
        "hf_hub_download_with_xet_fallback",
        lambda repo, fn, tok, **k: fetched.append(fn) or f"/hub/snapshots/abc/{fn}",
    )
    out = mb.fetch_base_snapshot(
        "Tongyi-MAI/Z-Image-Turbo", None, local_files_only = False, cancel_event = cancel
    )
    assert Path(out) == Path("/hub/snapshots/abc")  # native separators on Windows
    assert fetched == files[:3]  # README is outside the allow patterns


@pytest.mark.parametrize("predicted", ["mlx", None])
def test_the_load_route_takes_the_gpu_arbiter_for_mlx_on_a_cpu_torch_host(monkeypatch, predicted):
    # torch may resolve cpu on Apple Silicon, but MLX drives the GPU, so take the arbiter.
    import asyncio
    import types
    from unittest.mock import create_autospec

    import core.inference.diffusion_device as device_module
    import core.inference.diffusion_engine_router as router_module
    import core.inference.gpu_arbiter as arbiter
    from models.inference import DiffusionLoadRequest
    from routes.inference import load_diffusion_model_gated

    engine = create_autospec(mb.MlxDiffusionBackend, instance = True)
    engine.begin_load.return_value = {"loaded": False, "repo_id": None}
    engine.preflight_base_access.return_value = None

    def _predict(*a, **k):
        if predicted is None:
            raise RuntimeError("probe failed")
        return predicted

    monkeypatch.setattr(router_module, "predict_engine", _predict)
    monkeypatch.setattr(router_module, "active_engine_name", lambda: "mlx")
    monkeypatch.setattr(router_module, "engine_for", lambda name: engine)
    monkeypatch.setattr(router_module, "select_and_activate_engine", lambda *a, **k: engine)
    monkeypatch.setattr(router_module, "begin_load_on", lambda _engine, start: start())
    monkeypatch.setattr(router_module, "annotate_status", lambda status: status)
    monkeypatch.setattr(
        device_module,
        "resolve_diffusion_device_target",
        lambda: types.SimpleNamespace(device = "cpu"),
    )
    monkeypatch.setattr("routes.inference._guard_diffusion_load_against_training", lambda: None)

    async def _no_ordinal(*_a, **_k):
        return None

    monkeypatch.setattr("routes.inference._selected_gpu_ordinal", _no_ordinal)
    calls = []
    monkeypatch.setattr(
        arbiter, "acquire_for_request", lambda owner, fn, **_: calls.append("acquire") or fn()
    )
    monkeypatch.setattr(arbiter, "release", lambda owner: calls.append("release"))
    asyncio.run(
        load_diffusion_model_gated(
            DiffusionLoadRequest(model_path = REPO, gguf_filename = GGUF),
            "test-user",
            user_initiated = False,
        )
    )
    engine.begin_load.assert_called_once()
    assert calls == ["acquire"]


def test_the_anonymous_token_sentinel_reaches_every_fetch(env, monkeypatch):
    backend, _rt, _calls = env
    seen = []
    real_fetch_gguf, real_fetch_base = mb.fetch_gguf, mb.fetch_base_snapshot
    monkeypatch.setattr(
        mb,
        "fetch_gguf",
        lambda r, f, tok, **k: (seen.append(tok), real_fetch_gguf(r, f, tok, **k))[1],
    )
    monkeypatch.setattr(
        mb,
        "fetch_base_snapshot",
        lambda b, tok, **k: (seen.append(tok), real_fetch_base(b, tok, **k))[1],
    )
    monkeypatch.setattr(
        mb,
        "resolve_variant_base",
        lambda r, f, tok, *a, fallback, **k: (seen.append(tok), fallback)[1],
    )
    assert _load(backend, hf_token = False)["phase"] == "ready"
    assert seen == [False, False, False]
    seen.clear()
    backend.unload()
    assert _load(backend, hf_token = "  hf_x  ")["phase"] == "ready"
    assert seen == ["hf_x", "hf_x", "hf_x"]
    seen.clear()
    backend.unload()
    assert _load(backend, hf_token = "  ")["phase"] == "ready"
    assert seen == [None, None, None]


def test_unload_racing_begin_load_never_joins_an_unstarted_worker(env, monkeypatch):
    backend, _rt, _calls = env
    started = []
    real_thread = mb.account_thread

    def _thread(**kw):
        worker = real_thread(**kw)
        real_start = worker.start

        def _start():
            # Publication and start share one critical section, so unload() never sees an unstarted worker.
            held = not backend._lock.acquire(blocking = False)
            if not held:
                backend._lock.release()
            assert held
            started.append(worker)
            real_start()

        worker.start = _start
        return worker

    monkeypatch.setattr(mb, "account_thread", _thread)
    _load(backend)
    assert len(started) == 1


def test_a_load_cancelled_while_waiting_on_generation_skips_the_build(env):
    backend, runtime, _calls = env
    _load(backend)
    runtime.step_gate = threading.Event()
    errors = []
    gen = threading.Thread(
        target = lambda: _swallow(errors, lambda: backend.generate(prompt = "x", steps = 1))
    )
    gen.start()
    assert runtime.in_step.wait(5)
    builds_before = len(runtime.builds)
    backend.begin_load(REPO, gguf_filename = GGUF, model_kind = "gguf")
    deadline = time.time() + 5
    while backend._state is not None and time.time() < deadline:
        time.sleep(0.01)
    backend._cancel_event.set()
    runtime.step_gate.set()
    gen.join(5)
    backend._load_thread.join(5)
    assert len(runtime.builds) == builds_before
    assert backend.status()["loaded"] is False


def _swallow(errors, fn):
    try:
        fn()
    except Exception as exc:  # noqa: BLE001
        errors.append(exc)


@pytest.mark.parametrize("stage", ["build", "cache_text_encodings"])
def test_a_failed_build_frees_the_runtime(env, stage):
    backend, runtime, _calls = env

    def _boom(*_a, **_k):
        raise MemoryError("[metal::malloc] out of memory")

    setattr(runtime, stage, _boom)
    progress = _load(backend)
    assert progress["phase"] == "error" and "out of memory" in progress["error"]
    assert runtime.freed == 1
    assert backend.status()["loaded"] is False


def test_status_reports_the_engaged_mlx_quantization(env):
    backend, _rt, _calls = env
    _load(backend)
    status = backend.status()
    assert status["text_encoder_quant"] == "mlx_int4"
    assert status["transformer_quant"] == "mlx_int4_dense"


def test_derived_batch_seeds_stay_json_safe(env):
    backend, runtime, _calls = env
    _load(backend)
    result = backend.generate(
        prompt = "x", steps = 1, width = 256, height = 256, seed = 2**53 - 1, batch_size = 2
    )
    assert result["seeds"] == [2**53 - 1, 0]
    assert [g["seed"] for g in runtime.generates] == [2**53 - 1, 0]


def test_a_failed_replacement_hands_the_resident_model_back_to_its_owner(env, monkeypatch):
    import core.inference.gpu_arbiter as arbiter
    import hub.services.models.account_access as account_access

    backend, _rt, _calls = env
    restored = []
    monkeypatch.setattr(
        arbiter, "restore_owner_account", lambda owner, *a, **k: restored.append(owner)
    )
    monkeypatch.setattr(
        account_access, "restore_resident_metadata", lambda kind: restored.append(kind)
    )
    real_fetch_gguf = mb.fetch_gguf
    failing = [True]

    def _fetch(*a, **k):
        if failing[0]:
            raise OSError("fetch failed")
        return real_fetch_gguf(*a, **k)

    monkeypatch.setattr(mb, "fetch_gguf", _fetch)
    assert _load(backend)["phase"] == "error"
    assert restored == []
    failing[0] = False
    assert _load(backend)["phase"] == "ready"
    failing[0] = True
    assert _load(backend)["phase"] == "error"
    assert backend.is_loaded
    assert restored == [arbiter.DIFFUSION, "diffusion"]


def _hub_listing(monkeypatch, files):
    import huggingface_hub

    listed = []
    info = type(
        "Info", (), {"sha": "abc", "siblings": [type("S", (), {"rfilename": f}) for f in files]}
    )
    monkeypatch.setattr(
        huggingface_hub.HfApi,
        "model_info",
        lambda self, repo, *a, **k: listed.append(repo) or info,
    )
    return listed


@pytest.mark.parametrize("outcome", ["complete", "error", "unload"])
def test_mlx_cold_companions_overlap_and_drain(monkeypatch, tmp_path, outcome):
    import huggingface_hub
    import utils.hf_xet_fallback as xet

    files = ["text_encoder/a.safetensors", "text_encoder/b.safetensors", "model_index.json"]
    _hub_listing(monkeypatch, files)
    monkeypatch.setattr(mb, "prefer_ungated_mirror", lambda base, *a, **k: base)
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda *a, **k: None)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_DOWNLOAD_WORKERS", "2")
    cancel = threading.Event()
    both = threading.Barrier(2, timeout = 5)
    finished = threading.Event()
    seen = []

    def _download(repo, name, token, *, cancel_event, revision, cache_dir):
        assert (repo, revision) == (BASE, "abc")
        seen.append((name, cache_dir))
        if name in files[:2]:
            both.wait()
            if outcome == "unload":
                if name == files[1]:
                    cancel.set()
                assert cancel_event.wait(5)
                finished.set()
                raise RuntimeError("Cancelled")
            if name == files[1]:
                if outcome == "error":
                    raise OSError("shard unavailable")
                finished.set()
            elif outcome == "error":
                assert cancel_event.wait(5)
                finished.set()
                raise RuntimeError("Cancelled")
            else:
                assert finished.wait(5)
        return str(tmp_path / "snapshots" / revision / name)

    monkeypatch.setattr(xet, "hf_hub_download_with_xet_fallback", _download)
    if outcome == "unload":
        with pytest.raises(mb.MlxCancelled):
            mb.fetch_base_snapshot(BASE, None, local_files_only = False, cancel_event = cancel)
    elif outcome == "error":
        with pytest.raises(OSError, match = "shard unavailable"):
            mb.fetch_base_snapshot(BASE, None, local_files_only = False, cancel_event = cancel)
        assert not cancel.is_set()
    else:
        path = mb.fetch_base_snapshot(BASE, None, local_files_only = False, cancel_event = cancel)
        assert Path(path) == tmp_path / "snapshots" / "abc"
    assert finished.is_set()
    assert sorted(name for name, _ in seen) == sorted(files if outcome == "complete" else files[:2])
    assert len({root for _, root in seen}) == 1


def test_base_companions_come_from_the_repo_the_plan_staged(monkeypatch):
    import utils.hf_xet_fallback as xet

    files = ["text_encoder/a.safetensors", "vae/c.safetensors"]
    listed = _hub_listing(monkeypatch, files)
    judged = []
    monkeypatch.setattr(
        mb,
        "prefer_ungated_mirror",
        lambda base, tok = None, *, files = None: judged.append(files) or "unsloth/Z-Image-Turbo",
        raising = False,
    )
    fetched = []
    monkeypatch.setattr(
        xet,
        "hf_hub_download_with_xet_fallback",
        lambda repo, fn, tok, **k: fetched.append((repo, fn, k.get("revision")))
        or f"/hub/snapshots/abc/{fn}",
    )
    mb.fetch_base_snapshot(BASE, None, local_files_only = False)
    assert judged == [files]
    assert listed == [BASE, "unsloth/Z-Image-Turbo"]
    assert sorted(fetched) == [("unsloth/Z-Image-Turbo", f, "abc") for f in files]


def _companion_snapshot(
    root,
    complete = True,
    tokenizer_config = True,
):
    root.mkdir(parents = True, exist_ok = True)
    for sub in ("text_encoder", "tokenizer", "vae"):
        (root / sub).mkdir(exist_ok = True)
    (root / "tokenizer" / "tokenizer.json").write_text("{}")
    if tokenizer_config:
        (root / "tokenizer" / "tokenizer_config.json").write_text("{}")
    (root / "vae" / "diffusion_pytorch_model.safetensors").write_bytes(b"x")
    shards = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    (root / "text_encoder" / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": shards[0], "b": shards[1]}})
    )
    for shard in shards if complete else shards[:1]:
        (root / "text_encoder" / shard).write_bytes(b"x")
    return str(root)


def test_mlx_user_offline_load_uses_cache_for_both_fetches(env, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.delenv("UNSLOTH_DIFFUSION_MLX_OFFLINE_CACHE", raising = False)
    backend, runtime, calls = env
    assert _load(backend)["phase"] == "ready"
    assert calls["fetch_gguf"] == [(REPO, GGUF, True)]
    assert calls["fetch_base"] == [(BASE, True)]
    assert len(runtime.builds) == 1


def test_mlx_cache_only_pinned_companions(monkeypatch, tmp_path):
    from huggingface_hub import constants
    from huggingface_hub.errors import LocalEntryNotFoundError
    from utils import hf_cache_settings

    monkeypatch.delenv("UNSLOTH_DIFFUSION_NO_MIRROR", raising = False)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_MLX_OFFLINE_CACHE", raising = False)
    live, old = tmp_path / "live", tmp_path / "old"
    monkeypatch.setattr(hf_cache_settings, "active_hf_hub_cache", lambda: str(live))
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(old))
    folder = old / "models--unsloth--Z-Image-Turbo"
    first = folder / "snapshots" / ("a" * 40)
    _companion_snapshot(first, complete = False)

    def cached():
        return mb.fetch_base_snapshot(BASE, None, local_files_only = True)

    with pytest.raises(LocalEntryNotFoundError):
        cached()
    _companion_snapshot(first)
    assert Path(cached()) == first
    with monkeypatch.context() as upstream_only:
        upstream_only.setenv("UNSLOTH_DIFFUSION_NO_MIRROR", "1")
        with pytest.raises(LocalEntryNotFoundError):
            cached()
    with monkeypatch.context() as disabled:
        disabled.setenv("UNSLOTH_DIFFUSION_MLX_OFFLINE_CACHE", "0")
        with pytest.raises(LocalEntryNotFoundError):
            cached()
    second = folder / "snapshots" / ("b" * 40)
    _companion_snapshot(second)
    with pytest.raises(LocalEntryNotFoundError):
        cached()
    (folder / "refs").mkdir()
    (folder / "refs" / "main").write_text(second.name)
    assert Path(cached()) == second
    # Even when only one complete commit remains, an explicit ref is authoritative.
    (first / "tokenizer" / "tokenizer.json").unlink()
    (folder / "refs" / "main").write_text(first.name)
    with pytest.raises(LocalEntryNotFoundError):
        cached()
    (folder / "refs" / "main").write_text("c" * 40)
    with pytest.raises(LocalEntryNotFoundError):
        cached()


def test_cache_only_companions_read_the_mirror_and_the_live_cache_root(monkeypatch, tmp_path):
    import huggingface_hub
    from huggingface_hub.errors import LocalEntryNotFoundError

    import utils.hf_cache_settings as cache_settings

    live = str(tmp_path / "live")
    monkeypatch.setattr(cache_settings, "active_hf_hub_cache", lambda: live)
    monkeypatch.setattr(
        mb,
        "prefer_ungated_mirror",
        lambda base, tok = None, **k: "unsloth/Z-Image-Turbo",
        raising = False,
    )
    mirror_snapshot = _companion_snapshot(tmp_path / "live" / "mirror-snap")
    asked = []

    def _snapshot(
        repo,
        *,
        cache_dir = None,
        local_files_only = False,
        **_k,
    ):
        assert local_files_only
        asked.append((repo, cache_dir))
        if (repo, cache_dir) == ("unsloth/Z-Image-Turbo", live):
            return mirror_snapshot
        raise LocalEntryNotFoundError("not cached")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _snapshot)
    out = mb.fetch_base_snapshot(BASE, None, local_files_only = True)
    assert out == mirror_snapshot
    assert asked == [("unsloth/Z-Image-Turbo", live)]
    asked.clear()
    monkeypatch.setattr(mb, "prefer_ungated_mirror", lambda base, tok = None, **k: base)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_NO_MIRROR", "1")
    with pytest.raises(LocalEntryNotFoundError):
        mb.fetch_base_snapshot(BASE, None, local_files_only = True)
    assert asked and all(repo == BASE for repo, _ in asked)
    assert asked[0] == (BASE, live)


def test_cache_only_companions_skip_an_incomplete_upstream_for_the_staged_mirror(
    monkeypatch, tmp_path
):
    # The upstream holds some weights, so it stays the fetch repo, but the plan staged the mirror.
    import huggingface_hub
    from huggingface_hub.errors import LocalEntryNotFoundError

    import utils.hf_cache_settings as cache_settings

    live = str(tmp_path / "live")
    monkeypatch.setattr(cache_settings, "active_hf_hub_cache", lambda: live)
    monkeypatch.setattr(mb, "prefer_ungated_mirror", lambda base, tok = None, **k: base)
    snapshots = {
        BASE: _companion_snapshot(tmp_path / "upstream", complete = False),
        "unsloth/Z-Image-Turbo": _companion_snapshot(tmp_path / "mirror"),
    }

    def _snapshot(
        repo,
        *,
        cache_dir = None,
        local_files_only = False,
        **_k,
    ):
        assert local_files_only
        if cache_dir != live or repo not in snapshots:
            raise LocalEntryNotFoundError("not cached")
        return snapshots[repo]

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _snapshot)
    assert (
        mb.fetch_base_snapshot(BASE, None, local_files_only = True)
        == snapshots["unsloth/Z-Image-Turbo"]
    )
    del snapshots["unsloth/Z-Image-Turbo"]
    with pytest.raises(LocalEntryNotFoundError, match = "complete"):
        mb.fetch_base_snapshot(BASE, None, local_files_only = True)


def _resolved_loras(monkeypatch, fmt = "safetensors"):
    from core.inference import diffusion_lora

    seen = []

    def _resolve(
        specs,
        *,
        family,
        hf_token,
        cancel_event = None,
    ):
        seen.append((list(specs), family))
        return [
            diffusion_lora.ResolvedLora(
                i, diffusion_lora.sanitize_alias(i), f"/loras/{i}.{fmt}", fmt, w
            )
            for i, w in specs
        ]

    monkeypatch.setattr(diffusion_lora, "resolve_specs", _resolve)
    return seen


def test_generate_attaches_resolved_loras_and_reattaches_only_on_change(env, monkeypatch):
    backend, runtime, _calls = env
    seen = _resolved_loras(monkeypatch)
    _load(backend, loras = [("style", 1.0)])
    backend.generate(prompt = "x", steps = 1, loras = [("style", 0.8), ("off", 0.0)])
    assert seen[-1] == ([("style", 0.8)], "z-image")
    assert runtime.lora_calls == [[("/loras/style.safetensors", 0.8)]]
    backend.generate(prompt = "x", steps = 1, loras = [("style", 0.8)])
    assert len(runtime.lora_calls) == 1
    backend.generate(prompt = "x", steps = 1, loras = [("style", 0.5)])
    assert runtime.lora_calls[-1] == [("/loras/style.safetensors", 0.5)]
    backend.generate(prompt = "x", steps = 1)
    assert runtime.lora_calls[-1] == []
    assert len(runtime.generates) == 4
    backend.generate(prompt = "x", steps = 1)
    assert len(runtime.lora_calls) == 3


def _write_adapter(path, value, seconds):
    import struct

    head = json.dumps({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    path.write_bytes(struct.pack("<Q", len(head)) + head + struct.pack("<f", value))
    os.utime(path, (seconds, seconds))


def test_generate_reads_a_replaced_lora_file_again(env, monkeypatch, tmp_path):
    from core.inference import diffusion_lora

    backend, runtime, _calls = env
    monkeypatch.setattr(diffusion_lora, "loras_dir", lambda: tmp_path)
    path = tmp_path / "poster.safetensors"
    _write_adapter(path, 1.0, 1000)
    _load(backend)

    def generate():
        backend.generate(prompt = "x", steps = 1, loras = [("poster", 1.0)])

    generate()
    generate()
    assert len(runtime.lora_calls) == 1
    _write_adapter(path, 2.0, 1001)
    whole = path.read_bytes()
    path.write_bytes(whole[:-1])
    with pytest.raises(ValueError, match = "poster changed and is incomplete"):
        generate()
    assert len(runtime.lora_calls) == 1
    path.write_bytes(whole)
    generate()
    generate()
    assert runtime.lora_calls == [[(str(path), 1.0)]] * 2

    _write_adapter(path, 3.0, 1002)
    attach = runtime.apply_loras

    def written_meanwhile(model, loras):
        attach(model, loras)
        if loras:
            _write_adapter(path, 4.0, 1003)

    monkeypatch.setattr(runtime, "apply_loras", written_meanwhile)
    with pytest.raises(ValueError, match = "Generate again"):
        generate()
    assert runtime.lora_calls[-1] == []
    monkeypatch.setattr(runtime, "apply_loras", attach)
    generate()
    assert runtime.lora_calls[-1] == [(str(path), 1.0)]


def test_generate_refuses_a_gguf_adapter_and_reports_a_failed_attach(env, monkeypatch):
    backend, runtime, _calls = env
    _load(backend)
    _resolved_loras(monkeypatch, fmt = "gguf")
    with pytest.raises(ValueError, match = "GGUF LoRA adapters are not supported on the MLX engine"):
        backend.generate(prompt = "x", steps = 1, loras = [("style", 1.0)])
    assert runtime.lora_calls == [] and runtime.generates == []
    _resolved_loras(monkeypatch)
    runtime.lora_error = RuntimeError("no layer matched")
    with pytest.raises(ValueError, match = "Failed to apply LoRA: no layer matched"):
        backend.generate(prompt = "x", steps = 1, loras = [("style", 1.0)])
    assert backend._state.loras == () and runtime.generates == []
    runtime.lora_error = None
    backend.generate(prompt = "x", steps = 1, loras = [("style", 1.0)])
    assert backend._state.loras == (("/loras/style.safetensors", 1.0),)


def test_a_family_without_mlx_loras_is_still_refused(env, monkeypatch):
    from core.inference import mlx_diffusion_routing as routing

    backend, _runtime, _calls = env
    monkeypatch.setitem(routing.MLX_CAPABILITIES, "z-image", routing.MlxCapabilities(loras = False))
    with pytest.raises(ValueError, match = "LoRA"):
        backend.begin_load(REPO, gguf_filename = GGUF, loras = [("a/b", 1.0)])
    _load(backend)
    with pytest.raises(ValueError, match = "LoRA"):
        backend.generate(prompt = "x", steps = 1, loras = [("a/b", 1.0)])
    assert backend.status()["supports_lora"] is False


def _mlx_route_stubs(monkeypatch, *, predicted = "mlx"):
    import core.inference.diffusion_engine_router as router_module
    import core.inference.gpu_arbiter as arbiter

    touched = []
    monkeypatch.setattr(router_module, "predict_engine", lambda *a, **k: predicted)
    monkeypatch.setattr(router_module, "active_engine_name", lambda: "diffusers")
    monkeypatch.setattr(
        router_module, "engine_for", lambda name: touched.append(("engine_for", name))
    )
    monkeypatch.setattr(
        router_module,
        "select_and_activate_engine",
        lambda *a, **k: touched.append("select"),
    )
    monkeypatch.setattr(arbiter, "acquire_for_request", lambda *a, **k: touched.append("acquire"))
    monkeypatch.setattr("routes.inference._guard_diffusion_load_against_training", lambda: None)
    monkeypatch.setattr("routes.inference._training_is_active", lambda: False)

    async def _no_ordinal(_gpu_ids, **_k):
        return None

    monkeypatch.setattr("routes.inference._selected_gpu_ordinal", _no_ordinal)
    return touched


def _mlx_without_lora(monkeypatch):
    from core.inference import mlx_diffusion_routing as routing
    monkeypatch.setitem(routing.MLX_CAPABILITIES, "z-image", routing.MlxCapabilities(loras = False))


def test_the_load_route_checks_z_image_loras_for_mlx(monkeypatch):
    from fastapi import HTTPException

    from core.inference import diffusion_lora as dl
    from core.inference.diffusion_families import detect_family
    from models.inference import DiffusionLoadRequest
    from routes.inference import _refuse_mlx_loras

    request = DiffusionLoadRequest(
        model_path = REPO, gguf_filename = GGUF, loras = [{"id": "a/b", "weight": 1.0}]
    )
    shapes = {"diffusion_model.layers.0.attention.qkv.lora_A.weight": [4, 3840]}
    monkeypatch.setattr(dl, "lora_sources", lambda *_a, **_k: [("a/b", "x.safetensors")])
    monkeypatch.setattr(dl, "lora_file_shapes", lambda *_a: shapes)
    _refuse_mlx_loras(request, detect_family("z-image"))
    shapes["diffusion_model.layers.0.attention.qkv.dora_scale"] = [1, 3840]
    with pytest.raises(HTTPException, match = "a/b is a DoRA adapter, which the MLX engine cannot"):
        _refuse_mlx_loras(request, detect_family("z-image"))


def test_the_load_route_refuses_mlx_loras_before_activation_or_eviction(monkeypatch):
    import asyncio

    _mlx_without_lora(monkeypatch)

    from fastapi import HTTPException

    from models.inference import DiffusionLoadRequest
    from routes.inference import load_diffusion_model_gated

    touched = _mlx_route_stubs(monkeypatch)
    request = DiffusionLoadRequest(
        model_path = REPO, gguf_filename = GGUF, loras = [{"id": "a/b", "weight": 1.0}]
    )
    with pytest.raises(HTTPException) as err:
        asyncio.run(load_diffusion_model_gated(request, "test-user", user_initiated = False))
    assert err.value.status_code == 400
    assert "LoRA" in err.value.detail
    assert touched == []


def test_the_download_plan_refuses_mlx_loras_before_planning(monkeypatch):
    import asyncio

    _mlx_without_lora(monkeypatch)

    from fastapi import HTTPException

    from models.inference import DiffusionLoadRequest
    from routes import inference as routes

    touched = _mlx_route_stubs(monkeypatch)
    monkeypatch.setattr(
        mb.MlxDiffusionBackend,
        "download_plan",
        lambda self, *a, **k: touched.append("plan") or {},
    )
    request = DiffusionLoadRequest(
        model_path = REPO, gguf_filename = GGUF, loras = [{"id": "a/b", "weight": 1.0}]
    )
    with pytest.raises(HTTPException) as err:
        asyncio.run(routes.diffusion_download_plan(request, current_subject = "u"))
    assert err.value.status_code == 400
    assert "LoRA" in err.value.detail
    assert "plan" not in touched


def test_a_concurrent_unload_waits_for_the_active_teardown(env):
    backend, runtime, _calls = env
    gate = threading.Event()
    started = threading.Event()
    real_build = runtime.build

    def _slow_build(*a, **k):
        started.set()
        gate.wait(10)
        return real_build(*a, **k)

    runtime.build = _slow_build
    backend.begin_load(REPO, gguf_filename = GGUF, model_kind = "gguf")
    assert started.wait(5)
    first = threading.Thread(target = backend.unload)
    first.start()
    deadline = time.time() + 5
    while not backend._unloading and time.time() < deadline:
        time.sleep(0.01)
    done = threading.Event()
    second = threading.Thread(target = lambda: (backend.unload(), done.set()))
    second.start()
    try:
        assert not done.wait(
            0.5
        ), "a second unload returned while the first was still joining the build"
    finally:
        gate.set()
        first.join(5)
        second.join(5)
    assert done.is_set()
    assert runtime.freed == 1


def test_a_cancelled_load_keeps_its_repos_draining_until_the_worker_is_joined(env, monkeypatch):
    import core.inference.diffusion_engine_router as router
    from hub.services.models import deletion

    backend, runtime, _calls = env
    monkeypatch.setattr(router, "get_active_diffusion_engine", lambda: backend)
    gate = threading.Event()
    started = threading.Event()
    real_build = runtime.build

    def _slow_build(*a, **k):
        started.set()
        gate.wait(10)
        return real_build(*a, **k)

    runtime.build = _slow_build
    backend.begin_load(REPO, gguf_filename = GGUF, model_kind = "gguf")
    assert started.wait(5)
    unloader = threading.Thread(target = backend.unload)
    unloader.start()
    deadline = time.time() + 5
    while not backend._unloading and time.time() < deadline:
        time.sleep(0.01)
    try:
        assert backend.loading_repo_ids() == ()
        assert REPO in backend.draining_repo_ids()
        assert "still releasing" in (deletion._diffusion_blocks_delete(REPO) or "")
    finally:
        gate.set()
        unloader.join(5)
    assert backend.draining_repo_ids() == ()


def test_online_companions_land_under_one_cache_root(monkeypatch, tmp_path):
    import huggingface_hub
    from huggingface_hub import constants

    import utils.hf_cache_settings as cache_settings
    import utils.hf_xet_fallback as xet

    files = ["text_encoder/a.safetensors", "tokenizer/b.json", "vae/c.safetensors"]
    _hub_listing(monkeypatch, files)
    monkeypatch.setattr(mb, "prefer_ungated_mirror", lambda base, tok = None, **k: base)
    live, old = str(tmp_path / "live"), str(tmp_path / "old")
    monkeypatch.setattr(cache_settings, "active_hf_hub_cache", lambda: live)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", old)
    # Only the first file survives under the import-time root.
    monkeypatch.setattr(
        huggingface_hub,
        "try_to_load_from_cache",
        lambda repo, fn, *, cache_dir = None, **k: (
            f"{old}/snapshots/abc/{fn}" if cache_dir in (None, old) and fn == files[0] else None
        ),
    )
    roots = []

    def _download(
        repo,
        fn,
        tok,
        *,
        cache_dir = None,
        reuse_other_cache_root = False,
        **k,
    ):
        root = old if reuse_other_cache_root and fn == files[0] else (cache_dir or live)
        roots.append(root)
        return f"{root}/snapshots/abc/{fn}"

    monkeypatch.setattr(xet, "hf_hub_download_with_xet_fallback", _download)
    out = mb.fetch_base_snapshot(BASE, None, local_files_only = False)
    assert roots == [live] * len(files)
    assert Path(out) == Path(live) / "snapshots" / "abc"


def test_appledouble_files_leave_the_16gb_mlx_plan_unchanged(env, monkeypatch, tmp_path):
    backend, runtime, calls = env
    _clear_quant_env(monkeypatch)
    base = tmp_path / "base"
    for name, shape in (("text_encoder", (3072, 1024, 1280)), ("vae", (80, 1024, 1024))):
        _header_only_safetensors(base / name / "model.safetensors", {"w": shape})
        (base / name / "._model.safetensors").write_bytes(b"\x00\x05\x16\x07\x00\x02\x00\x00")
    monkeypatch.setattr(mb.convert, "planned_output_bytes", lambda path, *a, **k: dict(ZIMAGE_Q4_0))
    monkeypatch.setattr(mb, "_total_ram_bytes", lambda: 16 * GIB)
    monkeypatch.setattr(mb, "working_set_bytes", lambda ram_bytes = None: int(10.67 * GIB))
    monkeypatch.delenv("UNSLOTH_DIFFUSION_MLX_VAE_TILING", raising = False)
    monkeypatch.setattr(runtime, "vae_tiled", lambda: False, raising = False)
    assert _load(backend)["phase"] == "ready"
    assert runtime.builds[-1]["te_bits"] == 8 and calls["dense_bits"] == 0
    assert backend.status()["mlx"]["timings"]["quant_plan"]["source"] == "plan"


def test_offline_mlx_snapshot_ignores_only_appledouble_files(monkeypatch, tmp_path):
    from huggingface_hub import constants
    from huggingface_hub.errors import LocalEntryNotFoundError
    import utils.hf_cache_settings as cache_settings

    cache = tmp_path / "hub"
    root = cache / "models--Tongyi-MAI--Z-Image-Turbo"
    revision = "a" * 40
    snapshot = Path(_companion_snapshot(root / "snapshots" / revision))
    (root / "refs").mkdir()
    (root / "refs" / "main").write_text(revision)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_NO_MIRROR", "1")
    monkeypatch.setattr(mb, "prefer_ungated_mirror", lambda base, tok = None, **k: base)
    monkeypatch.setattr(cache_settings, "active_hf_hub_cache", lambda: str(cache))
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(cache))
    (snapshot / "text_encoder" / "._model.safetensors.index.json").write_bytes(b"\x00\x05\x16\x07")
    assert Path(mb.fetch_base_snapshot(BASE, None, local_files_only = True)) == snapshot
    vae = snapshot / "vae" / "diffusion_pytorch_model.safetensors"
    vae.rename(vae.with_name("._" + vae.name))
    with pytest.raises(LocalEntryNotFoundError):
        mb.fetch_base_snapshot(BASE, None, local_files_only = True)


def test_cache_only_companions_skip_a_snapshot_without_tokenizer_config(monkeypatch, tmp_path):
    # AutoTokenizer cannot resolve the tokenizer class without tokenizer_config.json.
    import huggingface_hub
    from huggingface_hub.errors import LocalEntryNotFoundError

    import utils.hf_cache_settings as cache_settings

    live = str(tmp_path / "live")
    monkeypatch.setattr(cache_settings, "active_hf_hub_cache", lambda: live)
    monkeypatch.setattr(mb, "prefer_ungated_mirror", lambda base, tok = None, **k: base)
    snapshots = {
        BASE: _companion_snapshot(tmp_path / "upstream", tokenizer_config = False),
        "unsloth/Z-Image-Turbo": _companion_snapshot(tmp_path / "mirror"),
    }

    def _snapshot(
        repo,
        *,
        cache_dir = None,
        local_files_only = False,
        **_k,
    ):
        if cache_dir != live or repo not in snapshots:
            raise LocalEntryNotFoundError("not cached")
        return snapshots[repo]

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _snapshot)
    assert (
        mb.fetch_base_snapshot(BASE, None, local_files_only = True)
        == snapshots["unsloth/Z-Image-Turbo"]
    )


def test_a_cancelled_load_keeps_the_companion_mirror_guarded(env, monkeypatch):
    import core.inference.diffusion_engine_router as router
    from hub.services.models import deletion

    backend, runtime, _calls = env
    monkeypatch.setattr(router, "get_active_diffusion_engine", lambda: backend)
    gate = threading.Event()
    started = threading.Event()
    real_build = runtime.build

    def _slow_build(*a, **k):
        started.set()
        gate.wait(10)
        return real_build(*a, **k)

    runtime.build = _slow_build
    backend.begin_load(REPO, gguf_filename = GGUF, model_kind = "gguf")
    assert started.wait(5)
    assert "unsloth/Z-Image-Turbo" in backend.loading_repo_ids()
    assert "using this repo" in (deletion._diffusion_blocks_delete("unsloth/Z-Image-Turbo") or "")
    unloader = threading.Thread(target = backend.unload)
    unloader.start()
    deadline = time.time() + 5
    while not backend._unloading and time.time() < deadline:
        time.sleep(0.01)
    try:
        assert "unsloth/Z-Image-Turbo" in backend.draining_repo_ids()
        assert "still releasing" in (
            deletion._diffusion_blocks_delete("unsloth/Z-Image-Turbo") or ""
        )
    finally:
        gate.set()
        unloader.join(5)
    assert backend.draining_repo_ids() == ()


class _PlanRecorder:
    def __init__(self):
        self.calls = []

    def download_plan(self, repo_id, **kwargs):
        self.calls.append(kwargs)
        return {"entries": [], "total_bytes": 0}


def test_the_mlx_plan_forces_off_the_memory_verdict(monkeypatch):
    import core.inference.diffusion as diffusion

    recorder = _PlanRecorder()
    monkeypatch.setattr(diffusion, "get_diffusion_backend", lambda: recorder)
    mb.MlxDiffusionBackend().download_plan(
        REPO, gguf_filename = GGUF, base_repo = BASE, memory_verdict = True
    )
    assert recorder.calls[-1]["memory_verdict"] is False


def test_the_mlx_plan_names_the_base_the_load_will_read(monkeypatch, tmp_path):
    import core.inference.diffusion as diffusion

    recorder = _PlanRecorder()
    monkeypatch.setattr(diffusion, "get_diffusion_backend", lambda: recorder)
    local = tmp_path / "picks"
    local.mkdir()
    gguf = "z-image-Q4_0.gguf"
    (local / gguf).write_bytes(b"GGUF")
    mb.MlxDiffusionBackend().download_plan(str(local), gguf_filename = gguf)
    assert recorder.calls[-1]["base_repo"] == "Tongyi-MAI/Z-Image"
    mb.MlxDiffusionBackend().download_plan(str(local), gguf_filename = "z-image-turbo-Q4_0.gguf")
    assert recorder.calls[-1]["base_repo"] == BASE
    mb.MlxDiffusionBackend().download_plan(str(local), gguf_filename = gguf, base_repo = BASE)
    assert recorder.calls[-1]["base_repo"] == BASE


@pytest.mark.parametrize("outcome", ["done", "cancelled", "failed"])
def test_the_runtime_releases_mlx_buffer_cache_after_every_generation(monkeypatch, outcome):
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mflux.utils.exceptions")

    class _Registry:
        def __init__(self):
            self.in_loop = []

        def register(self, callback):
            self.in_loop.append(callback)

    cleared = []
    real_clear = mx.clear_cache
    monkeypatch.setattr(mx, "clear_cache", lambda: (cleared.append(1), real_clear()))

    class _Image:
        image = "png"

    class _Model:
        callbacks = _Registry()

        def generate_image(self, **kwargs):
            latents = mx.zeros((2, 2))
            for t in range(kwargs["num_inference_steps"]):
                for cb in self.callbacks.in_loop:
                    cb.call_in_loop(t, kwargs["seed"], kwargs["prompt"], latents, None, None)
            if outcome == "failed":
                raise RuntimeError("boom")
            return _Image()

    def on_step(done):
        if outcome == "cancelled" and done == 2:
            raise mb.MlxCancelled("cancelled")

    runtime = mb.MfluxRuntime()
    kwargs = dict(
        prompt = "p",
        negative_prompt = None,
        seed = 1,
        steps = 3,
        width = 64,
        height = 64,
        guidance = None,
        on_step = on_step,
    )
    model = _Model()
    if outcome == "done":
        assert runtime.generate(model, **kwargs) == "png"
    else:
        with pytest.raises(mb.MlxCancelled if outcome == "cancelled" else RuntimeError):
            runtime.generate(model, **kwargs)
    assert cleared == [1]
    assert model.callbacks.in_loop == []


def test_every_mlx_cache_clear_goes_through_the_drain():
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(mb))
    sites = []
    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for node in ast.walk(func):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "clear_cache"
            ):
                sites.append(func.name)
    assert sites == ["release_buffer_cache"]


def _recording_mx(sync_error = None, clear_error = None):
    events = []

    class _Mx:
        @staticmethod
        def synchronize(stream = None):
            events.append("synchronize")
            if sync_error is not None:
                raise sync_error

        @staticmethod
        def clear_cache():
            events.append("clear_cache")
            if clear_error is not None:
                raise clear_error

    return _Mx, events


def test_release_buffer_cache_drains_before_clearing():
    mx, events = _recording_mx()
    mb.release_buffer_cache(mx)
    assert events == ["synchronize", "clear_cache"]


def test_release_buffer_cache_never_replaces_the_callers_exception():
    mx, events = _recording_mx(sync_error = RuntimeError("sync"), clear_error = RuntimeError("clear"))
    with pytest.raises(ValueError, match = "generation failed"):
        try:
            raise ValueError("generation failed")
        finally:
            mb.release_buffer_cache(mx)
    assert events == ["synchronize", "clear_cache"]


def test_the_mlx_base_fetch_keeps_the_fallback_scheduler_config():
    import fnmatch

    from core.inference.mlx_diffusion_backend import BASE_ALLOW_PATTERNS
    for name in ("scheduler/scheduler_config.json", "model_index.json"):
        assert any(fnmatch.fnmatch(name, pattern) for pattern in BASE_ALLOW_PATTERNS), name


def test_the_renderer_sees_the_shared_pool_beside_a_chat_model(monkeypatch):
    """The working set cannot see a chat worker, so tiling also checks system-wide headroom."""
    import sys
    import types

    import core.inference.gpu_residency as gr
    import core.inference.llama_cpp as llama_cpp

    core = types.SimpleNamespace(
        device_info = lambda: {"max_recommended_working_set_size": 96 * _GIB},
        get_active_memory = lambda: 8 * _GIB,
    )
    monkeypatch.setitem(sys.modules, "mlx", types.SimpleNamespace(core = core))
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    monkeypatch.setattr(gr, "_on_metal", lambda: True)
    monkeypatch.setattr(llama_cpp, "_apple_wired_headroom_bytes", lambda: 16 * _GIB)
    monkeypatch.setattr(gr, "_mlx_chat_unallocated_mib", lambda: 4096)
    runtime = mb.MfluxRuntime()
    monkeypatch.setattr(gr, "media_held_mib", lambda: {0: 9000})
    monkeypatch.setattr("psutil.virtual_memory", lambda: types.SimpleNamespace(available = 64 * _GIB))
    assert runtime.free_working_set_bytes() == 12 * _GIB
    monkeypatch.setattr("psutil.virtual_memory", lambda: types.SimpleNamespace(available = 5 * _GIB))
    assert runtime.free_working_set_bytes() == 1 * _GIB
    assert gr.metal_media_priced()
    monkeypatch.setattr(gr, "media_held_mib", lambda: {})
    assert runtime.free_working_set_bytes() == 88 * _GIB


def _fake_block_decoder(monkeypatch):
    import sys
    import types

    class _VAEBlockDecoder:
        LEGACY = "legacy"
        LOW_MEMORY = "low_memory"
        FULL_PRECISION = "full_precision"

    module = types.ModuleType("mflux.models.common.vae.block_decoder")
    module.VAEBlockDecoder = _VAEBlockDecoder
    monkeypatch.setitem(sys.modules, "mflux.models.common.vae.block_decoder", module)
    tiling = types.ModuleType("mflux.models.common.vae.tiling_config")
    tiling.TilingConfig = None
    monkeypatch.setitem(sys.modules, "mflux.models.common.vae.tiling_config", tiling)


@pytest.mark.parametrize(
    "side, free_gib, env, priced, mode",
    [
        (1024, 40.0, None, False, "full_precision"),
        (1024, 2.0, None, False, "low_memory"),
        (512, 2.0, None, False, "low_memory"),
        (512, 4.0, None, False, "full_precision"),
        (1024, 40.0, None, True, "low_memory"),
        (512, 40.0, "1", False, "low_memory"),
        (2048, 0.5, "0", False, "full_precision"),
    ],
)
def test_mflux_024_picks_strips_or_the_whole_image_decode_instead_of_tiles(
    monkeypatch, side, free_gib, env, priced, mode
):
    """mflux 0.24 ignores TilingConfig for Z-Image; Studio sets the VAE's decode_mode."""
    import types

    import core.inference.gpu_residency as gr

    _fake_block_decoder(monkeypatch)
    if env is None:
        monkeypatch.delenv(mb.VAE_TILING_ENV, raising = False)
    else:
        monkeypatch.setenv(mb.VAE_TILING_ENV, env)
    monkeypatch.setattr(gr, "metal_media_priced", lambda: priced)
    runtime = mb.MfluxRuntime()
    monkeypatch.setattr(runtime, "free_working_set_bytes", lambda: int(free_gib * _GIB))
    model = types.SimpleNamespace(
        tiling_config = "stale", vae = types.SimpleNamespace(decode_mode = "low_memory")
    )
    runtime._plan_vae_tiling(model, side, side)
    assert model.vae.decode_mode == mode
    assert model.tiling_config is None
    assert runtime.vae_tiled() is (mode == "low_memory")


# (side, full_precision GiB, low_memory GiB) above the weights; mflux 0.24 Z-Image VAE, bf16, Metal.
_MFLUX_024_DECODE_GIB = ((512, 2.07, 0.47), (768, 4.61, 0.79), (1024, 6.30, 1.34))


def test_strip_and_whole_image_decode_estimates_match_the_metal_measurements():
    for side, full_gib, strip_gib in _MFLUX_024_DECODE_GIB:
        assert full_gib <= mb.full_decode_bytes(side, side) / _GIB < full_gib + 1.0
        assert abs(mb.strip_decode_bytes(side, side) / _GIB - strip_gib) < 0.05
    assert mb.strip_decode_bytes(1024, 1024) <= mb.ACTIVATION_HEADROOM_BYTES


@pytest.mark.parametrize("priced, free_gib, expected", [(True, 40.0, True), (False, 40.0, False)])
def test_a_priced_media_model_on_metal_always_tiles(monkeypatch, priced, free_gib, expected):
    """Its price reserved the tiled decode, and a chat model may join while this render runs."""
    import sys
    import types

    import core.inference.gpu_residency as gr

    class _TilingConfig:
        @staticmethod
        def may_tile_implicitly(model):
            return True

    module = types.ModuleType("mflux.models.common.vae.tiling_config")
    module.TilingConfig = _TilingConfig
    monkeypatch.setitem(sys.modules, "mflux.models.common.vae.tiling_config", module)
    monkeypatch.delenv(mb.VAE_TILING_ENV, raising = False)
    monkeypatch.setattr(gr, "metal_media_priced", lambda: priced)
    runtime = mb.MfluxRuntime()
    monkeypatch.setattr(runtime, "free_working_set_bytes", lambda: int(free_gib * _GIB))
    model = types.SimpleNamespace(tiling_config = None)
    runtime._plan_vae_tiling(model, 1024, 1024)
    assert runtime.vae_tiled() is expected


class FakeVerdict(tuple):
    """Shaped like unsloth_zoo's Int8PrefillStatus (available, reason, projections)."""

    def __new__(cls, available, reason, projections):
        return super().__new__(cls, (available, reason, projections))


class FakeTransformer:
    def __init__(self):
        # mflux leaves its modules in nn.Module's default training mode.
        self.training = True

    def eval(self):
        self.training = False
        return self

    def train(self, mode = True):
        self.training = bool(mode)
        return self


class FakeModel(dict):
    def __init__(self, config):
        super().__init__(model = config)
        self.transformer = FakeTransformer()


class FakeZoo:
    def __init__(
        self,
        verdict = (True, "", 239),
        available_error = None,
        scope_error = None,
    ):
        self.verdict = FakeVerdict(*verdict)
        self.available_error = available_error
        self.scope_error = scope_error
        self.entered = []
        self.active = 0

    def int8_prefill_available(self, model):
        if self.available_error is not None:
            raise self.available_error
        return self.verdict

    def nax_quantized_linear(
        self,
        model,
        int8_prefill = None,
    ):
        zoo = self

        class _Scope:
            def __enter__(self):
                if zoo.scope_error is not None:
                    raise zoo.scope_error
                zoo.entered.append((model, int8_prefill))
                zoo.active += 1
                return model

            def __exit__(self, *exc):
                zoo.active -= 1
                return False

        return _Scope()


class Int8FakeRuntime(FakeRuntime):
    def __init__(
        self,
        zoo,
        preverify_error = None,
        verified = None,
    ):
        super().__init__()
        self.zoo = zoo
        self.preverify_error = preverify_error
        self.verified = verified
        self.preverifies = []
        self.seen_in_generate = []

    def build(
        self,
        model_path,
        *,
        model_config,
        precision,
        te_bits,
        cancel_event = None,
    ):
        super().build(model_path, model_config = model_config, precision = precision, te_bits = te_bits)
        return FakeModel(model_config)

    def int8_prefill_preverify(self, model, scope):
        with scope(model.transformer, int8_prefill = True):
            self.preverifies.append(
                dict(training = model.transformer.training, active = self.zoo.active)
            )
            if self.preverify_error is not None:
                raise self.preverify_error
        return {
            "shapes": 8,
            "verified": 8 if self.verified is None else self.verified,
            "projections": 239,
        }

    def apply_loras(self, model, loras):
        super().apply_loras(model, loras)
        # mflux's LoRA wrappers are new modules: they start in training mode.
        if loras:
            model.transformer.training = True

    def generate(self, model, **kw):
        self.seen_in_generate.append(
            dict(
                active = self.zoo.active,
                training = model.transformer.training,
                loras = list(model.get("loras", [])),
            )
        )
        return super().generate(model, **kw)


@pytest.fixture
def int8_env(env, monkeypatch):
    backend, _runtime, calls = env
    zoo = FakeZoo()
    runtime = Int8FakeRuntime(zoo)
    backend.runtime_factory = lambda: runtime
    monkeypatch.setattr(mb, "_int8_prefill_zoo", lambda: (zoo, ""))
    monkeypatch.setenv(mb.INT8_PREFILL_ENV, "auto")
    return backend, runtime, zoo


def _int8_status(backend):
    st = backend.status()
    return st["mlx"]["int8_prefill"], st


def test_int8_prefill_auto_engages_evals_and_preverifies_inside_the_scope(int8_env):
    backend, runtime, zoo = int8_env
    assert _load(backend)["phase"] == "ready"
    info, st = _int8_status(backend)
    assert info["engaged"] is True and info["mode"] == "auto"
    assert info["projections"] == 239 and info["verified_shapes"] == 8
    assert info["reason"] == ""
    assert runtime.preverifies == [dict(training = False, active = 1)]
    assert "mlx_int8_prefill" in st["speed_optims"]
    assert st["resolved"]["mlx_int8_prefill"]["value"] is True
    assert st["resolved"]["mlx_int8_prefill"]["source"] == "explicit"
    backend.generate(prompt = "p", steps = 2, seed = 1, batch_size = 2)
    assert [g["active"] for g in runtime.seen_in_generate] == [1, 1]
    assert all(g["training"] is False for g in runtime.seen_in_generate)
    model = backend._state.model
    assert zoo.entered[-1] == (model.transformer, True)
    assert zoo.active == 0
    assert all(img.get("int8_prefill") is True for img in backend.last_timings["images"])


def test_int8_prefill_is_off_unless_asked(int8_env, monkeypatch):
    # int8 prefill is lossy at the image level, so an unset env stays on the stock path.
    backend, runtime, zoo = int8_env
    monkeypatch.delenv(mb.INT8_PREFILL_ENV, raising = False)
    assert _load(backend)["phase"] == "ready"
    info, st = _int8_status(backend)
    assert info["engaged"] is False and info["mode"] == "off"
    assert runtime.preverifies == [] and zoo.entered == []
    assert backend._state.model.transformer.training is True
    assert "mlx_int8_prefill" not in st["speed_optims"]
    backend.generate(prompt = "p", steps = 1, seed = 1)
    assert runtime.seen_in_generate[-1]["active"] == 0


@pytest.mark.parametrize("value", ["0", "off", "false"])
def test_int8_prefill_off_is_the_stock_path(int8_env, monkeypatch, value):
    backend, runtime, zoo = int8_env
    monkeypatch.setenv(mb.INT8_PREFILL_ENV, value)
    assert _load(backend)["phase"] == "ready"
    info, st = _int8_status(backend)
    assert info["engaged"] is False and info["mode"] == "off" and info["reason"] == "disabled"
    assert runtime.preverifies == []
    assert backend._state.model.transformer.training is True
    assert "mlx_int8_prefill" not in st["speed_optims"]
    assert st["resolved"]["mlx_int8_prefill"]["source"] == "explicit"
    backend.generate(prompt = "p", steps = 1, seed = 1)
    assert runtime.seen_in_generate[-1]["active"] == 0 and zoo.entered == []


@pytest.mark.parametrize(
    "verdict, reason",
    [
        ((False, "nax_unavailable", 0), "nax_unavailable"),
        ((False, "no_eligible_projections", 0), "no_eligible_projections"),
    ],
)
@pytest.mark.parametrize("mode", [None, "1"])
def test_int8_prefill_stays_off_where_the_zoo_says_it_cannot_run(
    int8_env, monkeypatch, verdict, reason, mode
):
    backend, runtime, zoo = int8_env
    zoo.verdict = FakeVerdict(*verdict)
    if mode is not None:
        monkeypatch.setenv(mb.INT8_PREFILL_ENV, mode)
    assert _load(backend)["phase"] == "ready"
    info, st = _int8_status(backend)
    assert info["engaged"] is False and info["reason"] == reason
    assert runtime.preverifies == []
    assert backend._state.model.transformer.training is True
    expected = "unsupported" if mode == "1" else "applied"
    assert st["resolved"]["mlx_int8_prefill"]["status"] == expected
    backend.generate(prompt = "p", steps = 1, seed = 1)
    assert runtime.seen_in_generate[-1]["active"] == 0


def test_a_zoo_without_the_api_or_a_failed_import_is_off_with_a_reason(env, monkeypatch):
    import sys
    import types

    backend, runtime, _calls = env
    monkeypatch.setenv(mb.INT8_PREFILL_ENV, "auto")
    # Old zoo: nax_quantized_linear without int8_prefill.
    old = types.ModuleType("unsloth_zoo.mlx.inference")
    old.nax_quantized_linear = lambda model: None
    old.int8_prefill_available = lambda model: (True, "", 1)
    monkeypatch.setitem(sys.modules, "unsloth_zoo.mlx.inference", old)
    zoo, reason = mb._int8_prefill_zoo()
    assert zoo is None and reason == "unsupported_zoo"
    monkeypatch.setitem(sys.modules, "unsloth_zoo.mlx.inference", None)
    zoo, reason = mb._int8_prefill_zoo()
    assert zoo is None and reason.startswith("zoo_unavailable")
    assert _load(backend)["phase"] == "ready"
    info, _st = _int8_status(backend)
    assert info["engaged"] is False
    assert info["reason"] in ("unsupported_runtime",) or info["reason"].startswith(
        "zoo_unavailable"
    )


def test_a_preverify_exception_falls_back_to_stock_without_failing_the_load(int8_env):
    backend, runtime, zoo = int8_env
    runtime.preverify_error = RuntimeError("kernel build failed")
    assert _load(backend)["phase"] == "ready"
    info, st = _int8_status(backend)
    assert info["engaged"] is False
    assert info["reason"].startswith("preverify_failed") and "kernel build failed" in info["reason"]
    assert backend._state.model.transformer.training is True
    assert zoo.active == 0
    backend.generate(prompt = "p", steps = 1, seed = 1)
    assert runtime.seen_in_generate[-1]["active"] == 0


def test_an_availability_probe_exception_falls_back(int8_env):
    backend, runtime, zoo = int8_env
    zoo.available_error = ValueError("boom")
    assert _load(backend)["phase"] == "ready"
    info, _st = _int8_status(backend)
    assert info["engaged"] is False and info["reason"].startswith("probe_failed")
    assert runtime.preverifies == []


def test_no_verified_shape_means_not_engaged(int8_env):
    backend, runtime, zoo = int8_env
    runtime.verified = 0
    assert _load(backend)["phase"] == "ready"
    info, _st = _int8_status(backend)
    assert info["engaged"] is False and info["reason"] == "verify_failed"
    assert backend._state.model.transformer.training is True


def test_a_scope_that_fails_to_open_renders_stock(int8_env):
    backend, runtime, zoo = int8_env
    assert _load(backend)["phase"] == "ready"
    zoo.scope_error = RuntimeError("contract drift")
    out = backend.generate(prompt = "p", steps = 1, seed = 1)
    assert out["images"]
    assert runtime.seen_in_generate[-1]["active"] == 0
    assert backend.last_timings["images"][0]["int8_prefill"] is False


def test_int8_prefill_keeps_routing_with_loras(int8_env, monkeypatch):
    backend, runtime, zoo = int8_env
    from core.inference import diffusion_lora

    class _Resolved:
        def __init__(self, i, w):
            self.id, self.fmt, self.path, self.weight = i, "safetensors", f"/tmp/{i}.safetensors", w

    monkeypatch.setattr(
        diffusion_lora,
        "resolve_specs",
        lambda specs, **_k: [_Resolved(i, w) for i, w in specs],
    )
    assert _load(backend)["phase"] == "ready"
    backend.generate(prompt = "p", steps = 1, seed = 1, loras = [("style", 0.8)])
    seen = runtime.seen_in_generate[-1]
    assert seen["loras"], "the LoRA was applied"
    assert seen["active"] == 1 and seen["training"] is False
    backend.generate(prompt = "p", steps = 1, seed = 1, loras = [])
    assert runtime.seen_in_generate[-1]["active"] == 1


def test_int8_prefill_mode_parsing(monkeypatch):
    for raw, mode in [
        (None, "off"),
        ("", "off"),
        ("auto", "auto"),
        ("1", "on"),
        ("on", "on"),
        ("0", "off"),
        ("OFF", "off"),
        ("bogus", "off"),
    ]:
        if raw is None:
            monkeypatch.delenv(mb.INT8_PREFILL_ENV, raising = False)
        else:
            monkeypatch.setenv(mb.INT8_PREFILL_ENV, raw)
        assert mb.int8_prefill_mode()[0] == mode, raw


def test_the_base_fake_runtime_without_the_hook_loads_stock(env, monkeypatch):
    backend, runtime, _calls = env
    monkeypatch.setenv(mb.INT8_PREFILL_ENV, "auto")
    monkeypatch.setattr(mb, "_int8_prefill_zoo", lambda: (FakeZoo(), ""))
    assert _load(backend)["phase"] == "ready"
    info, _st = _int8_status(backend)
    assert info["engaged"] is False and info["reason"] == "unsupported_runtime"


def test_a_stopped_waiter_leaves_while_another_render_holds_the_engine(env):
    from concurrent.futures import ThreadPoolExecutor

    from core.inference.generation_ticket import GenerationTicket, generation_ticket

    backend, runtime, _calls = env
    _load(backend)
    runtime.step_gate = threading.Event()
    ticket = GenerationTicket()

    def stopped_request():
        with generation_ticket(ticket):
            backend.generate(prompt = "b", steps = 4, seed = 2, width = 256, height = 256)

    with ThreadPoolExecutor(max_workers = 2) as workers:
        holder = workers.submit(
            backend.generate, prompt = "a", steps = 4, seed = 1, width = 256, height = 256
        )
        assert runtime.in_step.wait(5)
        waiting = workers.submit(stopped_request)
        time.sleep(0.3)
        assert not waiting.done()
        assert ticket.stop()
        with pytest.raises(RuntimeError) as exc:
            waiting.result(timeout = 3)
        assert str(exc.value) == DIFFUSION_CANCELLED_MSG
        assert not holder.done()
        runtime.step_gate.set()
        assert holder.result(timeout = 10)["seeds"] == [1]
