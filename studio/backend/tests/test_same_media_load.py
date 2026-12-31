# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import importlib
import itertools
import os
import types

import pytest
import torch

import core.inference.diffusion as diffusion_module
import core.inference.diffusion_engine_router as engine_router
import core.inference.diffusion_multigpu as mg
import core.inference.diffusion_sequence_parallel as sp
from core.inference import (
    chat_media_swap,
    diffusion_memory,
    media_load_ids,
    same_media_load,
    video_cpu_host,
)
from core.inference.diffusion_families import detect_family
from core.inference.video_families import detect_video_family
from core.inference.video_ltx25 import LTX25_SINGLE_COMPANIONS, LTX25_SINGLE_DIT
from core.inference.video_minimax_h3 import H3_AUDIO_VAE, H3_VIDEO_VAE
from models.inference import DiffusionLoadRequest, VideoLoadRequest
from studio.backend.tests.test_diffusion_multigpu import _cfg_loop, _Dit
from studio.backend.tests.test_diffusion_routes import (  # noqa: F401
    _FakeBackend,
    _post_generate,
    _post_load,
    client,
)
from studio.backend.tests.test_diffusion_sequence_parallel import _loop, _model, _router
from studio.backend.tests.test_video_routes import _ample_cpu_host_ram  # noqa: F401 -- fixture

PICK = {"model_path": "unsloth/Z-Image-Turbo-GGUF", "gguf_filename": "z-image-turbo-Q4_K_S.gguf"}
FAMILY = detect_family("Tongyi-MAI/Z-Image-Turbo")


class _Engine(_FakeBackend):
    def __init__(self):
        super().__init__()
        self._load_token = 0
        self._state = None
        self.offload = "none"
        self.base = "Tongyi-MAI/Z-Image-Turbo"

    def begin_load(self, model_path, **kwargs):
        self._load_token += 1
        self.answer = super().begin_load(model_path, **kwargs)
        self.answer["base_repo"] = self.base
        self._state = types.SimpleNamespace(
            offload_policy = self.offload,
            repo_id = model_path,
            display_repo_id = kwargs.get("display_repo_id"),
            base_repo = self.base,
            family = FAMILY,
            hf_token = kwargs.get("hf_token"),
        )
        return self.answer

    def unload(self):
        self._load_token += 1
        self._state = None
        return super().unload()

    def status(self):
        return self.answer if self.loaded else super().status()


@pytest.fixture
def engine(client, monkeypatch):  # noqa: F811
    media_load_ids._reset_for_tests()
    engine = _Engine()
    monkeypatch.setattr(diffusion_module, "get_diffusion_backend", lambda: engine)
    monkeypatch.setattr(engine_router, "get_active_diffusion_engine", lambda: engine)
    monkeypatch.setattr(same_media_load, "_others_mib", lambda _ordinal: 1000)
    yield engine
    media_load_ids._reset_for_tests()


def _load(client, **more):  # noqa: F811
    answer = _post_load(client, **PICK, **more)
    assert answer.status_code == 200, answer.text
    assert answer.json()["loaded"] is True
    return answer.json()


def test_the_same_load_keeps_the_model(client, engine):  # noqa: F811
    first = _load(client, load_token = "tab-1", memory_mode = "auto")
    state = engine._state
    again = _load(client, load_token = "tab-2", memory_mode = "auto", local_files_only = True)
    assert engine._load_token == 1 and engine._state is state
    assert again["repo_id"] == first["repo_id"]
    assert media_load_ids.current_id("diffusion", engine) == "tab-2"


@pytest.mark.parametrize(
    "change",
    [
        {"memory_mode": "low_vram"},
        {"speed_mode": "off"},
        {"transformer_quant": "none"},
        {"gguf_filename": "z-image-turbo-Q8_0.gguf"},
        {"loras": [{"id": "style", "weight": 1.0}]},
    ],
    ids = lambda c: next(iter(c)),
)
def test_another_setting_loads(client, engine, change):  # noqa: F811
    _load(client)
    answer = _post_load(client, **{**PICK, **change})
    assert answer.status_code == 200, answer.text
    assert engine._load_token == 2


def test_after_an_unload_or_a_failed_picture_the_model_loads(client, engine, monkeypatch):  # noqa: F811
    _load(client)
    engine.unload()
    _load(client)
    assert engine._load_token == 3

    def broken(**_kwargs):
        raise RuntimeError("Expected all tensors to be on the same device")

    monkeypatch.setattr(engine, "generate", broken)
    assert _post_generate(client, prompt = "a cat").status_code == 500
    _load(client)
    assert engine._load_token == 4


def test_a_model_whose_server_ended_loads_again(client, engine):  # noqa: F811
    _load(client)
    server = types.SimpleNamespace(is_alive = lambda: False, ended_for_job = True)
    engine._state.server = server
    _load(client)
    assert engine._load_token == 1
    server.ended_for_job = False
    _load(client)
    assert engine._load_token == 2


def test_a_load_that_is_still_running_is_not_joined(client, engine):  # noqa: F811
    _load(client)
    engine.loading = (PICK["model_path"],)
    _load(client)
    assert engine._load_token == 2


@pytest.mark.parametrize(
    "offload, others, loads",
    [("streaming", 100, 2), ("streaming", 900, 1), ("streaming", 3000, 1), ("none", 100, 1)],
)
def test_a_streamed_model_loads_again_once_the_card_has_more_room(
    client,  # noqa: F811
    engine,
    monkeypatch,
    offload,
    others,
    loads,
):
    engine.offload = offload
    _load(client)
    monkeypatch.setattr(same_media_load, "_others_mib", lambda _ordinal: others)
    _load(client)
    assert engine._load_token == loads


def test_a_changed_switch_or_the_kill_switch_loads(client, engine, monkeypatch):  # noqa: F811
    monkeypatch.setenv("UNSLOTH_DISABLE_CUDA_GRAPH", "0")
    _load(client)
    monkeypatch.setenv("UNSLOTH_DISABLE_CUDA_GRAPH", "1")
    _load(client)
    assert engine._load_token == 2
    monkeypatch.setenv(same_media_load.KEEP_ENV, "0")
    _load(client)
    _load(client)
    assert engine._load_token == 4


def test_what_the_first_load_sets_by_importing_unsloth_is_no_change(client, engine, monkeypatch):  # noqa: F811
    monkeypatch.delenv("UNSLOTH_ENABLE_CCE", raising = False)
    _load(client)
    monkeypatch.setenv("UNSLOTH_ENABLE_CCE", "0")
    _load(client)
    _load(client)
    assert engine._load_token == 1


def test_a_changed_vram_budget_loads(client, engine, monkeypatch):  # noqa: F811
    budget = [0.97]
    monkeypatch.setattr(diffusion_memory, "_live_vram_budget_fraction", lambda: budget[0])
    _load(client)
    _load(client)
    assert engine._load_token == 1
    budget[0] = 0.5
    _load(client)
    assert engine._load_token == 2


def test_a_cache_only_load_is_not_kept_once_it_may_download(client, engine):  # noqa: F811
    _load(client, local_files_only = True)
    _load(client, local_files_only = True)
    assert engine._load_token == 1
    _load(client)
    assert engine._load_token == 2


def test_a_kept_load_is_the_generator_chat_uses_next(client, engine, monkeypatch):  # noqa: F811
    _load(client)
    names = []
    monkeypatch.setattr(
        chat_media_swap, "remember_image_model", lambda name, **_kwargs: names.append(name)
    )
    _load(client)
    assert engine._load_token == 1
    assert len(names) == 1 and names[0].startswith(PICK["model_path"])


@pytest.mark.parametrize(
    "flags, kept", [((), True), (("--backend", "cuda0"), True), (("--offload-to-cpu",), False)]
)
def test_sd_cpp_is_kept_only_when_it_does_not_stream(flags, kept):
    key = same_media_load.LoadKey("r", {}, {}, None, 1000)
    state = types.SimpleNamespace(offload_flags = flags)
    assert same_media_load.same_load(key, key, state) is kept


def test_a_file_that_changed_on_disk_loads(tmp_path):
    model = tmp_path / "model.safetensors"
    model.write_bytes(b"one")
    then = same_media_load._on_disk(str(tmp_path), model.name)
    assert then == same_media_load._on_disk(str(tmp_path), model.name) != None  # noqa: E711
    model.write_bytes(b"three")
    os.utime(model, ns = (1, 1))
    now = same_media_load._on_disk(str(tmp_path), model.name)
    key = lambda files: same_media_load.LoadKey("r", {}, files, None, None)  # noqa: E731
    state = types.SimpleNamespace(offload_policy = "none")
    assert not same_media_load.same_load(key({"m": then}), key({"m": now}), state)
    assert same_media_load.same_load(key({"m": now}), key({"m": now}), state)
    first = key({"m": None})
    assert same_media_load.same_load(first, key({"m": now}), state)
    assert not same_media_load.same_load(first, key({"m": then}), state)


def test_replacing_a_discovered_encoder_loads(client, engine, tmp_path):  # noqa: F811
    encoder = tmp_path / "qwen.safetensors"
    encoder.write_bytes(b"first")
    _load(client)
    # Discovery runs in the worker, after the request key was made.
    engine._state.discovered_encoders = same_media_load.encoder_stamps([str(encoder)])
    _load(client)
    assert engine._load_token == 1
    new = tmp_path / "update.safetensors"
    new.write_bytes(b"other")
    os.utime(new, ns = (1, 1))
    new.replace(encoder)
    _load(client)
    assert engine._load_token == 2
    engine._state.discovered_encoders = same_media_load.encoder_stamps([str(encoder)])
    _load(client)
    assert engine._load_token == 2
    encoder.unlink()
    _load(client)
    assert engine._load_token == 3


@pytest.mark.parametrize("field", ["vae_file", "text_encoder_file"])
def test_a_changed_component_beside_the_model_loads(tmp_path, field):
    model = tmp_path / "models" / "z-image.safetensors"
    part = tmp_path / "parts" / "part.safetensors"
    for path in (model, part):
        path.parent.mkdir()
        path.write_bytes(b"one")
    request = DiffusionLoadRequest(
        model_path = str(model.parent),
        gguf_filename = model.name,
        **{field: "../parts/part.safetensors"},
    )
    state = types.SimpleNamespace(offload_policy = "none")
    then = same_media_load.load_key(request, None)
    assert same_media_load.same_load(then, same_media_load.load_key(request, None), state)
    part.write_bytes(b"three")
    assert not same_media_load.same_load(then, same_media_load.load_key(request, None), state)


def test_a_changed_file_of_a_base_folder_that_holds_the_checkpoint_loads(tmp_path):
    for name in ("model.gguf", "vae/vae.safetensors"):
        (tmp_path / name).parent.mkdir(exist_ok = True)
        (tmp_path / name).write_bytes(b"one")
    request = DiffusionLoadRequest(
        model_path = str(tmp_path), gguf_filename = "model.gguf", base_repo = str(tmp_path)
    )
    state = types.SimpleNamespace(offload_policy = "none")
    then = same_media_load.load_key(request, None)
    assert same_media_load.same_load(then, same_media_load.load_key(request, None), state)
    (tmp_path / "vae/vae.safetensors").write_bytes(b"three")
    assert not same_media_load.same_load(then, same_media_load.load_key(request, None), state)


@pytest.mark.parametrize("companion", [H3_VIDEO_VAE, H3_AUDIO_VAE])
def test_a_changed_vae_of_a_video_folder_without_a_picked_file_loads(tmp_path, companion):
    for name in ("minimax_h3_fl2va-Q4_K_M.gguf", companion):
        (tmp_path / name).parent.mkdir(parents = True, exist_ok = True)
        (tmp_path / name).write_bytes(b"one")
    request = VideoLoadRequest(model_path = str(tmp_path))
    family = detect_video_family("", "minimax-h3")
    state = types.SimpleNamespace(offload_policy = "none")
    then = same_media_load.load_key(request, None, None, family)
    again = same_media_load.load_key(request, None, None, family)
    assert same_media_load.same_load(then, again, state)
    (tmp_path / companion).write_bytes(b"three")
    changed = same_media_load.load_key(request, None, None, family)
    assert not same_media_load.same_load(then, changed, state)


def test_a_component_file_on_the_hub_is_looked_up_in_its_repo(monkeypatch):
    asked = []
    monkeypatch.setattr(same_media_load, "_on_disk", lambda *ref: asked.append(ref))
    spec = "unsloth/Z-Image-Turbo-GGUF/vae/ae.safetensors"
    assert same_media_load.load_key(DiffusionLoadRequest(**PICK, vae_file = spec), None)
    assert ("unsloth/Z-Image-Turbo-GGUF", "vae/ae.safetensors") in asked
    assert (PICK["model_path"], PICK["gguf_filename"]) in asked


def test_another_card_loads():
    key = lambda ordinal: same_media_load.LoadKey("r", {}, {}, ordinal, None)  # noqa: E731
    state = types.SimpleNamespace(offload_policy = "none")
    assert same_media_load.same_load(key(0), key(0), state)
    assert not same_media_load.same_load(key(0), key(1), state)


def test_the_kept_model_fetches_with_the_new_token(client, engine):  # noqa: F811
    _load(client, hf_token = "first")
    state = engine._state
    assert state.hf_token == "first"
    _load(client, hf_token = " second ")
    assert engine._state is state and state.hf_token == "second"
    engine._card_replica_pool = object()
    _load(client, hf_token = "second")
    assert engine._load_token == 1
    _load(client, hf_token = "third")
    assert engine._load_token == 2


@pytest.mark.parametrize(
    "module, name",
    [
        ("diffusion", "_LoadState"),
        ("sd_cpp_backend", "_SdState"),
        ("mlx_diffusion_backend", "_MlxState"),
    ],
)
def test_the_token_of_a_real_state_can_change(module, name):
    cls = getattr(importlib.import_module(f"core.inference.{module}"), name)
    state = object.__new__(cls)
    object.__setattr__(state, "hf_token", "first")
    key = same_media_load.LoadKey("r", {}, {}, None, None, hf_token = "second")
    assert same_media_load.same_load(key, key, state)
    assert state.hf_token == "second"


VIDEO = {"model_path": "unsloth/LTX-2.3-GGUF", "gguf_filename": "ltx-2.3-Q4_K_M.gguf"}


@pytest.fixture
def video(monkeypatch, tmp_path, healthy_diffusers):
    from studio.backend.tests import test_video_routes as routes

    class _Video(routes._FakeBackend):
        broken = False

        def begin_load(self, model_path, **kwargs):
            self._load_token += 1
            self.answer = super().begin_load(model_path, **kwargs)
            return self.answer

        def status(self):
            return self.answer

        def generate(self, **kwargs):
            if self.broken:
                raise RuntimeError("Expected all tensors to be on the same device")
            return super().generate(**kwargs)

    monkeypatch.setattr(routes, "_FakeBackend", _Video)
    media_load_ids._reset_for_tests()
    video_client = routes.client.__wrapped__(monkeypatch, tmp_path)
    backend = routes.video_module.get_video_backend()
    yield types.SimpleNamespace(client = video_client, backend = backend, routes = routes)
    media_load_ids._reset_for_tests()


def test_the_video_model_stays_too(video):
    def load(**more):
        answer = video.client.post("/api/inference/video/load", json = {**VIDEO, **more})
        assert answer.status_code == 200, answer.text
        assert answer.json()["loaded"] is True
        return video.backend._load_token

    first = load(load_token = "tab-1")
    assert load(load_token = "tab-2") == first
    assert media_load_ids.current_id("video", video.backend) == "tab-2"
    assert load(memory_mode = "low_vram") == first + 1
    video.backend.broken = True
    assert (
        video.client.post("/api/inference/video/generate", json = {"prompt": "a cat"}).status_code
        == 200
    )
    assert video.routes._wait_terminal(video.client)["phase"] == "failed"
    assert load(memory_mode = "low_vram") == first + 2


@pytest.mark.parametrize(
    "name, picked, companion",
    [
        ("wan2.2-t2v-a14b", "HighNoise/wan-high_noise.gguf", "LowNoise/wan-low_noise.gguf"),
        ("wan2.2-t2v-a14b", "LowNoise/wan-low_noise.gguf", "HighNoise/wan-high_noise.gguf"),
        ("minimax-h3", "minimax_h3_fl2va-Q4_K_M.gguf", "qwen3vl_32b_minimax_h3-Q4_K_M.gguf"),
        ("minimax-h3", "minimax_h3_fl2va-Q4_K_M.gguf", H3_VIDEO_VAE),
        ("minimax-h3", "minimax_h3_fl2va-Q4_K_M.gguf", H3_AUDIO_VAE),
        *(("ltx-2.5", LTX25_SINGLE_DIT, companion) for companion in LTX25_SINGLE_COMPANIONS),
    ],
)
def test_a_changed_file_beside_the_video_checkpoint_loads(
    video, monkeypatch, tmp_path, name, picked, companion
):
    monkeypatch.setattr(
        video.backend, "validate_load_request", lambda *_a, **_k: detect_video_family("", name)
    )
    monkeypatch.setattr(video.routes.video_module, "h3_gguf_host_shortfall", lambda *_a, **_k: None)
    monkeypatch.setattr(video_cpu_host, "cpu_video_host_capacity_mib", lambda *_a, **_k: 1 << 30)
    for file in (picked, companion):
        (tmp_path / file).parent.mkdir(parents = True, exist_ok = True)
        (tmp_path / file).write_bytes(b"one")

    def load():
        body = {"model_path": str(tmp_path), "gguf_filename": picked}
        answer = video.client.post("/api/inference/video/load", json = body)
        assert answer.status_code == 200, answer.text
        return video.backend._load_token

    first = load()
    (tmp_path / "another-model.gguf").write_bytes(b"one")
    assert load() == first
    (tmp_path / companion).write_bytes(b"three")
    assert load() == first + 1
    (tmp_path / companion).unlink()
    assert load() == first + 2
    assert load() == first + 2
    (tmp_path / companion).write_bytes(b"three")
    assert load() == first + 3


class _Pool:
    def __init__(self, back):
        self.back = back

    def lost_a_server(self):
        return self.back


@pytest.mark.parametrize("name", ["_card_replica_pool", "_replicas"])
@pytest.mark.parametrize("back, loads", [(True, 2), (False, 1)])
def test_a_lost_second_server_loads_again_once_it_could_start(client, engine, name, back, loads):  # noqa: F811
    _load(client)
    setattr(engine, name, _Pool(back))
    _load(client)
    assert engine._load_token == loads


@pytest.mark.parametrize(
    "free, util, hooks, loads",
    [
        (15_000, 0.0, False, 2),
        (3_200, 0.0, False, 1),
        (15_000, 95.0, False, 1),
        (15_000, 0.0, True, 1),
    ],
    ids = ["free again", "still full", "still computing", "never copied"],
)
@pytest.mark.parametrize("fallback", [False, True])
def test_a_lost_copy_loads_again_once_the_second_card_is_free(  # noqa: F811
    client, engine, monkeypatch, free, util, hooks, loads, fallback
):
    _load(client)
    pipe = engine._state.pipe = type("Pipe", (), {})()
    dit = _Dit()
    if hooks:
        dit.proj.register_forward_hook(lambda _m, _i, o: o + 0)
    router = mg.CfgParallelRouter(dit, primary = "cpu", secondary = "cpu")
    router.automatic_idle_only = True
    room = [3_200]
    monkeypatch.setattr(mg, "_reusable_free_total_mib", lambda _card: (room[0], 15_360))
    monkeypatch.setattr(mg, "_smi_util_pct", lambda _ordinal: 0.0)
    dit.forward = router
    monkeypatch.setitem(mg._CFG_ROUTERS, pipe, router)
    if fallback:  # a real load sets one: it takes the router off after the picture
        assert mg.set_cfg_parallel_fallback(pipe, lambda _pipe: "not armed")
    _load(client)
    assert engine._load_token == 1
    _cfg_loop(dit, torch.randn(2, 4), steps = 2)
    mg.end_cfg_render(pipe)
    assert (pipe in mg._CFG_ROUTERS) is not fallback
    assert "no longer idle" in router.disabled_reason or hooks, router.disabled_reason
    room[0] = free
    monkeypatch.setattr(mg, "_smi_util_pct", lambda _ordinal: util)
    _load(client)
    assert engine._load_token == loads


@pytest.mark.parametrize(
    "error, free, back",
    [
        (torch.cuda.OutOfMemoryError("CUDA out of memory"), 900, False),
        (torch.cuda.OutOfMemoryError("CUDA out of memory"), 15_000, True),
        (RuntimeError("no kernel"), 900, True),
    ],
    ids = ["out of memory, still full", "out of memory, free again", "another reason"],
)
def test_a_copy_that_ran_out_of_memory_waits_for_room(monkeypatch, error, free, back):
    def copy():
        raise error

    pipe = type("Pipe", (), {})()
    dit = _Dit()
    router = mg.CfgParallelRouter(dit, primary = "cpu", secondary = "cpu", replica_factory = copy)
    room = [15_000]
    monkeypatch.setattr(mg, "_reusable_free_total_mib", lambda _card: (room[0], 15_360))
    dit.forward = router
    monkeypatch.setitem(mg._CFG_ROUTERS, pipe, router)
    _cfg_loop(dit, torch.randn(2, 4), steps = 2)
    assert str(error) in router.disabled_reason
    mg.uninstall_cfg_parallel(pipe)
    room[0] = free
    assert mg.lost_card_is_back(pipe) is back


@pytest.mark.parametrize("edit", [False, True])
def test_a_failed_split_on_the_second_card_loads_again(client, engine, monkeypatch, edit):  # noqa: F811
    monkeypatch.setenv(sp.SP_ENV, "force")
    _load(client)
    model = _model()

    def copy():
        replica = mg.build_replica(model, torch.device("cpu"))

        def lost(*_args, **_kwargs):
            raise RuntimeError("card lost")

        replica.blocks[1].forward = lost
        return replica

    router, _ = _router(model, copy)
    if edit:
        router._edit_split_failed(RuntimeError("card lost"))
    else:
        _loop(model)
        assert "card lost" in router.sequence_split_off
    _load(client)
    assert engine._load_token == 2


FP8 = "unsloth/Z-Image-Turbo-FP8"
OFFICIAL, MIRROR = "Tongyi-MAI/Z-Image-Turbo", "unsloth/Z-Image-Turbo"


def _named(client, engine, name, **more):  # noqa: F811
    engine.validate_load_request = lambda *_args, **_kwargs: FAMILY
    answer = _post_load(client, model_path = name, **more)
    assert answer.status_code == 200, answer.text
    return engine._load_token, engine._state


@pytest.mark.parametrize("names", list(itertools.permutations([FP8, OFFICIAL, MIRROR])), ids = str)
def test_a_model_is_the_same_under_each_of_its_names(client, engine, names):  # noqa: F811
    for name in names:
        token, state = _named(client, engine, name)
        assert token == 1
        shown = state.display_repo_id or state.repo_id
        assert shown == name, "the row that was picked has to be the loaded one"
    assert _named(client, engine, names[0])[1].display_repo_id in (None, names[0])


def test_what_the_page_always_sends_is_no_other_setting(client, engine):  # noqa: F811
    assert _named(client, engine, FP8)[0] == 1
    page = {"model_kind": "pipeline", "cpu_offload": False, "int8_attention": "auto"}
    assert _named(client, engine, MIRROR, **page)[0] == 1
    assert _named(client, engine, MIRROR, **{**page, "int8_attention": "off"})[0] == 2


def test_another_model_or_precision_loads(client, engine):  # noqa: F811
    _named(client, engine, FP8)
    assert _named(client, engine, OFFICIAL, transformer_quant = "none")[0] == 2
    assert _named(client, engine, "unsloth/Qwen-Image-FP8", transformer_quant = "none")[0] == 3


def test_the_copy_of_the_other_name_is_no_changed_file(client, engine, monkeypatch):  # noqa: F811
    here = {MIRROR: ("mirror",)}
    monkeypatch.setattr(same_media_load, "_on_disk", lambda name, *_rest: here.get(name))
    assert _named(client, engine, FP8)[0] == 1
    assert _named(client, engine, MIRROR)[0] == 1
    here[MIRROR] = ("another download",)
    assert _named(client, engine, MIRROR)[0] == 2


def test_a_new_download_of_either_copy_loads_again(client, engine, monkeypatch):  # noqa: F811
    here = {OFFICIAL: ("official",), MIRROR: ("mirror",)}
    monkeypatch.setattr(same_media_load, "_on_disk", lambda name, *_rest: here.get(name))
    assert _named(client, engine, MIRROR)[0] == 1
    assert _named(client, engine, OFFICIAL)[0] == 1
    here[MIRROR] = ("new mirror",)
    assert _named(client, engine, MIRROR)[0] == 2
    here[OFFICIAL] = ("new official",)
    assert _named(client, engine, FP8)[0] == 3


def test_a_lower_case_official_name_reads_both_copies_too(client, engine, monkeypatch):  # noqa: F811
    here = {"unsloth/sdxl-turbo": ("mirror",)}
    monkeypatch.setattr(same_media_load, "_on_disk", lambda name, *_rest: here.get(name))
    assert _named(client, engine, "unsloth/sdxl-turbo")[0] == 1
    assert _named(client, engine, "stabilityai/sdxl-turbo")[0] == 1


def test_two_names_of_one_folder_stay_two_loads(tmp_path):
    def key(shown):
        request = DiffusionLoadRequest(model_path = str(tmp_path), display_repo_id = shown)
        return same_media_load.load_key(request, None).request

    assert key("a/one") != key("a/two") and key("a/one") == key("a/one")


def test_ltx23_fp8_file_and_the_full_model_stay_two_loads():
    family = detect_video_family("Lightricks/LTX-2.3")

    def key(name):
        return same_media_load.load_key(
            VideoLoadRequest(model_path = name), None, None, family
        ).request

    assert key("unsloth/LTX-2.3-FP8") != key("Lightricks/LTX-2.3")
    assert key("unsloth/MiniMax-H3-FP8") == key("MiniMaxAI/MiniMax-H3")


def test_the_other_name_unloads_nothing(client, engine):  # noqa: F811
    assert _named(client, engine, FP8)[0] == 1
    engine.answer = {**engine.answer, "display_repo_id": FP8}
    answer = _post_load(client, model_path = MIRROR).json()
    assert engine._load_token == 1 and answer["evicted"] == []
    engine.answer = {**engine.answer, "repo_id": "Qwen/Qwen-Image", "display_repo_id": None}
    assert _post_load(client, model_path = MIRROR).json()["evicted"] == ["Qwen/Qwen-Image"]
