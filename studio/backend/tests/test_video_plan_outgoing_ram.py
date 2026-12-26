# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Before a video load unloads the chat or image model, the RAM they are about to give back counts: MiniMax-H3 on a
32 GB PC was refused for it (24 GB card: 25.8 GB free wanted), and other video plans ordered files no load opens."""

from __future__ import annotations

import sys
import types

import psutil
import pytest

torch = pytest.importorskip("torch")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from auth.authentication import authenticated_via_api_key, get_current_subject  # noqa: E402
from core.inference import diffusion_memory as dm  # noqa: E402
from core.inference import gpu_arbiter as arb  # noqa: E402
from core.inference import gpu_residency as residency  # noqa: E402
from core.inference import model_slots  # noqa: E402
from core.inference import video as v  # noqa: E402
from core.inference import video_minimax_h3 as vmh3  # noqa: E402
from core.inference.diffusion_device import DiffusionDeviceTarget  # noqa: E402
from core.inference.video_families import _FAMILIES  # noqa: E402

GB = 1_000_000_000
GIB = 1024
H3 = {"model_path": "MiniMaxAI/MiniMax-H3", "model_kind": "pipeline"}
HOSTED_INT8 = next(f for f in _FAMILIES if getattr(f, "native_offload_from_hosted_int8", False))
HUNYUAN = next(f for f in _FAMILIES if f.name == "hunyuanvideo-1.5")
CARD = DiffusionDeviceTarget(
    device = "cuda",
    dtype = torch.bfloat16,
    backend = "cuda",
    vendor = "nvidia",
    supports_model_cpu_offload = True,
    supports_default_torch_compile = True,
    supports_pinned_transfer = True,
    ordinal = 0,
)


def _pipe(gib, **extra):
    """A loaded pipeline with ``gib`` offloaded to RAM (address space only: nothing is written)."""
    module = torch.nn.Module()
    weight = torch.empty(int(gib * 2**30), dtype = torch.uint8)
    module.weight = torch.nn.Parameter(weight, requires_grad = False)
    return types.SimpleNamespace(components = {"transformer": module}, **extra)


def _server(pid):
    return types.SimpleNamespace(_process = types.SimpleNamespace(pid = pid))


@pytest.fixture
def pc(monkeypatch):
    """An RTX 3090 in a 32 GB Linux PC with 19 GB of RAM free. ``private``: {server pid: GiB only it holds}."""
    from routes import inference as routes
    from utils import host_memory

    state = types.SimpleNamespace(
        free = 19.0, mode = "off", private = {}, chat = None, image = None, video = None, idle = 0
    )
    state.evicted = []
    for name in ("UNSLOTH_H3_PRELOAD_HOST_RAM_CHECK", "UNSLOTH_H3_HOST_RELEASED_FLOOR"):
        monkeypatch.delenv(name, raising = False)
    patch = monkeypatch.setattr
    memory = dm.DeviceMemory("cuda", "cuda", "discrete_vram", 23 * GIB, 24 * GIB)
    patch(v, "resolve_diffusion_device_target", lambda *_a, **_k: CARD)
    patch("core.inference.diffusion_device.resolve_diffusion_device_target", lambda *_a, **_k: CARD)
    for module in (v, dm):
        patch(module, "snapshot_device_memory", lambda _t: memory)
    patch(vmh3.platform, "system", lambda: "Linux")
    patch(sys, "platform", "linux")
    patch(v, "_h3_load_schemes", lambda *_a, **_k: ("int8", "int8"))
    patch(v, "h3_fp16_host_shortfall", lambda *_a, **_k: None)
    patch(v, "refuse_video_cpu_host_ram", lambda *_a, **_k: None)
    patch(torch.cuda, "mem_get_info", lambda *_a: (23 << 30, 24 << 30))
    patch(host_memory, "cgroup_memory_budgets", lambda *_a, **_k: [])
    ram = lambda: types.SimpleNamespace(total = int(33.4 * GB), available = int(state.free * GB))
    patch(psutil, "virtual_memory", ram)
    patch(vmh3, "_proc_status_kb", lambda _f: {"RssAnon": 500_000, "RssShmem": 0})
    patch(dm, "_torch_is_rocm", lambda _t: False)
    patch(dm, "_idle_pinned_pool_mib", lambda: state.idle * GIB)

    def engine(owner):
        pipe = state.image if owner == arb.DIFFUSION else state.video
        return pipe and types.SimpleNamespace(_state = types.SimpleNamespace(pipe = pipe))

    patch(residency, "_media_engine", engine)
    patch("utils.multi_model_settings.get_multi_model_mode", lambda: state.mode)
    patch(routes, "get_llama_cpp_backend", lambda: state.chat)
    patch(routes, "_peek_inference_backend", lambda: None)
    patch(model_slots, "slots", [])
    patch(vmh3, "_LIVE_SLOTS", [])
    pid = lambda server: getattr(getattr(server, "_process", None), "pid", None)
    patch(residency, "_private_host_mib", lambda s: state.private.get(pid(s), 0) * GIB)

    def evict_chat():
        state.evicted.append("chat")
        state.free += state.private.pop(pid(state.chat)) * 2**30 / GB
        state.chat = None

    patch(arb, "_residents", {})
    patch(arb, "_owner", None)
    monkeypatch.setitem(arb._EVICTORS, arb.CHAT, evict_chat)
    return state


def _chat(pc, gib):
    pc.chat, pc.private[77] = _server(77), gib
    arb._residents[arb.CHAT] = None
    arb._owner = arb.CHAT


def _image(pc, pipe):
    pc.image = pipe
    arb._residents[arb.DIFFUSION] = None
    arb._owner = arb.DIFFUSION


@pytest.fixture
def client(pc, monkeypatch):
    """The real routes, arbiter and video backend; only the worker's loading itself is left out."""
    pytest.importorskip("diffusers")
    import routes.video as video_routes

    backend = v.VideoBackend()
    monkeypatch.setattr(v, "get_video_backend", lambda: backend)
    monkeypatch.setattr(v, "refuse_without_guardrail_access", lambda *_a, **_k: None)
    monkeypatch.setattr(v, "auto_cuda_ordinal_for_load", lambda *_a, **_k: 0)
    monkeypatch.setattr(v.VideoBackend, "_run_load", lambda *_a, **_k: None)
    empty = {"repo_id": H3["model_path"], "entries": []}
    sizes = dict.fromkeys(("total_bytes", "cached_bytes", "download_bytes"), 0)
    monkeypatch.setattr(backend, "download_plan", lambda *_a, **_k: {**empty, **sizes})

    async def first_card(*_a, **_k):
        return 0

    monkeypatch.setattr(video_routes, "_selected_gpu_ordinal", first_card)
    monkeypatch.setattr(video_routes, "_training_is_active", lambda: False)
    monkeypatch.setattr(video_routes, "_guard_video_load_against_training", lambda: None)
    speech = "core.inference.diffusion_compat.assert_pick_is_not_speech"
    monkeypatch.setattr(speech, lambda *_a, **_k: None)
    app = FastAPI()
    app.include_router(video_routes.router, prefix = "/api/inference")
    app.dependency_overrides[get_current_subject] = lambda: "u"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    return TestClient(app)


def _ask(client, route):
    response = client.post(f"/api/inference/video/{route}", json = H3)
    return response.status_code, str(response.json().get("detail", ""))


def test_both_routes_take_h3_when_the_chat_model_gives_enough_back(pc, client):
    for route in ("download-plan", "load"):
        status, why = _ask(client, route)
        assert status == 409 and "19.5 GB of 33.4 GB is free" in why
        assert "unload other models" in why
    _chat(pc, 8)
    assert _ask(client, "download-plan")[0] == 200 and not pc.evicted
    status, why = _ask(client, "load")
    assert status == 200, why
    # begin_load repeated the check after the unload, with the RAM really free then.
    assert pc.evicted == ["chat"]


def test_a_refused_load_leaves_the_chat_model_loaded(pc, client):
    _chat(pc, 5)  # 19.5 and 5.4 make 24.9 of the 25.8 GB
    for route in ("download-plan", "load"):
        status, why = _ask(client, route)
        assert status == 409 and "24.9 GB of 33.4 GB would be free once Studio unloads" in why
        assert "unload other models" not in why
    assert not pc.evicted and pc.chat is not None


def test_a_little_less_ram_after_the_unload_does_not_refuse_the_load(pc, client, monkeypatch):
    """Chat and video both loaded (the setting was changed to Off since): the video model still counts afterwards."""
    pc.free, pc.private[79] = 18.2, 3
    pc.video = _pipe(0, _unsloth_ltx25_encoder = _server(79))
    arb._residents[arb.VIDEO] = None
    _chat(pc, 4)
    evict = arb._EVICTORS[arb.CHAT]

    def evict_while_another_program_grows():
        evict()
        pc.free -= 0.3

    monkeypatch.setitem(arb._EVICTORS, arb.CHAT, evict_while_another_program_grows)
    status, why = _ask(client, "load")
    assert status == 200 and pc.evicted == ["chat"], (why, pc.evicted)


def test_an_image_load_is_not_promised_the_encoder_of_a_video_model_it_keeps(pc):
    pc.private.update({79: 4, 80: 5})
    pc.video = _pipe(0, _unsloth_ltx25_encoder = _server(79))
    vmh3._LIVE_SLOTS.append(types.SimpleNamespace(_server = _server(80)))
    assert residency.outgoing_host_mib() == 5 * GIB
    arb._residents[arb.VIDEO] = None
    arb._owner = arb.VIDEO
    assert residency.outgoing_host_mib() == 9 * GIB


@pytest.mark.parametrize("mode", ["fit", "always"])
def test_a_chat_model_that_may_stay_loaded_is_not_counted(pc, client, mode):
    _chat(pc, 12)
    pc.mode = mode
    assert _ask(client, "download-plan")[0] == 409
    assert _ask(client, "load")[0] == 409
    assert not pc.evicted


def test_a_chat_model_the_load_must_keep_is_never_unloaded(pc, client, monkeypatch):
    from core.inference import ensure_model

    _chat(pc, 12)
    monkeypatch.setattr(ensure_model, "current_load_policy", lambda: ensure_model.LoadPolicy.NEVER)
    assert _ask(client, "load")[0] >= 400 and not pc.evicted


def test_another_accounts_generation_is_never_cut_off(pc, client, monkeypatch):
    _chat(pc, 12)
    monkeypatch.setattr(arb, "other_accounts_active", lambda _me: 1)
    status, _why = _ask(client, "load")
    assert status == 409 and not pc.evicted


def test_an_image_models_own_ram_is_not_counted_twice(pc):
    # Page-locked or not, it is in this process's RSS, which the check adds anyway.
    _image(pc, _pipe(8))
    assert residency.outgoing_server_host_bytes() == 0


def _routed(worker):
    """``worker`` as automatic MLX routing offers it, once it serves the load."""
    from core.inference.mlx_diffusion_routing import RoutedMlxEngine

    routed = RoutedMlxEngine(lambda: types.SimpleNamespace(_state = None), lambda: worker)
    routed._diffusers_ours = True
    return routed


@pytest.mark.parametrize("offered", [lambda worker: worker, _routed])
def test_an_image_model_in_the_worker_process_counts_like_one_in_this_process(
    pc, monkeypatch, offered
):
    class Worker:
        _state = types.SimpleNamespace()

        def worker_memory(self, ordinal = None):
            return {"host_mib": 8 * GIB}

    pc.idle = 1
    engine = offered(Worker())
    monkeypatch.setattr(
        residency, "_media_engine", lambda owner: engine if owner == arb.DIFFUSION else None
    )
    assert residency.media_load_frees_host_mib() == 0
    _image(pc, None)
    assert residency.media_load_frees_host_mib() == 8 * GIB
    # The staging pool taken off for a video caller is this process' own, not the worker's.
    assert residency.outgoing_host_mib(_pipe(1), owner = "video") == 8 * GIB
    # This process' RSS does not show it.
    assert residency.outgoing_server_host_bytes() == 8 << 30
    pc.mode = "fit"
    assert residency.media_load_frees_host_mib() == 0
    assert residency.outgoing_host_mib(owner = "video") == 0
    assert residency.outgoing_server_host_bytes() == 0


def test_a_container_limit_caps_what_comes_back(pc, monkeypatch):
    from utils import host_memory

    monkeypatch.setattr(host_memory, "cgroup_headroom_mib", lambda _b: 10 * GIB)
    monkeypatch.setattr(host_memory, "cgroup_limit_mib", lambda _b: 30 * GIB)
    pc.free = 60.0
    own = 500_000 * 1024
    assert vmh3.h3_host_capacity_bytes() == (10 << 30) + own
    assert vmh3.h3_host_capacity_bytes(4 << 30) == (14 << 30) + own
    assert vmh3.h3_host_capacity_bytes(90 << 30) == 30 << 30


def test_every_server_that_ends_counts_once(pc):
    pc.private.update({77: 2, 78: 3, 79: 4, 80: 5})
    _chat(pc, 2)
    model_slots.slots.append(types.SimpleNamespace(llama = _server(78), orchestrator = _server(77)))
    pc.video = _pipe(0, _unsloth_ltx25_encoder = _server(79))
    vmh3._LIVE_SLOTS.append(types.SimpleNamespace(_server = _server(80)))
    assert residency.outgoing_server_host_bytes() == 14 << 30
    pc.mode = "fit"
    assert residency.outgoing_server_host_bytes() == 9 << 30


def _planned(monkeypatch, fam, *, quant, scheme):
    monkeypatch.setattr(v, "_video_auto_denoiser_scheme", lambda *_a, **_k: scheme)
    return v.VideoBackend()._video_planned_auto_denoiser_scheme(
        fam,
        base = fam.base_repo,
        kind = "pipeline",
        transformer_quant = quant,
        speed_mode = None,
        before_eviction = True,
    )


def test_a_streamed_fp8_video_plan_counts_the_loaded_models(pc, monkeypatch):
    """The FP8 file streams from page-locked RAM: with too little free the plan orders the full-size shards."""
    small = dm.DeviceMemory("cuda", "cuda", "discrete_vram", 15 * GIB, 16 * GIB)
    for module in (v, dm):
        monkeypatch.setattr(module, "snapshot_device_memory", lambda _t: small)
        monkeypatch.setattr(
            module, "settled_snapshot_device_memory", lambda _t: small, raising = False
        )
    monkeypatch.setattr(v, "select_transformer_quant_scheme", lambda _t, scheme, **_k: scheme)
    monkeypatch.setattr(v, "_evictable_before_video_load_mib", lambda _t: 0)
    monkeypatch.setattr(dm, "_installed_torchao_version", lambda: (0, 18))
    monkeypatch.setattr(dm, "_installed_diffusers_version", lambda: (0, 42))
    monkeypatch.setattr(dm, "is_rocm_torch", lambda _t: False)
    monkeypatch.setattr(dm, "_partial_denoiser_pin_supported", lambda *_a: False)
    monkeypatch.setattr(dm, "torchao_stream_staged", lambda *_a: False)
    monkeypatch.setattr(dm, "_pinned_memory_capped", lambda: False)
    monkeypatch.setattr(dm, "_host_ram_capacity_mib", lambda: 64 * GIB)
    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: 10 * GIB)
    monkeypatch.setattr(dm, "_cgroup_memory_limit_mib", lambda: None)
    monkeypatch.setattr(dm, "_locked_host_mib", lambda: 0)
    monkeypatch.delenv(dm.GROUP_OFFLOAD_PIN_ENV, raising = False)
    plan = lambda: _planned(monkeypatch, HUNYUAN, quant = "fp8", scheme = "fp8")
    assert plan() == v.DENOISER_SEED_DECLINED
    _chat(pc, 30)
    assert plan() == "fp8"
    pc.mode = "fit"
    assert plan() == v.DENOISER_SEED_DECLINED


def test_the_dense_or_int8_choice_counts_them_too(pc, monkeypatch):
    from core.inference import diffusion_small_host as small_host

    monkeypatch.setattr(small_host, "host_ram_check_disabled", lambda: False)
    monkeypatch.setattr(small_host, "host_ram_mib", lambda: (256 * GIB, 60 * GIB))
    monkeypatch.setattr(v, "_video_fp16_card_hosted_int8", lambda *_a: True)
    assert v._video_fp16_card_hosted_pick(HOSTED_INT8, "auto", CARD) == "int8"
    assert v._video_fp16_card_hosted_pick(HOSTED_INT8, "auto", CARD, None, 180 * GIB) is None
    assert v._auto_dense_load_exceeds_host_ram(HOSTED_INT8, "int8")
    assert not v._auto_dense_load_exceeds_host_ram(HOSTED_INT8, "int8", 180 * GIB)


def test_the_shared_pool_is_counted_once_and_the_video_models_own_server_too(pc):
    backend = v.VideoBackend()
    pc.idle = 3
    _image(pc, _pipe(8))
    pc.private[79] = 4
    pc.video = _pipe(2, _unsloth_ltx25_encoder = _server(79))
    assert backend._outgoing_host_mib(True) == (8 + 3 + 4) * GIB
    backend._state = types.SimpleNamespace(pipe = pc.video)
    assert backend._outgoing_host_mib(True) == (2 + 8 + 3 + 4) * GIB
    # The load asks after the image model is gone, before it replaces the video model.
    assert backend._outgoing_host_mib(False) == (2 + 3 + 4) * GIB


def test_the_model_list_counts_what_the_load_gets_back(pc, client):
    """/api/system tells the image and video lists how much RAM a load picked now frees, so they agree with it."""
    frees = residency.media_load_frees_host_mib
    assert frees() == 0
    _chat(pc, 8)
    assert frees() == 8 * GIB
    # The list wants 26 GiB for this card: 17.7 free and 8 back are not enough, though the load takes it.
    pc.private[77] = 9
    row = next(r for r in vmh3.h3_diffusers_fit_tiers(nvidia = True) if r["gpu_gb"] == 22.0)
    assert pc.free * GB / 2**30 < row["system_ram_gb"]
    assert pc.free * GB / 2**30 + frees() / GIB >= row["system_ram_gb"]
    assert _ask(client, "load")[0] == 200
    assert frees() == 0


@pytest.mark.parametrize("mode", ["fit", "always"])
def test_the_model_list_counts_nothing_that_may_stay(pc, mode):
    pc.idle = 1
    _chat(pc, 8)
    _image(pc, _pipe(3))
    assert residency.media_load_frees_host_mib() == (8 + 3 + 1) * GIB
    pc.mode = mode
    assert residency.media_load_frees_host_mib() == 0


@pytest.mark.parametrize("module", ["diffusion", "video"])
def test_an_unload_waits_for_a_poll_that_still_holds_the_weights(module):
    """A poll sizing the model when it is unloaded kept its VRAM reserved: empty_cache() ran before it let go."""
    import inspect

    from core.inference import diffusion as d

    unload = (
        d.DiffusionBackend._unload_locked
        if module == "diffusion"
        else v.VideoBackend._teardown_state_locked
    )
    source = inspect.getsource(unload)
    freed = source.rindex("clear_gpu_cache()\n        ")
    assert source.rindex("del state") < source.rindex("wait_for_sizing()") < freed


def test_waiting_for_a_poll_lasts_until_it_let_go(pc, monkeypatch):
    import threading

    sizing, let_go, waited = threading.Event(), threading.Event(), threading.Event()
    monkeypatch.setattr(
        residency, "_media_load_frees_host_mib", lambda: (sizing.set(), let_go.wait(10), 0)[-1]
    )
    poll = threading.Thread(target = residency.media_load_frees_host_mib)
    unload = threading.Thread(target = lambda: (residency.wait_for_sizing(), waited.set()))
    poll.start()
    assert sizing.wait(10)
    unload.start()
    assert not waited.wait(0.2)
    let_go.set()
    assert waited.wait(10)
    poll.join()
    unload.join()
