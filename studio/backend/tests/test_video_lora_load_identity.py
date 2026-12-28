# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from dataclasses import fields
import os
import sys
import types

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

sys.path.insert(0, os.path.dirname(__file__))

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("diffusers")
from safetensors.torch import save_file  # noqa: E402

from auth.authentication import authenticated_via_api_key, get_current_subject  # noqa: E402
from core.inference import (  # noqa: E402
    diffusion_compat,
    diffusion_device,
    diffusion_small_host,
    gpu_arbiter,
    media_load_ids,
    same_media_load,
    video as vid,
    video_gallery,
    video_lora,
)
from core.inference.video_families import VIDEO_MODEL_CHANGED_MSG, detect_video_family  # noqa: E402
from routes.video import router as video_router  # noqa: E402
from test_video_lora_side_branch import D, H3, _net  # noqa: E402
from test_video_lora_strength_in_place import NAMES, _fresh, _off, _out  # noqa: E402


def _make_lora_file(tmp_path, filename: str, rank: int, seed: int) -> str:
    gen = torch.Generator().manual_seed(seed)
    state = {}
    for part in NAMES:
        at = f"transformer_blocks.0.attn.{part}"
        state[f"{at}.lora_A.weight"] = torch.randn(rank, D, generator = gen) * 0.1
        state[f"{at}.lora_B.weight"] = torch.randn(48, rank, generator = gen) * 0.1
    path = tmp_path / filename
    save_file(state, str(path))
    return str(path)


def _h3_load_state(pipe, fam, repo_id: str) -> vid._VideoLoadState:
    defaults = {f.name: None for f in fields(vid._VideoLoadState) if f.init}
    defaults.update(
        pipe = pipe,
        family = fam,
        repo_id = repo_id,
        base_repo = fam.base_repo,
        device = "cpu",
        dtype = "bfloat16",
        kind = "pipeline",
        engine = "diffusers",
        h3_task = "fl2va",
        offload_policy = "none",
        vae_tiling = True,
        memory_mode = "auto",
        speed_mode = "off",
        speed_optims = (),
        transformer_quant = "int8",
        text_encoder_quant = "int8",
        denoiser_streamed = True,
        h3_residency = None,
    )
    return vid._VideoLoadState(**defaults)


@pytest.fixture
def h3_route_env(monkeypatch, tmp_path):
    media_load_ids._reset_for_tests()
    monkeypatch.setenv("UNSLOTH_DIFFUSION_NO_MIRROR", "1")
    monkeypatch.setattr(diffusion_small_host, "host_ram_mib", lambda *_a: (64_000, 32_000))
    monkeypatch.setattr(same_media_load, "_others_mib", lambda _ordinal: None)

    lora_paths = {
        "one": _make_lora_file(tmp_path, "one.safetensors", rank = 4, seed = 11),
        "two": _make_lora_file(tmp_path, "two.safetensors", rank = 8, seed = 23),
        "turbo": _make_lora_file(
            tmp_path, "pika_h3_flex_turbo_4step_fl2va.safetensors", rank = 4, seed = 37
        ),
    }

    monkeypatch.setattr(
        video_lora,
        "resolve",
        lambda specs, **_k: tuple((i, lora_paths[i], float(w), None) for i, w in specs if float(w)),
    )
    monkeypatch.setattr(video_lora, "refuse_unusable_loras", lambda *a, **k: None)
    monkeypatch.setattr(video_lora, "check_families", lambda *a, **k: None)
    monkeypatch.setattr(video_lora, "planned_side_branch_quant", lambda *a, **k: "int8")

    fam = detect_video_family(H3)
    backend = vid.VideoBackend()
    full_loads: list[int] = []

    monkeypatch.setattr(backend, "validate_load_request", lambda *a, **k: fam)
    monkeypatch.setattr(vid, "refuse_without_guardrail_access", lambda *a, **k: None)
    monkeypatch.setattr(vid, "assert_video_precision_available", lambda *a, **k: None)
    monkeypatch.setattr(vid, "_assert_pick_is_not_speech", lambda *a, **k: None)
    monkeypatch.setattr(diffusion_compat, "assert_pick_is_not_speech", lambda *a, **k: None)
    monkeypatch.setattr(vid, "auto_cuda_ordinal_for_load", lambda: 0)

    real_run_load = backend._run_load

    def _fake_full_load(**kwargs):
        token = kwargs.get("_load_token")
        specs = video_lora.active_specs(kwargs.get("loras"))
        baked = video_lora.resolve(specs) if specs else ()
        files = [(entry[1], entry[2]) for entry in baked]
        net = _net()
        if files:
            video_lora.attach_side_branch_(net, files, family = H3)
        pipe = types.SimpleNamespace(transformer = net)
        if files:
            video_lora.mark_baked(pipe, tuple(e[:3] for e in baked), specs)
            source = video_lora.side_branch_source(
                kwargs.get("_lora_request"), specs, [e[1] for e in baked]
            )
            setattr(pipe, video_lora.SIDE_BRANCH_SOURCE_ATTR, source)
        full_loads.append(token)
        with backend._lock:
            backend._state = _h3_load_state(pipe, fam, kwargs["repo_id"])
            if backend._load_token == token:
                backend._loading = None

    class _StopForFakeFullLoad(BaseException):
        pass

    def _intercept_full_load(*_a, **_k):
        raise _StopForFakeFullLoad()

    monkeypatch.setattr(vid.VideoBackend, "_te_prequant_sources", _intercept_full_load)

    def _run_load_wrapper(_self, **kwargs):
        try:
            real_run_load(**kwargs)
        except _StopForFakeFullLoad:
            _fake_full_load(**kwargs)

    monkeypatch.setattr(backend, "_run_load", types.MethodType(_run_load_wrapper, backend))
    monkeypatch.setattr(
        vid,
        "account_thread",
        lambda target, kwargs, daemon: types.SimpleNamespace(start = lambda: target(**kwargs)),
    )

    monkeypatch.setattr(vid, "get_video_backend", lambda: backend)
    monkeypatch.setattr(gpu_arbiter, "_owner", None)
    monkeypatch.setitem(gpu_arbiter._EVICTORS, gpu_arbiter.CHAT, lambda: None)
    monkeypatch.setitem(gpu_arbiter._EVICTORS, gpu_arbiter.DIFFUSION, lambda: None)
    monkeypatch.setitem(gpu_arbiter._EVICTORS, gpu_arbiter.VIDEO, lambda: None)
    monkeypatch.setattr(
        diffusion_device,
        "resolve_diffusion_device_target",
        lambda: types.SimpleNamespace(device = "cpu"),
    )
    monkeypatch.setattr(video_gallery, "gallery_dir", lambda: tmp_path)

    app = FastAPI()
    app.include_router(video_router, prefix = "/api/inference")
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    client = TestClient(app)
    yield types.SimpleNamespace(
        client = client,
        backend = backend,
        full_loads = full_loads,
        lora_paths = lora_paths,
    )
    media_load_ids._reset_for_tests()


def test_in_place_lora_swap_and_strength_update_load_id_and_unload(h3_route_env):
    client = h3_route_env.client
    backend = h3_route_env.backend
    lora_paths = h3_route_env.lora_paths

    r1 = client.post(
        "/api/inference/video/load",
        json = {
            "model_path": H3,
            "load_token": "t1",
            "loras": [{"id": "one", "weight": 1.0}],
        },
    )
    assert r1.status_code == 200, r1.text
    assert len(h3_route_env.full_loads) == 1
    s1 = client.get("/api/inference/video/status").json()
    assert (s1["load_id"], s1["resident_load_id"]) == ("t1", "t1")
    assert s1["baked_loras"] == ["one"]

    # Swap in place (#27554) to LoRA "two" under load_token "t2".
    r2 = client.post(
        "/api/inference/video/load",
        json = {
            "model_path": H3,
            "load_token": "t2",
            "loras": [{"id": "two", "weight": 0.7}],
        },
    )
    assert r2.status_code == 200, r2.text
    assert len(h3_route_env.full_loads) == 1
    assert all(
        torch.equal(a, b)
        for a, b in zip(
            _out(backend._state.pipe.transformer),
            _out(_fresh([(lora_paths["two"], 0.7)])),
        )
    )
    s2 = client.get("/api/inference/video/status").json()
    assert s2["baked_loras"] == ["two"]
    assert (s2["load_id"], s2["resident_load_id"]) == ("t2", "t2")

    # Stale unload naming superseded "t1" must NOT tear down "t2"'s live model.
    u_stale_1 = client.post("/api/inference/video/unload", json = {"expected_load_id": "t1"})
    assert u_stale_1.status_code == 200, u_stale_1.text
    assert u_stale_1.json() == {"unloaded": False, "outcome": "superseded"}
    assert backend._state is not None

    # Rescale strength in place (#25916) on LoRA "two" under load_token "t3".
    r3 = client.post(
        "/api/inference/video/load",
        json = {
            "model_path": H3,
            "load_token": "t3",
            "loras": [{"id": "two", "weight": 0.35}],
        },
    )
    assert r3.status_code == 200, r3.text
    assert len(h3_route_env.full_loads) == 1
    s3 = client.get("/api/inference/video/status").json()
    assert s3["baked_lora_specs"] == [{"id": "two", "weight": 0.35}]
    assert (s3["load_id"], s3["resident_load_id"]) == ("t3", "t3")

    u_stale_2 = client.post("/api/inference/video/unload", json = {"expected_load_id": "t2"})
    assert u_stale_2.status_code == 200, u_stale_2.text
    assert u_stale_2.json() == {"unloaded": False, "outcome": "superseded"}
    assert backend._state is not None

    # Current UI unload naming "t3" must cleanly unload the resident model.
    u_current = client.post("/api/inference/video/unload", json = {"expected_load_id": "t3"})
    assert u_current.status_code == 200, u_current.text
    assert u_current.json()["loaded"] is False
    assert backend._state is None


def test_switching_lora_off_in_place_rejoins_repeat_plain_load_without_reloading(h3_route_env):
    client = h3_route_env.client
    backend = h3_route_env.backend
    lora_paths = h3_route_env.lora_paths

    assert (
        client.post(
            "/api/inference/video/load",
            json = {
                "model_path": H3,
                "load_token": "t1",
                "loras": [{"id": "one", "weight": 1.0}],
            },
        ).status_code
        == 200
    )
    assert len(h3_route_env.full_loads) == 1

    # Switch LoRA off in place (#27021) under "t2" (plain load, loras omitted).
    assert (
        client.post(
            "/api/inference/video/load",
            json = {"model_path": H3, "load_token": "t2"},
        ).status_code
        == 200
    )
    assert len(h3_route_env.full_loads) == 1
    assert all(_off(backend._state.pipe.transformer))
    s2 = client.get("/api/inference/video/status").json()
    assert (s2["load_id"], s2["resident_load_id"]) == ("t2", "t2")
    epoch_after_off = backend._load_token

    # Clicking Load again with identical plain settings ("t3") must rejoin in <1 ms instead of a full reload.
    assert (
        client.post(
            "/api/inference/video/load",
            json = {"model_path": H3, "load_token": "t3"},
        ).status_code
        == 200
    )
    assert len(h3_route_env.full_loads) == 1
    assert backend._load_token == epoch_after_off
    s3 = client.get("/api/inference/video/status").json()
    assert (s3["load_id"], s3["resident_load_id"]) == ("t3", "t3")

    # And swapping another LoRA back on ("t4") still reuses the resident side branch in place.
    assert (
        client.post(
            "/api/inference/video/load",
            json = {
                "model_path": H3,
                "load_token": "t4",
                "loras": [{"id": "two", "weight": 0.8}],
            },
        ).status_code
        == 200
    )
    assert len(h3_route_env.full_loads) == 1
    assert all(
        torch.equal(a, b)
        for a, b in zip(
            _out(backend._state.pipe.transformer),
            _out(_fresh([(lora_paths["two"], 0.8)])),
        )
    )
    s4 = client.get("/api/inference/video/status").json()
    assert (s4["load_id"], s4["resident_load_id"]) == ("t4", "t4")


def test_in_place_lora_change_invalidates_generation_snapshot_and_re_resolves_turbo_flow_shift(
    h3_route_env, monkeypatch
):
    client = h3_route_env.client
    backend = h3_route_env.backend

    assert (
        client.post(
            "/api/inference/video/load",
            json = {
                "model_path": H3,
                "load_token": "t1",
                "loras": [{"id": "turbo", "weight": 1.0}],
            },
        ).status_code
        == 200
    )
    assert client.get("/api/inference/video/status").json()["defaults"]["flow_shift"] == 6.0

    # Snapshot taken while "turbo" is resident must be invalidated if "one" swaps in before begin_generate.
    _snap_status, expected_state = backend.generation_snapshot()
    assert expected_state is not None

    assert (
        client.post(
            "/api/inference/video/load",
            json = {
                "model_path": H3,
                "load_token": "t2",
                "loras": [{"id": "one", "weight": 1.0}],
            },
        ).status_code
        == 200
    )
    assert len(h3_route_env.full_loads) == 1
    assert client.get("/api/inference/video/status").json()["defaults"]["flow_shift"] == 12.0

    with pytest.raises(RuntimeError) as exc_info:
        backend.begin_generate(prompt = "a red fox", expected_state = expected_state)
    assert str(exc_info.value) == VIDEO_MODEL_CHANGED_MSG

    # Now switch back to "turbo" (flow_shift=6.0), and simulate an in-place swap to "one" (flow_shift=12.0)
    # landing right after begin_generate computed _resolve_flow_shifts on "turbo" before acquiring commit lock.
    assert (
        client.post(
            "/api/inference/video/load",
            json = {
                "model_path": H3,
                "load_token": "t3",
                "loras": [{"id": "turbo", "weight": 1.0}],
            },
        ).status_code
        == 200
    )

    real_resolve_shifts = backend._resolve_flow_shifts
    swapped_mid_reserve: list[bool] = []
    committed_shifts: list[float] = []

    def _resolve_then_swap(*args, **kwargs):
        shifts = real_resolve_shifts(*args, **kwargs)
        if not swapped_mid_reserve:
            swapped_mid_reserve.append(True)
            res = client.post(
                "/api/inference/video/load",
                json = {
                    "model_path": H3,
                    "load_token": "t4",
                    "loras": [{"id": "one", "weight": 1.0}],
                },
            )
            assert res.status_code == 200
        return shifts

    monkeypatch.setattr(backend, "_resolve_flow_shifts", _resolve_then_swap)
    monkeypatch.setattr(
        backend,
        "_run_generate",
        lambda **kwargs: (
            committed_shifts.append(kwargs["_resolved_inputs"].flow_shift),
            backend._finish_generate_job(
                job_token = kwargs["job_token"],
                cancel_event = kwargs["cancel_event"],
            ),
        ),
    )

    backend.begin_generate(prompt = "a red fox")
    assert len(h3_route_env.full_loads) == 1
    assert committed_shifts == [12.0]
