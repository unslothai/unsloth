# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Parallel capabilities / plan routes and /start's plan step on a spoofed 2x T4 host."""

from __future__ import annotations

import asyncio
import types

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from auth.authentication import authenticated_via_api_key, get_current_subject
from core.training import parallel_plan
from hub.dependencies import get_hf_token
from routes import training as training_routes


def _host(reason = None):
    return {
        "platform": "windows" if reason else "linux",
        "device": "cuda",
        "distributed_backend": None if reason else "nccl",
        "multi_process_reason": reason,
        "gpus": [
            {"index": 0, "name": "Tesla T4", "total_gb": 14.7, "free_gb": 14.5},
            {"index": 1, "name": "Tesla T4", "total_gb": 14.7, "free_gb": 14.5},
        ],
        "core": {"ddp": True, "fsdp2": True, "tp": True, "pp": True, "cp": True, "ep": False},
        "torch": (2, 9),
        "sm": 7,
    }


@pytest.fixture
def spoof(monkeypatch):
    state = {"host": _host(), "need": 6.0}
    monkeypatch.setattr(parallel_plan, "detect_host", lambda max_age_s = 5.0: state["host"])
    monkeypatch.setattr(
        parallel_plan,
        "model_facts",
        lambda name, **kw: {
            "required_gb": state["need"],
            "per_gpu_gb": {1: state["need"], 2: state["need"] / 2 + 1},
            "is_moe": False,
            "family": "qwen3",
            "multimodal": False,
            "mode": "lora",
            "trainer": "sft",
        },
    )
    return state


@pytest.fixture
def client(spoof):
    app = FastAPI()
    app.include_router(training_routes.router, prefix = "/api/train")
    app.dependency_overrides[get_current_subject] = lambda: "owner"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    app.dependency_overrides[get_hf_token] = lambda: None
    with TestClient(app) as http:
        yield http


def test_capabilities(client):
    body = client.get("/api/train/parallel/capabilities").json()
    assert body["multi_process"] and body["distributed_backend"] == "nccl"
    assert [g["index"] for g in body["gpus"]] == [0, 1]
    modes = {row["mode"]: row for row in body["modes"]}
    assert modes["ddp"]["available"] and not modes["ep"]["available"]


def test_plan_auto_is_ddp(client):
    body = client.post("/api/train/parallel/plan", json = {"model_name": "unsloth/Qwen3-0.6B"}).json()
    assert body["mode"] == "ddp" and body["spec"] == "dp=2" and body["gpu_ids"] == [0, 1]
    assert body["error"] is None


def test_plan_reports_a_refusal_inline(client, spoof):
    spoof["host"] = _host(reason = "Windows has no NCCL ...")
    response = client.post(
        "/api/train/parallel/plan",
        json = {"model_name": "unsloth/Qwen3-0.6B", "parallel_mode": "ddp"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["error"]["code"] == "parallel_platform"
    assert body["requested_mode"] == "ddp" and body["mode"] == "single"


def _request(
    mode,
    spec = None,
    row_sharded = False,
):
    return types.SimpleNamespace(
        parallel_mode = mode, parallel_spec = spec, fsdp2_row_sharded_embedding = row_sharded
    )


def _kwargs():
    return {
        "model_name": "unsloth/Qwen3-0.6B",
        "training_type": "LoRA/QLoRA",
        "load_in_4bit": False,
        "gpu_ids": None,
    }


def test_start_plan_step_pins_gpus_and_spec(spoof):
    kwargs = _kwargs()
    asyncio.run(training_routes._plan_parallel_training(_request("auto"), kwargs, None))
    assert kwargs["parallel"]["mode"] == "ddp" and kwargs["parallel"]["launcher"] == "multi_process"
    assert kwargs["parallel"]["spec"] == "dp=2" and kwargs["gpu_ids"] == [0, 1]
    # Rank r runs on the r-th id of the mask the worker writes, which is parallel.gpu_ids.
    assert kwargs["parallel"]["gpu_ids"] == kwargs["gpu_ids"]


@pytest.mark.parametrize(
    "need, mode, offload, sent",
    [
        (20.0, "fsdp2", "auto", 0),  # 11 GB sharded fits each GPU: nothing to stream
        (40.0, "fsdp2", "auto", "auto"),
        (20.0, "fsdp2", 4, 4),
        (20.0, "tp", "auto", "auto"),
    ],
)
def test_start_plan_step_sends_offload_layers(spoof, monkeypatch, need, mode, offload, sent):
    monkeypatch.setattr(
        parallel_plan, "offload_axes", lambda: ["cp", "dp", "ep", "fsdp", "pp", "tp"]
    )
    spoof["need"] = need
    kwargs = {**_kwargs(), "offload_layers": offload}
    asyncio.run(training_routes._plan_parallel_training(_request(mode), kwargs, None))
    assert kwargs["parallel"]["mode"] == mode and kwargs["offload_layers"] == sent, kwargs


@pytest.mark.parametrize(
    "budget", [{"offload_vram_gb": 6.0}, {"offload_vram_gb_per_device": [None, 6.0]}]
)
def test_start_plan_step_keeps_auto_with_a_vram_budget(spoof, monkeypatch, budget):
    monkeypatch.setattr(parallel_plan, "offload_axes", lambda: ["dp", "fsdp"])
    spoof["need"] = 20.0
    kwargs = {**_kwargs(), "offload_layers": "auto", **budget}
    asyncio.run(training_routes._plan_parallel_training(_request("fsdp2"), kwargs, None))
    assert kwargs["offload_layers"] == "auto", kwargs


@pytest.mark.parametrize("budget", [{}, {"offload_vram_gb_per_device": [None, 6.0]}])
def test_auto_expert_parallel_starts_without_offload_and_the_preview_agrees(
    client, spoof, monkeypatch, budget
):
    facts = {
        **parallel_plan.model_facts("m"),
        "is_moe": True,
        "family": "qwen3_moe",
        "num_experts": 128,
        "expert_gb": 16.0,
        "weights_gb": 18.0,
        "safetensors": True,
        "required_gb": 20.0,
    }
    monkeypatch.setattr(parallel_plan, "model_facts", lambda name, **kw: facts)
    spoof["host"].update(transformers = (5, 0), host_available_gb = 64.0)
    spoof["host"]["core"]["ep"] = True
    kwargs = {**_kwargs(), "offload_layers": "auto", **budget}
    asyncio.run(training_routes._plan_parallel_training(_request("auto"), kwargs, None))
    sent = (kwargs["parallel"]["mode"], kwargs["parallel"]["spec"], kwargs["offload_layers"])
    assert sent == (("ddp", "dp=2", "auto") if budget else ("ep", "ep=2", 0)), kwargs
    body = {"model_name": "m", "load_in_4bit": False, "offload_layers": "auto", **budget}
    assert client.post("/api/train/parallel/plan", json = body).json()["mode"] == sent[0]


def test_start_plan_step_refuses_with_400(spoof):
    spoof["host"] = _host(reason = "Windows has no NCCL ...")
    with pytest.raises(HTTPException) as err:
        asyncio.run(training_routes._plan_parallel_training(_request("fsdp2"), _kwargs(), None))
    assert err.value.status_code == 400
    assert err.value.detail["code"] == "parallel_platform"


def test_start_plan_step_keeps_auto_selection_for_one_process(spoof):
    spoof["host"]["gpus"] = spoof["host"]["gpus"][:1]
    kwargs = _kwargs()
    asyncio.run(training_routes._plan_parallel_training(_request("auto"), kwargs, None))
    assert kwargs["parallel"]["mode"] == "single" and kwargs["gpu_ids"] is None


def test_request_model_defaults_to_legacy():
    from models.training import TrainingStartRequest
    fields = TrainingStartRequest.model_fields
    assert fields["parallel_mode"].default is None and fields["parallel_spec"].default is None


def test_start_plan_step_refuses_a_subset_of_an_unnarrowable_mask(spoof, monkeypatch):
    monkeypatch.setattr(training_routes, "_parent_mask_takes_gpu_ids", lambda: False)
    with pytest.raises(HTTPException) as err:
        asyncio.run(training_routes._plan_parallel_training(_request("single"), _kwargs(), None))
    assert err.value.status_code == 400 and err.value.detail["code"] == "parallel_gpu_ids"
    # Every visible GPU needs no narrowing: the ranks take the mask as it is.
    kwargs = _kwargs()
    asyncio.run(training_routes._plan_parallel_training(_request("ddp"), kwargs, None))
    assert kwargs["parallel"]["world_size"] == 2 and kwargs["gpu_ids"] is None


@pytest.mark.parametrize("order, expected", [([1, 0], [1, 0]), ([0, 1], [0, 1]), ([], None)])
def test_unnarrowable_mask_reports_gpu_ids_in_rank_order(spoof, monkeypatch, order, expected):
    # The ranks inherit the parent mask, so gpu_ids follow its order; no telemetry index -> None.
    monkeypatch.setattr(training_routes, "_parent_mask_takes_gpu_ids", lambda: False)
    monkeypatch.setattr(training_routes, "_parent_visible_gpu_order", lambda: order)
    kwargs = _kwargs()
    asyncio.run(training_routes._plan_parallel_training(_request("ddp"), kwargs, None))
    assert kwargs["parallel"]["gpu_ids"] == expected and kwargs["gpu_ids"] is None


@pytest.mark.parametrize(
    "mode, row_sharded, expected",
    [("fsdp2", True, "1"), ("fsdp2", False, None), ("ddp", True, None)],
)
def test_row_sharded_embedding_reaches_the_rank_env_only_for_fsdp2(
    spoof, mode, row_sharded, expected
):
    from core.training.parallel_launch import _PLAN_ENV, ROW_SHARDED_EMBEDDING_ENV

    kwargs = _kwargs()
    asyncio.run(
        training_routes._plan_parallel_training(
            _request(mode, row_sharded = row_sharded), kwargs, None
        )
    )
    assert kwargs["parallel"]["mode"] == mode
    assert (kwargs["parallel"].get("env") or {}).get(ROW_SHARDED_EMBEDDING_ENV) == expected
    assert ROW_SHARDED_EMBEDDING_ENV in _PLAN_ENV


def test_row_sharded_embedding_defaults_off_and_names_cores_env():
    from pathlib import Path

    from core.training.parallel_launch import ROW_SHARDED_EMBEDDING_ENV
    from models.training import TrainingStartRequest

    assert TrainingStartRequest.model_fields["fsdp2_row_sharded_embedding"].default is False
    core = Path(__file__).resolve().parents[3] / "unsloth" / "models" / "fsdp2_row_embedding.py"
    source = core.read_text(encoding = "utf-8")
    assert f'ROW_SHARDED_ENV = "{ROW_SHARDED_EMBEDDING_ENV}"' in source
    assert 'os.environ.get(ROW_SHARDED_ENV, "0")' in source
