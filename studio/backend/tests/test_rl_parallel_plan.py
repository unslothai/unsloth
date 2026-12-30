# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""GRPO / DPO / ORPO / KTO with parallel_mode "auto" on a spoofed two-GPU host: /start and /parallel/plan."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import authenticated_via_api_key, get_current_subject
from core.training import parallel_plan
from core.training import training as training_core
from hub.dependencies import get_hf_token
from routes import training as training_routes

METHODS = ["GRPO", "DPO", "ORPO", "KTO"]
FITS_ONE_GPU, NEEDS_BOTH_GPUS = 6.0, 20.0


@pytest.fixture
def host(monkeypatch):
    gpu = {"name": "Tesla T4", "total_gb": 14.7, "free_gb": 14.5}
    state = {
        "platform": "linux",
        "device": "cuda",
        "distributed_backend": "nccl",
        "multi_process_reason": None,
        "gpus": [{"index": index, **gpu} for index in (0, 1)],
        "core": {"ddp": True, "fsdp2": True, "tp": True, "pp": True, "cp": True, "ep": True},
        "torch": (2, 9),
        "transformers": (5, 0),
        "host_available_gb": 64.0,
        "sm": 7,
    }
    facts = {
        "required_gb": FITS_ONE_GPU,
        "is_moe": False,
        "family": "qwen3",
        "multimodal": False,
        "mode": "lora",
        "trainer": "sft",
    }

    def _facts(name, **kw):
        need = facts["required_gb"]
        return {**facts, "per_gpu_gb": {1: need, 2: need / 2 + 1}}

    monkeypatch.setattr(parallel_plan, "detect_host", lambda max_age_s = 5.0: state)
    monkeypatch.setattr(parallel_plan, "model_facts", _facts)
    return SimpleNamespace(state = state, facts = facts)


@pytest.fixture
def client(host, monkeypatch, tmp_path):
    from utils.hardware import hardware

    # A local folder: no request to the Hub.
    model = tmp_path / "tiny"
    model.mkdir()
    (model / "config.json").write_text('{"model_type": "qwen3"}', encoding = "utf-8")
    header = b'{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    (model / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + bytes(4))

    started: dict = {}
    backend = SimpleNamespace(
        current_job_id = None,
        is_training_active = lambda: False,
        start_training = lambda **kwargs: started.update(kwargs) or True,
    )
    for name, value in {
        "get_training_backend": lambda: backend,
        "load_model_defaults": lambda *a, **kw: {},
        "_remote_untrainable_model_format": lambda *a, **kw: None,
        "_validate_training_platform": lambda *a, **kw: None,
        "_parent_mask_takes_gpu_ids": lambda: True,
        "normalize_resume_output_dir": lambda path: path,
        "can_resume_run": lambda run: True,
        "get_resume_checkpoint_path": lambda path: f"{path}/checkpoint-4",
    }.items():
        monkeypatch.setattr(training_routes, name, value)
    monkeypatch.setattr(hardware, "DEVICE", SimpleNamespace(value = "cuda"))
    monkeypatch.setattr(training_core, "get_device", lambda: SimpleNamespace(value = "cuda"))
    monkeypatch.setattr(training_core, "should_use_mlx_training_backend", lambda: False)
    monkeypatch.setattr(
        "core.inference.get_inference_backend", lambda: SimpleNamespace(active_model_name = None)
    )
    monkeypatch.setattr(
        "core.export.get_export_backend",
        lambda: SimpleNamespace(current_checkpoint = None, is_export_active = lambda: False),
    )
    app = FastAPI()
    app.include_router(training_routes.router, prefix = "/api/train")
    app.dependency_overrides[get_current_subject] = lambda: "owner"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    app.dependency_overrides[get_hf_token] = lambda: None
    with TestClient(app) as http:
        http.started, http.model = started, str(model)
        yield http


def _body(client, training_type, **kw):
    body = {
        "model_name": client.model,
        "training_type": training_type,
        "format_type": "auto",
        "load_in_4bit": False,
        "batch_size": 2,
        "gradient_accumulation_steps": 4,
        "eval_steps": 0,
        "parallel_mode": "auto",
        **kw,
    }
    if training_type == "GRPO":
        body["grpo"] = {"rewards": [{"type": "xml_format"}]}
    return body


def _start(client, body):
    client.started.clear()
    response = client.post("/api/train/start", json = body)
    assert response.status_code == 200, response.json()
    assert response.json()["status"] == "queued", response.json()
    return client.started


def _preview(client, body):
    response = client.post("/api/train/parallel/plan", json = body)
    assert response.status_code == 200, response.json()
    return response.json()


@pytest.mark.parametrize("need, mode", [(FITS_ONE_GPU, "single"), (NEEDS_BOTH_GPUS, "layer_split")])
@pytest.mark.parametrize("method", METHODS)
def test_auto_starts_in_one_process_and_the_preview_agrees(client, host, method, need, mode):
    host.facts["required_gb"] = need
    started = _start(client, _body(client, method))
    plan = started["parallel"]
    assert started["rl_method"] == method.lower()
    assert (plan["mode"], plan["world_size"], plan["launcher"]) == (mode, 1, "single_process")
    assert plan["reason"].startswith(f"{method} runs train in one process.")
    # The start-time selection picks the cards, as without parallel_mode.
    assert started["gpu_ids"] is None
    preview = _preview(client, _body(client, method))
    assert preview["error"] is None
    assert {key: preview.get(key) for key in plan} == plan


@pytest.mark.parametrize("method", METHODS)
def test_auto_keeps_one_process_where_sft_picks_expert_parallel(client, host, method):
    host.facts.update(
        required_gb = NEEDS_BOTH_GPUS,
        is_moe = True,
        family = "qwen3_moe",
        num_experts = 128,
        expert_gb = 16.0,
        weights_gb = 18.0,
        safetensors = True,
    )
    assert _start(client, _body(client, "LoRA/QLoRA"))["parallel"]["mode"] == "ep"
    assert _start(client, _body(client, method))["parallel"]["mode"] == "layer_split"


@pytest.mark.parametrize("method", METHODS)
def test_auto_with_picked_gpus_starts_and_the_preview_agrees(client, method):
    body = _body(client, method, gpu_ids = [1, 0])
    started = _start(client, body)
    assert started["parallel"]["mode"] == "layer_split" and started["gpu_ids"] == [1, 0]
    preview = _preview(client, body)
    assert preview["mode"] == "layer_split" and preview["gpu_ids"] == [1, 0]


@pytest.mark.parametrize("parallel", [None, "auto"])
@pytest.mark.parametrize("need", [FITS_ONE_GPU, NEEDS_BOTH_GPUS])
@pytest.mark.parametrize("method", METHODS)
def test_a_resumed_run_starts_in_one_process(client, host, monkeypatch, method, need, parallel):
    host.facts["required_gb"] = need
    # A source run from before the fix has no plan of its own.
    source = dict(_start(client, _body(client, method, parallel_mode = None)))
    stored = json.loads(json.dumps(training_core._build_training_worker_config(source)))
    monkeypatch.setattr(
        training_routes,
        "get_resumable_run_by_output_dir",
        lambda path: {
            "id": "run",
            "model_name": client.model,
            "config_json": json.dumps(stored),
        },
    )
    # As the History page does: the resumed request names LoRA, the stored run the method.
    body = _body(
        client, "LoRA/QLoRA", parallel_mode = parallel, resume_from_checkpoint = "/outputs/run"
    )
    resumed = _start(client, body)
    assert resumed["resume_from_checkpoint"] == "/outputs/run/checkpoint-4"
    assert resumed["rl_method"] == method.lower()
    assert ((resumed.get("parallel") or {}).get("world_size") or 1) == 1


@pytest.mark.parametrize("method", METHODS)
def test_explicit_layouts_are_refused_by_start_and_preview(client, method):
    for mode in ("ddp", "fsdp2", "tp", "pp", "cp", "ep", "custom", "layer_split"):
        body = _body(client, method, parallel_mode = mode)
        if mode == "custom":
            body["parallel_spec"] = "dp=2"
        response = client.post("/api/train/start", json = body)
        assert response.status_code == 400, (mode, response.json())
        assert "one training process" in response.json()["detail"]
        preview = _preview(client, body)
        assert preview["error"]["code"] == "parallel_feature", (mode, preview)
        assert preview["error"]["alternative"] == 'parallel_mode "auto" or "single"'
        assert preview["mode"] == "single"


@pytest.mark.parametrize("method", METHODS)
def test_the_mode_list_offers_what_start_accepts(client, method):
    modes = {row["mode"]: row for row in _preview(client, _body(client, method))["modes"]}
    assert {mode for mode, row in modes.items() if row["available"]} == {"auto", "single"}
    sft = {
        row["mode"]
        for row in _preview(client, _body(client, "LoRA/QLoRA"))["modes"]
        if row["available"]
    }
    assert {"auto", "single", "layer_split", "ddp"} <= sft


def test_a_grpo_run_that_overflows_its_gpu_gets_no_offload_advice(client, host):
    # The worker turns layer offload off for GRPO, so "set Offload layers to Auto" would not help.
    host.facts["required_gb"] = NEEDS_BOTH_GPUS
    for offload in ({}, {"offload_layers": 0}):
        for method, advises in (("GRPO", False), ("DPO", bool(offload))):
            body = _body(client, method, parallel_mode = "single", **offload)
            warning = " ".join(_preview(client, body)["warnings"])
            assert ("set Offload layers to Auto" in warning) is advises, (method, offload)
        warning = " ".join(
            _preview(client, _body(client, "GRPO", parallel_mode = "single"))["warnings"]
        )
        assert "lower the batch size, LoRA rank or sequence length" in warning


@pytest.mark.parametrize("method", METHODS)
def test_a_host_without_nccl_names_the_layouts_that_start_accepts(client, host, method):
    host.state["multi_process_reason"] = "Windows has no NCCL ..."
    error = _preview(client, _body(client, method, parallel_mode = "ddp"))["error"]
    assert error["alternative"] == 'parallel_mode "auto" or "single"'


def test_supervised_runs_keep_their_plan(client):
    started = _start(client, _body(client, "LoRA/QLoRA"))
    assert started["parallel"]["mode"] == "ddp" and started["gpu_ids"] == [0, 1]


@pytest.mark.parametrize("training_type, method", [("GRPO", "dpo"), ("DPO", "kto")])
def test_the_preview_refuses_a_method_that_contradicts_its_training_type(
    client, training_type, method
):
    response = client.post(
        "/api/train/parallel/plan", json = _body(client, training_type, rl_method = method)
    )
    assert response.status_code == 422 and "conflicts with rl_method" in response.text


def test_a_plan_request_with_rl_method_is_the_named_training_type(client):
    named = _preview(client, _body(client, "ORPO"))
    assert _preview(client, _body(client, "LoRA/QLoRA", rl_method = "orpo")) == named


def test_batched_members_stay_in_one_process(host):
    token = training_routes._PENDING_BATCH.set(("run", []))
    try:
        kwargs = {"model_name": "unsloth/test", "rl_method": None, "gpu_ids": None}
        request = SimpleNamespace(parallel_mode = "auto", parallel_spec = None)
        asyncio.run(training_routes._plan_parallel_training(request, kwargs, None))
    finally:
        training_routes._PENDING_BATCH.reset(token)
    assert kwargs["parallel"]["reason"].startswith("batched multi-LoRA runs train in one process.")


@pytest.fixture
def vllm(monkeypatch):
    import importlib.util
    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, *a: name == "vllm" or real(name, *a)
    )


def _vllm_body(client, **kw):
    body = _body(client, "GRPO", **kw)
    body["grpo"]["use_vllm"] = True
    return body


@pytest.mark.parametrize("need", [FITS_ONE_GPU, NEEDS_BOTH_GPUS])
def test_grpo_with_vllm_plans_one_gpu_never_a_layer_split(client, host, vllm, need):
    host.facts.update(required_gb = need, weights_gb = 5.0)
    plan = _start(client, _vllm_body(client))["parallel"]
    assert plan["mode"] == "single" and "vLLM keeps the whole model on one GPU" in plan["reason"]
    assert client.started["gpu_ids"] is None
    preview = _preview(client, _vllm_body(client))
    assert preview["error"] is None and {key: preview.get(key) for key in plan} == plan
    warned = "turn vLLM off so Auto can split the layers" in " ".join(preview["warnings"])
    assert warned is (need == NEEDS_BOTH_GPUS)
    split = next(row for row in preview["modes"] if row["mode"] == "layer_split")
    assert split["reason"] == "GRPO runs with vLLM keep the whole model on one GPU."


def test_grpo_with_vllm_refuses_weights_larger_than_every_gpu(client, host, vllm):
    host.facts.update(required_gb = NEEDS_BOTH_GPUS, weights_gb = 16.0)
    response = client.post("/api/train/start", json = _vllm_body(client))
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "16.0 GB while the largest GPU has 14.7 GB" in detail["message"]
    assert detail["alternative"].startswith("turn vLLM off")
    preview = _preview(client, _vllm_body(client))
    assert preview["error"] == detail and preview["mode"] == "single"
    # The Train page's request carries the flag without the GRPO settings.
    flat = {**_body(client, "GRPO"), "use_vllm": True}
    del flat["grpo"]
    assert _preview(client, flat)["error"] == detail
    assert _start(client, _body(client, "GRPO"))["parallel"]["mode"] == "layer_split"


def test_grpo_with_vllm_and_two_picked_gpus_is_refused_by_start_and_preview(client, vllm):
    body = _vllm_body(client, gpu_ids = [0, 1])
    assert client.post("/api/train/start", json = body).status_code == 400
    assert "runs on one GPU" in _preview(client, body)["error"]["message"]


@pytest.mark.parametrize(
    "use_vllm, need, expected",
    [(True, 6.0, [1]), (True, 20.0, [1]), (False, 6.0, [1]), (False, 20.0, [0, 1])],
)
def test_a_vllm_run_is_handed_only_the_freest_gpu(monkeypatch, use_vllm, need, expected):
    from utils.hardware import DeviceType, hardware

    spec = {
        "raw": "0,1",
        "numeric_ids": [0, 1],
        "supports_explicit_gpu_ids": True,
        "index_kind": "physical",
    }
    devices = [
        {"index": 0, "vram_total_gb": 14.7, "vram_used_gb": 4.0},
        {"index": 1, "vram_total_gb": 14.7, "vram_used_gb": 1.0},
    ]
    for name, value in {
        "DEVICE": DeviceType.CUDA,
        "get_device": lambda: DeviceType.CUDA,
        "estimate_required_model_memory_gb": lambda *a, **kw: (need, {"required_gb": need}),
        "_get_parent_visible_gpu_spec": lambda: spec,
        "get_parent_visible_gpu_ids": lambda: [0, 1],
        "_smi_rows_for_cuda_ordinals": lambda ids: None,
        "_mask_names_cuda_ordinals": lambda spec: False,
        "rocm_gpu_ids_without_torch_kernels": lambda: set(),
        "get_visible_gpu_utilization": lambda: {"mig_corrected": True, "devices": devices},
    }.items():
        monkeypatch.setattr(hardware, name, value)
    seen = {}

    class Process:
        pid = 4321

        def __init__(self, *args, **kwargs):
            seen.update(kwargs["kwargs"]["config"])

        def start(self):
            return None

    monkeypatch.setattr(training_core, "should_use_mlx_training_backend", lambda **kw: False)
    monkeypatch.setattr(training_core._CTX, "Queue", lambda *a: object())
    monkeypatch.setattr(training_core._CTX, "Process", Process)
    monkeypatch.setattr(
        training_core.threading, "Thread", lambda *a, **kw: SimpleNamespace(start = lambda: None)
    )
    assert training_core.TrainingBackend().start_training(
        job_id = "vllm",
        model_name = "unsloth/test",
        training_type = "LoRA/QLoRA",
        rl_method = "grpo",
        grpo = {"use_vllm": use_vllm},
    )
    assert sorted(seen["resolved_gpu_ids"]) == expected
    assert sorted(seen["gpu_selection"]["selected_gpu_ids"]) == expected
