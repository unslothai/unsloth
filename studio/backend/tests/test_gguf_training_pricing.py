# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A GGUF run is priced from its own header at start (it has no safetensors / config.json to size), and a
single-GPU plan that cannot hold the run with offload_layers 0 says so before it starts."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from core.training import parallel_plan as pp
from core.training.training import TrainingBackend
from utils.hardware import DeviceType
from utils.hardware.hardware import auto_select_gpu_ids

GIB = 1024**3


def _host(free = 32.0, device = "cuda"):
    gpu = {"index": 0, "name": "RTX 5090", "total_gb": 32.0, "free_gb": free}
    return {
        "platform": "windows",
        "device": device,
        "distributed_backend": None,
        "multi_process_reason": "Windows has no NCCL.",
        "gpus": [gpu],
        "core": {},
        "torch": (2, 9),
        "sm": 12,
    }


def _model(need, mode = "lora"):
    return {"required_gb": need, "per_gpu_gb": {1: need}, "mode": mode, "trainer": "sft"}


@pytest.fixture
def sized_gguf(monkeypatch):
    sizes = {"held_bytes": 22 * GIB, "elements": 35 * 10**9, "is_moe": True}
    monkeypatch.setattr(pp, "gguf_packed_sizes", lambda path: sizes)


def test_gguf_required_gb_prices_the_packed_file(sized_gguf):
    need = pp.gguf_required_gb("/m/x.gguf", 4, 2048)
    assert need is not None and need > 22
    # Activations grow with batch size and sequence length.
    assert pp.gguf_required_gb("/m/x.gguf", 8, 4096) > need


def test_gguf_required_gb_is_none_for_an_unreadable_header(monkeypatch):
    monkeypatch.setattr(pp, "gguf_packed_sizes", lambda path: None)
    assert pp.gguf_required_gb("/m/x.gguf", 4, 2048) is None


def test_selection_reports_the_override_source():
    devices = {"devices": [{"index": 0, "vram_total_gb": 32.0, "vram_used_gb": 1.0}]}
    with (
        patch("utils.hardware.hardware.get_device", return_value = DeviceType.CUDA),
        patch("utils.hardware.hardware.get_visible_gpu_utilization", return_value = devices),
    ):
        _ids, meta = auto_select_gpu_ids(
            "unsloth/Big-GGUF", required_override_gb = 34.0, required_override_source = "gguf_file"
        )
        _ids, plain = auto_select_gpu_ids("unsloth/Big-GGUF", required_override_gb = 34.0)
    assert meta["model_size_source"] == "gguf_file" and meta["required_gb"] == 34.0
    assert plain["model_size_source"] == "override"


def _start_and_capture(**kwargs):
    seen = {}

    def _select(gpu_ids, **kw):
        seen.update(kw)
        return ([0], {})

    class _Proc:
        pid = 1

        def start(self):
            return None

    class _Thread:
        def start(self):
            return None

    with (
        patch("utils.hardware.hardware.DEVICE", DeviceType.CUDA),
        patch("core.training.training.prepare_gpu_selection", side_effect = _select),
        patch("core.training.training._CTX.Queue", side_effect = [object(), object()]),
        patch("core.training.training._CTX.Process", return_value = _Proc()),
        patch("core.training.training.threading.Thread", return_value = _Thread()),
    ):
        assert TrainingBackend().start_training(
            job_id = "gguf-pricing",
            model_name = "unsloth/Big-GGUF",
            training_type = "LoRA/QLoRA",
            **kwargs,
        )
    return seen


def test_start_prices_a_gguf_run_from_its_file(sized_gguf):
    seen = _start_and_capture(gguf_file = "/m/x.gguf", batch_size = 4, max_seq_length = 2048)
    assert seen["required_override_gb"] == pp.gguf_required_gb("/m/x.gguf", 4, 2048)
    assert seen["required_override_source"] == "gguf_file"


def test_start_leaves_an_unreadable_gguf_unpriced(monkeypatch):
    monkeypatch.setattr(pp, "gguf_packed_sizes", lambda path: None)
    seen = _start_and_capture(gguf_file = "/m/x.gguf")
    assert "required_override_gb" not in seen


def test_start_leaves_a_hub_model_to_the_estimator():
    seen = _start_and_capture()
    assert "required_override_gb" not in seen


def test_plan_warns_when_the_run_overflows_the_card_without_offload():
    plan = pp.plan({"offload_layers": 0}, _host(), _model(33.3))
    assert plan["mode"] == "single"
    assert len(plan["warnings"]) == 1
    assert "33.3 GB" in plan["warnings"][0] and "Offload layers to Auto" in plan["warnings"][0]


def test_plan_does_not_warn_with_offload_on_or_unset_or_when_it_fits():
    assert pp.plan({"offload_layers": "auto"}, _host(), _model(33.3))["warnings"] == []
    assert pp.plan({"offload_layers": 8}, _host(), _model(33.3))["warnings"] == []
    assert pp.plan({}, _host(), _model(33.3))["warnings"] == []
    assert pp.plan({"offload_layers": 0}, _host(), _model(20.0))["warnings"] == []


def test_plan_warning_for_a_full_finetune_does_not_offer_offload():
    plan = pp.plan({"offload_layers": 0}, _host(), _model(40.0, mode = "full"))
    assert len(plan["warnings"]) == 1 and "Offload layers" not in plan["warnings"][0]


def test_plan_does_not_warn_off_an_accelerator():
    assert pp.plan({"offload_layers": 0}, _host(device = "mps"), _model(99.0))["warnings"] == []


# An unset offload_layers is Auto only where the worker's default can run it (a LoRA run with gradient
# checkpointing on one NVIDIA card); everywhere else it trains with no offload, so the overflow warning applies.


def test_plan_does_not_warn_when_unset_resolves_to_auto():
    assert pp.plan({"offload_layers": None}, _host(), _model(33.3))["warnings"] == []


@pytest.mark.parametrize(
    "request_, host, model",
    [
        ({}, _host(), _model(40.0, mode = "full")),
        ({"gradient_checkpointing": "false"}, _host(), _model(33.3)),
        ({"is_dataset_audio": True}, _host(), _model(33.3)),
        ({"is_embedding": True}, _host(), _model(33.3)),
        ({}, _host(device = "rocm"), _model(33.3)),
        ({}, _host(device = "xpu"), _model(33.3)),
    ],
)
def test_plan_warns_when_unset_resolves_to_off(request_, host, model):
    warnings = pp.plan(request_, host, model)["warnings"]
    assert len(warnings) == 1 and f"{model['required_gb']:.1f} GB" in warnings[0]


def test_plan_warning_with_checkpointing_off_says_to_turn_it_on():
    warnings = pp.plan({"gradient_checkpointing": "false"}, _host(), _model(33.3))["warnings"]
    assert "turn on gradient checkpointing" in warnings[0]


def test_plan_warns_for_an_empty_string_offload_as_the_worker_runs_it_off():
    assert len(pp.plan({"offload_layers": ""}, _host(), _model(33.3))["warnings"]) == 1
