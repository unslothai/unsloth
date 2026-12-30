# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os

import pytest

from core.training import parallel_launch
from core.training import parallel_plan as pp

_REPO_UNSLOTH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "unsloth")
)


@pytest.fixture(autouse = True)
def _core_from_this_checkout(monkeypatch):
    if not os.path.isfile(os.path.join(_REPO_UNSLOTH, "parallel_capabilities.py")):
        pytest.skip("Core source not beside Studio (installed wheel, not a checkout)")

    def _core_file(*parts):
        path = os.path.join(_REPO_UNSLOTH, *parts)
        return path if os.path.isfile(path) else None

    monkeypatch.setattr(pp, "_core_file", _core_file)
    monkeypatch.setattr(pp, "_CORE_MODULES", {})
    monkeypatch.setattr(pp, "_zoo_one_expert_shards", lambda: True, raising = False)
    monkeypatch.delenv("UNSLOTH_EP_ONE_EXPERT_SHARD", raising = False)
    monkeypatch.delenv("UNSLOTH_PARALLEL_AUTO_EP", raising = False)
    yield


def _host(n = 2):
    return {
        "platform": "linux",
        "device": "cuda",
        "distributed_backend": "nccl",
        "multi_process_reason": None,
        "gpus": [
            {"index": i, "name": "Tesla T4", "total_gb": 14.7, "free_gb": 14.5} for i in range(n)
        ],
        "core": {"ddp": True, "fsdp2": True, "tp": True, "pp": True, "cp": True, "ep": True},
        "torch": (2, 9),
        "sm": 7,
        "transformers": (5, 0),
        "host_available_gb": 64.0,
    }


def _model(
    *,
    moe = False,
    family = "qwen3",
    mode = "lora",
    experts = 128,
):
    return {
        "required_gb": 6.0,
        "per_gpu_gb": {1: 6.0, 2: 4.0, 4: 2.5, 8: 1.5},
        "is_moe": moe,
        "family": family,
        "multimodal": False,
        "hybrid": False,
        "mode": mode,
        "trainer": "sft",
        "num_experts": experts if moe else None,
        "expert_gb": 4.0 if moe else None,
        "safetensors": True,
    }


def _ep(
    optim,
    target_modules = None,
    **model,
):
    request = {"parallel_mode": "custom", "parallel_spec": "ep=2", "optim": optim}
    if target_modules is not None:
        request["target_modules"] = target_modules
    return pp.plan(request, _host(2), _model(moe = True, **model))


# These read the whole weight over the GPUs (#25898); another library's Muon would step on its slice alone.
_WHOLE_WEIGHT = ["muon", "muon_8bit", "adafactor"]
_SLICE_ONLY = ["otherlib.muon", "torch.optim.adafactor"]
_TRAINED_EXPERTS = [
    None,
    [],
    ["all-linear"],
    ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ["down_proj"],
]


@pytest.mark.parametrize("optim", _WHOLE_WEIGHT)
@pytest.mark.parametrize("target_modules", _TRAINED_EXPERTS)
def test_expert_lora_with_a_whole_weight_optimizer_plans(optim, target_modules):
    assert _ep(optim, target_modules)["launcher"] == "multi_process"


@pytest.mark.parametrize("optim", _SLICE_ONLY)
@pytest.mark.parametrize("target_modules", _TRAINED_EXPERTS)
def test_expert_lora_with_a_slice_only_optimizer_is_refused_before_launch(optim, target_modules):
    with pytest.raises(pp.ParallelPlanError) as err:
        _ep(optim, target_modules)
    payload = err.value.payload
    assert payload["code"] == "parallel_unsupported", payload
    assert "under expert parallel with trainable experts" in payload["message"], payload


@pytest.mark.parametrize("optim", _WHOLE_WEIGHT)
def test_full_finetune_with_a_whole_weight_optimizer_plans(optim):
    assert _ep(optim, mode = "full")["launcher"] == "multi_process"


@pytest.mark.parametrize("optim", _SLICE_ONLY)
def test_full_finetune_with_a_slice_only_optimizer_is_refused_before_launch(optim):
    with pytest.raises(pp.ParallelPlanError) as err:
        _ep(optim, mode = "full")
    assert err.value.payload["code"] == "parallel_unsupported", err.value.payload


@pytest.mark.parametrize("optim", ["adamw_8bit", "adamw_torch", ""])
def test_expert_lora_with_adamw_still_plans(optim):
    assert _ep(optim)["launcher"] == "multi_process"


@pytest.mark.parametrize(
    "target_modules",
    [
        ["q_proj", "k_proj", "v_proj", "o_proj"],
        ["all-linear", "q_proj"],
        ["mlp.shared_expert.down_proj"],
    ],
)
def test_lora_off_the_routed_experts_with_muon_still_plans(target_modules):
    assert _ep("muon", target_modules)["launcher"] == "multi_process"


def test_per_expert_lists_of_a_4bit_gpt_oss_keep_muon():
    # load_in_4bit gpt-oss keeps per-expert Linear4bit lists: each rank owns whole expert tensors (#21502).
    plan = _ep("muon", family = "gpt_oss", mode = "qlora", experts = 32)
    assert plan["launcher"] == "multi_process"


def test_a_16bit_gpt_oss_stack_refuses_only_a_slice_only_muon():
    model = dict(family = "gpt_oss", mode = "lora", experts = 32)
    assert _ep("muon", **model)["launcher"] == "multi_process"
    with pytest.raises(pp.ParallelPlanError) as err:
        _ep("otherlib.muon", **model)
    assert err.value.payload["code"] == "parallel_unsupported", err.value.payload


def _pp(spec, mode = "lora"):
    return pp.plan({"parallel_mode": "custom", "parallel_spec": spec}, _host(2), _model(mode = mode))


def test_interleaved_pipeline_forwards_keep_replica_off():
    plan = _pp("pp=2,pp_schedule=interleaved1f1b,pp_microbatches=2")
    assert plan["env"].get("UNSLOTH_PP_KEEP_REPLICA") == "0", plan["env"]
    assert "UNSLOTH_PP_KEEP_REPLICA" in parallel_launch._PLAN_ENV


@pytest.mark.parametrize("spec", ["pp=2", "pp=2,pp_schedule=gpipe", "pp=2,pp_schedule=1f1b"])
def test_single_stage_schedules_keep_the_replica(spec):
    assert "UNSLOTH_PP_KEEP_REPLICA" not in _pp(spec)["env"]


def test_interleaved_pipeline_without_microbatches_is_refused_before_launch():
    with pytest.raises(pp.ParallelPlanError) as err:
        _pp("pp=2,pp_schedule=interleaved1f1b")
    payload = err.value.payload
    assert payload["code"] == "parallel_bad_spec", payload
    assert "pp_microbatches" in payload["message"], payload


def test_interleaved_pipeline_plans_full_finetuning():
    plan = _pp("pp=2,pp_schedule=interleaved1f1b,pp_microbatches=2", mode = "full")
    assert plan["launcher"] == "multi_process"
    assert plan["env"].get("UNSLOTH_PP_KEEP_REPLICA") == "0", plan["env"]


def test_interleaved_pipeline_float8_training_is_refused_before_launch():
    with pytest.raises(pp.ParallelPlanError) as err:
        _pp("pp=2,pp_schedule=interleaved1f1b,pp_microbatches=2", mode = "fp8")
    assert err.value.payload["code"] == "parallel_unsupported", err.value.payload
