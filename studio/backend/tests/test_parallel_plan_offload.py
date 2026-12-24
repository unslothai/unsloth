# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""parallel_plan.py follows Core on offload layers (block swap) under DDP."""

from __future__ import annotations

import os
import types

import pytest

from core.training import parallel_plan as pp

_REPO_UNSLOTH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "unsloth")
)


@pytest.fixture(autouse = True)
def _core_from_this_checkout(monkeypatch):
    def _core_file(*parts):
        path = os.path.join(_REPO_UNSLOTH, *parts)
        return path if os.path.isfile(path) else None

    monkeypatch.setattr(pp, "_core_file", _core_file)
    monkeypatch.setattr(pp, "_CORE_MODULES", {})
    yield


def _t4(index, free = 14.5):
    return {"index": index, "name": "Tesla T4", "total_gb": 14.7, "free_gb": free}


def _host(
    n = 2,
    *,
    ep = True,
    ram = 64.0,
    transformers = (5, 0),
    gpus = None,
):
    return {
        "platform": "linux",
        "device": "cuda",
        "distributed_backend": "nccl",
        "multi_process_reason": None,
        "gpus": gpus if gpus is not None else [_t4(i) for i in range(n)],
        "core": {"ddp": True, "fsdp2": True, "tp": True, "pp": True, "cp": True, "ep": ep},
        "torch": (2, 9),
        "sm": 7,
        "transformers": transformers,
        "host_available_gb": ram,
    }


def _model(
    need = 6.0,
    shard = None,
    *,
    mode = "lora",
    weights = None,
    **extra,
):
    per = {n: (shard if shard is not None else need / n + 1) for n in (1, 2, 4, 8)}
    per[1] = need
    if shard is not None:
        per[8] = shard / 4
    return {
        "required_gb": need,
        "per_gpu_gb": per,
        "is_moe": False,
        "family": "qwen3",
        "multimodal": False,
        "hybrid": False,
        "mode": mode,
        "trainer": "sft",
        "weights_gb": weights,
        **extra,
    }


def _moe(
    need,
    shard = None,
    *,
    experts = 128,
    expert_gb = 16.0,
    family = "qwen3_moe",
    **extra,
):
    return _model(
        need,
        shard,
        is_moe = True,
        family = family,
        num_experts = experts,
        expert_gb = expert_gb,
        **extra,
    )


# ------------------------------------------------------------------ offload layers under DDP


@pytest.mark.parametrize("offload", ["auto", 4, "4"])
def test_ddp_keeps_offload_layers(offload):
    plan = pp.plan({"parallel_mode": "ddp", "offload_layers": offload}, _host(), _model())
    assert plan["mode"] == "ddp" and plan["spec"] == "dp=2", plan
    rows = {r["mode"]: r for r in plan["modes"]}
    assert rows["ddp"]["available"], rows["ddp"]
    for mode in ("fsdp2", "tp", "pp", "cp"):
        assert not rows[mode]["available"] and "Offload layers" in rows[mode]["reason"], rows[mode]
    # Over one GPU the advice is not FSDP2, which refuses block swap.
    big = pp.plan({"parallel_mode": "ddp", "offload_layers": offload}, _host(), _model(need = 20.0))
    assert not any("FSDP2" in w for w in big["warnings"]), big["warnings"]


@pytest.mark.parametrize(
    "request_",
    [
        {"parallel_mode": "fsdp2"},
        {"parallel_mode": "tp"},
        {"parallel_mode": "custom", "parallel_spec": "dp=2,fsdp=1"},
        {"parallel_mode": "custom", "parallel_spec": "tp=2"},
    ],
)
def test_other_layouts_refuse_offload_layers(request_):
    with pytest.raises(pp.ParallelPlanError) as err:
        pp.plan({**request_, "offload_layers": "auto"}, _host(), _model())
    assert err.value.payload["code"] == "parallel_feature", err.value.payload
    assert '"ddp"' in err.value.payload["alternative"], err.value.payload


def test_expert_parallel_refuses_offload_layers():
    with pytest.raises(pp.ParallelPlanError) as err:
        pp.plan({"parallel_mode": "ep", "offload_layers": 2}, _host(), _moe(6.0))
    assert err.value.payload["code"] == "parallel_feature", err.value.payload


def test_custom_data_parallel_keeps_offload_layers():
    plan = pp.plan(
        {"parallel_mode": "custom", "parallel_spec": "dp=2", "offload_layers": "auto"},
        _host(),
        _model(),
    )
    assert plan["spec"] == "dp=2" and plan["launcher"] == "multi_process", plan


def test_block_swap_reaches_cores_rules():
    # Core refuses block swap under FSDP2 (parallel_capabilities RULES "fsdp2 x memory").
    sizes = {"dp": 2, "tp": 1, "pp": 1, "cp": 1, "ep": 1, "fsdp": True}
    pp._core_check(sizes, _model(), _host(), {"parallel_mode": "fsdp2"})
    with pytest.raises(pp.ParallelPlanError) as err:
        pp._core_check(
            sizes, _model(), _host(), {"parallel_mode": "fsdp2", "offload_layers": "auto"}
        )
    assert "block swap" in err.value.payload["message"].lower(), err.value.payload


def test_auto_with_offload_takes_ddp_when_the_model_fits():
    plan = pp.plan({"parallel_mode": "auto", "offload_layers": "auto"}, _host(), _model(need = 6.0))
    assert plan["mode"] == "ddp" and plan["spec"] == "dp=2", plan


def test_auto_with_an_offload_count_takes_ddp():
    # Core: an explicit offload_layers = N takes DDP, as FSDP2 refuses block swap.
    plan = pp.plan({"parallel_mode": "auto", "offload_layers": 8}, _host(), _model(need = 20.0))
    assert plan["mode"] == "ddp" and "8 decoder layers" in plan["reason"], plan


def test_auto_with_offload_streams_under_ddp_within_cores_limits():
    request = {"parallel_mode": "auto", "offload_layers": "auto"}
    # 16 GB on 14.5 GB T4s: about 3 GB of 12 GB weights streams per rank.
    plan = pp.plan(request, _host(ram = 64.0), _model(need = 16.0, weights = 12.0))
    assert plan["mode"] == "ddp" and "streams about 2.9 GB" in plan["reason"], plan
    # Not enough host RAM for one streamed copy per rank, more than half the weights over, unknown weights or
    # host RAM, or full finetuning: one process, as before.
    for host, model in (
        (_host(ram = 8.0), _model(need = 16.0, weights = 12.0)),
        (_host(ram = None), _model(need = 16.0, weights = 12.0)),
        (_host(), _model(need = 30.0, weights = 20.0)),
        (_host(), _model(need = 16.0)),
        (_host(), _model(need = 16.0, weights = 12.0, mode = "full")),
    ):
        legacy = pp.plan(request, host, model)
        assert legacy["launcher"] == "single_process", (host, model, legacy)
        assert "Offload layers" in legacy["reason"], legacy
    # A card that holds the model alone still trains it alone.
    mixed = _host(gpus = [_t4(0, free = 4.0), _t4(1, free = 14.5)])
    alone = pp.plan(request, mixed, _model(need = 12.0, weights = 10.0))
    assert alone["mode"] == "single", alone


@pytest.mark.parametrize(
    "facts",
    [
        {"quant_method": "gptq"},
        {"quant_method": "fp8"},
        {"quant_method": "bitsandbytes", "family": "falcon_h1"},
    ],
)
def test_checkpoints_core_cannot_load_to_host_keep_one_process(facts):
    # Core turns offload_layers = "auto" into 0 for these loads, so a streamed rank would load whole and OOM.
    for offload, need in (("auto", 16.0), (8, 20.0)):
        model = _model(need = need, weights = 12.0, **facts)
        plan = pp.plan({"parallel_mode": "auto", "offload_layers": offload}, _host(ram = 64.0), model)
        assert plan["launcher"] == "single_process", (facts, offload, plan)
    plan = pp.plan(
        {"parallel_mode": "auto", "offload_layers": "auto"},
        _host(ram = 64.0),
        _model(need = 16.0, weights = 12.0, quant_method = "bitsandbytes"),
    )
    assert plan["mode"] == "ddp", plan


def test_model_facts_carry_the_weight_size(monkeypatch):
    from utils.hardware import hardware as hw

    monkeypatch.setattr(
        hw,
        "estimate_required_model_memory_gb",
        lambda *a, **k: (
            20.0,
            {"vram_breakdown": {"model_weights_gb": 15.3, "min_per_gpu_2": 11.0}},
        ),
    )
    monkeypatch.setattr(hw, "_resolve_model_identifier_for_gpu_estimate", lambda name, **k: name)
    monkeypatch.setattr(hw, "_load_config_for_gpu_estimate", lambda name, **k: None)
    facts = pp.model_facts("Qwen/Qwen3-8B", load_in_4bit = False)
    assert facts["weights_gb"] == 15.3 and facts["required_gb"] == 20.0, facts
