# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
    monkeypatch.setattr(pp, "_zoo_keeps_shards", lambda: True)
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


@pytest.fixture
def _older_core(monkeypatch):
    """A Core without SWAP_AXES streams layers under DDP alone."""
    monkeypatch.delattr(pp._core_module("parallel_capabilities"), "SWAP_AXES")


@pytest.mark.parametrize("offload", ["auto", 4, "4"])
def test_ddp_keeps_offload_layers(offload):
    plan = pp.plan({"parallel_mode": "ddp", "offload_layers": offload}, _host(), _model())
    assert plan["mode"] == "ddp" and plan["spec"] == "dp=2", plan
    rows = {r["mode"]: r for r in plan["modes"]}
    assert rows["ddp"]["available"], rows["ddp"]
    for mode in ("fsdp2", "tp", "pp", "cp"):
        assert rows[mode]["available"], rows[mode]
    big = pp.plan({"parallel_mode": "ddp", "offload_layers": offload}, _host(), _model(need = 20.0))
    assert not any("FSDP2" in w for w in big["warnings"]), big["warnings"]


_LAYOUTS = [
    {"parallel_mode": "fsdp2"},
    {"parallel_mode": "tp"},
    {"parallel_mode": "pp"},
    {"parallel_mode": "cp"},
    {"parallel_mode": "custom", "parallel_spec": "dp=2,fsdp=1"},
    {"parallel_mode": "custom", "parallel_spec": "tp=2"},
]


@pytest.mark.parametrize("offload", ["auto", 4])
@pytest.mark.parametrize("request_", _LAYOUTS)
def test_every_layout_keeps_offload_layers(request_, offload):
    # 40 GB: over a GPU whole and over two sharded, so Auto has layers to stream.
    plan = pp.plan({**request_, "offload_layers": offload}, _host(), _model(need = 40.0))
    assert plan["mode"] == request_["parallel_mode"], plan
    assert plan["launcher"] == "multi_process" and "offload_layers" not in plan, plan


def test_expert_parallel_keeps_offload_layers():
    plan = pp.plan({"parallel_mode": "ep", "offload_layers": 2}, _host(), _moe(6.0))
    assert plan["mode"] == "ep" and "offload_layers" not in plan, plan


def test_auto_offload_is_off_where_fsdp2_shards_fit():
    # 20 GB is over one T4, but its FSDP2 shards fit without streaming.
    model = _model(need = 20.0)
    for request_ in (_LAYOUTS[0], _LAYOUTS[4]):
        plan = pp.plan({**request_, "offload_layers": "auto"}, _host(), model)
        assert plan["offload_layers"] == 0, plan
        asked = pp.plan({**request_, "offload_layers": 4}, _host(), model)
        assert "offload_layers" not in asked, asked
    tp = pp.plan({"parallel_mode": "tp", "offload_layers": "auto"}, _host(), model)
    assert "offload_layers" not in tp, tp


@pytest.mark.parametrize("need, off", [(10.0, True), (20.0, False), (None, False)])
def test_auto_offload_without_a_sharded_estimate_uses_the_whole_model(need, off):
    model = {**_model(need = need or 10.0), "required_gb": need, "per_gpu_gb": {}}
    plan = pp.plan({"parallel_mode": "fsdp2", "offload_layers": "auto"}, _host(), model)
    assert plan.get("offload_layers") == (0 if off else None), plan


def test_tensor_parallel_offload_needs_the_zoo_that_keeps_shards(monkeypatch):
    monkeypatch.setattr(pp, "_zoo_keeps_shards", lambda: False)
    with pytest.raises(pp.ParallelPlanError) as err:
        pp.plan({"parallel_mode": "tp", "offload_layers": 4}, _host(), _model())
    assert "pip install --upgrade unsloth_zoo" in err.value.payload["message"], err.value.payload
    assert pp.plan({"parallel_mode": "pp", "offload_layers": 4}, _host(), _model())["mode"] == "pp"
    assert pp.capabilities(_host())["offload_axes"] == ["cp", "dp", "ep", "fsdp", "pp"]


def test_capabilities_name_the_axes_core_streams_under(monkeypatch):
    assert pp.capabilities(_host())["offload_axes"] == ["cp", "dp", "ep", "fsdp", "pp", "tp"]
    monkeypatch.delattr(pp._core_module("parallel_capabilities"), "SWAP_AXES")
    assert pp.capabilities(_host())["offload_axes"] == ["dp"]


@pytest.mark.parametrize("request_", _LAYOUTS)
def test_an_older_core_refuses_offload_layers(request_, _older_core):
    with pytest.raises(pp.ParallelPlanError) as err:
        pp.plan({**request_, "offload_layers": "auto"}, _host(), _model())
    assert err.value.payload["code"] == "parallel_feature", err.value.payload
    assert '"ddp"' in err.value.payload["alternative"], err.value.payload


def test_an_older_core_refuses_expert_parallel_with_offload_layers(_older_core):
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


def test_block_swap_reaches_cores_rules(monkeypatch):
    caps, seen = pp._core_module("parallel_capabilities"), []
    monkeypatch.setattr(caps, "check", lambda query, cells: seen.append(query.block_swap))
    sizes = {"dp": 2, "tp": 1, "pp": 1, "cp": 1, "ep": 1, "fsdp": True}
    for offload in (None, "auto"):
        request_ = {"parallel_mode": "fsdp2", "offload_layers": offload}
        pp._core_check(sizes, _model(), _host(), request_)
    assert seen == [False, True]


def test_auto_with_offload_takes_ddp_when_the_model_fits():
    plan = pp.plan({"parallel_mode": "auto", "offload_layers": "auto"}, _host(), _model(need = 6.0))
    assert plan["mode"] == "ddp" and plan["spec"] == "dp=2", plan


def test_auto_with_an_offload_count_takes_ddp():
    plan = pp.plan({"parallel_mode": "auto", "offload_layers": 8}, _host(), _model(need = 20.0))
    assert plan["mode"] == "ddp" and "8 decoder layers" in plan["reason"], plan


def test_auto_with_offload_streams_under_ddp_within_cores_limits():
    request = {"parallel_mode": "auto", "offload_layers": "auto"}
    # 16 GB on 14.5 GB T4s: about 3 GB of 12 GB weights streams per rank.
    plan = pp.plan(request, _host(ram = 64.0), _model(need = 16.0, weights = 12.0))
    assert plan["mode"] == "ddp" and "streams about 2.9 GB" in plan["reason"], plan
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
    mixed = _host(gpus = [_t4(0, free = 4.0), _t4(1, free = 14.5)])
    alone = pp.plan(request, mixed, _model(need = 12.0, weights = 10.0))
    assert alone["mode"] == "single", alone


def test_auto_with_offload_takes_expert_parallel_before_streaming():
    """As Core does; a mixture of experts trains faster this way and needs no host RAM."""
    request = {"parallel_mode": "auto", "offload_layers": "auto"}
    moe = dict(weights = 18.0, safetensors = True)
    for ram in (64.0, 8.0):
        plan = pp.plan(request, _host(ram = ram), _moe(20.0, 11.0, **moe))
        assert plan["mode"] == "ep" and plan["offload_layers"] == 0, plan
    assert pp.plan(request, _host(), _moe(6.0, 4.0, **moe))["mode"] == "ddp"
    mixed = _host(gpus = [_t4(0, free = 11.0), _t4(1, free = 14.5)])
    for host in (mixed, {**mixed, "pins_gpu_ids": False}):
        plan = pp.plan(request, host, _moe(13.0, 7.0, expert_gb = 9.0, **moe))
        assert plan["mode"] != "ep" and "offload_layers" not in plan, plan
    # Not when the experts' halves do not fit, and never over a layer count or a VRAM budget of the user.
    small = pp.plan(request, _host(), _moe(20.0, 11.0, expert_gb = 4.0, **moe))
    assert small["mode"] == "ddp" and "offload_layers" not in small, small
    own = (
        {"offload_layers": 8},
        {"offload_vram_gb": 6},
        {"offload_vram_gb_per_device": [None, 6]},
        {"gpu_ids": [1, 0]},
    )
    for host, extra in [(_host(), o) for o in own] + [({**_host(), "device": "rocm"}, {})]:
        plan = pp.plan({**request, **extra}, host, _moe(20.0, 11.0, **moe))
        assert plan["mode"] != "ep" and "offload_layers" not in plan, (extra, plan)


@pytest.mark.parametrize(
    "facts",
    [
        {"quant_method": "gptq"},
        {"quant_method": "fp8"},
        {"quant_method": "bitsandbytes", "family": "falcon_h1"},
    ],
)
def test_checkpoints_core_cannot_load_to_host_keep_one_process(facts):
    # Core turns "auto" into 0 for these loads, so a streamed rank would load whole and OOM.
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
