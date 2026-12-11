# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Automatic plans native FSDP2 with Core's auto CPU offload units for a full fine-tune whose shards do not fit,
instead of Layer split, only when host RAM holds the offloaded blocks."""

from __future__ import annotations

import os

import pytest

from core.training import parallel_launch
from core.training import parallel_plan as pp

_REPO_UNSLOTH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "unsloth")
)
_UNITS = "UNSLOTH_FSDP2_CPU_OFFLOAD_UNITS"


@pytest.fixture(autouse = True)
def _core_from_this_checkout(monkeypatch):
    def _core_file(*parts):
        path = os.path.join(_REPO_UNSLOTH, *parts)
        return path if os.path.isfile(path) else None

    monkeypatch.setattr(pp, "_core_file", _core_file)
    monkeypatch.setattr(pp, "_CORE_MODULES", {})
    for key in (
        "UNSLOTH_FSDP2_CPU_OFFLOAD",
        "UNSLOTH_FSDP2_CPU_OFFLOAD_FRACTION",
        _UNITS,
        "UNSLOTH_FSDP2_BNB_LOCAL",
    ):
        monkeypatch.delenv(key, raising = False)
    yield


def _host(
    n = 2,
    *,
    ram = 64.0,
    free = 14.5,
    fsdp2 = True,
    sm = 8,
):
    return {
        "platform": "linux",
        "device": "cuda",
        "distributed_backend": "nccl",
        "multi_process_reason": None,
        "gpus": [
            {"index": i, "name": "GPU", "total_gb": 14.7, "free_gb": free, "sm": sm}
            for i in range(n)
        ],
        "core": {"ddp": True, "fsdp2": fsdp2, "tp": True, "pp": True, "cp": True, "ep": True},
        "torch": (2, 9),
        "sm": sm,
        "transformers": (5, 0),
        "host_available_gb": ram,
        "bnb_steps_cpu": True,
    }


def _model(
    need,
    shard,
    *,
    mode = "full",
    world = 2,
):
    return {
        "required_gb": need,
        "per_gpu_gb": {1: need, world: shard},
        "is_moe": False,
        "family": "qwen3",
        "multimodal": False,
        "hybrid": False,
        "mode": mode,
        "trainer": "sft",
        "weights_gb": need / 4,
    }


# 2 bfloat16 GPUs at 14.5 GB free: need 30 = 28 GB of weights, gradients and optimizer state + 2 GB per GPU, so a shard is
# 14 + 2 = 16 GB (over 0.9 x 14.5). Core keeps 0.6 x 14.5 = 8.7 GB of shards per GPU: 5.3 GB per GPU on host, and
# host RAM must hold 2 x (1.5 x 5.3 + 4) = 23.9 GB.
_BIG = (30.0, 16.0)


def test_auto_plans_fsdp2_cpu_offload_when_shards_do_not_fit():
    plan = pp.plan({"parallel_mode": "auto"}, _host(ram = 64.0), _model(*_BIG))
    assert plan["mode"] == "fsdp2" and plan["spec"] == "dp=2,fsdp=1", plan
    assert plan["env"] == {"UNSLOTH_FSDP2_LAYOUT": "sharded", _UNITS: "auto"}, plan
    assert plan["launcher"] == "multi_process" and plan["world_size"] == 2, plan
    assert "CPU offload" in plan["reason"] and "5.3 GB per GPU in host RAM" in plan["reason"], plan
    assert any("host RAM" in note for note in plan["notes"]), plan
    # The panel's per-GPU figure is what stays on the GPU: 2 GB + the 8.7 GB budget.
    assert plan["estimate"]["per_gpu_gb"]["fsdp2"] == pytest.approx(10.7), plan


def test_gpus_without_bfloat16_keep_layer_split():
    # T4: Core trains full fine-tuning in float32 there and the offloaded blocks step on the host, far slower
    # than Layer split.
    t4 = pp.plan({"parallel_mode": "auto"}, _host(ram = 512.0, sm = 7), _model(*_BIG))
    assert t4["mode"] == "layer_split" and t4["env"] == {}, t4
    unknown = pp.plan({"parallel_mode": "auto"}, _host(sm = None), _model(*_BIG))
    assert unknown["mode"] == "layer_split", unknown
    rocm = pp.plan({"parallel_mode": "auto"}, dict(_host(sm = None), device = "rocm"), _model(*_BIG))
    assert rocm["mode"] == "fsdp2" and rocm["env"].get(_UNITS) == "auto", rocm
    explicit = pp.plan({"parallel_mode": "fsdp2"}, _host(sm = 7), _model(*_BIG))
    assert explicit["env"] == {"UNSLOTH_FSDP2_LAYOUT": "sharded"}, explicit


def test_low_host_ram_keeps_layer_split():
    plan = pp.plan({"parallel_mode": "auto"}, _host(ram = 23.0), _model(*_BIG))
    assert plan["mode"] == "layer_split" and plan["env"] == {}, plan
    assert pp.plan({"parallel_mode": "auto"}, _host(ram = 24.0), _model(*_BIG))["mode"] == "fsdp2"
    unknown = pp.plan({"parallel_mode": "auto"}, _host(ram = None), _model(*_BIG))
    assert unknown["mode"] == "layer_split", unknown


def test_runs_layer_split_holds_across_the_gpus_keep_layer_split():
    # 25 GB fits 2 x 0.9 x 14.5 = 26.1 GB across both GPUs: Layer split trains it with every step on the GPU.
    plan = pp.plan({"parallel_mode": "auto"}, _host(), _model(25.0, 14.5))
    assert plan["mode"] == "layer_split" and plan["env"] == {}, plan
    explicit = pp.plan({"parallel_mode": "fsdp2"}, _host(), _model(25.0, 14.5))
    assert explicit["env"] == {"UNSLOTH_FSDP2_LAYOUT": "sharded"}, explicit


def test_lora_and_runs_offload_cannot_save_keep_layer_split():
    lora = pp.plan({"parallel_mode": "auto"}, _host(), _model(*_BIG, mode = "lora"))
    assert lora["mode"] == "layer_split", lora
    # 22 GB per GPU of activations: no offload of the shards makes room for them.
    activations = pp.plan({"parallel_mode": "auto"}, _host(), _model(30.0, 22.0))
    assert activations["mode"] == "layer_split", activations


def test_kill_switch_and_missing_fsdp2_keep_layer_split(monkeypatch):
    assert pp.plan({"parallel_mode": "auto"}, _host(fsdp2 = False), _model(*_BIG))["mode"] == (
        "layer_split"
    )
    monkeypatch.setenv("UNSLOTH_FSDP2_CPU_OFFLOAD", "0")
    assert pp.plan({"parallel_mode": "auto"}, _host(), _model(*_BIG))["mode"] == "layer_split"
    monkeypatch.delenv("UNSLOTH_FSDP2_CPU_OFFLOAD")
    monkeypatch.setenv(_UNITS, "0")
    assert pp.plan({"parallel_mode": "auto"}, _host(), _model(*_BIG))["mode"] == "layer_split"


def test_decisions_that_fit_are_unchanged():
    host = _host()
    sharded = pp.plan({"parallel_mode": "auto"}, host, _model(20.0, 11.0))
    assert sharded["mode"] == "fsdp2" and sharded["env"] == {"UNSLOTH_FSDP2_LAYOUT": "sharded"}
    assert pp.plan({"parallel_mode": "auto"}, host, _model(6.0, 4.0))["mode"] == "ddp"
    assert pp.plan({"parallel_mode": "ddp"}, host, _model(*_BIG))["env"] == {}
    pinned = pp.plan({"parallel_mode": "auto", "gpu_ids": [0, 1]}, _host(ram = 8.0), _model(*_BIG))
    assert pinned["mode"] == "layer_split" and pinned["gpu_ids"] == [0, 1], pinned


def test_explicit_fsdp2_gets_cpu_offload_only_when_shards_do_not_fit():
    big = pp.plan({"parallel_mode": "fsdp2"}, _host(), _model(*_BIG))
    assert big["env"] == {"UNSLOTH_FSDP2_LAYOUT": "sharded", _UNITS: "auto"}, big
    assert big["reason"].endswith("on 2 GPUs, as requested."), big
    low_ram = pp.plan({"parallel_mode": "fsdp2"}, _host(ram = 8.0), _model(*_BIG))
    assert low_ram["env"] == {"UNSLOTH_FSDP2_LAYOUT": "sharded"}, low_ram
    fits = pp.plan({"parallel_mode": "fsdp2"}, _host(), _model(20.0, 11.0))
    assert fits["env"] == {"UNSLOTH_FSDP2_LAYOUT": "sharded"}, fits


def test_launcher_passes_the_offload_env_to_ranks():
    assert _UNITS in parallel_launch._PLAN_ENV


def test_bnb_optimizer_cpu_fallback_keeps_layer_split(monkeypatch):
    # bitsandbytes without CPU 8-bit Adam: Core steps the offloaded shards with fp32 AdamW, about 4x the state.
    old_bnb = dict(_host(), bnb_steps_cpu = False)
    assert pp.plan({"parallel_mode": "auto"}, old_bnb, _model(*_BIG))["mode"] == "layer_split"
    assert (
        pp.plan({"parallel_mode": "auto", "optim": "adamw_torch"}, old_bnb, _model(*_BIG))["mode"]
        == "fsdp2"
    )
    assert (
        pp.plan({"parallel_mode": "auto", "optim": "muon_8bit"}, _host(), _model(*_BIG))["mode"]
        == "layer_split"
    )
    monkeypatch.setenv("UNSLOTH_FSDP2_BNB_LOCAL", "0")
    assert pp.plan({"parallel_mode": "auto"}, _host(), _model(*_BIG))["mode"] == "layer_split"


_LION_ADEMAMIX = (
    "lion_8bit",
    "paged_lion_8bit",
    "lion_32bit",
    "paged_lion_32bit",
    "ademamix_8bit",
    "paged_ademamix_8bit",
    "ademamix",
    "paged_ademamix_32bit",
)


@pytest.mark.parametrize("optim", _LION_ADEMAMIX)
def test_lion_and_ademamix_get_cpu_offload_when_bitsandbytes_steps_cpu_shards(optim):
    # Core steps Lion / AdEMAMix on each rank's local shard, CPU-offloaded ones included (bitsandbytes 0.50+),
    # in 8-bit; Layer split used to be planned for a full fine-tune only FSDP2 CPU offload fits.
    for mode in ("auto", "fsdp2"):
        plan = pp.plan({"parallel_mode": mode, "optim": optim}, _host(), _model(*_BIG))
        assert plan["mode"] == "fsdp2", plan
        assert plan["env"] == {"UNSLOTH_FSDP2_LAYOUT": "sharded", _UNITS: "auto"}, plan


@pytest.mark.parametrize("optim", _LION_ADEMAMIX)
def test_lion_and_ademamix_without_local_cpu_shards_keep_layer_split(optim, monkeypatch):
    # Without local CPU shards Core refuses Lion / AdEMAMix under FSDP2 (torch has nothing to switch to), so
    # planning the offload would fail at the start of training. The 32-bit names used to be planned onto it.
    old_bnb = dict(_host(), bnb_steps_cpu = False)
    plan = pp.plan({"parallel_mode": "auto", "optim": optim}, old_bnb, _model(*_BIG))
    assert plan["mode"] == "layer_split" and plan["env"] == {}, plan
    explicit = pp.plan({"parallel_mode": "fsdp2", "optim": optim}, old_bnb, _model(*_BIG))
    assert explicit["env"] == {"UNSLOTH_FSDP2_LAYOUT": "sharded"}, explicit
    monkeypatch.setenv("UNSLOTH_FSDP2_BNB_LOCAL", "0")
    plan = pp.plan({"parallel_mode": "auto", "optim": optim}, _host(), _model(*_BIG))
    assert plan["mode"] == "layer_split" and plan["env"] == {}, plan


def test_local_shard_optimizers_mirror_core():
    import ast

    path = os.path.join(_REPO_UNSLOTH, "models", "fsdp2_native.py")
    if not os.path.isfile(path):
        pytest.skip(
            reason = "Core checkout (unsloth/models/fsdp2_native.py) not next to this Studio tree"
        )
    tree = ast.parse(open(path, encoding = "utf-8").read())
    core = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(getattr(t, "id", None) == "_BNB_LOCAL_SHARD_OPTIMS" for t in node.targets)
    )
    assert set(pp._BNB_LOCAL_OPTIMS) == set(core)
