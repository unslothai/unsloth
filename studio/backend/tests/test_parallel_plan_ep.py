# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""parallel_plan.py follows Core on Automatic expert parallel and one expert per rank."""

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
    monkeypatch.setattr(pp, "_zoo_one_expert_shards", lambda: True, raising = False)
    monkeypatch.delenv("UNSLOTH_EP_ONE_EXPERT_SHARD", raising = False)
    monkeypatch.delenv("UNSLOTH_PARALLEL_AUTO_EP", raising = False)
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
        **{"safetensors": True, **extra},
    )


# ------------------------------------------------------------------ (b) Automatic expert parallel


def test_auto_picks_expert_parallel_when_only_an_expert_shard_fits():
    # 20 GB does not fit a T4 whole nor as FSDP2's 15 GB shard; ep=2 leaves 20 - 16 / 2 = 12 GB per rank.
    plan = pp.plan({"parallel_mode": "auto"}, _host(), _moe(20.0, shard = 15.0))
    assert plan["mode"] == "ep" and plan["spec"] == "ep=2", plan
    assert (
        plan["launcher"] == "multi_process" and "64 of its 128 routed experts" in plan["reason"]
    ), plan


def test_auto_takes_expert_parallel_before_fsdp2_as_core_does():
    plan = pp.plan({"parallel_mode": "auto"}, _host(), _moe(20.0, shard = 11.0))
    assert plan["mode"] == "ep" and plan["spec"] == "ep=2", plan


def test_auto_expert_parallel_on_eight_gpus_uses_every_rank():
    plan = pp.plan({"parallel_mode": "auto"}, _host(8), _moe(40.0, shard = 30.0, expert_gb = 36.0))
    assert plan["mode"] == "ep" and plan["spec"] == "ep=8" and plan["world_size"] == 8, plan


@pytest.mark.parametrize(
    "host, model, env",
    [
        (_host(), _moe(6.0), None),  # fits every GPU: DDP
        (_host(ep = False), _moe(20.0, shard = 11.0), None),  # no expert parallel in Core
        (_host(transformers = (4, 57)), _moe(20.0, shard = 11.0), None),  # per-expert modules
        (_host(), _moe(20.0, shard = 11.0, family = "jetmoe"), None),  # no parity run
        (_host(), _moe(20.0, shard = 11.0, mode = "full"), None),
        (_host(), _moe(20.0, shard = 11.0, expert_gb = None), None),
        (_host(), _moe(20.0, shard = 11.0, expert_gb = 4.0), None),  # 18 GB per rank does not fit
        (_host(), _moe(20.0, shard = 11.0), "0"),  # UNSLOTH_PARALLEL_AUTO_EP=0
        (_host(), _moe(20.0, shard = 11.0, quant_method = "mxfp4"), None),  # Core does not size it
        (_host(), _moe(20.0, shard = 11.0, quant_method = "fp8"), None),
        (_host(), _moe(20.0, shard = 11.0, adapter = True), None),  # loads whole on every rank
        (_host(), _moe(20.0, shard = 11.0, safetensors = False), None),  # .bin loads whole too
    ],
)
def test_auto_keeps_expert_parallel_off_where_core_would(host, model, env, monkeypatch):
    if env is not None:
        monkeypatch.setenv("UNSLOTH_PARALLEL_AUTO_EP", env)
    plan = pp.plan({"parallel_mode": "auto"}, host, model)
    assert plan["mode"] != "ep", plan


def test_auto_takes_expert_parallel_on_a_bitsandbytes_checkpoint():
    model = _moe(20.0, shard = 15.0, quant_method = "bitsandbytes", prequantized = True)
    plan = pp.plan({"parallel_mode": "auto"}, _host(), model)
    assert plan["mode"] == "ep" and plan["spec"] == "ep=2", plan


def test_auto_with_offload_never_picks_expert_parallel():
    # Expert parallel refuses block swap (Core's "ep x memory" rule).
    plan = pp.plan({"parallel_mode": "auto", "offload_layers": 4}, _host(), _moe(20.0, shard = 15.0))
    assert plan["mode"] != "ep", plan


# ------------------------------------------------------------------ (c) one expert per rank


def test_ep_size_takes_one_expert_per_rank_when_core_shards_it():
    assert pp._ep_size(8, 8, 1) == 8 and pp._ep_size(8, 8, 2) == 4 and pp._ep_size(8, 8) == 4
    assert pp._ep_size(2, 2, 1) == 2 and pp._ep_size(2, 2, 2) == 2  # no ep fits: the whole world


def test_mixtral_on_eight_gpus_is_ep8_for_a_16bit_stack():
    host = _host(8)
    mixtral = _moe(6.0, experts = 8, family = "mixtral")
    plan = pp.plan({"parallel_mode": "ep", "load_in_4bit": False}, host, mixtral)
    assert plan["spec"] == "ep=8", plan
    assert not any("replicas" in n for n in plan["notes"]), plan["notes"]


@pytest.mark.parametrize("case", ["qlora", "prequantized", "bnb_name", "kill_switch", "old_zoo"])
def test_two_experts_per_rank_where_core_keeps_two(case, monkeypatch):
    host = _host(8)
    model = _moe(6.0, experts = 8, family = "mixtral", mode = "qlora" if case == "qlora" else "lora")
    request = {"parallel_mode": "ep"}
    if case == "prequantized":
        model["prequantized"] = True
    elif case == "bnb_name":
        request["model_name"] = "unsloth/Mixtral-8x7B-v0.1-bnb-4bit"
    elif case == "kill_switch":
        monkeypatch.setenv("UNSLOTH_EP_ONE_EXPERT_SHARD", "0")
    elif case == "old_zoo":
        monkeypatch.setattr(pp, "_zoo_one_expert_shards", lambda: False, raising = False)
    plan = pp.plan(request, host, model)
    assert plan["spec"] == "ep=4", plan
    assert any("x 2 replicas" in n for n in plan["notes"]), plan["notes"]


def test_zoo_one_expert_shards_reads_the_zoo_source(tmp_path, monkeypatch):
    monkeypatch.undo()
    pkg = tmp_path / "unsloth_zoo"
    (pkg / "temporary_patches").mkdir(parents = True)
    (pkg / "__init__.py").write_text("")
    moe = pkg / "temporary_patches" / "moe_utils.py"
    real_find_spec = pp.importlib.util.find_spec

    def find_spec(name, *args, **kwargs):
        if name == "unsloth_zoo":
            return types.SimpleNamespace(origin = str(pkg / "__init__.py"))
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(pp.importlib.util, "find_spec", find_spec)
    moe.write_text("def other():\n    pass\n")
    assert pp._zoo_one_expert_shards() is False
    moe.write_text("def _is_one_expert_stack(wrapper, num_experts):\n    return True\n")
    assert pp._zoo_one_expert_shards() is True


def test_model_facts_carry_experts_and_prequantization(monkeypatch):
    import transformers

    from utils.hardware import hardware as hw

    config = transformers.Qwen3MoeConfig(
        hidden_size = 2048,
        moe_intermediate_size = 768,
        num_experts = 128,
        num_hidden_layers = 48,
        num_attention_heads = 32,
        num_key_value_heads = 4,
        vocab_size = 151936,
    )
    monkeypatch.setattr(
        hw,
        "estimate_required_model_memory_gb",
        lambda *a, **k: (
            70.0,
            {"vram_breakdown": {"model_weights_gb": 57.0, "min_per_gpu_2": 40.0}},
        ),
    )
    monkeypatch.setattr(hw, "_resolve_model_identifier_for_gpu_estimate", lambda name, **k: name)
    monkeypatch.setattr(hw, "_load_config_for_gpu_estimate", lambda name, **k: config)
    monkeypatch.setattr(pp, "_has_safetensors", lambda name, token: True)
    lora = pp.model_facts("Qwen/Qwen3-30B-A3B", load_in_4bit = False)
    assert lora["safetensors"] is True, lora
    assert lora["adapter"] is False, lora
    # 2048 x 768 x 3 x 128 x 48 bf16 elements of routed experts.
    assert lora["expert_gb"] == pytest.approx(
        2048 * 768 * 3 * 128 * 48 * 2 / 1024**3, rel = 1e-3
    ), lora
    assert lora["num_experts"] == 128 and not lora["prequantized"], lora
    qlora = pp.model_facts("Qwen/Qwen3-30B-A3B", load_in_4bit = True)
    assert 0 < qlora["expert_gb"] < lora["expert_gb"] / 3, qlora
    config.quantization_config = {"quant_method": "fp8"}
    fp8 = pp.model_facts("Qwen/Qwen3-30B-A3B-FP8", load_in_4bit = False)
    assert fp8["prequantized"] and fp8["quant_method"] == "fp8", fp8
    config.quantization_config = {"quant_method": "bitsandbytes", "load_in_4bit": True}
    bnb = pp.model_facts("unsloth/Qwen3-30B-A3B-bnb-4bit", load_in_4bit = False)
    # A 4-bit checkpoint's experts are charged at their 4-bit size even on a 16-bit request.
    assert (
        bnb["quant_method"] == "bitsandbytes" and 0 < bnb["expert_gb"] < lora["expert_gb"] / 3
    ), bnb


@pytest.mark.parametrize("model_type", ["gemma4", "qwen4_moe"])
def test_automatic_reads_the_expert_count_of_a_multimodal_moe(monkeypatch, model_type):
    from utils.hardware import hardware as hw

    text = types.SimpleNamespace(
        model_type = f"{model_type}_text",
        hidden_size = 2816,
        intermediate_size = 2112,
        moe_intermediate_size = 704,
        num_experts = 128,
        num_hidden_layers = 30,
        num_attention_heads = 16,
        num_key_value_heads = 8,
        vocab_size = 262144,
    )
    config = types.SimpleNamespace(
        model_type = model_type, text_config = text, vision_config = types.SimpleNamespace()
    )
    monkeypatch.setattr(
        hw,
        "estimate_required_model_memory_gb",
        lambda *a, **k: (
            24.4,
            {"vram_breakdown": {"model_weights_gb": 16.7, "min_per_gpu_2": 13.0}},
        ),
    )
    monkeypatch.setattr(hw, "_resolve_model_identifier_for_gpu_estimate", lambda name, **k: name)
    monkeypatch.setattr(hw, "_load_config_for_gpu_estimate", lambda name, **k: config)
    monkeypatch.setattr(pp, "_has_safetensors", lambda name, token: True)
    facts = pp.model_facts("me/moe", load_in_4bit = True)
    assert facts["num_experts"] == 128 and facts["is_moe"] and facts["family"] == model_type, facts
    cards = [{"index": i, "name": "RTX 3090", "total_gb": 23.6, "free_gb": 23.2} for i in range(2)]
    plan = pp.plan({"parallel_mode": "auto", "load_in_4bit": True}, _host(gpus = cards), facts)
    assert plan["mode"] == "ep", plan


def test_model_facts_flag_an_adapter_resolved_to_its_base(monkeypatch):
    import transformers

    from utils.hardware import hardware as hw

    config = transformers.Qwen3MoeConfig(num_experts = 8, num_hidden_layers = 2)
    monkeypatch.setattr(hw, "estimate_required_model_memory_gb", lambda *a, **k: (20.0, {}))
    monkeypatch.setattr(
        hw, "_resolve_model_identifier_for_gpu_estimate", lambda name, **k: "base/moe"
    )
    monkeypatch.setattr(hw, "_load_config_for_gpu_estimate", lambda name, **k: config)
    monkeypatch.setattr(pp, "_is_lora", lambda name, token: True)
    monkeypatch.setattr(pp, "_has_safetensors", lambda name, token: True)
    assert pp.model_facts("me/moe-lora", load_in_4bit = False)["adapter"] is True


def test_has_safetensors_reads_a_local_checkpoint(tmp_path):
    (tmp_path / "pytorch_model.bin").write_bytes(b"")
    (tmp_path / "adapter_model.safetensors").write_bytes(b"")
    assert pp._has_safetensors(str(tmp_path), None) is False
    (tmp_path / "model-00001-of-00002.safetensors").write_bytes(b"")
    assert pp._has_safetensors(str(tmp_path), None) is True


# ------------------------------------------------------------------ custom ep spec vs the GPU count


@pytest.mark.parametrize("spec, gpus", [("ep=4", 2), ("ep=2", 3), ("ep=4", 6)])
def test_custom_ep_that_does_not_divide_the_ranks_is_refused_before_launch(spec, gpus):
    with pytest.raises(pp.ParallelPlanError) as err:
        pp.plan({"parallel_mode": "custom", "parallel_spec": spec}, _host(gpus), _moe(20.0))
    payload = err.value.payload
    assert payload["code"] == "parallel_world_mismatch", payload
    assert f"ep={spec.split(',')[0].split('=')[1]}" in payload["message"]


@pytest.mark.parametrize(
    "spec, gpus",
    [("ep=2", 2), ("ep=2", 4), ("ep=2,cp=2", 4), ("ep=2,tp=2", 4), ("ep=4", 4), ("ep=2,fsdp=1", 2)],
)
def test_custom_ep_that_divides_the_ranks_still_plans(spec, gpus):
    plan = pp.plan({"parallel_mode": "custom", "parallel_spec": spec}, _host(gpus), _moe(20.0))
    assert plan["launcher"] == "multi_process"


@pytest.mark.parametrize(
    "spec, gpus", [("ep=2,tp=2,fsdp=1", 4), ("ep=2,tp=2,cp=2", 8), ("ep=2,pp=2", 4)]
)
def test_custom_ep_with_another_axis_keeps_the_unsupported_refusal(spec, gpus):
    with pytest.raises(pp.ParallelPlanError) as err:
        pp.plan({"parallel_mode": "custom", "parallel_spec": spec}, _host(gpus), _moe(20.0))
    assert err.value.payload["code"] == "parallel_unsupported", err.value.payload
    assert err.value.payload["message"].startswith("Expert parallel"), err.value.payload


@pytest.mark.parametrize("optim", ["muon", "adafactor", "adamw_8bit", "otherlib.muon"])
def test_auto_says_why_another_muon_skips_expert_parallel(optim):
    # Unsloth's Muon reads the whole weight over the GPUs (#25898); another library's does not.
    plan = pp.plan({"parallel_mode": "auto", "optim": optim}, _host(), _moe(20.0, shard = 11.0))
    said = any("Expert parallel is off" in note for note in plan.get("notes") or [])
    if optim == "otherlib.muon":
        assert plan["mode"] != "ep" and said, plan
    else:
        assert plan["mode"] == "ep" and not said, plan


def test_muon_note_only_when_adamw_would_get_expert_parallel():
    model = _moe(20.0, shard = 11.0, ep_blocker = "experts cannot be sharded for this family")
    plan = pp.plan({"parallel_mode": "auto", "optim": "otherlib.muon"}, _host(), model)
    assert plan["mode"] != "ep", plan
    assert not any("Expert parallel is off" in note for note in plan.get("notes") or []), plan
