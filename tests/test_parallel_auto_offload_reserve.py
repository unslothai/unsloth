# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Streamed DDP loads give the block swap planner the reserve the fit check counted, not its smaller default."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_parallel_auto import (  # noqa: E402
    _GiB,
    _from_pretrained,
    _offload_env,
    clean,  # noqa: F401  (fixture)
)

RESERVE = "UNSLOTH_PARALLEL_AUTO_OFFLOAD_RESERVE"
_T4_GIB = 14.46  # what auto measured free on each Kaggle T4


@pytest.fixture
def streamed(clean):  # noqa: F811
    mp, env, auto = clean
    mp.delenv(RESERVE, raising = False)
    # Expert parallel would take OLMoE first; off here to reach the DDP / block swap choice.
    mp.setenv("UNSLOTH_PARALLEL_AUTO_EP", "0")
    mp.delenv("UNSLOTH_PARALLEL_AUTO_OFFLOAD_RESOLVED", raising = False)
    yield mp, env, auto
    os.environ.pop(RESERVE, None)


def _fit_check(auto, tensors, budget):
    """(frozen weights, adapter, need) exactly as resolve_for_load's estimate sizes a fresh 16-bit LoRA load."""
    weights, trainable = auto.checkpoint_estimate(tensors, hidden_size = None)
    adapter = 4 * trainable
    state = auto.training_state_bytes(trainable)
    _, need = auto.decide(weights + adapter, state, budget)
    return weights, adapter, need


def test_streamed_load_keeps_the_fit_checks_reserve(streamed):
    mp, _, auto = streamed
    _offload_env(mp, auto)
    from test_parallel_auto import _BIG

    budget = int(7.5 * _GiB)
    weights, adapter, need = _fit_check(auto, _BIG, budget)
    kwargs = {"load_in_4bit": False}
    assert auto.resolve_for_load(_from_pretrained, ("org/model",), kwargs) == "ddp", auto._STATE[
        "reason"
    ]
    assert kwargs["offload_layers"] == "auto"
    planner = kwargs.get("device_map_planner_kwargs") or {}
    reserve = planner.get("reserve_bytes")
    assert reserve == need - weights, (reserve, need - weights)
    assert weights - (budget - reserve) == need - budget
    assert os.environ[RESERVE] == str(reserve)


def test_a_callers_planner_reserve_and_explicit_count_are_kept(streamed):
    mp, _, auto = streamed
    _offload_env(mp, auto)
    kwargs = {
        "load_in_4bit": False,
        "device_map_planner_kwargs": {"reserve_bytes": 123, "lora_rank": 8},
    }
    assert auto.resolve_for_load(_from_pretrained, ("org/model",), kwargs) == "ddp"
    assert kwargs["device_map_planner_kwargs"] == {"reserve_bytes": 123, "lora_rank": 8}
    auto._STATE.update(choice = None, reason = None)
    kwargs = {"load_in_4bit": False, "device_map_planner_kwargs": {"lora_rank": 8}}
    auto.resolve_for_load(_from_pretrained, ("org/model",), kwargs)
    assert kwargs["device_map_planner_kwargs"]["lora_rank"] == 8
    assert kwargs["device_map_planner_kwargs"]["reserve_bytes"] > 0
    auto._STATE.update(choice = None, reason = None)
    _offload_env(mp, auto, budget_gib = 64)
    kwargs = {"load_in_4bit": False}
    assert auto.resolve_for_load(_from_pretrained, ("org/model",), kwargs) == "ddp"
    assert "device_map_planner_kwargs" not in kwargs and RESERVE not in os.environ


def test_child_streams_with_the_parents_reserve(streamed):
    mp, env, auto = streamed
    _offload_env(mp, auto)
    parent = {"load_in_4bit": False}
    auto.resolve_for_load(_from_pretrained, ("org/model",), parent)
    reserve = parent["device_map_planner_kwargs"]["reserve_bytes"]
    environ = {
        "UNSLOTH_PARALLEL": "auto",
        "UNSLOTH_FSDP2": "0",
        "UNSLOTH_PARALLEL_AUTO_RESOLVED": "ddp",
        "UNSLOTH_PARALLEL_AUTO_OFFLOAD_RESOLVED": "1",
        "WORLD_SIZE": "2",
    }
    auto._STATE.update(choice = None, reason = None, offload = False)
    env.apply_parallel_env(environ)
    child = {"load_in_4bit": False}
    assert auto.resolve_for_load(_from_pretrained, ("org/model",), child) == "ddp"
    assert child["offload_layers"] == "auto"
    assert child["device_map_planner_kwargs"] == {"reserve_bytes": reserve}


_OLMOE = dict(
    hidden_size = 2048,
    intermediate_size = 1024,
    num_hidden_layers = 16,
    num_attention_heads = 16,
    num_key_value_heads = 16,
    num_experts = 64,
    num_experts_per_tok = 8,
    vocab_size = 50304,
    max_position_embeddings = 4096,
    tie_word_embeddings = False,
)


def _olmoe_checkpoint(tmp_path):
    """Save _OLMOE (allenai/OLMoE-1B-7B-0924's config) as config.json; tensor headers from a meta model, no weights."""
    transformers = pytest.importorskip("transformers")
    torch = pytest.importorskip("torch")
    config = transformers.OlmoeConfig(**_OLMOE)
    config.save_pretrained(tmp_path)
    with torch.device("meta"):
        model = transformers.OlmoeForCausalLM(config)
    tensors = [(k, "BF16", tuple(p.shape)) for k, p in model.state_dict().items()]
    return str(tmp_path), tensors


def test_olmoe_on_a_t4_streams_what_does_not_fit(streamed, tmp_path):
    mp, _, auto = streamed
    planner = pytest.importorskip("unsloth_zoo.device_map_planner")
    if not hasattr(planner, "plan_block_swap"):
        pytest.skip("this unsloth_zoo has no plan_block_swap")
    path, tensors = _olmoe_checkpoint(tmp_path)
    _offload_env(mp, auto, budget_gib = _T4_GIB)
    mp.setattr(auto, "_checkpoint_tensors", lambda *a, **k: tensors)
    budget = int(_T4_GIB * _GiB)
    weights, adapter, need = _fit_check(auto, tensors, budget)
    assert need > budget
    kwargs = {"load_in_4bit": False}
    assert auto.resolve_for_load(_from_pretrained, ("org/model",), kwargs) == "ddp", auto._STATE[
        "reason"
    ]
    assert kwargs["offload_layers"] == "auto"
    import torch

    plan = planner.plan_block_swap(
        path,
        max_memory = {0: budget},
        seq_len = 1024,
        placement = "spread",
        dtype = torch.float16,
        **(kwargs.get("device_map_planner_kwargs") or {}),
    )
    assert plan.reserve_bytes >= need - weights, (plan.describe(), need - weights)
    assert plan.swapped_bytes >= need - budget, (plan.describe(), need - budget)
