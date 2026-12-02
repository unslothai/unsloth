# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Expert parallel with as many experts as ranks (E = ep = 2, gloo CPU, fp32): each rank keeps one real expert, not
max(2, E / ep) slots of which half are zero padding. The 1-expert shard is still a 3-D stack: PEFT's ParamWrapper
and unsloth_zoo's MoE forward must not read it as a plain 2-D LoRA (gpt-oss, Llama 4 and Qwen3-VL-MoE failed that
way). Loss and every gradient match one process, the saved adapter equals the one-process file, and
UNSLOTH_EP_ONE_EXPERT_SHARD=0 restores 2 slots per rank."""

import os
import sys

import pytest
import torch
import transformers

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_ep_moe_families_gloo as T  # noqa: E402

FAMILY_EXPERTS_KEY = dict(
    olmoe = "num_experts",
    qwen3_moe = "num_experts",
    mixtral = "num_local_experts",
    glm4_moe = "n_routed_experts",
    gpt_oss = "num_local_experts",
    llama4 = "num_local_experts",
    qwen3_vl_moe = "num_experts",
)


def _two_experts(family):
    spec = T._family(family)
    key = FAMILY_EXPERTS_KEY[family]
    if "config" in spec:
        config = dict(spec["config"])
        text = config.get("text_config")
        if text is not None:
            config["text_config"] = dict(text, **{key: 2})
        else:
            config[key] = 2
        spec["config"] = config
    else:
        spec["overrides"] = dict(spec.get("overrides") or {}, **{key: 2})
    return spec


def _check(results, per_rank):
    assert all(r is not None and "error" not in r for r in results), results
    for r in results:
        assert r["experts"] == 2 and r["per_rank"] == per_rank, (r["experts"], r["per_rank"])
        got, want = r["loss"]
        assert got == pytest.approx(want, rel = 1e-6), r["loss"]
        got, want = r["norm"]
        assert got == pytest.approx(want, rel = 1e-5), r["norm"]
        got, want = r["grads"]
        assert set(got) == set(want), sorted(set(got) ^ set(want))[:6]
        assert (
            sum(1 for k in want if ".experts." in k and "lora_" in k) >= 4
        )  # both factors of both stacks
        for k in want:
            torch.testing.assert_close(got[k], want[k], rtol = 1e-5, atol = 1e-6, msg = k)


@pytest.mark.parametrize("family", sorted(FAMILY_EXPERTS_KEY))
def test_one_expert_per_rank_matches_one_process(family):
    if family == "gpt_oss" and int(transformers.__version__.split(".")[0]) < 5:
        pytest.skip(
            reason = "gpt_oss at E = 2 on transformers 4.x misses one process by ~2e-5 at 2 per rank on main too"
        )
    _check(T._spawn("_case_family", **_two_experts(family)), per_rank = 1)


@pytest.mark.parametrize("family", ("gpt_oss", "llama4", "qwen3_vl_moe", "olmoe"))
def test_one_expert_per_rank_saves_the_one_process_adapter(family):
    # The save gathers the 1-expert factor shards back to the whole stack: same keys, shapes and bytes as one process
    # (a 1-expert shard written as a 2-D LoRA would reload silently wrong in vanilla PEFT).
    results = T._spawn("_case_save", **_two_experts(family))
    assert all(r is not None and "error" not in r for r in results), results
    for r in results:
        assert r["worst"] == 0 and r["expert_keys"] > 0, r
        if not r["swapped"]:
            assert r["saved_shapes"] == r["trained_shapes"], r


def test_kill_switch_keeps_two_slots_per_rank(monkeypatch):
    monkeypatch.setenv("UNSLOTH_EP_ONE_EXPERT_SHARD", "0")
    _check(T._spawn("_case_family", **_two_experts("olmoe")), per_rank = 2)
