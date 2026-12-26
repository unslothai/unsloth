# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_pp_moe_checkpoint_gloo import CASES, FAMILIES, _checkpoint, _close, _train  # noqa: E402


@pytest.mark.parametrize("compile", ["eager", "block"])
@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("family", FAMILIES)
def test_cp2_moe_trainer_matches_one_process(family, case, compile, tmp_path):
    trl = pytest.importorskip("trl")
    if "router_aux_loss_coef" not in getattr(trl.SFTConfig, "__dataclass_fields__", {}):
        pytest.skip("this TRL's SFTConfig has no router_aux_loss_coef")
    four = CASES[case].get("four", 0)
    if four:
        pytest.importorskip("bitsandbytes")
    path = str(tmp_path / "model")
    _checkpoint(family, path)
    blocks = compile == "block"
    if blocks and tuple(int(x) for x in torch.__version__.split(".")[:2]) < (2, 13):
        pytest.skip("compiled blocks over several ranks need torch 2.13")
    # Ernie 4.5 has no CP router loss yet, so aux stays off.
    for aux in (True, False) if family == "qwen3_moe" else (family != "ernie4_5_moe",):
        extra = {}
        if blocks:
            # Needs Unsloth's experts: transformers' make the compiled layer depend on token count.
            extra = dict(
                TEST_BLOCK_COMPILE = "1", TEST_UNSLOTH_EXPERTS = "1", UNSLOTH_BLOCK_MOE = "inside"
            )
        if four:
            # oneDNN bf16 matmul on avx512_bf16 rounds shard and batch differently: pin AVX2.
            extra["ONEDNN_MAX_CPU_ISA"] = "AVX2"
        [one] = _train(str(tmp_path), f"one{int(aux)}", 1, path, CASES[case], aux, **extra)
        two = _train(str(tmp_path), f"two{int(aux)}", 2, path, CASES[case], aux, axis = "cp", **extra)
        limit = 2e-5
        for res in two:
            assert res["cp_size"] == 2 and one["cp_size"] == 1
            assert res["memory"] == "gc" and res["compiled"] == one["compiled"] == compile
            assert (res["packed"] > 0) == bool(four)
            assert res["loss"] == pytest.approx(one["loss"], abs = 1e-5)
            if compile == "block":
                [stats] = res["blocks"].values()
                assert stats["compiled"] == 4 and not stats["fallback"], stats
                for key, more in (("graph_breaks", 0), ("recompiles", 1)):
                    reasons = "\n".join(res["used"]["recompile_reasons"])
                    assert res["used"][key] <= one["used"][key] + more, (key, reasons)
            assert len(one["grads"]) == 4
            for step, want in one["grads"].items():
                _close(res["grads"][step], want, limit)
            _close(res["weights"], one["weights"], limit)


@pytest.mark.parametrize("gc", ["unsloth", "unsloth_nonre"])
@pytest.mark.parametrize("family", FAMILIES)
def test_cp2_moe_with_unsloth_checkpointing_matches_one_process(family, gc, tmp_path):
    trl = pytest.importorskip("trl")
    if "router_aux_loss_coef" not in getattr(trl.SFTConfig, "__dataclass_fields__", {}):
        pytest.skip("this TRL's SFTConfig has no router_aux_loss_coef")
    if tuple(int(x) for x in torch.__version__.split(".")[:2]) < (2, 13):
        pytest.skip("compiled blocks over several ranks need torch 2.13")
    path = str(tmp_path / "model")
    _checkpoint(family, path)
    aux = gc == "unsloth_nonre" and family != "ernie4_5_moe"
    extra = {"TEST_BLOCK_COMPILE": "1", "TEST_UNSLOTH_GC": gc}
    [one] = _train(str(tmp_path), "one", 1, path, CASES["lora_experts"], aux)
    two = _train(str(tmp_path), "two", 2, path, CASES["lora_experts"], aux, axis = "cp", **extra)
    for res in two:
        assert res["cp_size"] == 2 and res["gc_stats"]["checkpoint_calls"] > 0, res["gc_stats"]
        assert res["memory"].startswith("unsloth") and res["compiled"] == "block", res["memory"]
        assert res["loss"] == pytest.approx(one["loss"], abs = 1e-5)
        for step, want in one["grads"].items():
            _close(res["grads"][step], want, 2e-5)
        _close(res["weights"], one["weights"], 2e-5)


@pytest.mark.parametrize("compile", ["eager", "block"])
@pytest.mark.parametrize("memory", ["none", "gc", "unsloth_gc", "unsloth_offload"])
@pytest.mark.parametrize("mode", ["lora", "qlora"])
def test_the_default_run_is_supported(mode, memory, compile):
    from unsloth import parallel_capabilities as caps
    for kw in ({}, {"router_aux_loss": False}, {"expert_lora": False}):
        query = caps.Query(
            **{
                **dict(trainer = "sft", family = "mixtral", moe = True, router_aux_loss = True),
                **dict(expert_lora = True, cp = 2, cp_backend = "ulysses", torch = (2, 15)),
                **dict(mode = mode, memory = memory, compile = compile, **kw),
            }
        )
        status, cell = caps.cell_status(query)
        assert status == "supported", (kw, cell)
        caps.check(query)
