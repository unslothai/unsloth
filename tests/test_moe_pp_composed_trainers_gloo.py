# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Mixture-of-experts models over two pipeline stages that tensor parallel or FSDP2 also share, against one process."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_cp_tp_rl_gloo import _close, _run, reference  # noqa: E402,F401  (the fixture)
from test_moe_pp_trainers_gloo import CLASSES  # noqa: E402

pytestmark = pytest.mark.timeout(900)
LAYOUTS = {"tp2_pp2": ("tp=2,pp=2", 1), "fsdp2_pp2": ("dp=2,pp=2,fsdp=1", 2)}
RUNS = {
    "lora-router_loss": dict(four = False, args = dict(router_aux_loss_coef = 0.5)),
    "qlora-router_loss": dict(four = True, args = dict(router_aux_loss_coef = 0.5)),
    "lora": dict(four = False, args = {}),
    "qlora": dict(four = True, args = {}),
}


@pytest.mark.parametrize("run", list(RUNS))
@pytest.mark.parametrize("kind", ["sft", "dpo", "grpo"])
@pytest.mark.parametrize(
    "arch", ["Qwen3Moe", "mm:qwen3_5_moe", "mm:qwen4_moe", "mm:qwen4_exp", "mm:gemma4_moe"]
)
@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_pp2_shared_with_tp_or_fsdp2_matches_one_process(
    reference,  # noqa: F811
    layout,
    arch,
    kind,
    run,
):
    pytest.importorskip("torch.distributed.pipelining")
    transformers = pytest.importorskip("transformers")
    if not (hasattr(transformers, "Gemma4Config") and hasattr(transformers, CLASSES[arch])):
        pytest.skip(reason = f"{arch} needs a newer transformers")
    if layout == "fsdp2_pp2" and kind != "sft":
        pytest.skip(reason = "refused: the last stage of these trainers takes no FSDP2 replicas")
    router_loss = run.endswith("router_loss")
    if router_loss and (kind == "grpo" or arch == "mm:gemma4_moe"):
        pytest.skip(reason = "GRPO trains without a router loss, and Gemma 4 has none")
    if run == "lora" and arch != "mm:gemma4_moe":
        pytest.skip(reason = "without the router loss these are checked in 4-bit only")
    if RUNS[run]["four"]:
        pytest.importorskip("bitsandbytes")
    axes, replicas = LAYOUTS[layout]
    run = dict(RUNS[run], gc = "unsloth")
    # The router loss is not linear in the rows: one process takes each replica's rows as a micro-batch.
    alone = dict(run, args = dict(run["args"], gradient_accumulation_steps = replicas))
    tmp, one = reference(kind, arch, 4, **alone)
    ranks = _run(tmp, kind, 4, arch, 4, axes, **run)
    whole = dict(ranks[-1], grads = {}, state = {})
    owned = {0: set(), 1: set()}
    for res in ranks:
        stage = int("stage 1" in res["stage"])
        assert f"stage {stage}" in res["stage"], res["stage"]
        assert res["ran"] == one["ran"] and res["ran"]["router_aux_loss"] == router_loss, res["ran"]
        owned[stage] |= set(res["grads"])
        for name, grad in res["grads"].items():
            if name in whole["grads"]:  # the other tensor parallel or FSDP2 rank of this stage
                torch.testing.assert_close(grad, whole["grads"][name], rtol = 1e-4, atol = 1e-7)
            whole["grads"][name], whole["state"][name] = grad, res["state"][name]
        assert res["losses"] == pytest.approx(whole["losses"], rel = 1e-6, abs = 1e-7)
    assert owned[0] and owned[1] and not owned[0] & owned[1], "both stages train their own layers"
    _close(whole, one, (layout, arch, kind))
