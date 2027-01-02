# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_moe_pp_trainers_gloo as _pp2  # noqa: E402
from _cp_tp_rl_runs import close as _close  # noqa: E402
from _cp_tp_rl_runs import run_worker as _run  # noqa: E402
from pp_gloo_train import moe_layer_modes  # noqa: E402

pytestmark = _pp2.pytestmark
CLASSES, launch = _pp2.CLASSES, _pp2.launch
LAYOUTS = {"tp2_pp2": ("tp=2,pp=2", 1), "fsdp2_pp2": ("dp=2,pp=2,fsdp=1", 2)}
RUNS = {
    "lora-router_loss": dict(four = False, args = dict(router_aux_loss_coef = 0.5)),
    "qlora-router_loss": dict(four = True, args = dict(router_aux_loss_coef = 0.5)),
    "lora": dict(four = False, args = {}),
    "qlora": dict(four = True, args = {}),
}


def _cases():
    """Groups keep warm processes together; the CI shard runs two workers, more would top a runner's 16 GB."""
    for layout in LAYOUTS:
        for name, run in RUNS.items():
            group = pytest.mark.xdist_group(f"moe_pp_composed_{layout}_{run['four']}")
            yield pytest.param(layout, name, marks = group)


@pytest.mark.parametrize("kind", ["sft", "dpo", "grpo"])
@pytest.mark.parametrize(
    "arch",
    ["Qwen3Moe", "mm:qwen3_5_moe", "mm:qwen4_moe", "mm:qwen4_exp", "mm:gemma4_moe", "nemochonk"],
)
@pytest.mark.parametrize("layout,run", list(_cases()))
def test_pp2_shared_with_tp_or_fsdp2_matches_one_process(launch, tmp_path, layout, arch, kind, run):
    pytest.importorskip("torch.distributed.pipelining")
    transformers = pytest.importorskip("transformers")
    if CLASSES[arch] and not hasattr(transformers, CLASSES[arch]):
        pytest.skip(reason = f"{arch} needs a newer transformers")
    if layout == "fsdp2_pp2" and kind != "sft":
        pytest.skip(reason = "refused: the last stage of these trainers takes no FSDP2 replicas")
    router_loss = run.endswith("router_loss")
    no_router_loss = arch in ("mm:gemma4_moe", "nemochonk")
    if router_loss and (kind == "grpo" or no_router_loss):
        pytest.skip(reason = "GRPO, Gemma 4 and NemoChonk train without a router loss")
    if run == "lora" and not no_router_loss:
        pytest.skip(reason = "without the router loss these are checked in 4-bit only")
    trl = pytest.importorskip("trl")
    if kind == "grpo" and not hasattr(trl.GRPOTrainer, "_generate_single_turn"):
        pytest.skip(reason = "the worker records the rollouts of a newer TRL")
    if (
        router_loss
        and arch == "mm:qwen3_5_moe"
        and not hasattr(trl.SFTConfig, "router_aux_loss_coef")
    ):
        pytest.skip(reason = "TRL 0.23 stops: Transformers 5.5 returns no router loss for this model")
    if RUNS[run]["four"]:
        pytest.importorskip("bitsandbytes")
    axes, replicas = LAYOUTS[layout]
    run = dict(RUNS[run], gc = "unsloth")
    # The router loss is not linear in the rows: the reference takes each replica's rows as a micro-batch. Without it,
    # one batch: a forward's own mean weighs accumulated micro-batches equally, not by their tokens.
    parts = replicas if router_loss else 1
    alone = dict(run, args = dict(run["args"], gradient_accumulation_steps = parts))
    (one,) = _run(tmp_path, kind, 4 * replicas // parts, arch, 1, None, launch, **alone)
    for compiled in moe_layer_modes(arch):
        ranks = _run(tmp_path, kind, 4, arch, 4, axes, launch, compile = compiled, **run)
        _check_ranks(ranks, one, (layout, arch, kind), router_loss, compiled)


def _check_ranks(ranks, one, what, router_loss, compiled):
    whole = dict(ranks[-1], grads = {}, state = {})
    owned = {0: set(), 1: set()}
    for res in ranks:
        stage = int("stage 1" in res["stage"])
        assert f"stage {stage}" in res["stage"], res["stage"]
        assert (res["blocks_compiled"] > 0) == compiled, res["blocks_compiled"]
        ran = dict(one["ran"], compile = "block" if compiled else "eager")
        assert res["ran"] == ran and res["ran"]["router_aux_loss"] == router_loss, res["ran"]
        owned[stage] |= set(res["grads"])
        for name, grad in res["grads"].items():
            if name in whole["grads"]:
                torch.testing.assert_close(grad, whole["grads"][name], rtol = 1e-4, atol = 1e-7)
            whole["grads"][name], whole["state"][name] = grad, res["state"][name]
        assert res["losses"] == pytest.approx(whole["losses"], rel = 1e-6, abs = 1e-7)
    assert owned[0] and owned[1] and not owned[0] & owned[1], "both stages train their own layers"
    _close(whole, one, what)
