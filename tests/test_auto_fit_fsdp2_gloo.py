# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import multiprocessing
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

from _rendezvous_port import free_port  # noqa: E402

import _auto_fit_fsdp2_worker as worker  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (torch.distributed.is_available() and torch.distributed.is_gloo_available()),
    reason = "needs torch.distributed with gloo",
)

TOL = 1e-5
STEPS = worker.STEPS

# name: (grad accumulation steps, clip mode, micro-batch sync, bf16 compute, arm)
CASES = {
    "adamw": (1, None, "no_sync", False, "in_backward"),
    "estimate": (1, "estimate", "no_sync", False, "in_backward"),
    "exact": (1, "exact", "no_sync", False, "in_backward"),
    "lagged": (1, "lagged", "no_sync", False, "in_backward"),
    "per_tensor": (1, "per_tensor", "no_sync", False, "in_backward"),
    "ga2_no_sync": (2, "estimate", "no_sync", False, "in_backward"),
    "ga2_sync_gate": (2, "estimate", "every", False, "in_backward"),
    "ga2_exact": (2, "exact", "no_sync", False, "in_backward"),
    "accelerate_order": (1, "estimate", "no_sync", False, "in_backward_swap"),
    "bf16_reduce_fp32": (1, None, "no_sync", True, "in_backward"),
    "bf16_reduce_fp32_exact": (1, "exact", "no_sync", True, "in_backward"),
}


@pytest.fixture(scope = "module")
def results():
    pytest.importorskip("transformers")
    try:
        from torch.distributed.fsdp import fully_shard  # noqa: F401
    except ImportError:
        pytest.skip("torch without torch.distributed.fsdp.fully_shard")
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    port = free_port()
    procs = [ctx.Process(target = worker.run_rank, args = (r, port, queue, CASES)) for r in range(2)]
    for p in procs:
        p.start()
    out = {}
    for _ in procs:
        rank, result = queue.get(timeout = 240)
        out[rank] = result
    for p in procs:
        p.join(timeout = 60)
    skip = next((r["skip"] for r in out.values() if "skip" in r), None)
    if skip:
        pytest.skip(skip)
    return out


def _case(results, rank, case):
    r = results[rank][case]
    assert "error" not in r, f"rank {rank}:\n{r['error']}"
    return r


@pytest.mark.parametrize("case", list(CASES))
def test_weights_match_standard_fsdp2_and_single_process(results, case):
    ga, clip, sync, mp, arm = CASES[case]
    for rank in (0, 1):
        r = _case(results, rank, case)
        if mp:
            if clip is None:
                assert r["inb_vs_std"] == 0.0, r
                assert r["loss_vs_std"] == 0.0, r
                continue
            # bf16 clip-coefficient rounding diverges chaotically: bound only the first update.
            eps = torch.finfo(torch.float32).eps
            n = r["max_numel"] + 64
            assert r["norm0_vs_std"] <= n * eps, r
            bound = worker.LR * n * eps + 2 * eps * r["max_weight"]
            assert r["first_vs_std"] <= bound, (r["first_vs_std"], bound)
            continue
        assert r["moved"] > 1e-3, r
        if clip in (None, "exact"):
            assert r["std_vs_ref"] < TOL, r
            assert r["inb_vs_std"] < TOL, r
        assert r["inb_vs_ref"] < TOL, r
        assert r["norm_diff"] < 1e-5, r
        assert r["loss_diff"] < 1e-5, r
        want = (
            0
            if ga > 1
            else (STEPS if clip == "exact" else (1 if clip in ("estimate", "lagged") else 0))
        )
        assert r["inb_stats"]["measured_steps"] == want, r


def test_clip_modes_differ(results):
    for rank in (0, 1):
        ref = {
            c: _case(results, rank, c)["inb_vs_std"] for c in ("estimate", "lagged", "per_tensor")
        }
        assert min(ref.values()) > 1e-4, ref


@pytest.mark.parametrize("case", list(CASES))
def test_steps_in_backward_and_frees_each_group(results, case):
    for rank in (0, 1):
        r = _case(results, rank, case)
        inb, std = r["inb_stats"], r["std_stats"]
        assert len(inb["groups"]) >= 3, inb["groups"]
        ga, clip = CASES[case][0], CASES[case][1]
        deferred_steps = (
            (STEPS if clip == "exact" else 1) if ga > 1 and clip not in (None, "per_tensor") else 0
        )
        assert inb["late_steps"] == deferred_steps * inb["total_params"], inb
        kept = deferred_steps if clip == "exact" else min(deferred_steps, 1)
        assert inb["live_after_backward"] == [inb["total_params"]] * kept + [0] * (
            STEPS - kept
        ), inb
        assert all(n == std["total_params"] for n in std["live_after_backward"]), std
        if kept:
            continue
        if CASES[case][2] == "every" and CASES[case][0] > 1:
            assert inb["peak_live"] == inb["total_params"], inb
        else:
            assert inb["peak_live"] <= max(inb["groups"]), inb
            assert inb["peak_live"] < inb["total_params"], inb


def test_hooks_not_run_falls_back_to_step(results):
    for rank in (0, 1):
        r = _case(results, rank, "adamw")
        assert r["unarmed_vs_ref"] < TOL, r
        assert r["unarmed_late_steps"] == STEPS * r["inb_stats"]["total_params"], r
        assert r["unarmed_vs_ref"] < TOL, r


def test_planner_reads_which_fsdp2_groups_stay_whole(results):
    for rank in (0, 1):
        got = results[rank]["_gathered"]
        assert tuple(got["got"]) == tuple(got["want"]), got


def test_planner_sizes_whole_weights_in_the_param_dtype(results):
    """torch 2.15 keeps the MixedPrecisionPolicy on each FSDPParam only, not on the group."""
    for rank in (0, 1):
        got = results[rank]["_gathered_mp"]
        assert tuple(got["got"]) == tuple(got["want"]), got


def test_ranks_agree_on_the_memory_budget(results):
    assert results[0]["_min_over_ranks"] == results[1]["_min_over_ranks"] == 1000


def test_a_failed_budget_agreement_raises(results):
    assert (
        results[0]["_min_over_ranks_failure"] == results[1]["_min_over_ranks_failure"] == "raised"
    )
