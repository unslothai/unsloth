# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""GRPO and generate() on tensor parallel x native FSDP2 (gloo CPU ranks) against one process: greedy answers,
losses, the first step's gradients and the trained adapter."""

import pytest
import torch

from tests.test_cp_tp_rl_gloo import _close, _run

pytestmark = pytest.mark.timeout(900)


@pytest.mark.parametrize(
    "arch, run",
    [("Qwen3", {}), ("Qwen3", {"four": True}), ("Qwen3Moe", {})],
    ids = ["qwen3", "qwen3-4bit", "qwen3_moe"],
)
def test_grpo_matches_one_process(tmp_path, arch, run):
    run = dict(run, args = dict(top_k = 1), generate_after = True)
    one = _run(tmp_path, "grpo", 4, arch, 1, None, **run)[0]
    results = _run(tmp_path, "grpo", 2, arch, 4, "dp=2,tp=2,fsdp=1", **run)
    answers = {}
    for rank, got in enumerate(results):
        assert got["is_tp"] and got["generated"] and got["four_bit"] == one["four_bit"]
        assert (
            got["answers"] == results[rank - rank % 2]["answers"]
        ), "tensor parallel ranks sampled apart"
        answers.update(got["answers"])
        _close(got, one, rank)
        refused = got["after"]["refused"]
        assert len(refused) == 2, refused
        assert all("rank 1 needs" in why and "use DDP" in why for why in refused), refused
        # Whole after for_inference; split again by a save and by a training forward.
        assert got["after"]["whole"] == [True, False, False, False], got["after"]["whole"]
        assert got["after"]["plain"] == got["after"]["inference"] == one["after"]["plain"], rank
        saved, want = got["after"]["saved"], one["after"]["saved"]
        assert saved.keys() == want.keys() and saved
        for key, value in want.items():
            torch.testing.assert_close(saved[key], value, rtol = 1e-3, atol = 1e-5)
        assert got["after"]["loss"] == pytest.approx(one["after"]["loss"], rel = 1e-4), rank
    assert answers == one["answers"] and answers
