# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.


import importlib
from pathlib import Path

import pytest

from tests._cp_tp_rl_runs import (
    ARCHS,
    DEFAULTS,
    KINDS,
    LAYERS,
    check,
    close,
    reference,
    run_worker,
    skip_grpo_below_trl_0_24,
)  # noqa: F401

pytestmark = pytest.mark.timeout(900)


@pytest.mark.parametrize("kind", ["dpo", "grpo"])
@pytest.mark.parametrize(
    "world, layout, cp, tp, dp",
    [
        (2, "cp=2", 2, 1, 1),
        (4, "dp=2,cp=2", 2, 1, 2),
        (4, "tp=2,cp=2", 2, 2, 1),
        (8, "dp=2,tp=2,cp=2", 2, 2, 2),
    ],
    ids = ["cp2", "dp2_cp2", "cp2_tp2", "dp2_cp2_tp2"],
)
def test_rl_layouts_match_one_process(reference, kind, world, layout, cp, tp, dp):
    check(reference, kind, "Qwen3", world, layout, cp, tp, dp)


@pytest.mark.parametrize("layout, tp", [("cp=2", 1), ("tp=2,cp=2", 2)], ids = ["cp2", "cp2_tp2"])
def test_dpo_counts_every_token_of_a_last_batch_of_one_row(reference, layout, tp):
    # 16 rows by 5: accelerate keeps one entry of the last batch.
    run = dict(batch = 5, args = dict(max_steps = 4))
    check(reference, "dpo", "Qwen3", 2 * tp, layout, 2, tp, 1, **run)


def test_grpo_context_parallel_with_a_vllm_server_matches_one_process(reference):
    skip_grpo_below_trl_0_24()
    tmp, one = reference("server", "Qwen3", 8)
    assert one["served"][0] == [8, 8] and one["served"][1] > 0
    results = run_worker(tmp, "server", 4, "Qwen3", 4, "dp=2,cp=2")
    assert results[0]["served"] == one["served"]
    for rank, res in enumerate(results):
        assert res["exchanges"] >= LAYERS * 2 and res["rewarded"] == [4] * 2
        assert rank == 0 or res["served"] == ([], 0)
        close(res, one, rank)


def test_every_family_run_is_in_one_file():
    found = []
    for path in sorted(Path(__file__).parent.glob("test_cp_tp_rl_*_gloo.py")):
        module = importlib.import_module(f"tests.{path.stem}")
        for test in vars(module).values():
            found += getattr(test, "family_runs", [])
    assert sorted(found) == sorted((a, k, r) for a in ARCHS for k in KINDS for r in DEFAULTS)
