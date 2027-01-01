# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""GRPO rollouts under a parallel layout read no tensor's value per token: on a GPU that waits for the card and keeps decode out of a CUDA graph."""

import pytest
import torch
from tests.pp_gloo_train import checkpoint, train

pytestmark = pytest.mark.skipif(
    not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
    reason = "two gloo ranks over TCP localhost",
)


@pytest.mark.parametrize(
    "family, layout",
    [
        ("qwen3", "tp=2"),
        ("qwen3", "cp=2"),
        ("qwen3", "pp=2"),
        ("qwen3", "fsdp=1"),
        ("qwen3_moe", "tp=2"),
        ("qwen3_moe", "ep=2"),
        ("qwen3_moe", "cp=2"),
        ("qwen3_moe", "pp=2"),
    ],
)
def test_a_rollout_reads_no_value_per_token(family, layout, tmp_path):
    if not layout.startswith("tp"):
        pytest.importorskip("trl", minversion = "0.24.0", reason = "GRPO refuses this layout with it")
    pytest.importorskip("trl")
    if (family, layout) == ("qwen3_moe", "cp=2"):
        pytest.importorskip(
            "transformers", minversion = "5.0.0", reason = "refused on per-expert modules"
        )
    path = str(tmp_path / "model")
    checkpoint(family, path)
    kw = dict(trainer = "grpo", host_reads = True)
    kw["args"] = dict(num_generations = 2, max_completion_length = 12, max_steps = 1)
    if layout != "pp=2":  # stages keep a cache of their own
        kw["args"]["cache_implementation"] = "static"
    ranks = train(str(tmp_path), "two", path, layout, 2, **kw)
    decoded = [res["host_reads"] for res in ranks if res["host_reads"]]
    assert decoded, "no rank decoded token by token"
    for tokens in decoded:
        assert len(tokens) > 4
        # Stages tell each other over the CPU what comes next: _tell's reads are expected.
        reads = [[r for r in token if r != "pp_driver.py:_tell"] for token in tokens[2:-1]]
        assert not any(reads), reads
