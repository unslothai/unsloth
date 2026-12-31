# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""GRPO rollouts under a parallel layout read no tensor's value for each token: on a GPU that waits for the card and
keeps the decode step from being recorded as a CUDA graph."""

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
    pytest.importorskip("trl")
    path = str(tmp_path / "model")
    checkpoint(family, path)
    kw = dict(trainer = "grpo", host_reads = True)
    kw["args"] = dict(num_generations = 2, max_completion_length = 12, max_steps = 1)
    if layout != "pp=2":  # stages keep a cache of their own
        kw["args"]["cache_implementation"] = (
            "static"  # its length is a tensor, on the GPU in a real run
        )
    ranks = train(str(tmp_path), "two", path, layout, 2, **kw)
    decoded = [res["host_reads"] for res in ranks if res["host_reads"]]
    assert decoded, "no rank decoded token by token"
    for tokens in decoded:
        assert len(tokens) > 4
        # The stages of a pipeline tell each other over the CPU what comes next.
        reads = [[r for r in token if r != "pp_driver.py:_tell"] for token in tokens[2:-1]]
        assert not any(reads), reads
