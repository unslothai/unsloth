# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import pytest
from tests.pp_gloo_train import checkpoint, train

pytest.importorskip("torch.distributed.pipelining")


@pytest.mark.parametrize("layout, world", [("pp=2", 2), ("pp=2,tp=2", 4)])
def test_one_process_of_a_pipeline_asks_the_tools(layout, world, tmp_path):
    """The last stage generates; its tensor parallel peers build the same conversation from the first one's answers."""
    pytest.importorskip("trl", minversion = "1.0.0")
    path = str(tmp_path / "model")
    checkpoint("qwen3", path)
    args = dict(num_generations = 2, max_completion_length = 4, max_steps = 2)
    ranks = train(str(tmp_path), "run", path, layout, world, trainer = "grpo", tools = True, args = args)
    answers = [res["tool_answers"] for res in ranks]
    asked = [a for a in answers if a]
    assert len(asked) == world // 2, answers
    assert all(a == asked[0] for a in asked) and len(set(asked[0])) == 1, answers
