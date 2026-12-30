# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.


import importlib.metadata

import pytest

from tests._cp_tp_rl_runs import check, reference  # noqa: F401

pytestmark = pytest.mark.timeout(900)


@pytest.mark.parametrize("kind", ["dpo", "grpo"])
@pytest.mark.parametrize("arch", ["Llama", "Mistral", "Gemma2", "Qwen3Moe"])
def test_rl_context_parallel_on_other_hf_attention_matches_one_process(reference, kind, arch):
    if arch.endswith("Moe") and int(importlib.metadata.version("transformers").split(".")[0]) < 5:
        pytest.skip(reason = "Ulysses cp refuses per-expert MoE modules (transformers 4.x)")
    check(reference, kind, arch, 2, "cp=2", 2, 1, 1)
