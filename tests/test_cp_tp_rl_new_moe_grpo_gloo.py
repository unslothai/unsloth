# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.


import pytest

from tests._cp_tp_rl_runs import check_family_run, family_runs, reference  # noqa: F401

pytestmark = pytest.mark.timeout(900)


@family_runs("mm:qwen3_5_moe", "mm:qwen4_moe", "mm:qwen4_exp", kinds = ("grpo",))
def test_context_parallel_on_vision_language_and_moe_models_matches_one_process(
    reference, arch, kind, run
):
    check_family_run(reference, arch, kind, run)
