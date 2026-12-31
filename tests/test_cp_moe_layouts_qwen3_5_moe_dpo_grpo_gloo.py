# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import pytest

from tests._cp_tp_rl_runs import check_layout_run, layout_runs, reference  # noqa: F401

pytestmark = pytest.mark.timeout(900)


@layout_runs("mm:qwen3_5_moe", "dpo", "grpo")
def test_context_parallel_with_replicas_or_expert_parallel(
    reference,  # noqa: F811
    arch,
    kind,
    layout,
    run,
):
    check_layout_run(reference, arch, kind, layout, run)
