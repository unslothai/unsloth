# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import sys

import pytest

from tests._cp_tp_rl_runs import check_pp_layout_run, pp_layout_runs, reference  # noqa: F401

pytestmark = [
    pytest.mark.timeout(900),
    pytest.mark.skipif(sys.platform == "win32", reason = "torchrun needs libuv, absent on Windows"),
]


@pp_layout_runs("mm:qwen3_5_moe", "kto", "orpo")
def test_two_stages_with_replicas_or_expert_parallel(
    reference,  # noqa: F811
    arch,
    kind,
    layout,
    mode,
):
    check_pp_layout_run(reference, arch, kind, layout, mode)
