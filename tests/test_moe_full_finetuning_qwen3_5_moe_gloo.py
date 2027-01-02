# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import sys

import pytest

from tests._cp_tp_rl_runs import (  # noqa: F401
    check_full_finetuning,
    full_finetuning_runs,
    warm_reference,
)

pytestmark = [
    pytest.mark.timeout(900),
    pytest.mark.skipif(sys.platform == "win32", reason = "torchrun needs libuv, absent on Windows"),
]


@full_finetuning_runs("mm:qwen3_5_moe")
def test_two_cards_match_one_process(warm_reference, arch, kind, run):  # noqa: F811
    check_full_finetuning(warm_reference, arch, kind, run)
