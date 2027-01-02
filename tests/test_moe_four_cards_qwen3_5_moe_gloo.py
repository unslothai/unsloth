# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import sys

import pytest

from tests._cp_tp_rl_runs import check_four_card_run, four_card_runs, reference  # noqa: F401

pytestmark = [
    pytest.mark.timeout(900),
    pytest.mark.skipif(sys.platform == "win32", reason = "torchrun needs libuv, absent on Windows"),
]
WARM_RANKS = True


@four_card_runs("mm:qwen3_5_moe")
def test_three_or_four_cards_match_one_process(reference, arch, kind, run):  # noqa: F811
    check_four_card_run(reference, arch, kind, run)
