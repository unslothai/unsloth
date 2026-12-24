# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Where the edge rule (UNSLOTH_MOE_EDGE_CTX) moves experts to RAM, a launch keeps the context, the chat slots and the
n-gram drafter of the plan without the rule. Qwen3.6-35B-A3B-MTP-GGUF once started there without a drafter."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(_TESTS_DIR.parent), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402

FREE = {f"free{mib}": {"free_mib": mib} for mib in (22900, 23200, 23300)}
CELLS = [
    f"{group}|qwen36_35b_a3b_mtp_q4kxl|v24|g4|r64|{profile}"
    for group in ("cuda-linux", "cuda-win")
    for profile in FREE
]


def _flag(
    argv,
    name,
    default = "",
):
    return argv[argv.index(name) + 1] if name in argv else default


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    if sys.platform != "linux":
        pytest.skip("Linux launch harness")
    variants = [(CELLS, {}), (CELLS, {"UNSLOTH_MOE_EDGE_CTX": "off"})]
    return H.plan_variants(tmp_path_factory.mktemp("edge_ngram"), variants, FREE)


@pytest.mark.parametrize("cell", CELLS)
def test_the_edge_rule_keeps_what_starts_without_it(plans, cell):
    new, old = (p[cell][2] for p in plans)
    assert int(_flag(new, "-c")) >= int(_flag(old, "-c"))
    assert int(_flag(new, "--parallel")) >= int(_flag(old, "--parallel"))
    if "ngram" in _flag(old, "--spec-type"):
        assert "ngram" in _flag(new, "--spec-type")
