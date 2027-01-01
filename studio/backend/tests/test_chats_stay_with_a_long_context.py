# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""From 262,144 tokens on, chats are not given up beside the drafter for the last 5% of the context."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(_TESTS_DIR.parent), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402
from core.inference import llama_cpp as lc  # noqa: E402


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_a_little_more_memory_keeps_the_chats(tmp_path):
    free = {"muse_38g": 36709, "muse_39g": 38139, "muse_41g": 39569}
    cells = [
        H.cell_from_id(f"cuda-linux|muse_glimmer_q4kxl|v48|g4|r64|{profile}") for profile in free
    ]
    models = str(tmp_path / "models")
    H.materialize(models)
    profiles = {name: {"total_mib": 49152, "free_mib": mib} for name, mib in free.items()}
    rows = H.run_plans([(cells, {}, {})], models, str(tmp_path), H.usable_cpus(), profiles)[0]
    argvs = [rows[cell["id"]]["argv"] for cell in cells]
    contexts = [int(H.flag(argv, "-c")) for argv in argvs]
    assert [H.flag(argv, "--parallel") for argv in argvs] == ["4", "4", "4"]
    assert contexts == sorted(contexts) and contexts[0] >= lc._MTP_KEEP_SLOTS_CTX
    assert all("dflash" in H.flag(argv, "--spec-type") for argv in argvs)


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_a_typed_number_of_chats_keeps_its_launch(tmp_path):
    """One chat asked for by hand gets the context of one chat, not that of the four chats that Auto keeps."""
    card = {"total_mib": 49152, "free_mib": 38139}
    profiles = {
        "auto": card,
        "np": {**card, "extra_args": ("-np", "1")},
        "parallel": {**card, "extra_args": ("--parallel", "1")},
        "env": {**card, "env": {"LLAMA_ARG_N_PARALLEL": "1"}},
    }
    cells = {p: H.cell_from_id(f"cuda-linux|muse_glimmer_q4kxl|v48|g4|r64|{p}") for p in profiles}
    models = str(tmp_path / "models")
    H.materialize(models)
    plans = [(list(cells.values()), {}, {})]
    rows = H.run_plans(plans, models, str(tmp_path), H.usable_cpus(), profiles)[0]
    got = {p: rows[cell["id"]]["argv"] for p, cell in cells.items()}
    plan = {p: (int(H.flag(argv, "-c")), H.flag(argv, "--parallel")) for p, argv in got.items()}
    auto = plan.pop("auto")
    assert auto[1] == "4"
    assert set(plan.values()) == {(plan["np"][0], "1")} and plan["np"][0] > auto[0]
