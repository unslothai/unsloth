# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""When the 32K per-slot floor would spill a reasoning model and drop its default slots, Auto plans
the slots it would end at first, fully on the GPU, as the same count set by hand does."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _launch_plan_harness as H  # noqa: E402

CELL = "cuda-linux|muse_glimmer_q4kxl|v16|g4|r64|"
PROFILES = {
    "one_slot": {"n_parallel": 1},
    "four_slots": {"n_parallel": 4},
    "kv_f16": {"kv": "f16"},
}


def _flag(argv, name):
    return argv[argv.index(name) + 1] if name in argv else None


def test_auto_takes_the_one_slot_plan_that_stays_on_the_gpu(tmp_path):
    plans, no_step = H.plan_variants(
        tmp_path,
        [
            ([CELL + p for p in ("auto", *PROFILES)], {}),
            ([CELL + "auto"], {"UNSLOTH_KV_STEP": "off"}),
        ],
        PROFILES,
    )
    argv = {cid.rsplit("|", 1)[1]: plan[2] for cid, plan in plans.items()}
    assert argv["auto"] == argv["one_slot"]
    assert _flag(argv["auto"], "--fit") == "off"
    assert int(_flag(argv["auto"], "-c")) > 32768
    # A slot count or KV type the user set, and the KV step's own switch, keep the spilled plan.
    assert _flag(argv["four_slots"], "--parallel") == "4"
    assert _flag(argv["kv_f16"], "--cache-type-k") == "f16"
    for kept in (argv["four_slots"], argv["kv_f16"], no_step[CELL + "auto"][2]):
        assert _flag(kept, "--fit") == "on"
        assert _flag(kept, "-c") == "32768"
