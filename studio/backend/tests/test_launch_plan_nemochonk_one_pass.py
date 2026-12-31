# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""NemoChonk's prompts in one pass come only with the memory reserve that Studio plans for a 24 GB RTX 30 card."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _TESTS_DIR.parent
for _p in (str(_BACKEND_DIR), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402

ONE_PASS = "LLAMA_PROMPT_ONE_PASS_MIN"
RELEASE = {"LAUNCH_PLAN_RELEASE": "1"}
_CARD = H.PROFILES["rtx3090"]
PROFILES = {
    "auto": _CARD,
    **{f"typed_{n}": {**_CARD, "extra_args": ["--fit-target", str(n)]} for n in (512, 1024, 1815)},
}


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_a_smaller_typed_fit_target_keeps_the_launch_as_it_was(tmp_path):
    cells = {name: f"cuda-linux|nemochonk_95b_a7b_q4kxl|v24|g4|r128|{name}" for name in PROFILES}
    names = list(cells.values())
    on, off, target, reserve = H.plan_variants(
        tmp_path,
        [
            (names, {}, RELEASE),
            (names, {"UNSLOTH_MOE_PROMPT_ONE_PASS": "0"}, RELEASE),
            ([cells["auto"]], {"LLAMA_ARG_FIT_TARGET": "512"}, RELEASE),
            ([cells["auto"]], {"UNSLOTH_MEASURED_RESERVE": "0"}, RELEASE),
        ],
        profiles = PROFILES,
    )
    for name, cell in cells.items():
        row, summ, argv = on[cell]
        assert argv == off[cell][2], name
        assert ONE_PASS not in off[cell][0]["env_added"], name
        wide = name in ("auto", "typed_1815")
        assert row["env_added"].get(ONE_PASS) == ("12000" if wide else None), (name, summ)
        assert (float(H.flag(argv, "--fit-target")) >= 1815) is wide, (name, summ)
        if not wide:
            assert row["env_added"] == off[cell][0]["env_added"], name
    for plan in (target, reserve):
        assert ONE_PASS not in plan[cells["auto"]][0]["env_added"], plan[cells["auto"]][1]
