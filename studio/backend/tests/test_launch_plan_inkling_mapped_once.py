# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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

DIO = "LLAMA_MOE_CACHE_DIRECT_IO"
CELL = "cuda-linux|inkling2_mini_q4kxl|v08|g4|r24|"


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_inkling_8gb_21gib_turns_the_reader_off(tmp_path):
    names = ("ink_once", "ink_once_off", "ink_once_user", "ink_once_18g")
    [res] = H.plan_variants(tmp_path, [([CELL + p for p in names], {})])
    row, summ, argv = res[CELL + "ink_once"]
    assert H.flag(argv, "--moe-cache-mib") == "auto" and H.flag(argv, "--cache-ram"), summ
    assert row["env_added"].get(DIO) == "0", summ
    assert DIO not in res[CELL + "ink_once_off"][0]["env_added"], res[CELL + "ink_once_off"][1]
    assert res[CELL + "ink_once_user"][0]["env_added"].get(DIO) != "0", res[CELL + "ink_once_user"][
        1
    ]
    assert DIO not in res[CELL + "ink_once_18g"][0]["env_added"], res[CELL + "ink_once_18g"][1]
    # Only the env changes: argv is identical with the switch off.
    assert argv == res[CELL + "ink_once_off"][2]
