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

CELLS = [
    f"{group}|inkling2_mini_q4kxl_dspark|v{vram}|g4|r32|"
    for group in ("cuda-linux", "cuda-win")
    for vram in (24, 32)
]
# These builds also keep rejected drafts safe, so the two-slot limit does not apply.
KEEP = {
    f"{name}_keep": {**H.PROFILES[name], "lib_names": ("LLAMA_RS_KEEP_OPEN_CELLS",)}
    for name in ("bigub_rows", "bigub_off")
}


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_a_build_with_the_slot_keys_keeps_every_inkling_slot(tmp_path):
    """Against the same build with the keys switched off: as many slots, no less context."""
    [res] = H.plan_variants(tmp_path, [([c + p for c in CELLS for p in KEEP], {})], profiles = KEEP)
    ctx = lambda argv: int(H.flag(argv, "-c", "--ctx-size"))
    for cell in CELLS:
        (_, summ, on), (_, _, off) = res[cell + "bigub_rows_keep"], res[cell + "bigub_off_keep"]
        assert H.flag(on, "--parallel") == H.flag(off, "--parallel") == "4", summ
        assert H.flag(on, "--spec-type") == "draft-dspark", summ
        assert ctx(on) >= ctx(off), summ
