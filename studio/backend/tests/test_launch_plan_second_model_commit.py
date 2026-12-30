# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(_TESTS_DIR.parent), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402

_SHORT = H.PROFILES["radeon_commit"]
PROFILES = {
    "beside": {**_SHORT, "other_server": True},
    "freed": {**_SHORT, "avail_mib": 56000, "commit_mib": (60000, 68990)},
}
CARDS = [f"{group}|qwen38_27b_q4kxl|v08|g4|r64|" for group in ("rocm-win", "vulkan-win")]


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_the_other_model_is_freed_before_the_kv_cache_shrinks(tmp_path):
    models = str(tmp_path / "models")
    H.materialize(models)
    cells = [H.cell_from_id(card + name) for card in CARDS for name in PROFILES]
    rows = H.run_plans([(cells, {}, {})], models, str(tmp_path), H.usable_cpus(), PROFILES)[0]
    for card in CARDS:
        beside, freed = rows[card + "beside"], rows[card + "freed"]
        # The chat load loop answers this error by freeing a model.
        assert not beside.get("argv") and "GpuMemoryShortError" in beside["error"], beside
        assert freed.get("argv") and "q8_0" not in freed["argv"], freed
