# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Radeon on Windows (#28293): the 4 GB kept free for the load go where RAM plus page file hold the fast load."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(_TESTS_DIR.parent), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402

OLD = {"UNSLOTH_WINDOWS_COMMIT_PLAN": "0"}
QWEN4 = "rocm-win|qwen4_35b_a3b_q4kxl|v{}|g4|r64|"


def _card(total, name, gfx):
    held = {"Dedicated Usage": 1500, "Shared Usage": 0, "Total Committed": 1500}
    return {
        "total_mib": total,
        "free_mib": total - 150,
        "card": f"AMD Radeon {name}",
        "rocm_torch": gfx,
        "wddm": {"own": total, **held},
    }


def _pc(card, ram_mib, free_gb, page_file_mib, growth_mib, **more):
    limit = ram_mib + page_file_mib
    used = ram_mib - free_gb * 1024 + 3072
    return {
        **card,
        "ram_mib": ram_mib,
        "avail_mib": free_gb * 1024,
        "commit_mib": (limit - used, limit),
        "pagefile_growth": growth_mib,
        **more,
    }


_RX_7900_GRE = _card(16368, "RX 7900 GRE", "gfx1100")
_RX_7900_XTX = _card(24560, "RX 7900 XTX", "gfx1100")
_MANAGED = (4096, 100000)
_FIXED = (8192, 0)
CASES = {
    "reporter": (16, _pc(_RX_7900_GRE, 49049, 35, *_MANAGED, ctx = 65536)),
    "auto": (16, _pc(_RX_7900_GRE, 49049, 35, *_MANAGED)),
    "small page file": (16, _pc(_RX_7900_GRE, 49049, 35, *_FIXED)),
    "too little RAM": (16, _pc(_RX_7900_GRE, 49049, 32, *_MANAGED)),
    "24 GB card": (24, _pc(_RX_7900_XTX, 49049, 35, *_MANAGED)),
    "24 GB card, small page file": (24, _pc(_RX_7900_XTX, 49049, 35, *_FIXED)),
}
FAST = {"reporter", "auto", "24 GB card"}


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_the_fast_load_needs_ram_and_commit(tmp_path):
    models = str(tmp_path / "models")
    H.materialize(models)
    cells = {
        name: H.cell_from_id(QWEN4.format(card) + name.replace(",", "").replace(" ", "_"))
        for name, (card, _) in CASES.items()
    }
    profiles = {cells[name]["profile"]: pc for name, (_, pc) in CASES.items()}
    batches = [(list(cells.values()), env, {}) for env in ({}, OLD)]
    new, old = H.run_plans(batches, models, str(tmp_path), H.usable_cpus(), profiles)
    for name, cell in cells.items():
        now, before = new[cell["id"]], old[cell["id"]]
        assert now.get("argv") and before.get("argv"), (name, now.get("error"), before.get("error"))
        if name not in FAST:
            same = [H.normalize(row["argv"], models) for row in (now, before)]
            assert same[0] == same[1], name
            continue
        assert H.flag(before["argv"], "--load-mode") is None, name
        # With 48 GB of RAM the old rule wanted more free RAM than closing programs gives a 24 GB card: no notice.
        assert "slower mode" in (before.get("warning") or "") or name == "24 GB card", name
        assert H.flag(now["argv"], "--load-mode") == "none", name
        assert not now.get("warning"), name
        for flag in ("-c", "--parallel", "--spec-type", "--cache-type-k", "--moe-cache-mib"):
            assert H.flag(now["argv"], flag) == H.flag(before["argv"], flag), (name, flag)
