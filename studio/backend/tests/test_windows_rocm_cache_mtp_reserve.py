# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows ROCm keeps the 480 MiB MTP reserve when Auto trades a spilled Qwen4's context for the expert
cache (#24637): the stock 512 MiB --fit-target there cut MTP decode on a 16 GB RX 7900 GRE by about 25%.
Linux ROCm and CUDA keep the stock margin of #23082."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402

GOLDEN = Path(__file__).resolve().parent / "fixtures" / "launch_plan" / "golden.txt"


def _rows():
    out = {}
    for line in GOLDEN.read_text(encoding = "utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        cid, _, rest = line.partition("  ")
        out[cid] = dict(kv.split("=", 1) for kv in rest.split() if "=" in kv)
    return out


def _capped_mtp_cache(row):
    # The #23082 shape: Auto context capped for the expert cache, MTP drafting, the cache on.
    return row["spec"].startswith("mtp:") and row["moe"] == "auto" and row["c"] == "145920"


def test_switch_name():
    assert lc._WINDOWS_ROCM_CACHE_MTP_RESERVE_ENV == "UNSLOTH_WINDOWS_ROCM_CACHE_MTP_RESERVE"
    assert lc._SPILLED_MOE_MTP_SCRATCH_MIB == 480


def test_windows_rocm_capped_cache_keeps_reserve():
    rows = _rows()
    win = {
        cid: r
        for cid, r in rows.items()
        if cid.startswith("rocm-win|qwen4_35b_a3b_q4kxl|v16|")
        and _capped_mtp_cache(r)
        and not cid.endswith("|rocm_win_reserve_off")
    }
    # The reporter's 16 GB card with 36 GB free of 48 GB, and the 64 GB host.
    assert "rocm-win|qwen4_35b_a3b_q4kxl|v16|g4|r48|avail36" in win
    assert "rocm-win|qwen4_35b_a3b_q4kxl|v16|g4|r64|auto" in win
    assert {cid: r["ft"] for cid, r in win.items()} == {cid: "992" for cid in win}


def test_switch_off_restores_stock_margin():
    row = _rows()["rocm-win|qwen4_35b_a3b_q4kxl|v16|g4|r64|rocm_win_reserve_off"]
    assert _capped_mtp_cache(row)
    assert row["ft"] == "512"


def test_linux_rocm_and_cuda_keep_stock_margin():
    rows = _rows()
    capped = {
        cid: r
        for cid, r in rows.items()
        if cid.startswith("rocm-linux|qwen4_35b_a3b_q4kxl|v16|") and _capped_mtp_cache(r)
    }
    assert "rocm-linux|qwen4_35b_a3b_q4kxl|v16|g4|r48|avail36" in capped
    assert {r["ft"] for r in capped.values()} == {"512"}
    # CUDA's capped cache plan on a 16 GB card (its own context cap) keeps the stock margin too.
    cuda = rows["cuda-linux|qwen4_35b_a3b_q4kxl|v16|g4|r64|auto"]
    assert cuda["spec"] == "mtp:2" and cuda["moe"] == "auto" and cuda["ft"] == "512"
