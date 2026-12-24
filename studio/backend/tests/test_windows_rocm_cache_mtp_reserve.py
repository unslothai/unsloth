# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows ROCm keeps the MTP reserve under a capped expert cache (#24637). Linux ROCm keeps #23082's margin, one CUDA card
starts with llama.cpp's own fit target (#25066)."""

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


def test_linux_rocm_and_cuda_do_not_take_the_windows_reserve():
    rows = _rows()
    capped = {
        cid: r
        for cid, r in rows.items()
        if cid.startswith("rocm-linux|qwen4_35b_a3b_q4kxl|v16|")
        and _capped_mtp_cache(r)
        and "LLAMA_KV_LEND=" not in r.get("env", "")  # lending has its own target
    }
    assert "rocm-linux|qwen4_35b_a3b_q4kxl|v16|g4|r48|avail36" in capped
    assert {r["ft"] for r in capped.values()} == {"512"}
    # CUDA's capped cache plan on a 16 GB card has its own context cap and its own launch target.
    cuda_target = str(int(lc._LLAMA_FIT_TARGET_DEFAULT_MIB))
    cuda = rows["cuda-linux|qwen4_35b_a3b_q4kxl|v16|g4|r64|auto"]
    assert cuda["spec"] == "mtp:2" and cuda["moe"] == "auto" and cuda["ft"] == cuda_target
