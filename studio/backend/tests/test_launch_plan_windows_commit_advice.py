# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A load refused for the Windows commit limit names a context and a page file size: each is planned again here."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(_TESTS_DIR.parent), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402

_PC = {"ram_mib": 65143, "avail_mib": 20153, "pagefile_growth": 0, "ctx": 524288}
_RTX_5060_TI = {
    **_PC,
    "total_mib": 16368,
    "free_mib": 16218,
    "cuda_card": ("NVIDIA GeForce RTX 5060 Ti", "12.0"),
}
_RTX_5090 = {
    **_PC,
    "total_mib": 32752,
    "free_mib": 32602,
    "cuda_card": ("NVIDIA GeForce RTX 5090", "12.0"),
}
_RX_7900_GRE = {
    **_PC,
    "total_mib": 16368,
    "free_mib": 16218,
    "card": "AMD Radeon RX 7900 GRE",
    "rocm_torch": "gfx1100",
    "wddm": {
        "own": 16368,
        "Dedicated Usage": 3100,
        "Shared Usage": 0,
        "Total Committed": 3100,
    },
}
LIMIT_MIB = 68990
CASES = {
    "rtx5060ti": ("cuda-win|qwen38_27b_q4kxl|v16|g4|r64|", _RTX_5060_TI, 8000),
    "rtx5090": ("cuda-win|qwen38_27b_q4kxl|v32|g4|r64|", _RTX_5090, 8000),
    "rtx5090q8": (
        "cuda-win|qwen38_27b_q4kxl|v32|g4|r64|",
        {**_RTX_5090, "kv": "q8_0"},
        8000,
    ),
    "rx7900gre": ("rocm-win|qwen38_27b_q4kxl|v16|g4|r64|", _RX_7900_GRE, 8000),
    "rx7900gre-vk": ("vulkan-win|qwen38_27b_q4kxl|v16|g4|r64|", _RX_7900_GRE, 10000),
}
_RX_7600 = {
    **_RX_7900_GRE,
    "total_mib": 8176,
    "free_mib": 8026,
    "card": "AMD Radeon RX 7600",
    "rocm_torch": "gfx1102",
    "wddm": {**_RX_7900_GRE["wddm"], "own": 8176},
}
_FIXED = {"commit_mib": (12000, LIMIT_MIB), "pagefile_growth": 0}
_MANAGED = {"commit_mib": (6000, LIMIT_MIB), "pagefile_growth": 6000}
_DENSE = "rocm-win|qwen38_27b_q4kxl|v08|g4|r64|"
_Q8_ARGS = ("-ctk", "q8_0", "-ctv", "q8_0")
_RX_7700_XT = {
    **_RX_7900_GRE,
    "total_mib": 12272,
    "free_mib": 12122,
    "card": "AMD Radeon RX 7700 XT",
    "rocm_torch": "gfx1101",
    "wddm": {**_RX_7900_GRE["wddm"], "own": 12272},
}
# Launches that start: Studio's own f16 becomes q8_0 where it is clearly too large, one the user chose stays.
STARTS = {
    "own-fixed": (_DENSE, {**_RX_7600, **_FIXED, "ctx": 131072}, "q8_0"),
    "own-managed": (_DENSE, {**_RX_7600, **_MANAGED, "ctx": 131072}, "q8_0"),
    "f16-fixed": (_DENSE, {**_RX_7600, **_FIXED, "ctx": 131072, "kv": "f16"}, "f16"),
    "f16-managed": (_DENSE, {**_RX_7600, **_MANAGED, "ctx": 131072, "kv": "f16"}, "f16"),
    # An automatic context was planned with its own reserve.
    "auto": (
        "vulkan-win|inkling2_mini_q4kxl|v08|g4|r64|",
        {**_RX_7600, "ctx": 0, "commit_mib": (8000, LIMIT_MIB)},
        "f16",
    ),
    # Auto's own launch wins here: the context is the user's all the same.
    "autos-launch": (
        "rocm-win|qwen4_35b_a3b_q4kxl|v12|g4|r64|",
        {
            **_RX_7700_XT,
            "ctx": 65536,
            "commit_mib": (12000, LIMIT_MIB),
            "commit_over_mib": 0,
        },
        "q8_0",
    ),
    # The user's own q8_0: no other launch, and no notice that f16 did not fit.
    "q8-args": (
        "cuda-win|qwen38_27b_q4kxl|v32|g4|r64|",
        {
            **_RTX_5090,
            "ctx": 65536,
            "commit_mib": (24000, LIMIT_MIB),
            "commit_over_mib": 0,
            "extra_args": _Q8_ARGS,
        },
        "q8_0",
    ),
    "q8-args-card": (
        "vulkan-win|qwen4_35b_a3b_q4kxl|v16|g4|r64|",
        {
            **_RX_7900_GRE,
            "ctx": 131072,
            "commit_mib": (18000, LIMIT_MIB),
            "extra_args": _Q8_ARGS,
        },
        "q8_0",
    ),
}
# Qwen3.8-27B: 64 KiB of f16 KV cache per token.
KV_MIB_PER_TOKEN = {"f16": 1 / 16, "q8_0": 17 / 32 / 16}


def _plans(tmp_path, profiles):
    models = str(tmp_path / "models")
    if not Path(models).exists():
        H.materialize(models)
    cells = {
        name: H.cell_from_id({**CASES, **STARTS}[name.split("+")[0]][0] + name) for name in profiles
    }
    rows = H.run_plans(
        [(list(cells.values()), {}, {})], models, str(tmp_path), H.usable_cpus(), profiles
    )[0]
    return {name: rows[cell["id"]] for name, cell in cells.items()}


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_what_a_refused_load_names_does_start_and_fit(tmp_path):
    first = {
        name: {**prof, "commit_mib": (room, LIMIT_MIB)} for name, (_, prof, room) in CASES.items()
    }
    rows = _plans(tmp_path, {**first, **{name: case[1] for name, case in STARTS.items()}})
    for name, (_, _, kind) in STARTS.items():
        row = rows.pop(name)
        assert row.get("argv"), (name, row.get("error"))
        kv = H.flag(row["argv"], "--cache-type-k") or H.flag(row["argv"], "-ctk") or "f16"
        assert kv == kind, name
        stepped = kind == "q8_0" and not name.startswith("q8-args")
        assert ("q8_0" in (row.get("warning") or "")) is stepped, name
        assert name != "q8-args" or "--no-mmproj-offload" not in row["argv"]
    again = {}
    for name, row in rows.items():
        assert not row.get("argv"), (name, row.get("argv"))
        tokens = re.search(r"A context of ([\d,]+) tokens would fit", row["error"])
        more = re.search(r"by about (\d+) GB, under", row["error"])
        assert tokens or more, (name, row["error"])
        room = first[name]["commit_mib"][0]
        if tokens:
            again[name + "+ctx"] = {**first[name], "ctx": int(tokens[1].replace(",", ""))}
        if more:
            grown = 1024 * int(more[1])
            again[name + "+pagefile"] = {
                **first[name],
                "commit_mib": (room + grown, LIMIT_MIB + grown),
            }
    assert {name.split("+")[1] for name in again} == {"ctx", "pagefile"}
    for name, row in _plans(tmp_path, again).items():
        assert row.get("argv"), (name, row.get("error"))
        kind = H.flag(row["argv"], "--cache-type-k") or "f16"
        kv_mib = int(H.flag(row["argv"], "-c")) * KV_MIB_PER_TOKEN[kind]
        assert kv_mib < again[name]["commit_mib"][0], (name, kind, kv_mib)
