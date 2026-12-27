# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Gemma-4-12B on 12 GB cards: the drafter is priced at the one row per slot that it is started with."""

from pathlib import Path
import sys

import pytest

pytestmark = [
    pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness"),
    pytest.mark.xdist_group("gemma12_shared_mtp_ctx"),
]

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _launch_plan_harness as h  # noqa: E402


def test_resident_gemma12_draft_price(tmp_path):
    cases = {
        "auto12": ("cuda-linux", 12, {}),
        "two": ("rocm-linux", 12, {"n_parallel": 2}),
        "windows": ("cuda-win", 12, {}),
        "arc": ("vulkan-linux", 12, {"card": "Intel(R) Arc(TM) B580 Graphics"}),
        "manual": ("cuda-linux", 12, {"ctx": 65536}),
        "wider": ("cuda-linux", 12, {"extra_args": ["--spec-draft-n-ubatch", "32"]}),
        "text": ("cuda-linux", 12, {"disable_vision": True}),
        "full": ("cuda-linux", 12, {"free_mib": 12150}),
        "cache": ("cuda-linux", 16, {"n_parallel": 4}),
        "spill": ("cuda-linux", 8, {}),
        "ten": ("cuda-linux", 10, {"free_mib": 9952}),
        "kill": ("cuda-linux", 12, {"env": {"UNSLOTH_GEMMA_SHARED_MTP_RESIDENT_CTX": "0"}}),
    }
    ids = {
        name: f"{backend}|gemma4_12b_q4kxl|v{size:02d}|g4|r64|{name}"
        for name, (backend, size, _) in cases.items()
    }
    switch = "UNSLOTH_GEMMA12_SHARED_MTP_CTX"
    on, off = h.plan_variants(
        tmp_path / "plans",
        [(list(ids.values()), env, {"LAUNCH_PLAN_RELEASE": "1"}) for env in ({}, {switch: "0"})],
        profiles = {name: profile for name, (_, _, profile) in cases.items()},
    )
    for name, cid in ids.items():
        before, after = off[cid][2], on[cid][2]
        # "arc": with a full context Vulkan takes several hundred MiB more than planned.
        if name not in ("auto12", "two", "windows"):
            assert after == before
            continue
        assert h.flag(before, "--spec-draft-n-ubatch") == h.flag(before, "--parallel")
        assert h.flag(before, "--spec-type") == "draft-mtp"
        i = before.index("-c") + 1
        assert int(before[i]) * 1.1 < int(after[i]) <= 192 * 1024
        assert before[:i] + before[i + 1 :] == after[:i] + after[i + 1 :]
