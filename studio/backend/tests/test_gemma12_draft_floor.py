# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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


def test_gemma12_one_row_floor(tmp_path):
    cases = {
        "auto": ("cuda-linux", 10, {}),
        "windows": ("cuda-win", 10, {}),
        "amd": ("vulkan-linux", 10, {"card": "AMD Radeon RX 6700"}),
        "arc": ("vulkan-win", 10, {"card": "Intel(R) Arc(TM) B570 Graphics"}),
        "rocm": ("rocm-linux", 10, {}),
        "manual": ("cuda-linux", 10, {"ctx": 49152}),
        "width": ("cuda-linux", 10, {"extra_args": ["--spec-draft-n-ubatch", "1"]}),
        "metrics": ("cuda-linux", 10, {"extra_args": ["--metrics"]}),
        "hand_ctx": ("cuda-linux", 10, {"extra_args": ["-c", "49152"]}),
        "hand_batch": ("cuda-linux", 10, {"extra_args": ["--metrics", "-ub", "1024"]}),
        "hand_cache": ("cuda-linux", 10, {"extra_args": ["-ctk", "q8_0", "-ctv", "q8_0"]}),
        "hand_other": ("cuda-linux", 10, {"extra_args": ["--keep", "5"]}),
        "two": ("cuda-linux", 10, {"n_parallel": 2}),
        "text": ("cuda-linux", 10, {"disable_vision": True}),
        "other": ("cuda-linux", 12, {}),
        "fit": ("cuda-linux", 8, {}),
        "off": ("cuda-linux", 10, {"env": {"UNSLOTH_GEMMA_SHARED_MTP_UBATCH": "0"}}),
    }
    ids = {
        name: f"{backend}|gemma4_12b_q4kxl|v{size:02d}|g4|r64|{name}"
        for name, (backend, size, _) in cases.items()
    }
    switch = "UNSLOTH_GEMMA12_DRAFT_FLOOR"
    off, on, forced = h.plan_variants(
        tmp_path / "plans",
        [(list(ids.values()), env) for env in ({switch: "0"}, {}, {switch: "1"})],
        profiles = {name: profile for name, (_, _, profile) in cases.items()},
    )
    for name, cid in ids.items():
        before, after = off[cid][2], on[cid][2]
        assert forced[cid][2] == after
        if name in ("width", "metrics"):
            assert h.flag(after, "-c") == h.flag(on[ids["auto"]][2], "-c")
            continue
        if name != "auto":
            assert after == before
            continue
        assert "--no-mmproj-offload" in before
        assert h.flag(before, "--spec-draft-n-ubatch") == h.flag(before, "--parallel") == "1"
        assert h.flag(before, "--spec-type") == "draft-mtp"
        i = before.index("-c") + 1
        assert int(before[i]) * 1.1 < int(after[i]) <= 60 * 1024
        assert before[:i] + before[i + 1 :] == after[:i] + after[i + 1 :]
