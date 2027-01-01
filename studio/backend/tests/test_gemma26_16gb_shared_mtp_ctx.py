# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Gemma-4-26B-A4B UD-Q2_K_XL resident on 16 GB: price the 1-row-per-slot shared MTP width Studio already launches."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

pytestmark = [
    pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness"),
    pytest.mark.xdist_group("gemma26_16gb_shared_mtp_ctx"),
]

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _launch_plan_harness as h  # noqa: E402
from _sparse_file import extend_sparse  # noqa: E402

SWITCH = "UNSLOTH_DRAFT_GRAPH_MEASURED"
UD_Q2_K_XL_BYTES = 10_546_934_240


def test_gemma26_16gb_shared_mtp_ctx(tmp_path):
    work = tmp_path / "plans"
    models = work / "models"
    h.materialize(str(models))
    # The header of UD-Q4_K_XL with the size of UD-Q2_K_XL: only the size decides here.
    with open(next(models.rglob("gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf")), "r+b") as f:
        extend_sparse(f, UD_Q2_K_XL_BYTES)
    model, card, card50 = (
        "gemma4_26b_a4b_q4kxl",
        ("NVIDIA GeForce RTX 4080", "8.9"),
        ("NVIDIA GeForce RTX 5080", "12.0"),
    )

    def on_4080(**more):
        q2 = {"hide": ("__none__",), "rename": "gemma-4-26B-A4B-it-UD-Q2_K_XL"}
        return {**q2, "cuda_card": card, "total_mib": 16376, "free_mib": 15754, **more}

    def on_5080(free, **more):
        return on_4080(cuda_card = card50, total_mib = 16303, free_mib = free, **more)

    longer = {
        "lin_5080": ("cuda-linux", 16, on_5080(15685)),
        # Here the longer context alone would bring the picture encoder back to the card and end shorter than today.
        "lin_5080_edge": ("cuda-linux", 16, on_5080(15540)),
        "lin_5080_four_chats": ("cuda-linux", 16, on_5080(14900)),
        "lin_5080_desk": ("cuda-linux", 16, on_5080(14144)),
    }
    same = {
        # The longer context was never filled there.
        "lin_4080": ("cuda-linux", 16, on_4080()),
        "win_5080": ("cuda-win", 16, on_5080(15685)),
        # Only a draft of two tokens is priced.
        "own_draft_length": ("cuda-linux", 16, on_5080(15685, spec = "mtp", depth = 3)),
        "text_only": ("cuda-linux", 16, on_5080(15685, disable_vision = True)),
        "own_ctx": ("cuda-linux", 16, on_5080(15685, ctx = 65536)),
        "own_draft_ub": (
            "cuda-linux",
            16,
            on_5080(15685, extra_args = ["--spec-draft-n-ubatch", "32"]),
        ),
        "no_shared": (
            "cuda-linux",
            16,
            on_5080(15685, env = {"UNSLOTH_GEMMA_SHARED_MTP_RESIDENT_CTX": "0"}),
        ),
        "spill_12gb": (
            "cuda-linux",
            12,
            {**on_4080(), "cuda_card": None, "total_mib": 12288, "free_mib": 10496},
        ),
        # Measured on NVIDIA only.
        "vulkan": ("vulkan-linux", 16, {**on_4080(), "cuda_card": None}),
    }
    for name in ("spill_12gb", "vulkan"):
        same[name][2].pop("cuda_card")
    cases = {**longer, **same}
    ids = {n: f"{group}|{model}|v{size}|g4|r64|{n}" for n, (group, size, _) in cases.items()}
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    new, old = h.plan_variants(
        work,
        [(list(ids.values()), {}, release), (list(ids.values()), {SWITCH: "0"}, release)],
        profiles = {n: prof for n, (*_, prof) in cases.items()},
    )
    for name, cid in ids.items():
        after, before = (
            [Path(x).name if "/cells/" in x else x for x in run[cid][2]] for run in (new, old)
        )
        if name in same:
            assert after == before, name
            continue
        four = name == "lin_5080_four_chats"
        assert h.flag(before, "--fit") == "off"
        assert h.flag(before, "--spec-type") == ("ngram-mod,draft-mtp" if four else "draft-mtp")
        assert h.flag(before, "--spec-draft-n-ubatch") == ("4" if four else "1")
        i = before.index("-c") + 1
        assert 1.08 * int(before[i]) <= int(after[i]) <= 192 * 1024, (name, before[i], after[i])
        before[i] = after[i]
        if four:  # A longer context leaves the saved chats a little less RAM.
            i = before.index("--preempt-ram") + 1
            assert 0.95 * int(before[i]) <= int(after[i]) <= int(before[i])
            before[i] = after[i]
        assert before == after, name
