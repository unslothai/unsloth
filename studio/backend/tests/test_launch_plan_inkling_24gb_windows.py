# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A 24 GB RTX 50 in Windows: Inkling 2's DSpark leaves room for micro-batch 1024 beside the same context."""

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

RTX_50 = ("NVIDIA GeForce RTX 5090 Laptop GPU", "12.0")
SWITCHES = ("LLAMA_KV_RANGE", "LLAMA_INKLING_BANDED_CAUSAL_SEQS")


def _profile(**kw):
    base = {"width": 16, "cuda_card": RTX_50, "total_mib": 24463, "free_mib": 24400}
    return {**base, **kw}


WHOLE = {
    "cuda_card": ("NVIDIA GeForce RTX 5090", "12.0"),
    "total_mib": 32607,
    "free_mib": 25300,
}
PROFILES = {
    "rtx50": _profile(**WHOLE),
    # A K/V type set by the user keeps its launch. The typed 8 bit is planned as Auto's launch with 8 bit.
    "eight_bit": _profile(kv = "q8_0"),
    "sixteen_bit": _profile(**WHOLE, kv = "f16"),
    "sixteen_bit_typed": _profile(**WHOLE, extra_args = ["-ctk", "f16", "-ctv", "f16"]),
    "eight_bit_typed": _profile(**WHOLE, extra_args = ["-ctk", "q8_0", "-ctv", "q8_0"]),
    "own_streams": _profile(**{**WHOLE, "free_mib": 25500}, extra_args = ["--no-kv-unified"]),
    "rtx40": _profile(cuda_card = ("NVIDIA GeForce RTX 4090", "8.9"), total_mib = 24564),
}
CELL = "cuda-win|inkling2_mini_q4kxl_dspark|v32|g4|r64|"
RELEASE = {"LAUNCH_PLAN_RELEASE": "1"}


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_the_larger_micro_batch_keeps_the_context(tmp_path):
    cells = [CELL + name for name in PROFILES]
    off = {"UNSLOTH_INKLING_UBATCH": "off"}
    typed = CELL + "eight_bit_typed"
    new, old = H.plan_variants(
        tmp_path,
        [
            (cells, {}, RELEASE),
            ([typed], off, RELEASE),
        ],
        profiles = PROFILES,
    )

    def facts(row):
        argv, env = row["argv"], row["env_added"]
        keys = ("-c", "--parallel", "--spec-type", "--ubatch-size")
        return [H.flag(argv, k) for k in keys], [env.get(k) for k in SWITCHES]

    (ctx, slots, spec, ub), switches = facts(new[CELL + "rtx50"][0])
    assert (slots, spec, ub, switches) == ("4", "draft-dspark", "1024", ["1", "1"])
    assert ctx == "129536"  # As with micro-batch 512.
    for name in ("eight_bit", "sixteen_bit", "sixteen_bit_typed", "rtx40"):
        (_, _, _, other_ub), other = facts(new[CELL + name][0])
        assert other_ub is None and other == [None, None], name
    (ctx, _, _, ub), _ = facts(new[typed][0])
    assert ub is None and ctx == facts(old[typed][0])[0][0]
    (ctx, _, _, ub), _ = facts(new[CELL + "own_streams"][0])
    assert ub is None and ctx == "128000"  # As before this micro-batch.
