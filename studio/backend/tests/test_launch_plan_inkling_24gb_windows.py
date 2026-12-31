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
    base = {"width": 16, "cuda_card": RTX_50, "total_mib": 24463, "free_mib": 24400, "kv": "f16"}
    return {**base, **kw}


PROFILES = {
    "rtx50": _profile(),
    "eight_bit": _profile(kv = "q8_0"),
    "rtx40": _profile(cuda_card = ("NVIDIA GeForce RTX 4090", "8.9"), total_mib = 24564),
}
CELL = "cuda-win|inkling2_mini_q4kxl_dspark|v32|g4|r64|"
RELEASE = {"LAUNCH_PLAN_RELEASE": "1"}


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_the_larger_micro_batch_keeps_the_context(tmp_path):
    cells = [CELL + name for name in PROFILES]
    off = {"UNSLOTH_INKLING_UBATCH": "off", "UNSLOTH_INKLING_CAUSAL_SEQS": "off"}
    new, old = H.plan_variants(
        tmp_path, [(cells, {}, RELEASE), (cells[:1], off, RELEASE)], profiles = PROFILES
    )

    def facts(row):
        argv, env = row["argv"], row["env_added"]
        keys = ("-c", "--parallel", "--spec-type", "--ubatch-size")
        return [H.flag(argv, k) for k in keys], [env.get(k) for k in SWITCHES]

    (ctx, slots, spec, ub), switches = facts(new[CELL + "rtx50"][0])
    assert (slots, spec, ub, switches) == ("4", "draft-dspark", "1024", ["1", "1"])
    (old_ctx, old_slots, old_spec, old_ub), _ = facts(old[CELL + "rtx50"][0])
    assert (ctx, slots, spec) == (old_ctx, old_slots, old_spec) and old_ub is None
    for name in ("eight_bit", "rtx40"):
        (_, _, _, other_ub), other = facts(new[CELL + name][0])
        assert other_ub is None and other[1] is None, name
