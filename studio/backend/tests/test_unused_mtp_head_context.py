# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An MTP head that Auto does not draft with stays unloaded. A plan with the whole model on the card must not keep memory
for it, and no launch may lose context, slots or 16-bit K/V for that. Launches with experts in RAM stay as they are.

Qwen3.6-35B-A3B-MTP-GGUF UD-Q4_K_XL on a 24 GB card planned 77,824 tokens, the same model without the head 119,296."""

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
import core.inference.llama_cpp as lc  # noqa: E402
from core.inference import auto_one_card  # noqa: E402

HEAD, PLAIN = "qwen36_35b_a3b_mtp_q4kxl", "qwen36_35b_a3b_q4kxl"
OFF = {"UNSLOTH_UNUSED_MTP_HEAD": "0"}
EDGE = {
    "edge": {"free_mib": 22400}
}  # the weights just fit: without the head's bytes the plan would stay on the card


def _cid(
    group,
    vram,
    model = HEAD,
    profile = "auto",
    ram = 32,
):
    return f"{group}|{model}|v{vram:02d}|g4|r{ram}|{profile}"


CELLS = [_cid(g, v) for g in ("cuda-linux", "cuda-win") for v in (8, 10, 12, 16, 24, 32)]
EDGE_CELL = _cid("cuda-linux", 24, profile = "edge", ram = 64)
KEPT = {c for c in CELLS if "|v24|" not in c} | {EDGE_CELL}


def _flag(
    argv,
    name,
    default = "",
):
    return argv[argv.index(name) + 1] if name in argv else default


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    if sys.platform != "linux":
        pytest.skip("Linux launch harness")
    plain = [_cid("cuda-linux", v, PLAIN) for v in (16, 24)]
    names = ("on", "off")
    variants = [
        ([*CELLS, EDGE_CELL, *plain], {}),
        ([*CELLS, EDGE_CELL, *plain], OFF),
    ]
    return dict(zip(names, H.plan_variants(tmp_path_factory.mktemp("plans"), variants, EDGE)))


@pytest.mark.parametrize("cell", [*CELLS, EDGE_CELL])
def test_no_launch_loses(plans, cell):
    new, old = plans["on"][cell][2], plans["off"][cell][2]
    if cell in KEPT:
        assert new == old
        return
    assert int(_flag(new, "-c")) > int(_flag(old, "-c"))
    assert int(_flag(new, "--parallel")) >= int(_flag(old, "--parallel"))
    assert _flag(new, "--moe-cache-mib") == _flag(old, "--moe-cache-mib")
    assert _flag(new, "--cache-type-k") == _flag(old, "--cache-type-k")
    assert _flag(new, "--spec-type") == "ngram-mod"


@pytest.mark.parametrize("vram", (24,))
def test_as_long_as_without_a_head(plans, vram):
    head = plans["on"][_cid("cuda-linux", vram)][2]
    plain = _cid("cuda-linux", vram, PLAIN)
    assert int(_flag(head, "-c")) >= int(_flag(plans["on"][plain][2], "-c"))
    assert plans["on"][plain][2] == plans["off"][plain][2]


@pytest.mark.parametrize(
    "change", [dict(ctx = 9), dict(slots = 1), dict(full_kv = False), dict(gpu_projector = False)]
)
def test_the_plan_of_today_stays_when_the_other_loses(change):
    today = auto_one_card.Plan(10, 2, False, True, True)
    again = lc._UnusedHeadPlan(today)
    again.settle(today._replace(ctx = 20), spilled = False)
    for plan, spilled in ((today._replace(**{"ctx": 20, **change}), False), (today, True)):
        with pytest.raises(lc._UnusedHeadPlan) as back:
            again.settle(plan, spilled = spilled)
        assert back.value.off is False
        back.value.settle(today, spilled = False)
