# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Launch plans on a Windows Radeon beside other programs, whose VRAM its driver hides (#24637)."""

import _launch_plan_harness as H
import pytest

pytestmark = pytest.mark.xdist_group("windows_radeon_counts_desktop")

TOTAL = 16 * 1019
QWEN, GEMMA, DENSE = "qwen4_35b_a3b_q4kxl", "gemma4_26b_a4b_q4kxl", "qwen38_27b_q4kxl"
HELD = (0, 1638, 2560)


def _cid(
    model,
    held,
    ram = 64,
):
    return f"rocm-win|{model}|v16|g4|r{ram}|held{held}"


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    profiles = {
        f"held{held}": {
            "wddm": {
                "own": TOTAL,
                "Dedicated Usage": held,
                "Shared Usage": 0,
                "Total Committed": held,
            }
        }
        for held in HELD
    }
    cids = [_cid(m, held) for m in (QWEN, GEMMA, DENSE) for held in HELD]
    cids += [_cid(QWEN, 1638, ram = 32)]
    rows = H.plan_variants(tmp_path_factory.mktemp("plans"), [(cids, {})], profiles)[0]
    return {cid: (row[0]["argv"], row[1]) for cid, row in rows.items()}


def _flag(argv, name):
    return int(argv[argv.index(name) + 1])


@pytest.mark.parametrize("model", [QWEN, GEMMA])
@pytest.mark.parametrize("held", HELD[1:])
def test_a_spilling_moe_stays_inside_the_memory_that_is_left(plans, model, held):
    argv = plans[_cid(model, held)][0]
    _, _, total, free = H.fake_gpu(H.cell_from_id(f"rocm-win|{model}|v16|g4|r64|auto"))
    # llama.cpp fills the card up to the free memory its driver reports, less the target.
    assert free - _flag(argv, "--fit-target") + held <= total - 512
    assert _flag(argv, "-c") >= 65536


def test_qwen4_trades_context_for_the_expert_cache(plans):
    ctx = [_flag(plans[_cid(QWEN, held)][0], "-c") for held in HELD]
    assert ctx == sorted(ctx, reverse = True) and len(set(ctx)) == 3


@pytest.mark.parametrize("held", HELD)
def test_qwen4_keeps_its_drafter(plans, held):
    assert "draft-mtp" in plans[_cid(QWEN, held)][0]


def test_32_gb_of_ram_gives_up_context_before_the_drafter(plans):
    small, large = plans[_cid(QWEN, 1638, ram = 32)][0], plans[_cid(QWEN, 1638)][0]
    assert "draft-mtp" in small
    assert _flag(small, "-c") == _flag(large, "-c")


def test_a_dense_model_keeps_its_layers(plans):
    assert len({plans[_cid(DENSE, held)][1] for held in HELD}) == 1
