# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import sys

import pytest

_TESTS = os.path.dirname(os.path.abspath(__file__))
for _p in (_TESTS, os.path.dirname(_TESTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402

import core.inference.llama_cpp as L  # noqa: E402

pytestmark = pytest.mark.xdist_group("launch_plan_hybrid_keep")

MIB = 1024 * 1024
CKPT = int(62.8125 * MIB)
STATE = int((1125.3125 + 14.0625) * MIB)  # Qwen4-35B-A3B at 80K, q8_0 KV, plus a title
KEEP = "LLAMA_SERVER_CACHE_HYBRID_KEEP"
CARD = "cuda-linux|%s|v08|g4|r%02d|%s"
Q4, IQ3 = "qwen4_35b_a3b_q4kxl", "qwen4_35b_a3b_iq3xxs"


def test_budget_moves_whole_checkpoints_into_the_cache():
    assert L._hybrid_keep_budget(855, 26, CKPT, STATE) == (1265, 19)


@pytest.mark.parametrize("cache", range(300, 2000, 37))
@pytest.mark.parametrize("checkpoints", (16, 19, 21, 26, 32))
def test_budget_never_takes_more_ram(cache, checkpoints):
    plan = L._hybrid_keep_budget(cache, checkpoints, CKPT, STATE)
    if plan is None:
        return
    new_cache, kept = plan
    assert new_cache * MIB + kept * CKPT <= cache * MIB + checkpoints * CKPT
    assert new_cache * MIB >= STATE + 2 * CKPT
    assert L._HYBRID_KEEP_MIN_CHECKPOINTS <= kept <= checkpoints


@pytest.mark.parametrize(
    "args",
    [
        (0, 26, CKPT, STATE),  # prompt cache off
        (300, 16, CKPT, STATE),  # too few checkpoints to pay with
        (855, None, CKPT, STATE),  # the count is the user's
        (855, 26, 0, STATE),  # not a hybrid model
        (855, 26, CKPT, 0),  # unpriced placement
    ],
)
def test_budget_stands_down(args):
    assert L._hybrid_keep_budget(*args) is None


def test_a_large_enough_cache_keeps_every_checkpoint():
    assert L._hybrid_keep_budget(1651, 26, CKPT, STATE) == (1651, 26)
    assert L._hybrid_keep_budget(1651, None, CKPT, STATE) == (1651, None)


@pytest.mark.parametrize(
    "cache, shorter, kept", [(700, True, "1"), (700, False, None), (100, True, None)]
)
def test_a_cache_too_small_for_the_whole_context_can_still_keep_shorter_chats(
    monkeypatch, cache, shorter, kept
):
    monkeypatch.setattr(L, "_lib_reads_env", lambda *_a, **_k: True)
    monkeypatch.setattr(L, "_llama_lib_dir", lambda *_a: "")
    backend = L.LlamaCppBackend.__new__(L.LlamaCppBackend)
    backend._sized_cache_ram_flags = ["--cache-ram", str(cache)]
    backend._moe_cache_cache_ram_swap = False
    backend._rollback_state_bytes = lambda _n: CKPT
    cmd, env = ["llama-server", "--parallel", "1", "--cache-ram", str(cache)], {}
    backend._apply_hybrid_keep(
        cmd,
        env,
        binary = "llama-server",
        n_parallel = 1,
        one_chat_bytes = 10 * STATE,
        checkpoints = 29,
        checkpoint_flags = (),
        shorter_chats = shorter,
    )
    assert env.get(KEEP) == kept and cmd[-1] == str(cache)


def _cell(
    model,
    ram,
    profile,
    avail = None,
):
    cell = H.cell_from_id(CARD % (model, ram, profile))
    if avail is not None:
        cell["avail_gb"] = avail
        cell["id"] += f"@{avail}"
    return cell


def _row(res, cell):
    row, _summ, argv = res[cell["id"]]
    cache = H.flag(argv, "--cache-ram")
    checkpoints = H.flag(argv, "--ctx-checkpoints")
    return (
        None if cache is None else int(cache),
        None if checkpoints is None else int(checkpoints),
        row["env_added"].get(KEEP),
    )


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    if sys.platform != "linux":
        pytest.skip("Linux launch harness")
    cells = [
        _cell(Q4, ram, profile, avail)
        for ram, avail in ((16, None), (26, 21), (32, 25.4), (32, 26), (32, 27))
        for profile in ("c80k", "c80k_old", "c80k_off")
    ]
    cells += [_cell(Q4, 32, p, 25.4) for p in ("c80k_user_cache", "c80k_user_ckpt", "c80k_np2")]
    cells.append(_cell(Q4, 32, "c80k_user_np2", 26))
    cells += [_cell(m, 32, p) for m in (IQ3, "gemma4_26b_a4b_q4kxl") for p in ("c80k", "c80k_old")]
    cells += [H.cell_from_id(f"cuda-win|{IQ3}|v16|g4|r32|{p}") for p in ("c80k", "c80k_old")]
    return H.plan_variants(tmp_path_factory.mktemp("hybrid_keep"), [(cells, {})])[0]


def test_short_cache_gets_the_measured_split(plans):
    assert _row(plans, _cell(Q4, 32, "c80k_old", 25.4)) == (831, 26, None)
    assert _row(plans, _cell(Q4, 32, "c80k", 25.4)) == (1266, 19, "1")


@pytest.mark.parametrize("ram,avail", [(16, None), (26, 21), (32, 25.4), (32, 26), (32, 27)])
def test_plan_ram_and_old_builds(plans, ram, avail):
    old = _row(plans, _cell(Q4, ram, "c80k_old", avail))
    new = _row(plans, _cell(Q4, ram, "c80k", avail))
    assert old[2] is None
    assert _row(plans, _cell(Q4, ram, "c80k_off", avail)) == old
    if new[2] is None:
        assert new == old
        return
    ckpt = CKPT / MIB
    assert new[0] + new[1] * ckpt <= old[0] + old[1] * ckpt
    assert new[0] * MIB >= STATE + 2 * CKPT


def test_low_ram_hosts_keep_todays_plan(plans):
    for ram, avail in ((16, None), (26, 21)):
        assert _row(plans, _cell(Q4, ram, "c80k", avail))[0] is None


def test_user_values_and_two_slots_are_left_alone(plans):
    assert _row(plans, _cell(Q4, 32, "c80k_user_cache", 25.4)) == (900, 26, None)
    assert _row(plans, _cell(Q4, 32, "c80k_user_ckpt", 25.4)) == (831, 26, None)
    assert _row(plans, _cell(Q4, 32, "c80k_np2", 25.4))[2] is None
    assert _row(plans, _cell(Q4, 32, "c80k_user_np2", 26)) == (385, 26, None)


def test_a_drafter_reserve_is_not_part_of_a_saved_chat(plans):
    cells = [H.cell_from_id(f"cuda-win|{IQ3}|v16|g4|r32|{p}") for p in ("c80k_old", "c80k")]
    old, new = (_row(plans, c) for c in cells)
    assert new == (old[0], old[1], "1")


def test_only_hybrid_models(plans):
    old, new = (_row(plans, _cell(IQ3, 32, p)) for p in ("c80k_old", "c80k"))
    assert new[2] == "1" and old[0] < new[0] and new[1] < old[1]
    gemma = [_row(plans, _cell("gemma4_26b_a4b_q4kxl", 32, p)) for p in ("c80k_old", "c80k")]
    assert gemma[0] == gemma[1] and gemma[1][2] is None
