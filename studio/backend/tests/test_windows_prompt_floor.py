# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from test_auto_fit_target_trim import _fit_target, windows_cuda  # noqa: E402, F401
from test_second_model_cuda_fit import CUDA_FREE, _spawned, small_card  # noqa: E402, F401

from core.inference import llama_cpp as lc  # noqa: E402

FLOOR = lc._LM_GROW_FLOOR_ENV
CUDA = {"CUDA_VISIBLE_DEVICES": "0"}
# nvidia-smi and CUDA free MiB: 16 GB and 24 GB cards with a busy desktop, and one where CUDA has less.
CARDS = {
    "v16": {"free_mib": 14469, "cuda_free_mib": 15172, "cuda_sm_count": 36},
    "v24": {"free_mib": 22621, "cuda_free_mib": 23324, "cuda_sm_count": 82},
    "v16idle": {"free_mib": 15442, "cuda_free_mib": 15172, "cuda_sm_count": 36},
    "v12": {"free_mib": 10440, "cuda_free_mib": 11182, "cuda_sm_count": 46},
}
CARDS = {card: {**profile, "pin_oi_lib": True} for card, profile in CARDS.items()}
QWEN4, GEMMA4 = "qwen4_35b_a3b_q4kxl", "gemma4_26b_a4b_q4kxl"


def _cell(model, card):
    return f"cuda-win|{model}|v{card[1:3]}|g4|r64|{card}"


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_prompt_groups_leave_what_cuda_does_not_count(tmp_path):
    import _launch_plan_harness as harness

    cells = [_cell(QWEN4, card) for card in CARDS] + [_cell(GEMMA4, "v16")]
    off = {**CUDA, lc._WINDOWS_PROMPT_FLOOR_ENV: "0"}
    retry = ([_cell(QWEN4, "v16")], CUDA, {"LAUNCH_PLAN_TEXTONLY_RETRY": "1"})
    now, old, text = harness.plan_variants(tmp_path, [(cells, CUDA), (cells, off), retry], CARDS)
    room = lc._WINDOWS_PROMPT_GROUP_MIB["qwen4exp"]
    for card, hidden in (("v16", 836), ("v24", 965)):
        new, was = now[_cell(QWEN4, card)], old[_cell(QWEN4, card)]
        assert new[0]["env_added"][FLOOR] == str(512 + hidden) and FLOOR not in was[0]["env_added"]
        assert float(_fit_target(new[2])) == max(512 + hidden + room, float(_fit_target(was[2])))
        assert [a for a in new[2] if a != _fit_target(new[2])] == [
            a for a in was[2] if a != _fit_target(was[2])
        ]
    for cell in (_cell(QWEN4, "v16idle"), _cell(QWEN4, "v12"), _cell(GEMMA4, "v16")):
        assert now[cell][1:] == old[cell][1:] and FLOOR not in now[cell][0]["env_added"]
    row = text[_cell(QWEN4, "v16")][0]
    assert _fit_target(row["retry_argv"]) == _fit_target(row["argv"])
    assert row["retry_env_added"][FLOOR] == row["env_added"][FLOOR]


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_a_typed_fit_target_that_equals_autos_keeps_autos_launch(tmp_path):
    """With the reserve raised, Auto's launch no longer had the typed value: 162,304 tokens became 132,096."""
    import _launch_plan_harness as harness

    card = {"free_mib": 15103, "cuda_free_mib": 15845, "cuda_sm_count": 84, "pin_oi_lib": True}
    card |= {"ram_mib": 130172, "avail_mib": 115000, "extra_args": ["-fitt", "2048"]}
    cell = "cuda-win|qwen38_flash_next_q4kxl|v16|g4|r128|typed"
    off = {**CUDA, lc._WINDOWS_PROMPT_FLOOR_ENV: "0"}
    now, old = harness.plan_variants(tmp_path, [([cell], CUDA), ([cell], off)], {"typed": card})
    assert now[cell][2] == old[cell][2] and FLOOR not in now[cell][0]["env_added"]
    assert _fit_target(now[cell][2]) == "2048" and "ngram-mod" in now[cell][2]


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_nemochonk_gets_the_floor_on_a_24gb_card(tmp_path):
    import _launch_plan_harness as harness

    nemo = "nemochonk_95b_a7b_q4kxl"
    cards = {**CARDS, "v24typed": {**CARDS["v24"], "extra_args": ["--fit-target", "2048"]}}
    cards["v32"] = {**CARDS["v24"], "total_mib": 32607}
    cells = [_cell(nemo, card) for card in ("v24", "v16", "v24typed", "v32")]
    off = {**CUDA, lc._WINDOWS_PROMPT_FLOOR_ENV: "0"}
    now, old = harness.plan_variants(tmp_path, [(cells, CUDA), (cells, off)], cards)
    new, was = now[cells[0]], old[cells[0]]
    assert new[0]["env_added"][FLOOR] == "1477" and FLOOR not in was[0]["env_added"]
    assert float(_fit_target(new[2])) == max(2757, float(_fit_target(was[2])))
    at = was[2].index("--fit-target")
    assert new[2][: at + 1] + new[2][at + 2 :] == was[2][: at + 1] + was[2][at + 2 :]
    for cell in cells[1:]:
        assert now[cell][1:] == old[cell][1:] and FLOOR not in now[cell][0]["env_added"], cell


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_nemochonk_on_a_16gb_card_drafts_beside_the_expert_cache(tmp_path):
    import _launch_plan_harness as harness

    nemo = "nemochonk_95b_a7b_q4kxl"
    # The fixture is UD-Q4_K_XL: count it as the smaller file that was timed.
    timed = {**CARDS["v16"], "cuda_sm_count": 84, "ram_mib": 130172, "avail_mib": 115000}
    timed |= {"cuda_card": ("NVIDIA GeForce RTX 5080", "12.0"), "total_mib": 16303}
    timed = {k: v for k, v in timed.items() if k != "pin_oi_lib"}
    count = {"constants": {"_NEMOCHONK_WIN16_FILES": ["ud-q4_k_xl", "q8_0"]}}
    cards = {
        "timed": {**timed, **count},
        "no pictures": {**timed, **count, "disable_vision": True},
        "larger": timed,
        "typed": {**timed, **count, "extra_args": ["-c", "65536"]},
        **{
            name: {**timed, **count, "env": {name: value}}
            for name, value in (
                *lc._NEMOCHONK_WIN16_SETS,
                (FLOOR, "512"),
                ("LLAMA_MOE_PROMPT_LEND_FLOOR_MIB", "768"),
                ("UNSLOTH_KV_LEND_KEEP", "0"),
            )
        },
        "busy": {**timed, **count, "free_mib": 13000},
        "20 GB": {**timed, **count, "total_mib": 20475},
    }
    cells = {card: f"cuda-win|{nemo}|v16|g4|r128|{card}" for card in cards}
    off = {**CUDA, lc._NEMOCHONK_WIN16_DRAFTS_ENV: "0"}
    release, ids = {"LAUNCH_PLAN_RELEASE": "1"}, list(cells.values())
    refused = ([cells["timed"]], CUDA, {**release, "LAUNCH_PLAN_TEXTONLY_RETRY": "1"})
    plans = [(ids, CUDA, release), (ids, off, release), refused]
    new, old, retry = harness.plan_variants(tmp_path, plans, cards)
    _, _, argv = new[cells["timed"]]
    env, before = new[cells["timed"]][0]["env_added"], old[cells["timed"]][2]
    hidden = 15172 - 14469 + lc._CUDA_CONTEXT_MIB + round(lc._CUDA_CONTEXT_MIB_PER_SM * 84)
    assert "--model-draft" in argv and "--moe-cache-mib" in argv and "--model-draft" not in before
    assert harness.flag(argv, "-c") == harness.flag(before, "-c")
    text = new[cells["no pictures"]][2]
    assert "--mmproj" in argv and "--mmproj" not in text
    assert abs(float(_fit_target(argv)) - 1884 - 224 - hidden) <= 1
    assert abs(float(_fit_target(text)) - 1884 - hidden) <= 1
    again = retry[cells["timed"]][0]
    assert "--mmproj" not in again["retry_argv"] and "--model-draft" in again["retry_argv"]
    assert _fit_target(again["retry_argv"]) == _fit_target(text)
    assert harness.flag(again["retry_argv"], "--cache-ram") == harness.flag(text, "--cache-ram")
    assert again["retry_env_added"][FLOOR] == env[FLOOR]
    assert abs(int(env[FLOOR]) - 636 - hidden) <= 1
    assert env["LLAMA_MOE_PROMPT_LEND_FLOOR_MIB"] == env[FLOOR]
    assert dict(lc._NEMOCHONK_WIN16_SETS).items() <= env.items()
    for card in list(cards)[2:]:
        assert new[cells[card]][1:] == old[cells[card]][1:], card


def test_a_refused_launch_first_gives_back_the_room_for_prompts(tmp_path, monkeypatch, small_card):  # noqa: F811
    monkeypatch.setattr(lc, "_windows_prompt_floor", lambda *_a: (1344, 12000))
    beside = str(1024 + CUDA_FREE - 3000)
    cmds = _spawned(tmp_path, refuses_above = float(beside))
    assert cmds.loaded is True and [_fit_target(c) for c in cmds] == ["12000", beside]
    cmds = _spawned(tmp_path, refuses_above = 1024)
    assert cmds.loaded is True and [_fit_target(c) for c in cmds] == ["12000", beside, "1024"]


@pytest.mark.parametrize(
    "case", ["cache_off", "fit_off", "typed_target", "typed_floor", "reserve", "linux", "sms"]
)
def test_only_an_auto_windows_cache_launch_gets_a_floor(monkeypatch, windows_cuda, case):  # noqa: F811
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(lc, "_lib_reads_env", lambda *_a: True)
    monkeypatch.setattr(windows_cuda, "lone_cuda_sm_count", lambda: 36)
    cmd, env, user = ["llama-server", "--fit", "on", "--moe-cache-mib", "auto"], {}, []
    probe = (16311, 14469, 1024.0)

    def floor():
        return lc._windows_prompt_floor(cmd, env, "qwen4exp", probe, user)

    free = 15172
    monkeypatch.setattr(windows_cuda, "get_cuda_free_mib", lambda: [free])
    assert floor() == (1348, 1348 + 896)
    if case == "sms":
        monkeypatch.setattr(windows_cuda, "lone_cuda_sm_count", lambda: None)
        assert floor() == (512 + 703 + lc._CUDA_FIT_OWN_CONTEXT_MIB, 1727 + 896)
        free = None
    elif case == "cache_off":
        cmd[-1] = "0"
    elif case == "fit_off":
        cmd[2] = "off"
    elif case == "typed_target":
        user += ["--fit-target", "1024"]
    elif case == "typed_floor":
        env[FLOOR] = "512"
    elif case == "reserve":
        monkeypatch.setenv("UNSLOTH_WINDOWS_SYSMEM_RESERVE_MIB", "1024")
    else:
        monkeypatch.setattr(sys, "platform", "linux")
    assert floor() is None
