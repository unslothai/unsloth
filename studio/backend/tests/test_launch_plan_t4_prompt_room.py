# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(_TESTS_DIR.parent), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402

POOL = "LLAMA_MOE_LAYER_MAJOR_POOL_MIB"
T4 = {
    **H.PROFILES["auto"],
    "cuda_card": ("Tesla T4", "7.5"),
    "total_mib": 15360,
    "free_mib": 14908,
}
PROFILES = {
    "t4": T4,
    "t4_8bit": {**T4, "kv": "q8_0"},
    "kaggle": {**T4, "ram_mib": 32098, "avail_mib": 29300, "cpus": 4, "phys": 2},
    "kaggle_8bit": {
        **T4,
        "kv": "q8_0",
        "ram_mib": 30720,
        "avail_mib": 28900,
        "cpus": 4,
        "phys": 2,
    },
    "other_card": {**T4, "cuda_card": H.CUDA_CARDS[16]},
    "one_slot_32k": {**T4, "ctx": 32768, "n_parallel": 1},
}
PROFILES["kaggle_8bit_mmap"] = {**PROFILES["kaggle_8bit"], "load_mode": "mmap"}
Q4 = "cuda-linux|qwen4_35b_a3b_q4kxl|v16|g3|r64|"
IQ3 = "cuda-linux|qwen4_35b_a3b_iq3xxs|v16|g3|r64|t4"
WINDOWS = "cuda-win|qwen4_35b_a3b_q4kxl|v16|g3|r64|t4"
KAGGLE = Q4.replace("r64", "r32") + "kaggle"
RESERVE = "LLAMA_MOE_LAYER_MAJOR_RESERVE_MIB"


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_a_t4_keeps_more_room_for_prompt_groups(tmp_path):
    covered = [Q4 + "t4", Q4 + "t4_8bit"]
    others = [KAGGLE, Q4 + "other_card", Q4 + "one_slot_32k", IQ3, WINDOWS]
    cells = [*covered, KAGGLE + "_8bit", *others]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    on, off = H.plan_variants(
        tmp_path,
        [(cells, {}, release), (cells, {"UNSLOTH_MOE_PROMPT_FREE_FLOOR": "0"}, release)],
        profiles = PROFILES,
    )
    for cell in covered:
        new, old = on[cell], off[cell]
        assert new[2] == old[2], cell
        assert H.flag(new[2], "-c") == "65536" and H.flag(new[2], "--parallel") == "2", new[2]
        assert H.flag(new[2], "--cache-type-k") == ("q8_0" if cell.endswith("8bit") else None)
        added = dict(new[0]["env_added"])
        assert added.pop(POOL) == "288", cell
        assert added == old[0]["env_added"], cell
        assert H.flag(new[2], "--load-mode") == "none", new[2]
        assert H.flag(new[2], "--spec-type") == "draft-mtp", new[2]
    new, old = on[KAGGLE + "_8bit"], off[KAGGLE + "_8bit"]
    assert new[2] == old[2]
    assert H.flag(new[2], "-c") == "65536" and H.flag(new[2], "--parallel") == "2", new[2]
    assert H.flag(new[2], "--cache-type-k") == "q8_0"
    assert H.flag(new[2], "--load-mode") is None and H.flag(new[2], "--spec-type") == "none"
    assert new[0]["env_added"] == {**old[0]["env_added"], POOL: "288", RESERVE: "160"}
    assert all(RESERVE not in on[cell][0]["env_added"] for cell in (*covered, *others))
    assert H.flag(on[KAGGLE][2], "--load-mode") is None
    assert H.flag(on[KAGGLE][2], "--spec-type") == "none"
    for cell in others:
        assert on[cell][0]["env_added"].get(POOL) != "288", cell


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_a_mapped_t4_keeps_the_users_own_load_mode_and_reserve(tmp_path):
    cell, mmap = KAGGLE + "_8bit", KAGGLE + "_8bit_mmap"
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    auto, own = H.plan_variants(
        tmp_path,
        [([cell, mmap], {}, release), ([cell], {RESERVE: "99"}, release)],
        profiles = PROFILES,
    )
    assert auto[cell][0]["env_added"][RESERVE] == "160"
    assert H.flag(auto[mmap][2], "--load-mode") == "mmap"
    for row in (auto[mmap], own[cell]):
        assert not {POOL, RESERVE} & set(row[0]["env_added"]), row[0]["env_added"]


DESKTOP = {"cuda_card": H.CUDA_CARDS[16], "total_mib": 16380, "free_mib": 14500}
SMALL = {"cuda_card": H.CUDA_CARDS[8], "total_mib": 8192, "free_mib": 6500}
LOW = {
    "low_q4": ("qwen4_35b_a3b_q4kxl_v35|v16", DESKTOP),
    "low_q4_one": ("qwen4_35b_a3b_q4kxl_v35|v16", {**DESKTOP, "n_parallel": 1}),
    "low_q4_8bit": (
        "qwen4_35b_a3b_q4kxl_v35|v16",
        {**DESKTOP, "cuda_card": ("NVIDIA GeForce RTX 5070 Ti", "12.0"), "kv": "q8_0"},
    ),
    "low_iq3": ("qwen4_35b_a3b_iq3xxs_v35|v16", {**DESKTOP, "free_mib": 14000}),
}
ROOMY = {
    "roomy_iq3": ("qwen4_35b_a3b_iq3xxs_v35|v16", DESKTOP),
    "low_8gb": ("qwen4_35b_a3b_q4kxl_v35|v8", SMALL),
}
LEND = {"LLAMA_MOE_LAYER_MAJOR_BATCH": "6144", "LLAMA_MOE_PROMPT_LEND": "1"}
GRAPHS = "GGML_CUDA_GRAPH_RESERVE_MIB"


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_a_card_that_a_screen_uses_keeps_vram_free_while_a_prompt_is_read(tmp_path):
    named = {**LOW, **ROOMY}
    cell = {name: f"cuda-linux|{where}|g4|r64|{name}" for name, (where, _) in named.items()}
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    cells = list(cell.values())
    on, off = H.plan_variants(
        tmp_path,
        [(cells, {}, release), (cells, {"UNSLOTH_MOE_PROMPT_FREE_FLOOR": "0"}, release)],
        profiles = {name: profile for name, (_, profile) in named.items()},
    )
    for name in LOW:
        new, old = on[cell[name]], off[cell[name]]
        assert (H.flag(old[2], "--fit-target"), H.flag(new[2], "--fit-target")) == ("512", "608")
        assert [a for a in new[2] if a != "608"] == [a for a in old[2] if a != "512"], name
        env = new[0]["env_added"]
        assert (env[POOL], env[GRAPHS]) == ("288", "224"), name
        assert not {POOL, GRAPHS} & set(old[0]["env_added"]), name
    for name in ROOMY:
        assert on[cell[name]][2] == off[cell[name]][2], name
        assert on[cell[name]][0]["env_added"] == off[cell[name]][0]["env_added"], name


@pytest.mark.parametrize(
    "target, ubatch, env, low",
    [
        ("512", "1024", {}, True),
        ("512", "1024", {RESERVE: "224"}, True),
        ("608", "1024", {RESERVE: "224"}, True),
        ("1024", "1024", {}, False),
        (None, "1024", {}, False),
        ("512", "4096", {}, False),
        ("512", "1024", {POOL: "384"}, False),
        ("512", "1024", {POOL: "288"}, True),
        ("512", "1024", {GRAPHS: "224"}, True),
        ("512", "1024", {GRAPHS: "300"}, False),
        ("512", "1024", {"LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB": "344"}, False),
        (None, "1536", {"LLAMA_MOE_LAYER_MAJOR_BATCH": "6144"}, True),
        (None, "1536", {**LEND, "LLAMA_MOE_PROMPT_LEND_FLOOR_MIB": "480"}, False),
        ("512", "1024", {"LLAMA_MOE_LAYER_MAJOR_BATCH": "0"}, False),
        ("abc", "1024", {}, False),
    ],
)
def test_the_planned_rest_of_a_prompt(target, ubatch, env, low):
    from core.inference import llama_cpp as lc

    cmd = ["llama-server", "--ubatch-size", ubatch]
    cmd += ["--fit-target", target] if target else []
    assert lc._prompt_rest_too_low(cmd, env, 288, 224) is low


@pytest.mark.parametrize("flag", ["--batch-size", "-b"])
@pytest.mark.parametrize(
    "batch, env, low",
    [
        ("1024", {}, True),
        ("2048", {RESERVE: "224"}, True),
        ("8192", {RESERVE: "224"}, True),
        ("2048", {"LLAMA_MOE_LAYER_MAJOR_BATCH": "0"}, False),
    ],
)
def test_a_typed_batch_size_still_grows_to_the_group_size(flag, batch, env, low):
    from core.inference import llama_cpp as lc
    cmd = ["llama-server", "--ubatch-size", "1024", "--fit-target", "512", flag, batch]
    assert lc._prompt_rest_too_low(cmd, env, 288, 224) is low


@pytest.mark.parametrize("name", [POOL, GRAPHS])
def test_a_value_of_the_user_stays_alone(monkeypatch, name):
    from core.inference import llama_cpp as lc

    cmd = ["llama-server", "--ubatch-size", "1024", "--fit-target", "512"]
    env = {POOL: "288", GRAPHS: "224"}
    assert lc._prompt_rest_too_low(cmd, env, 288, 224)
    monkeypatch.setenv(name, env[name])
    assert not lc._prompt_rest_too_low(cmd, env, 288, 224)


def test_wsl2_keeps_its_launch(monkeypatch):
    from core.inference import llama_cpp as lc

    cmd = ["llama-server", "--ubatch-size", "1024", "--fit-target", "512"]
    assert lc._prompt_rest_too_low(cmd, {}, 288, 224)
    monkeypatch.setattr(lc, "_is_wsl", lambda: True)
    assert not lc._prompt_rest_too_low(cmd, {}, 288, 224)
