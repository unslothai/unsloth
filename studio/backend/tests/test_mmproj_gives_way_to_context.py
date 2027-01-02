# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import _launch_plan_harness as H  # noqa: E402

pytestmark = pytest.mark.xdist_group("mmproj_gives_way_to_context")

Q36 = "cuda-linux|qwen36_35b_a3b_q4kxl|v24|g4|r64|"
MUSE = "cuda-linux|muse_glimmer_q4kxl|v24|g4|r64|"
GB10 = "cuda-linux|qwen36_35b_a3b_q4kxl|v110|g4|r64|gb10"
CARD = {"total_mib": 24564}


def _plan(row):
    argv = row[2]
    return {
        "ctx": int(H.flag(argv, "-c", "--ctx-size")),
        "cpu": "--no-mmproj-offload" in argv,
        "mmproj": Path(str(H.flag(argv, "--mmproj"))).name,
    }


def test_projector_placement_over_free_vram(tmp_path):
    profiles = {f"f{f}": {**CARD, "free_mib": f} for f in (21500, 23860, 23900, 24160, 24560)}
    profiles["ctx"] = {**CARD, "free_mib": 23900, "ctx": 8192}
    profiles["kept"] = {**CARD, "free_mib": 23900, "extra_args": ["--mmproj-offload"]}
    profiles["gb10"] = {**H.PROFILES["gb10_linux"], "free_mib": 27600, "avail_mib": 27600}
    q36 = [Q36 + p for p in ("f23860", "f23900", "f24160", "f24560", "ctx", "kept")]
    got, resident = H.plan_variants(
        tmp_path,
        [([*q36, MUSE + "f21500", GB10], {}), (q36[-1:], {"UNSLOTH_MOE_EDGE_CTX": "0"})],
        profiles = profiles,
    )
    below, at, headless, full, user_ctx, edge_kept = (_plan(got[c]) for c in q36)
    user_kept = _plan(resident[q36[-1]])
    # On the GPU these three would leave under 65,536 tokens.
    for p in (below, at, headless):
        assert p["cpu"] and p["ctx"] >= 65536, p
    assert below["ctx"] <= at["ctx"] <= headless["ctx"]
    assert not full["cpu"] and full["ctx"] >= 65536, full
    assert not user_ctx["cpu"] and user_ctx["ctx"] == 8192, user_ctx
    assert not user_kept["cpu"] and user_kept["ctx"] < 65536, user_kept
    assert not edge_kept["cpu"] and edge_kept["ctx"] >= 65536, edge_kept
    muse = _plan(got[MUSE + "f21500"])
    assert not muse["cpu"] and muse["ctx"] >= 65536 and "BF16" not in muse["mmproj"], muse
    unified = _plan(got[GB10])
    assert not unified["cpu"] and unified["ctx"] < 65536, unified


KV_TYPES = ("auto", "f16", "q8_0", "q4_0")
TWO_CARDS = H.PROFILES["rtx4070tis+rtx3060"]
VULKAN_32 = "vulkan-linux|muse_glimmer_q4kxl|v32|g4|r64|"
DRAFT_Q8 = ["--cache-type-k-draft", "q8_0", "--cache-type-v-draft", "q8_0"]


@pytest.mark.parametrize(
    "cell, profile, frees",
    [
        (MUSE, CARD, (21200, 21280, 21560, 22040, 22080, 23760, 23800, 24120, 24500)),
        (MUSE.replace("cuda", "rocm"), CARD, (21280, 21560, 22080, 23800, 24120)),
        (MUSE, {**CARD, "spec": "off"}, (21100, 23600, 23700, 23800, 24500)),
        (MUSE.replace("v24", "v16"), TWO_CARDS, (13600, 14300, 15300, 15370, 15885, 15887)),
        # On Vulkan the drafter's cache follows the main type. One set by hand must not move the file.
        (VULKAN_32, {}, (26683, 26740, 26801)),
        (VULKAN_32, {"extra_args": DRAFT_Q8}, (26683, 26740, 26801)),
    ],
    ids = ["cuda", "rocm", "no_drafter", "two_cards", "vulkan", "vulkan_draft_q8"],
)
def test_lighter_cache_never_gets_less_context(tmp_path, cell, profile, frees):
    profiles = {
        f"{kv}{f}": {**profile, "free_mib": f, **({} if kv == "auto" else {"kv": kv})}
        for f in frees
        for kv in KV_TYPES
    }
    (got,) = H.plan_variants(tmp_path, [([cell + p for p in profiles], {})], profiles = profiles)
    for f in frees:
        plans = [_plan(got[f"{cell}{kv}{f}"]) for kv in KV_TYPES]
        auto, f16, q8, q4 = (p["ctx"] for p in plans)
        assert max(auto, f16) <= q8 <= q4, (f, auto, f16, q8, q4)
        assert not any(p["cpu"] for p in plans), (f, plans)


@pytest.mark.parametrize(
    "profile, frees", [({}, (18200, 18300)), ({"spec": "dflash"}, (20560, 20680, 20800))]
)
def test_lighter_cache_follows_f16_to_the_cpu_projector(tmp_path, profile, frees):
    profiles = {
        f"{kv}{f}": {**CARD, **profile, "free_mib": f, **({} if kv == "auto" else {"kv": kv})}
        for f in frees
        for kv in KV_TYPES
    }
    profiles["typed_ctx"] = {**CARD, **profile, "free_mib": frees[-1], "kv": "q4_0", "ctx": 32768}
    fits = {"free_mib": 20800, "spec": "dflash", "kv": "f16", "extra_args": DRAFT_Q8}
    profiles["f16_draft_q8"] = {**CARD, **fits}
    (got,) = H.plan_variants(tmp_path, [([MUSE + p for p in profiles], {})], profiles = profiles)
    assert not _plan(got[MUSE + "f16_draft_q8"])["cpu"]
    for f in frees:
        plans = [_plan(got[f"{MUSE}{kv}{f}"]) for kv in KV_TYPES]
        auto, f16, q8, q4 = (p["ctx"] for p in plans)
        assert 65536 < max(auto, f16) <= q8 <= q4, (f, auto, f16, q8, q4)
        assert all(p["cpu"] for p in plans), (f, plans)
    typed = _plan(got[MUSE + "typed_ctx"])
    assert not typed["cpu"] and typed["ctx"] == 32768, typed


def test_smaller_projector_keeps_the_chat_slots(tmp_path):
    cell = MUSE.replace("v24", "v32")
    profiles = {f"q4{f}": {"total_mib": 32607, "free_mib": f, "kv": "q4_0"} for f in (25800, 26400)}
    (got,) = H.plan_variants(tmp_path, [([cell + p for p in profiles], {})], profiles = profiles)
    for p in profiles:
        row = got[cell + p]
        assert H.flag(row[2], "--parallel", "-np") == "4" and "dflash" in row[1], row[1]
        assert _plan(row)["ctx"] > 900_000 and "BF16" not in _plan(row)["mmproj"], row[1]


def test_log_says_what_the_smaller_projector_costs_a_picture(tmp_path):
    profiles = {"small": {**CARD, "free_mib": 21701, "image_cap_lib": True}}
    log = {**os.environ, "LAUNCH_PLAN_LOG_LEVEL": "INFO"}
    H.plan_variants(tmp_path, [([MUSE + "small"], {}, log)], profiles = profiles)
    text = "".join(p.read_text() for p in tmp_path.rglob("studio.log"))
    assert (
        "up to 2048 tokens each with mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf, "
        "in place of 4096 with mmproj-Muse-Glimmer-1.5-30B-BF16.gguf" in text
    ), text[-3000:]


def test_a_projector_that_costs_over_a_quarter_of_the_context_stays_in_ram(tmp_path):
    profiles = {
        f"f{f}": {
            "cuda_card": ("NVIDIA GeForce RTX 5090", "12.0"),
            "total_mib": 32607,
            "free_mib": f,
            "ram_mib": 64636,
            "avail_mib": 51200,
        }
        for f in (24600, 24800, 25200, 25600)
    }
    profiles["kept"] = {**profiles["f24800"], "extra_args": ["--mmproj-offload"]}
    profiles["typed"] = {**profiles["f24800"], "extra_args": ["--image-max-tokens", "4096"]}
    cell = "cuda-linux|qwen36_35b_a3b_q4kxl|v32|g4|r64|"
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    cells = [cell + p for p in profiles]
    new, off, no_visit = H.plan_variants(
        tmp_path,
        [
            (cells, {}, release),
            (cells, {"UNSLOTH_MMPROJ_KEEPS_CONTEXT": "0"}, release),
            (cells, {"UNSLOTH_MMPROJ_VISIT": "off"}, release),
        ],
        profiles = profiles,
    )
    plan = {p: _plan(new[cell + p]) for p in profiles}
    old = {p: _plan(off[cell + p]) for p in profiles}
    for p in ("f24800", "f25200"):
        assert old[p]["ctx"] < 0.75 * old["f24600"]["ctx"] and not old[p]["cpu"], old[p]
        assert plan[p]["ctx"] > plan["f24600"]["ctx"] and plan[p]["cpu"], plan[p]
        assert _plan(no_visit[cell + p]) == old[p]
    assert plan["typed"] == plan["f24800"]
    assert old["f25600"]["ctx"] >= 131072
    assert plan["f25600"] == old["f25600"] and plan["kept"] == old["kept"]
    assert not plan["f25600"]["cpu"] and not plan["kept"]["cpu"]


def test_the_projector_never_leaves_the_card_for_fewer_chats_or_no_drafter():
    from core.inference.auto_one_card import Plan
    from core.inference.llama_cpp import _ProjectorInRamPlan

    today = Plan(66816, 4, True, False, True)
    again = _ProjectorInRamPlan(today)
    again.settle(Plan(163584, 4, True, False, False), spilled = False)
    for plan, spilled in (
        (Plan(163584, 1, True, False, False), False),
        (Plan(163584, 4, False, False, False), False),
        (Plan(89088, 4, True, False, False), False),
        (Plan(163584, 4, True, False, False), True),
    ):
        with pytest.raises(_ProjectorInRamPlan) as back:
            again.settle(plan, spilled = spilled)
        assert not back.value.on and back.value.today == today
    back.value.settle(today, spilled = False)


def test_smaller_prompt_parts_give_todays_plan_back():
    from core.inference.auto_one_card import Plan
    from core.inference.llama_cpp import _ProjectorInRamPlan

    again = _ProjectorInRamPlan(Plan(87040, 4, True, False, True), ubatch = 1024)
    longer = Plan(145152, 4, True, False, False)
    again.settle(longer, spilled = False, ubatch = 1024)
    with pytest.raises(_ProjectorInRamPlan) as back:
        again.settle(longer, spilled = False, ubatch = 512)
    assert not back.value.on


@pytest.mark.parametrize("group", ["rocm-linux", "rocm-win"])
def test_a_radeon_card_moves_the_projector_only_when_asked(tmp_path, group):
    cell = f"{group}|qwen38_27b_q4kxl|v24|g4|r64|f20800"
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    auto, off, on = H.plan_variants(
        tmp_path,
        [
            ([cell], env, release)
            for env in (
                {},
                {"UNSLOTH_MMPROJ_KEEPS_CONTEXT": "0"},
                {"UNSLOTH_MMPROJ_KEEPS_CONTEXT": "1"},
            )
        ],
        profiles = {"f20800": {**CARD, "free_mib": 20800}},
    )
    assert auto[cell][2] == off[cell][2] and not _plan(auto[cell])["cpu"]
    assert auto[cell][0]["env_added"]["GGML_CUDA_POOL_CROSS_FLUSH"] == "1"
    assert _plan(on[cell])["cpu"] and _plan(on[cell])["ctx"] > _plan(auto[cell])["ctx"]


def test_the_projector_never_costs_the_saved_chats(tmp_path):
    cell = "rocm-win|inkling2_mini_q4kxl|v24|g4|r16|f20400"
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    new, off = H.plan_variants(
        tmp_path,
        [([cell], {"UNSLOTH_MMPROJ_KEEPS_CONTEXT": v}, release) for v in ("1", "0")],
        profiles = {"f20400": {**CARD, "free_mib": 20400}},
    )
    assert int(H.flag(off[cell][2], "--cache-ram")) > 0
    assert new[cell][2] == off[cell][2]


@pytest.mark.parametrize("refusal", [ValueError, RuntimeError, OSError])
def test_a_second_plan_that_cannot_start_gives_todays_launch(refusal):
    import threading
    from types import SimpleNamespace

    from core.inference import llama_cpp as lc
    from core.inference.auto_one_card import Plan

    today, seen = Plan(66816, 4, True, False, True), []

    def load(
        self,
        intent,
        load_cancel_event = None,
    ):
        plan = lc._PROJECTOR_IN_RAM_PLAN.plan
        seen.append(plan and plan.on)
        if plan is None:
            raise lc._ProjectorInRamPlan(today)
        if plan.on:
            raise refusal("This model and context need about 5 GB of system RAM")
        return plan.today

    backend = SimpleNamespace(_serial_load_lock = threading.RLock(), _cancel_event = threading.Event())
    wrapped = lc._plan_again_with_projector_in_ram(load)
    assert wrapped(backend, None) == today and seen == [None, True, False]

    def broken(
        self,
        intent,
        load_cancel_event = None,
    ):
        raise refusal("no server")

    with pytest.raises(refusal):
        lc._plan_again_with_projector_in_ram(broken)(backend, None)


def test_a_second_plan_whose_server_dies_gives_todays_launch(tmp_path):
    profiles = {
        "f24800": {
            "cuda_card": ("NVIDIA GeForce RTX 5090", "12.0"),
            "total_mib": 32607,
            "free_mib": 24800,
            "ram_mib": 64636,
            "avail_mib": 51200,
        }
    }
    cell = "cuda-linux|qwen36_35b_a3b_q4kxl|v32|g4|r64|f24800"
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    off, died = H.plan_variants(
        tmp_path,
        [
            ([cell], {"UNSLOTH_MMPROJ_KEEPS_CONTEXT": "0"}, release),
            ([cell], {}, {**release, "LAUNCH_PLAN_TEXTONLY_RETRY": "1"}),
        ],
        profiles = profiles,
    )
    today, row = off[cell], died[cell][0]
    models = str(tmp_path / "models")
    assert "--no-mmproj-offload" in row["argv"]
    assert H.normalize(row["retry_argv"], models) == today[2]
    assert "LLAMA_MMPROJ_VISIT" not in row["retry_env_added"]


def test_a_projector_that_costs_chats_stays_in_ram(tmp_path):
    card = {"cuda_card": ("NVIDIA GeForce RTX 5090", "12.0"), "total_mib": 32607}
    profiles = {
        "one": {**card, "free_mib": 26_500},
        "two": {**card, "free_mib": 27_000},
        "four": {**card, "free_mib": 28_500},
        "typed_chats": {**card, "free_mib": 26_500, "n_parallel": 1},
        "typed_two": {**card, "free_mib": 27_100, "extra_args": ["-np", "2"]},
        "kept": {**card, "free_mib": 26_500, "extra_args": ["--mmproj-offload"]},
        "little_ram": {**card, "free_mib": 26_500, "avail_mib": 3_000},
        # Cards and systems it was not timed on.
        "wsl2": {**card, "free_mib": 26_500, "wsl": True},
        "laptop": {
            **card,
            "free_mib": 26_500,
            "cuda_card": ("NVIDIA GeForce RTX 5090 Laptop GPU", "12.0"),
        },
        "shared_48gb": {
            "cuda_card": ("NVIDIA RTX 6000 Ada Generation", "8.9"),
            "total_mib": 49_140,
            "free_mib": 26_500,
        },
    }
    cell = "cuda-linux|gemma4_26b_a4b_q4kxl|v32|g4|r64|"
    cells = [cell + p for p in profiles]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    new, old = H.plan_variants(
        tmp_path,
        [(cells, {}, release), (cells, {"UNSLOTH_MMPROJ_KEEPS_CONTEXT": "0"}, release)],
        profiles = profiles,
    )
    for name in profiles:
        argv, before = new[cell + name][2], old[cell + name][2]
        if name not in ("one", "two"):
            assert argv == before or name == "little_ram", name
            assert "--no-mmproj-offload" not in argv, name
            continue
        assert int(H.flag(before, "--parallel")) < 4 and "--no-mmproj-offload" not in before, name
        assert H.flag(argv, "--parallel") == "4" and "--no-mmproj-offload" in argv, name
        # The chats share the context: one alone can still use all of it.
        assert "--kv-unified" in argv, name
        assert int(H.flag(argv, "-c")) >= int(H.flag(before, "-c")), name
        for flag in ("--spec-type", "--cache-type-k", "--ubatch-size"):
            assert H.flag(argv, flag) == H.flag(before, flag), (name, flag)


def test_more_chats_never_cost_context_drafter_or_kv_bits():
    from core.inference.auto_one_card import Plan
    from core.inference.llama_cpp import _ProjectorInRamPlan

    today, more = Plan(262144, 1, True, True, True), Plan(262144, 4, True, True, False)
    for before, after in ((1964, 1095), (900, 900)):
        _ProjectorInRamPlan(today, cache_mib = before, for_chats = True).settle(
            more, spilled = False, cache_mib = after
        )
    with pytest.raises(_ProjectorInRamPlan):
        _ProjectorInRamPlan(today, cache_mib = 1464, for_chats = True).settle(
            more, spilled = False, cache_mib = 595
        )
    again = _ProjectorInRamPlan(today, for_chats = True)
    again.settle(more, spilled = False)
    for plan in (
        Plan(262144, 1, True, True, False),
        Plan(261888, 4, True, True, False),
        Plan(262144, 4, False, True, False),
        Plan(262144, 4, True, False, False),
    ):
        with pytest.raises(_ProjectorInRamPlan) as back:
            again.settle(plan, spilled = False)
        assert not back.value.on


def test_a_long_context_grows_on_timed_cards(tmp_path):
    H.needs_fork()
    rtx5090 = {"cuda_card": ("NVIDIA GeForce RTX 5090", "12.0"), "total_mib": 32_607}
    rtx3090 = {"cuda_card": ("NVIDIA GeForce RTX 3090", "8.6"), "total_mib": 24_576}
    profiles = {
        "eight_bits": {**rtx5090, "free_mib": 28_900},
        "sixteen_bits": {**rtx5090, "free_mib": 31_600},
        "sixteen_bits_short": {**rtx5090, "free_mib": 30_000},
        "eight_bits_windows": {**rtx5090, "free_mib": 29_200},
        # There seven more settings would change with the projector.
        "kept_windows": {**rtx5090, "free_mib": 31_600},
        "kept": {**rtx5090, "free_mib": 31_600, "extra_args": ["--mmproj-offload"]},
        "typed": {**rtx5090, "free_mib": 31_600, "ctx": 190_000},
        "typed_chats": {**rtx5090, "free_mib": 31_600, "n_parallel": 2},
        "typed_kv": {**rtx5090, "free_mib": 31_000, "kv": "q8_0"},
        "typed_drafter": {**rtx5090, "free_mib": 31_600, "n_parallel": 3, "spec": "dflash"},
        "env_chats": {**rtx5090, "free_mib": 31_600, "env": {"LLAMA_ARG_N_PARALLEL": "2"}},
        "env_kv": {**rtx5090, "free_mib": 31_000, "env": {"LLAMA_ARG_CACHE_TYPE_K": "q8_0"}},
        # Any setting by hand: as an argument, a variable or a field of the settings.
        **{
            f"by_hand_{i}": {**rtx5090, "free_mib": 31_600, **typed}
            for i, typed in enumerate(
                (
                    {"extra_args": ["-ub", "512"]},
                    {"extra_args": ["--image-max-tokens", "2048"]},
                    {"extra_args": ["--spec-draft-n-max", "3"]},
                    {"extra_args": ["--cache-ram", "4096"]},
                    {"env": {"LLAMA_ARG_UBATCH": "1024"}},
                    {"env": {"LLAMA_MMPROJ_VISIT": "1"}},
                    {"n_ubatch": 512},
                    {"load_mode": "mmap"},
                    {"depth": 3},
                )
            )
        },
        "wsl2": {**rtx5090, "free_mib": 31_600, "wsl": True},
        "little_ram": {**rtx5090, "free_mib": 31_600, "avail_mib": 3_000},
        "laptop": {
            "cuda_card": ("NVIDIA GeForce RTX 5090 Laptop GPU", "12.0"),
            "total_mib": 24_463,
            "free_mib": 23_800,
        },
        "shared_96gb": {
            "cuda_card": ("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "12.0"),
            "total_mib": 97_887,
            "free_mib": 31_600,
        },
        "inkling_windows": {**rtx3090, "free_mib": 23_300},
        "inkling_a6000": {
            "cuda_card": ("NVIDIA RTX A6000", "8.6"),
            "total_mib": 49_140,
            "free_mib": 23_300,
        },
        "inkling_6000ada": {
            "cuda_card": ("NVIDIA RTX 6000 Ada Generation", "8.9"),
            "total_mib": 49_140,
            "free_mib": 23_300,
        },
        "inkling_windows_rtx4090": {
            "cuda_card": ("NVIDIA GeForce RTX 4090", "8.9"),
            "total_mib": 24_564,
            "free_mib": 23_300,
        },
        "rtx5000ada": {
            "cuda_card": ("NVIDIA RTX 5000 Ada Generation", "8.9"),
            "total_mib": 32_760,
            "free_mib": 31_600,
        },
        "inkling": {**rtx3090, "free_mib": 23_300},
        "inkling_rtx4090": {
            "cuda_card": ("NVIDIA GeForce RTX 4090", "8.9"),
            "total_mib": 24_564,
            "free_mib": 23_300,
        },
    }
    inkling = [name for name in profiles if name.startswith("inkling")]
    models = dict.fromkeys(inkling, "inkling2_mini_q4kxl_dspark|v24")
    ids = {
        name: f"cuda-{'win' if 'windows' in name else 'linux'}|{models.get(name, 'qwen4_35b_a3b_q4kxl|v32')}|g5|r64|{name}"
        for name in profiles
    }
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    off = {"UNSLOTH_MMPROJ_KEEPS_CONTEXT": "0"}
    new, old = H.plan_variants(
        tmp_path, [([*ids.values()], {}, release), ([*ids.values()], off, release)], profiles
    )
    for name, cell in ids.items():
        now, before = new[cell][2], old[cell][2]
        ctx, was = int(H.flag(now, "-c")), int(H.flag(before, "-c"))
        if not name.startswith(("eight_bits", "sixteen_bits")) and name not in (
            "inkling",
            "inkling_rtx4090",
        ):
            assert now == before, name
            continue
        # Room left for other programs takes some of the context before.
        assert was >= 131072 * 0.9 and ctx * 0.9 > was, name
        assert "--no-mmproj-offload" in now and "--no-mmproj-offload" not in before, name
        for flag in ("--parallel", "--spec-type", "--cache-type-k", "--ubatch-size"):
            assert H.flag(now, flag) == H.flag(before, flag), (name, flag)


def test_a_long_context_never_costs_kv_bits_or_saved_chats():
    from core.inference.auto_one_card import Plan
    from core.inference.llama_cpp import _ProjectorInRamPlan

    today = Plan(160000, 4, True, True, True)
    again = _ProjectorInRamPlan(today, cache_mib = 8192, long_ctx = True)
    again.settle(Plan(180000, 4, True, True, False), spilled = False, cache_mib = 1024)
    for plan, cache in (
        (Plan(170000, 4, True, True, False), 8192),
        (Plan(300000, 4, True, False, False), 8192),
        (Plan(180000, 4, True, True, False), 1000),
        (Plan(180000, 4, False, True, False), 8192),
        (Plan(180000, 2, True, True, False), 8192),
    ):
        with pytest.raises(_ProjectorInRamPlan) as back:
            again.settle(plan, spilled = False, cache_mib = cache)
        assert not back.value.on
    # Windows: nothing beside the projector and the context may change.
    again = _ProjectorInRamPlan(today, long_ctx = True, alike = (1024, False))
    again.settle(Plan(180000, 4, True, True, False), spilled = False, alike = (1024, False))
    for alike in ((1024, True), (2048, False)):
        with pytest.raises(_ProjectorInRamPlan):
            again.settle(Plan(180000, 4, True, True, False), spilled = False, alike = alike)
