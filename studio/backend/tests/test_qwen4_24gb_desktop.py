# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import itertools

import _launch_plan_harness as H
import pytest
from core.inference import llama_cpp as lc

pytestmark = pytest.mark.xdist_group("qwen4_24gb_desktop")

STEP = ("GGML_CUDA_HC_STEP_FUSE", "GGML_CUDA_Q8_1_ONCE", "GGML_CUDA_MOE_STEP_TAIL")
FLOOR = "LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB"
RETRY = "LLAMA_MOE_LAYER_MAJOR_LEND_RETRY"
# Not timed on a card that a desktop uses, nor under WSL2.
FREE_LINUX_ONLY = (
    "GGML_CUDA_QSA_INDEX_STEP",
    "GGML_CUDA_QSA_STEP_SELECT",
    "GGML_CUDA_MIXER_STREAM_PAD",
)
LONG_PROMPTS = (
    "LLAMA_ROWS_AHEAD",
    "LLAMA_MOE_PROMPT_KEEP",
    "LLAMA_KQ_MASK_FAST",
    "LLAMA_QSA_PROMPT_RANGE",
)
CARDS = {"4090": "8.9", "3090": "8.6"}
BY_HAND = {
    "target900": {"extra_args": ["--fit-target", "900"]},
    "target1500": {"extra_args": ["--fit-target", "1500"]},
    "env900": {"env": {"LLAMA_ARG_FIT_TARGET": "900"}},
    "reserve_off": {"env": {"UNSLOTH_MEASURED_RESERVE": "0"}},
    "dflash_target600": {"env": {"UNSLOTH_DFLASH_CACHE_FIT_TARGET_MIB": "600"}},
    "ubatch1536": {"extra_args": ["--ubatch-size", "1536"]},
}
FREE = (20992, 21504, 22200, 22528, 22600)
GRID = list(
    itertools.product(CARDS, (False, True), ("32768", "65536", "98304"), (22200, 22600, 24080))
)


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    card = lambda n, free, **kw: {  # noqa: E731
        "cuda_card": (f"NVIDIA GeForce RTX {n}", CARDS[n]),
        "free_mib": free,
        "width": 16,
        **kw,
    }
    profiles = {f"{n}_{free}": card(n, free) for n in CARDS for free in FREE}
    profiles.update({f"3090_{free}": card("3090", free) for free in (22900, 23200, 23551)})
    profiles["3090_typed"] = card("3090", 23200, extra_args = ["--fit-target", "1100"])
    profiles["3090_low_typed"] = card("3090", 22200, extra_args = ["--fit-target", "1100"])
    profiles["3090_64k"] = card("3090", 21000)
    profiles["3090_free_64k"] = card("3090", 24080, extra_args = ["-c", "65536"])
    for n, wsl, ctx, free in GRID:
        given = {"wsl": wsl, "extra_args": ["-c", ctx]}
        profiles[f"grid_{n}_{wsl}_{ctx}_{free}"] = card(n, free, **given)
    for target in ("1100", "1500"):
        given = ["-c", "65536", "--fit-target", target]
        profiles[f"3090_wsl_{target}"] = card("3090", 24080, wsl = True, extra_args = given)
    profiles["4090_64k"] = card("4090", 21000)
    profiles["4090_wsl"] = card("4090", 22200, wsl = True)
    profiles["3090_wsl"] = card("3090", 22200, wsl = True)
    profiles["4090_wsl_free"] = card("4090", 22600, wsl = True)
    profiles["4090_typed"] = card("4090", 22200, extra_args = ["--spec-draft-n-max", "3"])
    profiles["4090_target"] = card("4090", 22200, extra_args = ["--fit-target", "1500"])
    for n in CARDS:
        for free in (21504, 22600, 24082):
            for name, given in BY_HAND.items():
                profiles[f"{n}_{free}_{name}"] = card(n, free, **given)
    f16 = ["--cache-type-k", "f16", "--cache-type-v", "f16"]
    for target in ("900", "1500"):
        given = [*f16, "--fit-target", target]
        profiles[f"4090_short_{target}"] = card("4090", 21504, extra_args = given)
    shared = {
        "mtp": {},
        "mtp_wsl": {"wsl": True},
        "mtp_own_target": {"extra_args": ["--fit-target", "733"]},
        "mtp_target": {"extra_args": ["--fit-target", "800"]},
        "mtp_reserve_off": {"env": {"UNSLOTH_MEASURED_RESERVE": "0"}},
    }
    for n in CARDS:
        profiles[f"{n}_20800"] = card(n, 20800)
        profiles.update({f"{n}_{k}": card(n, 19400, **v) for k, v in shared.items()})
    profiles["3090_q8"] = card("3090", 24116)
    small = {"cuda_card": ("NVIDIA RTX A4500", "8.6"), "total_mib": 20470, "width": 16}
    for free in (16900, 20070):
        profiles[f"a4500_mtp_{free}"] = {**small, "free_mib": free}
    cell = "cuda-{}|qwen4_35b_a3b_{}|v24|g4|r64|{}"
    ids = {k: cell.format("linux", "q4kxl", k) for k in profiles}
    ids["win"] = cell.format("win", "q4kxl", "4090_22200")
    ids["iq3"] = cell.format("linux", "iq3xxs", "4090_22200")
    # Only the newer files have the MTP drafter inside.
    mtp = {k: "q4kxl_v35" for k in profiles if "_mtp" in k}
    mtp["3090_q8"] = "q8kxl_v35"
    ids.update({k: cell.format("linux", quant, k) for k, quant in mtp.items()})
    (rows,) = H.plan_variants(
        tmp_path_factory.mktemp("desktop"),
        [(list(ids.values()), {}, {"LAUNCH_PLAN_RELEASE": "1"})],
        profiles,
    )
    return {k: rows[i] for k, i in ids.items()}


def _env(row):
    return row[0]["env_added"]


@pytest.mark.parametrize("free", [21504, 22200, 22528])
def test_a_desktop_card_starts_like_a_free_one(plans, free):
    row, full = plans[f"4090_{free}"], plans["4090_22600"]
    grows = {H.flag(r[2], f) for r in (row, full) for f in ("-c", "--preempt-ram")}
    assert [a for a in row[2] if a not in grows] == [a for a in full[2] if a not in grows]
    assert _env(full) == {**_env(row), **dict.fromkeys(FREE_LINUX_ONLY, "1")}
    assert not any(k in _env(row) for k in FREE_LINUX_ONLY)
    assert H.flag(row[2], "--fit-target") == "1344" and H.flag(row[2], "--spec-draft-n-max") == "7"
    assert _env(row)["LLAMA_MOE_PROMPT_CHAIN"] == "1"
    assert all(k in _env(row) for k in STEP)


@pytest.mark.parametrize(
    "cell", ["4090_20992", "3090_64k", "3090_low_typed", "iq3", "win", "4090_wsl", "3090_wsl"]
)
def test_other_launches_do_not_move(plans, cell):
    env = _env(plans[cell])
    assert not any(k in env for k in (*STEP, "LLAMA_DFLASH2_P_CUM"))
    # Windows with an RTX 40 card has its own prompt switches.
    assert ("LLAMA_MOE_PROMPT_CHAIN" in env) == (cell == "win")


def test_a_context_of_65536_gets_the_reserve_too(plans):
    row = plans["4090_64k"]
    assert H.flag(row[2], "-c") == "65536" and H.flag(row[2], "--fit-target") == "1344"
    assert "LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB" in _env(row)
    assert "LLAMA_DFLASH2_P_CUM" in _env(row) and all(k in _env(row) for k in STEP)


def test_a_free_3090_gets_the_reserve_with_65536_tokens(plans):
    row = plans["3090_free_64k"]
    assert H.flag(row[2], "-c") == "65536" and H.flag(row[2], "--fit-target") == "1344"
    assert _env(row)["LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB"] == "448"
    assert "LLAMA_DFLASH2_P_CUM" in _env(row)


@pytest.mark.parametrize("n, wsl, ctx, free", GRID)
def test_no_launch_has_the_longer_drafts_without_the_reserve(plans, n, wsl, ctx, free):
    row = plans[f"grid_{n}_{wsl}_{ctx}_{free}"]
    more = free > 22528 or (n == "4090" and not wsl)
    assert ("LLAMA_DFLASH2_P_CUM" in _env(row)) == more
    assert H.flag(row[2], "--spec-draft-n-max") == ("7" if more else "3")
    floor = more or not wsl
    assert H.flag(row[2], "--fit-target") == ("1344" if more else "1376" if floor else "1024")
    assert _env(row).get(FLOOR) == ("448" if floor else None)


@pytest.mark.parametrize("n", CARDS)
def test_a_card_that_others_use_keeps_memory_free_beside_long_prompts(plans, n):
    def got(name):
        row = plans[f"{n}_{name}"]
        return H.flag(row[2], "--fit-target"), _env(row).get(FLOOR), _env(row).get(RETRY)

    assert got("mtp") == ("960", "304", "1") and got("20800") == ("1376", "448", None)
    assert H.flag(plans[f"{n}_mtp"][2], "--spec-type") == "draft-mtp"
    assert got("mtp_wsl") == got("mtp_reserve_off") == ("733", None, None)
    assert got("mtp_own_target") == ("733", None, None)
    assert got("mtp_target") == ("800", None, None)


def test_an_idle_20gb_card_keeps_memory_free_beside_long_prompts(plans):
    row, less = plans["a4500_mtp_20070"], plans["a4500_mtp_16900"]
    assert H.flag(row[2], "--spec-type") == "draft-mtp"
    assert H.flag(row[2], "--fit-target") == "960"
    assert (_env(row)[FLOOR], _env(row)[RETRY]) == ("304", "1")
    assert H.flag(less[2], "--fit-target") == "960" and _env(less)[FLOOR] == "304"


def test_the_largest_file_keeps_memory_free_on_a_whole_card(plans):
    row = plans["3090_q8"]
    assert H.flag(row[2], "--fit-target") == "960"
    assert (_env(row)[FLOOR], _env(row)[RETRY]) == ("304", "1")


def test_a_typed_target_in_wsl2_stays_and_limits_the_drafts(plans):
    for target, drafts in (("1100", "3"), ("1500", "7")):
        row = plans[f"3090_wsl_{target}"]
        assert H.flag(row[2], "--fit-target") == target
        assert H.flag(row[2], "--spec-draft-n-max") == drafts


def test_what_the_user_set_stays(plans):
    typed, target = plans["4090_typed"], plans["4090_target"]
    assert H.flag(typed[2], "--spec-draft-n-max") == "3"
    assert "LLAMA_DFLASH2_P_CUM" not in _env(typed)
    assert H.flag(target[2], "--fit-target") == "1500"


def test_wsl2_keeps_the_settings_of_a_free_card(plans):
    wsl, full = _env(plans["4090_wsl_free"]), dict(_env(plans["4090_22600"]))
    ahead = {k: full.pop(k, None) for k in LONG_PROMPTS}  # not timed in WSL2 either
    assert ahead["LLAMA_ROWS_AHEAD"] == "1"
    assert full == {**wsl, **dict.fromkeys(FREE_LINUX_ONLY, "1")}
    assert not any(k in wsl for k in (*FREE_LINUX_ONLY, *LONG_PROMPTS))


@pytest.mark.parametrize("quant", ["UD-Q3_K_XL", "UD-Q4_K_M", "UD-Q5_K_XL", "UD-Q6_K"])
def test_other_files_keep_the_short_drafts_beside_a_desktop(plans, quant, monkeypatch):
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    row, env = plans["4090_22200"][0], _env(plans["4090_22200"])
    other = [str(a).replace("UD-Q4_K_XL", quant) for a in row["argv"]]
    for free, drafts in ((22200, False), (22600, quant == "UD-Q4_K_M")):
        rows = [r for r in lc._PIN_OPT_INS if r.env == "LLAMA_DFLASH2_P_CUM"]
        near = [r for r in rows if 89 in r.cuda_sms and r.free_mib[0] < free <= r.free_mib[1]]
        assert any(r.when(row["argv"], env) for r in near)
        assert any(r.when(other, env) for r in near) == drafts


@pytest.mark.parametrize(
    "free, ubatch, target",
    [
        (21504, "2048", "1376"),
        (22200, "2048", "1376"),
        (22528, "2048", "1376"),
        (22900, "2048", "1376"),
        (23200, "1536", "1216"),
    ],
)
def test_a_3090_beside_a_desktop_keeps_memory_free(plans, free, ubatch, target):
    row = plans[f"3090_{free}"]
    env = _env(row)
    assert H.flag(row[2], "--cache-type-k") == "q8_0"
    assert H.flag(row[2], "--ubatch-size") == ubatch
    assert H.flag(row[2], "--fit-target") == target
    assert env["LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB"] == "448"
    assert "LLAMA_KV_LEND" not in env
    assert all((k in env) == (free > 22400) for k in STEP)
    assert H.flag(row[2], "--spec-draft-n-max") == "7" and "LLAMA_DFLASH2_P_CUM" in env
    assert "LLAMA_MOE_PROMPT_CHAIN" in env


def test_a_free_3090_and_a_typed_target_do_not_move(plans):
    full, typed = plans["3090_23551"], plans["3090_typed"]
    assert H.flag(full[2], "--fit-target") == "1344" and "LLAMA_KV_LEND" in _env(full)
    assert H.flag(typed[2], "--fit-target") == "1100"
    assert "LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB" not in _env(typed)


def test_a_3090_without_the_reserve_keeps_its_old_launch(tmp_path):
    H.needs_fork()
    cid = "cuda-linux|qwen4_35b_a3b_q4kxl|v24|g4|r64|off"
    card = {"cuda_card": ("NVIDIA GeForce RTX 3090", "8.6"), "free_mib": 22200, "width": 16}
    env = {"LAUNCH_PLAN_RELEASE": "1"}
    off = {"UNSLOTH_MEASURED_RESERVE": "0"}
    (rows,) = H.plan_variants(tmp_path, [([cid], off, env)], {"off": card})
    row = rows[cid]
    assert H.flag(row[2], "--fit-target") == "1024"
    assert not {"LLAMA_DFLASH2_P_CUM", "LLAMA_MOE_PROMPT_CHAIN"} & set(_env(row))


@pytest.mark.parametrize("quant", ["UD-Q4_K_XL", "UD-Q3_K_XL", "UD-Q4_K_M", "UD-IQ4_XS", "UD-Q6_K"])
@pytest.mark.parametrize("card", ["4090", "3090"])
def test_longer_drafts_never_come_without_the_larger_reserve(plans, card, quant, monkeypatch):
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    monkeypatch.delenv(lc._DFLASH_CACHE_FIT_TARGET_ENV, raising = False)
    row, env = plans[f"{card}_22600"][0], _env(plans[f"{card}_22600"])
    argv = [str(a).replace("UD-Q4_K_XL", quant) for a in row["argv"]]
    argv[argv.index("--fit-target") + 1] = "1024"
    sm = {"4090": 89, "3090": 86}[card]
    seen = set()
    for free in range(20993, 24577, 64):
        for kv, ubatch in (("q8_0", "2048"), ("q8_0", "1536"), ("f16", "2048"), ("f16", "1024")):
            cmd = [*argv, "--cache-type-k", kv, "--cache-type-v", kv, "--ubatch-size", ubatch]
            drafts = any(
                r.env == "LLAMA_DFLASH2_P_CUM"
                and sm in r.cuda_sms
                and r.free_mib[0] < free <= r.free_mib[1]
                and r.when(cmd, env)
                for r in lc._PIN_OPT_INS
            )
            got = lc._card24_fit_target_argv(cmd, env, "qwen4exp", (free,), sm == 86)
            assert got or not drafts, (free, kv, ubatch)
            seen.add(drafts)
    assert (True in seen) == (quant == "UD-Q4_K_XL" or (quant, card) == ("UD-Q4_K_M", "4090"))


@pytest.mark.parametrize(
    "card, quant, free, target",
    [
        ("4090", "UD-Q4_K_M", 24082, "1344"),
        ("4090", "UD-Q4_K_M", 22200, None),
        ("3090", "UD-Q4_K_M", 24082, None),
        ("4090", "UD-Q4_K_S", 24082, None),
        ("4090", "UD-IQ3_XXS", 24082, None),
    ],
)
def test_q4_k_m_gets_the_reserve_with_three_drafts_too(plans, card, quant, free, target):
    # With three drafts it left 125 MiB of a free RTX 4090 at a full context.
    row = plans[f"{card}_22600"]
    argv = [str(a).replace("UD-Q4_K_XL", quant) for a in row[0]["argv"]]
    argv[argv.index("--fit-target") + 1] = "1024"
    argv[argv.index("--spec-draft-n-max") + 1] = "3"
    env = {k: v for k, v in _env(row).items() if k != "LLAMA_DFLASH2_P_CUM"}
    if free < 22529 or card == "3090":
        env.pop("GGML_CUDA_HC_STEP_FUSE", None)
    got = lc._card24_fit_target_argv(argv, env, "qwen4exp", (free,))
    assert (got and H.flag(got, "--fit-target")) == target


def test_longer_drafts_need_the_reserve_whatever_was_set_by_hand(plans):
    kept = set()
    for name, row in plans.items():
        env, ctx = _env(row), int(H.flag(row[2], "-c"))
        if "LLAMA_DFLASH2_P_CUM" in env:
            assert int(H.flag(row[2], "--fit-target")) >= 1216, name
            assert "LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB" in env, name
            kept.add(name)
    assert {"4090_22600", "3090_22600", "4090_22600_ubatch1536"} <= kept
    for name in ("4090_21504_target1500", "4090_24082_target1500", "3090_21504_target1500"):
        # The user's own target leaves enough: it stays, and so do the longer drafts.
        assert name in kept and H.flag(plans[name][2], "--fit-target") == "1500"
    short = ("target900", "env900", "reserve_off", "dflash_target600")
    for name in (f"4090_21504_{given}" for given in short):
        assert H.flag(plans[name][2], "--spec-draft-n-max") == "3"
        assert not {*STEP, "LLAMA_MOE_PROMPT_CHAIN"} & set(_env(plans[name])), name


@pytest.mark.parametrize("ctx", [32768, 49152, 65536, 65792, 98304])
@pytest.mark.parametrize("quant", ["UD-Q4_K_XL", "UD-Q4_K_M", "UD-Q4_K_S", "UD-IQ3_XXS"])
@pytest.mark.parametrize("card", ["4090", "3090"])
def test_longer_drafts_only_where_the_reserve_applies(plans, card, quant, ctx, monkeypatch):
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    monkeypatch.delenv(lc._DFLASH_CACHE_FIT_TARGET_ENV, raising = False)
    row, env = plans[f"{card}_22600"][0], _env(plans[f"{card}_22600"])
    argv = [str(a).replace("UD-Q4_K_XL", quant) for a in row["argv"]]
    argv[argv.index("-c") + 1] = str(ctx)
    argv[argv.index("--fit-target") + 1] = "1024"
    sm = {"4090": 89, "3090": 86}[card]
    timed = quant == "UD-Q4_K_XL" or (quant, card) == ("UD-Q4_K_M", "4090")
    if not timed:
        env = {k: v for k, v in env.items() if k != "GGML_CUDA_HC_STEP_FUSE"}
    for free in (21504, 22200, 22600, 23200, 24082):
        for kv in ("f16", "q8_0"):
            cmd = [*argv, "--cache-type-k", kv, "--cache-type-v", kv]
            drafts = any(
                r.env == "LLAMA_DFLASH2_P_CUM"
                and sm in r.cuda_sms
                and r.free_mib[0] < free <= r.free_mib[1]
                and r.when(cmd, env)
                for r in lc._PIN_OPT_INS
            )
            got = lc._card24_fit_target_argv(cmd, env, "qwen4exp", (free,), sm == 86)
            assert got or not drafts, (free, kv)
            if free > 22528:
                assert drafts == bool(got) == timed, (free, kv)
            elif card == "3090" and ctx <= 65536:
                assert not got, (free, kv)  # not timed beside a desktop


def test_a_short_context_needs_only_the_usual_target(plans):
    for target, drafts in (("900", "3"), ("1500", "7")):
        row = plans[f"4090_short_{target}"]
        assert int(H.flag(row[2], "-c")) <= 65536 and H.flag(row[2], "--fit-target") == target
        assert H.flag(row[2], "--spec-draft-n-max") == drafts
        assert ("GGML_CUDA_HC_STEP_FUSE" in _env(row)) == (drafts == "7")


@pytest.mark.parametrize("quant", ["UD-Q3_K_XL", "UD-Q4_K_M", "UD-Q5_K_XL", "UD-Q6_K_XL", "Q8_0"])
@pytest.mark.parametrize(
    "draft, ubatch, room",
    [
        ("draft-mtp", "1536", (304, 960, True)),
        ("draft-mtp", "2048", (304, 960, True)),
        ("draft-dflash", "1536", (448, 1216, False)),
        ("draft-dflash", "2048", (448, 1376, False)),
        ("draft-eagle3", "1536", None),
    ],
)
def test_every_qwen4_file_keeps_memory_free(monkeypatch, quant, draft, ubatch, room):
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)

    def got(
        total = 24576,
        free = 22200,
        target = "737",
        **env,
    ):
        cmd = ["llama-server", "-m", f"/m/Qwen4-35B-A3B-{quant}-00001-of-00002.gguf"]
        cmd += ["--fit", "on", "--fit-target", target, "--moe-cache-mib", "auto"]
        cmd += ["--spec-type", draft, "--ubatch-size", ubatch]
        return lc._card24_shared_room(cmd, env, "qwen4exp", [total], [free])

    assert got() == got(20470, 20070) == room
    assert got(target = "1500") is got(16380) is got(32607) is got(free = 12000) is None
    assert got(GGML_CUDA_GRAPH_RESERVE_MIB = "224") is None
    for name in ("POOL", "GROW_FLOOR"):
        with monkeypatch.context() as typed:
            typed.setenv(f"LLAMA_MOE_LAYER_MAJOR_{name}_MIB", "304")
            assert got() is None
