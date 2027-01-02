# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import os
import struct
import sys

import pytest

TESTS = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(TESTS), TESTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402
from core.inference import llama_cpp as L  # noqa: E402

MTP = ("--spec-type", "draft-mtp")
CACHE = ("--moe-cache-mib", "auto")


def _cmd(
    ft = "512",
    spec = MTP,
    cache = CACHE,
    fit = "on",
):
    return ["llama-server", "-m", "m.gguf", "--fit", fit, "--fit-target", ft, *spec, *cache]


DFLASH = ("--spec-type", "draft-dflash", "--model-draft", "d.gguf")
RESERVE = {"LLAMA_MOE_LAYER_MAJOR_RESERVE_MIB": "224"}


def test_raises_the_target():
    assert L._cache_fit_target_argv(_cmd(), {}, "qwen4exp") == _cmd("1024")


@pytest.mark.parametrize(
    "cmd, env, arch",
    [
        (_cmd(), RESERVE, "qwen4exp"),
        (_cmd("736"), {}, "qwen4exp"),
        (_cmd(spec = ()), {}, "qwen4exp"),
        (_cmd(spec = DFLASH), {}, "qwen4exp"),
        (_cmd(cache = ()), {}, "qwen4exp"),
        (_cmd(cache = ("--moe-cache-mib", "0")), {}, "qwen4exp"),
        (_cmd(fit = "off"), {}, "qwen4exp"),
        (_cmd(), {}, "gemma4"),
        (_cmd(), {}, None),
    ],
)
def test_other_launches_stay(cmd, env, arch):
    assert L._cache_fit_target_argv(cmd, env, arch) is None


LEND = {"LLAMA_KV_LEND": "20480"}


def test_a_lend_of_0_keeps_the_target_of_a_launch_that_does_not_lend():
    small = ("--spec-draft-n-ubatch", str(L._QWEN4_SMALL_CACHE_DRAFT_UBATCH))
    for quant in L._QWEN4_LONG_CTX_QUANTS:
        cmd = [*_cmd(), *small, "-m", f"{quant}.gguf"]
        none, zero, lent = (
            L._cache_fit_target_argv(cmd, env, "qwen4exp")
            for env in ({}, {"LLAMA_KV_LEND": "0"}, LEND)
        )
        assert zero == none, quant
        assert (lent == none) == (quant != L._QWEN4_LONG_CTX_QUANTS[1]), quant


def test_nemochonk_on_24gb_keeps_more_free(monkeypatch):
    monkeypatch.setattr(L, "_x86_64_linux", lambda: True)
    monkeypatch.setattr(L, "_is_wsl", lambda: False)
    raised = L._nemochonk_card24_fit_target_argv
    ub, small = ("--ubatch-size", "1024"), ("--spec-draft-n-ubatch", "256")
    cmd = [*_cmd("736"), *ub]
    base = {"cmd": cmd, "env": LEND, "arch": "nemochonk", "free_mib": (24100,)}
    assert raised(**base) == [*_cmd("1815"), *ub, *small]
    assert raised(**{**base, "cmd": [*_cmd("1024"), *ub]}) == [*_cmd("1815"), *ub, *small]
    for retry, want in (("1760", "2839"), ("2784", "3863")):
        assert raised(**{**base, "cmd": [*_cmd(retry), *ub]}) == [*_cmd(want), *ub, *small]
    files = ("--model", "Nemo-UD-IQ2_XXS.gguf", "--model-draft", "mtp-Nemo-Q8_0.gguf")
    held = {**base, "cmd": [*cmd, *files], "free_mib": (17500,), "total_mib": (24564,)}
    assert raised(**held) == [*_cmd("1815"), *ub, *files, *small]
    for other in (
        {**held, "free_mib": (17408,)},
        # A free 20 GB card, a 32 GB card that is half full.
        {**held, "total_mib": (20475,)},
        {**held, "total_mib": (32607,)},
        {**held, "cmd": [*cmd, "--model", "Nemo-UD-Q4_K_XL.gguf", *files[2:]]},
        {"free_mib": (22000,)},
        {"cmd": raised(**base)},
        {"cmd": [*cmd, "--spec-draft-n-ubatch", "512"]},
        {"cmd": [*cmd, "--ubatch-size", "512"]},
        {"cmd": [*_cmd("736", spec = ()), *ub]},
        {"cmd": [*_cmd("736", cache = ()), *ub]},
        {"cmd": [*_cmd("736", fit = "off"), *ub]},
        {"env": {}},
        {"env": {**LEND, "LLAMA_ARG_SPEC_DRAFT_N_UBATCH": "512"}},
        {"free_mib": (15750,)},
        {"free_mib": (32000,)},
        {"free_mib": (24100, 24100)},
        {"free_mib": None},
    ):
        assert raised(**{**base, **other}) is None, other
    monkeypatch.setenv("UNSLOTH_MEASURED_RESERVE", "0")
    assert raised(**base) is None
    monkeypatch.delenv("UNSLOTH_MEASURED_RESERVE")
    monkeypatch.setattr(L, "_is_wsl", lambda: True)
    assert raised(**base) is None


def test_nemochonk_on_16gb_keeps_more_free(monkeypatch):
    monkeypatch.setattr(L, "_x86_64_linux", lambda: True)
    monkeypatch.setattr(L, "_is_wsl", lambda: False)
    raised = L._nemochonk_card16_fit_target_argv
    ctx, small = ["-c", "286720"], ("--spec-draft-n-ubatch", "256")
    ctx += ["-m", "NemoChonk-UD-IQ2_XXS.gguf", "--model-draft", "mtp-NemoChonk-Q8_0.gguf"]
    base = {"cmd": [*_cmd(), *ctx], "env": LEND, "arch": "nemochonk", "free_mib": (15700,)}
    assert raised(**base) == [*_cmd("768"), *ctx, *small]
    for other in (
        {"cmd": raised(**base)},
        {"cmd": [*_cmd("1536"), *ctx]},
        {"cmd": [*_cmd(), *ctx, "--spec-draft-n-ubatch", "512"]},
        {"cmd": [*_cmd(), *ctx, "-c", "32768"]},
        {"cmd": [*_cmd(), *ctx, "--ubatch-size", "1024"]},
        {"cmd": [*_cmd(), *ctx, "-m", "NemoChonk-UD-Q4_K_XL.gguf"]},
        {"cmd": [*_cmd(spec = ()), *ctx]},
        {"cmd": [*_cmd(cache = ()), *ctx]},
        {"cmd": [*_cmd(fit = "off"), *ctx]},
        {"env": {}},
        {"arch": "qwen4exp"},
        {"free_mib": (12000,)},
        {"free_mib": (24100,)},
        {"free_mib": (15700, 15700)},
        {"free_mib": None},
    ):
        assert raised(**{**base, **other}) is None, other
    monkeypatch.setenv("UNSLOTH_MEASURED_RESERVE", "0")
    assert raised(**base) is None
    monkeypatch.delenv("UNSLOTH_MEASURED_RESERVE")
    monkeypatch.setattr(L, "_is_wsl", lambda: True)
    assert raised(**base) is None


def test_one_nemochonk_chat_on_16gb_keeps_its_context_where_the_card_lends(monkeypatch):
    monkeypatch.setattr(L, "_x86_64_linux", lambda: True)
    monkeypatch.setattr(L, "_is_wsl", lambda: False)
    total = {0: 16303}
    base = ("nemochonk", [(0, 15700)], total, 286720, "Nemo-UD-IQ2_XXS.gguf", "mtp-Nemo-Q8_0.gguf")
    assert L._nemochonk_card16_lends(*base)
    for at, other in (
        (0, "qwen4exp"),
        (1, [(0, 12000)]),
        (1, [(0, 24000)]),
        (1, [(0, 15700), (1, 15700)]),
        (2, {0: 24564}),
        (2, {0: 32607}),
        (3, 32768),
        (4, "Nemo-UD-Q4_K_XL.gguf"),
        (5, "mtp-Nemo-BF16.gguf"),
        (5, None),
    ):
        assert not L._nemochonk_card16_lends(*base[:at], other, *base[at + 1 :]), other


def test_nemochonk_on_12gb_keeps_more_free(monkeypatch):
    raised = L._nemochonk_card12_fit_target_argv
    more = ("--ubatch-size", "1024", "--load-mode", "none")
    cmd = [*_cmd(spec = ()), *more]
    assert raised(cmd, {}) == [*_cmd("768", spec = ()), *more]
    for other in (
        raised(cmd, {}),
        # A start that failed asks for 1024 more: that is enough.
        [*_cmd("1536", spec = ()), *more],
        [*_cmd(), *more],
        [*cmd, "--ubatch-size", "512"],
        [*cmd, "--load-mode", "mmap"],
        [*_cmd(spec = (), cache = ()), *more],
        [*_cmd(spec = (), fit = "off"), *more],
    ):
        assert raised(other, {}) is None, other
    assert raised([*cmd, "--load-mode", "mmap"], {}, mapped = True)
    monkeypatch.setenv("UNSLOTH_MEASURED_RESERVE", "0")
    assert raised(cmd, {}) is None


def test_nemochonk_on_32gb_keeps_more_free(monkeypatch):
    def raised(
        cmd,
        share = "1",
        arch = "nemochonk",
        total = (32110,),
    ):
        return L._nemochonk_card32_fit_target_argv(
            cmd, {"LLAMA_SHARE_COMPUTE_BUFFERS": share}, arch, total
        )

    mtp, more = ("--spec-type", "draft-mtp"), ("--ubatch-size", "2048")
    cmd = [*_cmd("978", spec = mtp), *more]
    want = [*_cmd("1170", spec = mtp), *more]
    assert raised(cmd) == want
    for other in (
        want,
        # Windows keeps more than that already.
        [*_cmd("2048", spec = mtp), *more],
        [*cmd, "--ubatch-size", "1024"],
        [*_cmd("978", spec = ()), *more],
        [*_cmd("978", spec = mtp, cache = ()), *more],
        [*_cmd("978", spec = mtp, fit = "off"), *more],
    ):
        assert raised(other) is None, other
    assert raised(cmd, share = "0") is None
    monkeypatch.setattr(L, "_nemochonk_lends_32gb", lambda cmd, env: True)
    assert raised(cmd, share = "0") == want
    # A start that ran out of graphics memory plans with 1024 more: the reserve comes on top, once.
    for planned, kept in (("2002", "2194"), ("3026", "3218")):
        kept = [*_cmd(kept, spec = mtp), *more]
        assert raised([*_cmd(planned, spec = mtp), *more]) == kept
        assert raised(kept) is None
    for total in (30720, 32510, 32760, 33792):
        for more_mib in (0, 1024, 2048):
            planned = [*_cmd(str(int(total * 0.03) + more_mib), spec = mtp), *more]
            kept = [*_cmd(str(1170 + more_mib), spec = mtp), *more]
            assert raised(planned, total = (total,)) == kept
            assert raised(kept, total = (total,)) is None
    assert raised(cmd, arch = "qwen4exp") is None
    assert raised(cmd, total = (24110,)) is None
    assert raised(cmd, total = (32110, 32110)) is None
    monkeypatch.setenv("UNSLOTH_MEASURED_RESERVE", "0")
    assert raised(cmd) is None


@pytest.mark.parametrize("have", ["512", "992"])
def test_lending_on_rocm_raises_the_target_once(have):
    assert L._rocm_lend_fit_target_argv(_cmd(have), LEND, "qwen4exp") == _cmd("1120")
    assert L._rocm_lend_fit_target_argv(_cmd("1120"), LEND, "qwen4exp") is None


@pytest.mark.parametrize(
    "cmd, env, arch",
    [
        (_cmd(), {}, "qwen4exp"),
        (_cmd(), {"LLAMA_KV_LEND": "0"}, "qwen4exp"),
        (_cmd(cache = ()), LEND, "qwen4exp"),
        (_cmd(fit = "off"), LEND, "qwen4exp"),
        (_cmd("2048"), LEND, "qwen4exp"),
        (_cmd(), LEND, "gemma4"),
    ],
)
def test_other_rocm_launches_stay(cmd, env, arch):
    assert L._rocm_lend_fit_target_argv(cmd, env, arch) is None


@pytest.mark.parametrize("have", ["512", "611"])
def test_gemma_on_rocm_raises_the_target_once(have):
    want = str(L._GEMMA_ROCM_FIT_TARGET_MIB)
    assert L._gemma_rocm_fit_target_argv(_cmd(have), {}, "gemma4") == _cmd(want)
    assert L._gemma_rocm_fit_target_argv(_cmd(want), {}, "gemma4") is None


@pytest.mark.parametrize(
    "free, want",
    [
        ((11891,), "880"),
        ((13312,), "880"),
        ((10240,), "944"),
        ((13313,), "944"),
        ((15900,), "944"),
        (None, "768"),
    ],
)
def test_gemma_on_a_12gb_radeon_card_leaves_room_for_pictures(monkeypatch, free, want):
    monkeypatch.setattr(L, "_x86_64_linux", lambda: True)
    assert L._gemma_rocm_fit_target_argv(_cmd(), {}, "gemma4", 0, free) == _cmd(want)
    assert L._gemma_rocm_fit_target_argv(_cmd(want), {}, "gemma4", 0, free) is None
    monkeypatch.setattr(L, "_x86_64_linux", lambda: False)
    assert L._gemma_rocm_fit_target_argv(_cmd(), {}, "gemma4", 0, free) == _cmd("768")


def test_rocm_reserves_sit_on_top_of_memory_the_driver_hides():
    assert L._rocm_lend_fit_target_argv(_cmd("2012"), LEND, "qwen4exp", 1500) == _cmd("2620")
    steps = {**LEND, "LLAMA_KV_LEND_STEP": "16384"}
    assert L._rocm_lend_fit_target_argv(_cmd("2012"), steps, "qwen4exp", 1500) == _cmd("2812")
    assert L._rocm_lend_fit_target_argv(_cmd("2012"), steps, "qwen4exp") is None
    assert L._gemma_rocm_fit_target_argv(_cmd("2012"), {}, "gemma4", 1500) == _cmd("2268")
    assert L._gemma_rocm_fit_target_argv(_cmd("2268"), {}, "gemma4", 1500) is None


@pytest.mark.parametrize(
    "cmd, arch",
    [
        (_cmd("1088"), "gemma4"),
        (_cmd(spec = ()), "gemma4"),
        (_cmd(cache = ()), "gemma4"),
        (_cmd(fit = "off"), "gemma4"),
        (_cmd(), "qwen4exp"),
        (_cmd(), None),
    ],
)
def test_other_launches_on_rocm_keep_their_target(cmd, arch):
    assert L._gemma_rocm_fit_target_argv(cmd, {}, arch) is None


def _card16(
    ft = "512",
    model = "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf",
    **kw,
):
    cmd = _cmd(ft, **{"cache": (), **kw})
    cmd[2] = model
    return cmd


CARD16_ROOMS = {
    "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf": 1024,
    "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf": 1152,
    "Qwen3.8-Flash-Next-UD-IQ1_S-00001-of-00003.gguf": 896,
    "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf": 768,
    "Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf": 768,
}


@pytest.mark.parametrize(
    "platform, hidden, more", [("linux", 0, 0), ("linux", 300, 300), ("win32", 0, 416)]
)
@pytest.mark.parametrize("model", CARD16_ROOMS)
@pytest.mark.parametrize("have", ["512", "700"])
@pytest.mark.parametrize("free", [(13313,), (16100,)])
def test_a_16gb_radeon_keeps_room_for_full_chats(
    monkeypatch, platform, hidden, more, model, have, free
):
    monkeypatch.setattr(sys, "platform", platform)
    got = L._rocm_card16_fit_target_argv(_card16(have, model), {}, hidden, free)
    small_draft = ["--spec-draft-n-ubatch", "256"] if "IQ2_XXS" in model else []
    assert got == [*_card16(str(CARD16_ROOMS[model] + more), model), *small_draft]
    assert L._rocm_card16_fit_target_argv(got, {}, hidden, free) is None


def test_the_16gb_radeon_drafter_batch(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    plain = _card16(spec = ())
    assert L._rocm_card16_fit_target_argv(plain, {}, 0, (16100,)) == _card16("1024", spec = ())
    typed = [*_card16(), "--spec-draft-n-ubatch", "128"]
    want = [*_card16("1024"), "--spec-draft-n-ubatch", "128"]
    assert L._rocm_card16_fit_target_argv(typed, {}, 0, (16100,)) == want


@pytest.mark.parametrize(
    "cmd, free",
    [
        (_card16(model = "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"), (16100,)),
        (_card16(model = "Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf"), (16100,)),
        (_card16("2048"), (16100,)),
        (_card16(fit = "off"), (16100,)),
        (_card16(), (13312,)),
        (_card16(), (17409,)),
        (_card16(), (16100, 16100)),
        (_card16(), None),
    ],
)
def test_other_radeon_launches_stay(cmd, free):
    assert L._rocm_card16_fit_target_argv(cmd, {}, 0, free) is None


def test_the_16gb_radeon_room_follows_the_measured_reserve_switch(monkeypatch):
    monkeypatch.setenv(L._MEASURED_RESERVE_SWITCH, "0")
    assert L._rocm_card16_fit_target_argv(_card16(), {}, 0, (16100,)) is None


def _spill(
    cmd,
    arch = "nemochonk",
    experts = 64,
    total = (32624,),
    free = (32480,),
    hidden = 0,
    env = None,
):
    if not L._rocm_spills_moe(cmd, env or {}, arch, experts, total, free):
        return None
    return L._rocm_spill_fit_target_argv(cmd, env or {}, arch, hidden, total[0])


@pytest.mark.parametrize(
    "platform, hidden, more", [("linux", 0, 0), ("linux", 300, 300), ("win32", 0, 416)]
)
@pytest.mark.parametrize("arch", ["nemochonk", "qwen4exp"])  # Flash-Next is qwen4exp too
@pytest.mark.parametrize(
    "total, have, want", [(20464, 613, 1093), (24560, 736, 1216), (32624, 978, 1458)]
)
def test_a_whole_radeon_keeps_qwen4s_reserve_for_every_spilled_moe(
    monkeypatch, platform, hidden, more, total, have, want, arch
):
    monkeypatch.setattr(sys, "platform", platform)
    kw = dict(arch = arch, total = (total,), free = (total - 144,), hidden = hidden)
    got = _spill(_card16(str(have)), **kw)
    assert got == _card16(str(want + more))
    assert _spill(got, **kw) is None


@pytest.mark.parametrize(
    "total, have, want", [(16304, 512, 2048), (24560, 736, 2272), (32624, 978, 2514)]
)
@pytest.mark.parametrize(
    "rows, env, more",
    [
        (None, None, 0),
        ("512", None, 0),
        ("1024", None, 0),
        ("1536", None, 0),
        ("2048", None, 512),
        (None, {"LLAMA_ARG_UBATCH": "2048"}, 512),
    ],
)
def test_deepseek_on_a_radeon_keeps_room_for_its_prompts(
    monkeypatch, total, have, want, rows, env, more
):
    monkeypatch.setattr(sys, "platform", "linux")
    kw = dict(arch = "deepseek41", total = (total,), free = (total - 144,), env = env)
    ub = ["--ubatch-size", rows] if rows else []
    assert _spill([*_card16(str(have)), *ub], **kw) == [*_card16(str(want + more)), *ub]
    assert _spill(_card16(str(have)), **{**kw, "free": (13 * 1024,)}) is None


def test_a_48gb_radeon_gets_the_reserve_on_llama_cpps_own(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    cmd = [x for x in _card16() if x not in ("--fit-target", "512")]
    assert _spill(cmd, total = (49136,), free = (48900,)) == [*cmd, "--fit-target", "1504"]


@pytest.mark.parametrize(
    "kw",
    [
        {"arch": "gemma4"},
        {"arch": "inkling2"},
        {"experts": 0},
        {"experts": None},
        {"free": (17408,)},
        {"free": (32480, 32480), "total": (32624, 32624)},
        {"free": None},
        {"cmd": _card16("2048")},
        {"cmd": _card16("978", fit = "off")},
    ],
)
def test_launches_outside_the_spill_reserve(kw):
    assert _spill(**{"cmd": _card16("978"), **kw}) is None


@pytest.mark.parametrize("platform, hidden", [("linux", 0), ("win32", 416)])
@pytest.mark.parametrize(
    "extra, room, batch",
    [
        (("--moe-cache-mib", "auto"), 1280, "256"),
        (("--moe-cache-mib", "auto", "--spec-draft-n-ubatch", "512"), 1280, "512"),
        ((), 576, None),
    ],
)
def test_nemochonk_beside_an_expert_cache(monkeypatch, platform, hidden, extra, room, batch):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(L, "_windows_radeon_room", lambda *_a: None)
    b = object.__new__(L.LlamaCppBackend)
    b._architecture, b._n_experts, b._commit_cut_fit_mib = "nemochonk", 64, 0
    b._detected_gpu_free_mib, b._detected_gpu_total_mib = (24400,), (24560,)
    b._mtp_draft_gpu_backend = lambda binary: "rocm"
    b._rocm_plans_as_apu = lambda binary: False
    model = "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
    cmd = [*_card16("736", model = model), "--spec-type", "draft-mtp", *extra]
    out = b._cache_fit_target_spawn_argv(cmd, {}, (0,), ())
    assert out[out.index("--fit-target") + 1] == str(1216 + hidden)
    assert b._rocm_prompt_room_env({}) == {L._LM_POOL_ENV: str(room + hidden)}
    assert L.last_flag_text(out, ("--spec-draft-n-ubatch",)) == batch
    assert out.count("--spec-draft-n-ubatch") == (batch is not None)
    b._detected_gpu_free_mib, b._detected_gpu_total_mib = (20320,), (20464,)
    small = ["613" if x == "736" else x for x in cmd]
    out = b._cache_fit_target_spawn_argv(small, {}, (0,), ())
    want = 1216 if room == 1280 else 1093  # the copies of a cached launch left 197 MiB with 1093
    assert out[out.index("--fit-target") + 1] == str(want + hidden)
    b._detected_gpu_free_mib, b._detected_gpu_total_mib = (32480,), (32624,)
    out = b._cache_fit_target_spawn_argv(cmd, {}, (0,), ())
    assert out == [
        *cmd[: cmd.index("--fit-target") + 1],
        str(1458 + hidden),
        *cmd[cmd.index("--fit-target") + 2 :],
    ]
    assert b._rocm_prompt_room_env({}) == {L._LM_POOL_ENV: str(576 + hidden)}


def test_the_spill_reserve_follows_the_measured_reserve_switch(monkeypatch):
    monkeypatch.setenv(L._MEASURED_RESERVE_SWITCH, "0")
    assert _spill(_card16("978")) is None


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_whole_radeon_launches_keep_room_for_long_prompts(tmp_path):
    room, switch = L._LM_POOL_ENV, L._MEASURED_RESERVE_SWITCH
    arms = {
        "spnew": {},
        "spoff": {"env": {switch: "0"}},
        "sptyped": {"env": {room: "200"}},
        "sptarget": {"extra_args": ("--fit-target", "700")},
    }
    arms = {name: {"free_mib": 24400, "total_mib": 24560, **arm} for name, arm in arms.items()}
    cell = "{}|{}|v24|g4|r64|{}".format
    models = ("nemochonk_95b_a7b_q4kxl", "qwen38_flash_next_q4kxl")
    groups = {"rocm-linux": 0, "rocm-win": 416}
    ids = [cell(g, m, arm) for g in groups for m in models for arm in arms]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    plans = H.plan_variants(tmp_path, [(ids, {}, release)], {**H.PROFILES, **arms})[0]
    for group, hidden in groups.items():
        for model in models:
            new, off, typed, target = (plans[cell(group, model, arm)][0] for arm in arms)
            assert new["env_added"].get(room) == str(576 + hidden), (group, model)
            assert H.flag(new["argv"], "--fit-target") == str(1216 + hidden)
            assert room not in off["env_added"] and room not in target["env_added"], (group, model)
            assert typed["env_added"].get(room, "200") == "200", (group, model)
            same = {**new["env_added"], switch: "0"}
            assert same.pop(room) and same == off["env_added"], (group, model)


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_windows_16gb_radeon_launches_count_the_hidden_memory(tmp_path):
    room, arms = L._LM_POOL_ENV, ("w16new", "w16off")
    card = {"free_mib": 16100, "total_mib": 16304}
    off = {"env": {L._MEASURED_RESERVE_SWITCH: "0"}}
    profiles = {**H.PROFILES, "w16new": card, "w16off": {**card, **off}}
    models = {"qwen4_35b_a3b_q8kxl": 1568, "qwen35_35b_a3b_q4kxl": 1184}
    cell = "{}|{}|v16|g4|r64|{}".format
    ids = [cell(g, m, arm) for g in ("rocm-win", "rocm-linux") for m in models for arm in arms]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    plans = H.plan_variants(tmp_path, [(ids, {}, release)], profiles)[0]
    for model, want in models.items():
        new, old = (plans[cell("rocm-win", model, arm)][0] for arm in arms)
        assert H.flag(new["argv"], "--fit-target") == str(want), model
        assert new["env_added"].get(room) == "800" and room not in old["env_added"], model
    new, old = (plans[cell("rocm-linux", "qwen4_35b_a3b_q8kxl", arm)][1] for arm in arms)
    assert new == old


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_a_typed_target_on_a_16gb_radeon_starts_as_before(tmp_path):
    typed = {"extra_args": ("--fit-target", "512")}
    arms = {"rxtyped": typed, "rxbefore": {**typed, "env": {L._MEASURED_RESERVE_SWITCH: "0"}}}
    cell = "rocm-linux|qwen38_flash_next_q4kxl|v16|g4|r64|{}".format
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    ids = [cell(arm) for arm in arms]
    plans = H.plan_variants(tmp_path, [(ids, {}, release)], {**H.PROFILES, **arms})[0]
    now, before = (plans[cell(arm)][1] for arm in arms)
    assert " ft=512 " in now and now.split(" env=")[0] == before.split(" env=")[0]


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_16gb_radeon_launches_change_only_their_target(tmp_path):
    arms = {"rxnew": {}, "rxoff": {"env": {L._MEASURED_RESERVE_SWITCH: "0"}}}
    cell = "{}|{}|v16|g4|r64|{}".format
    models = {
        "nemochonk_95b_a7b_q4kxl": 1152,
        "qwen38_flash_next_q4kxl": 896,
        "qwen36_35b_a3b_q4kxl": 768,
        "qwen35_35b_a3b_q4kxl": 768,
    }
    groups = {"rocm-linux": 0, "rocm-win": 416}
    ids = [cell(g, m, arm) for g in groups for m in models for arm in arms]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    plans = H.plan_variants(tmp_path, [(ids, {}, release)], {**H.PROFILES, **arms})[0]
    for group, hidden in groups.items():
        for model, want in models.items():
            new, off = (plans[cell(group, model, arm)][0]["argv"] for arm in arms)
            assert H.flag(new, "--fit-target") == str(want + hidden), (group, model)
            assert int(H.flag(off, "--fit-target")) < want + hidden, (group, model)
            for name in ("-c", "--parallel", "--ubatch-size", "--spec-type", "--cache-type-k"):
                assert H.flag(new, name) == H.flag(off, name), (group, model, name)


QWEN4 = "cuda-linux|qwen4_35b_a3b_iq3xxs|v{}|g4|r32|auto"


KEEP = {"LLAMA_KV_LEND": "8192", "LLAMA_KV_LEND_KEEP": "2"}


@pytest.mark.parametrize("free", [(8705,), (9872,), (10240,), (10241,), (11900,), (13312,)])
def test_gemma_that_lends_on_10_or_12gb_raises_the_target_once(free):
    want = str(L._GEMMA_10GB_FIT_TARGET_MIB if free[0] <= 10240 else L._GEMMA_12GB_FIT_TARGET_MIB)
    assert L._gemma_lend_fit_target_argv(_cmd(), KEEP, "gemma4", free) == _cmd(want)
    assert L._gemma_lend_fit_target_argv(_cmd(want), KEEP, "gemma4", free) is None
    assert L._gemma_lend_fit_target_argv(_cmd("1024"), KEEP, "gemma4", free) is None


@pytest.mark.parametrize("load, want", [("none", "896"), ("mmap", "832")])
def test_gemma_with_pinned_experts_on_12gb_keeps_more_free(load, want):
    mode = ("--load-mode", load)
    for free, target in ((11705, want), (9872, "832")):
        got = L._gemma_lend_fit_target_argv([*_cmd(), *mode], KEEP, "gemma4", (free,))
        assert got == [*_cmd(target), *mode]


def test_gemma_with_grouped_prompts_on_12gb_keeps_more_free():
    env = {**KEEP, "LLAMA_MOE_LAYER_MAJOR_STRIDE": "all"}
    want = str(L._GEMMA_12GB_PROMPT_GROUPS_FIT_TARGET_MIB)
    assert L._gemma_lend_fit_target_argv(_cmd(), env, "gemma4", (11278,)) == _cmd(want)
    assert L._gemma_lend_fit_target_argv(_cmd(want), env, "gemma4", (11278,)) is None
    ten = _cmd(str(L._GEMMA_10GB_FIT_TARGET_MIB))
    assert L._gemma_lend_fit_target_argv(_cmd(), env, "gemma4", (9872,)) == ten


@pytest.mark.parametrize(
    "cmd, env, arch, free",
    [
        (_cmd(), KEEP, "gemma4", (8704,)),
        (_cmd(), LEND, "gemma4", (9872,)),
        (_cmd(), {}, "gemma4", (9872,)),
        (_cmd(), KEEP, "gemma4", (15900,)),
        (_cmd(), KEEP, "gemma4", (11900, 11900)),
        (_cmd(), KEEP, "gemma4", None),
        (_cmd(), KEEP, "qwen4exp", (11900,)),
        (_cmd(), LEND, "gemma4", (11900,)),
        (_cmd(), {**KEEP, "LLAMA_KV_LEND_KEEP": "0"}, "gemma4", (11900,)),
        (_cmd(), {**KEEP, "LLAMA_KV_LEND": "0"}, "gemma4", (11900,)),
        (_cmd(), {}, "gemma4", (11900,)),
        (_cmd(cache = ()), KEEP, "gemma4", (11900,)),
        (_cmd(fit = "off"), KEEP, "gemma4", (11900,)),
    ],
)
def test_other_gemma_launches_stay(cmd, env, arch, free):
    assert L._gemma_lend_fit_target_argv(cmd, env, arch, free) is None


Q4_24 = "/m/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"


def _card24(
    target = "1024",
    spec = DFLASH,
    model = Q4_24,
    ubatch = "2048",
    ctx = "153856",
    **kw,
):
    return [*_cmd(target, spec, **kw), "-m", model, "--ubatch-size", ubatch, "-c", ctx]


@pytest.mark.parametrize("free", [(22529,), (24145,), (24163,)])
def test_qwen4_on_24gb_raises_the_target_once(free):
    want = _card24(str(L._CARD24_DFLASH_FIT_TARGET_MIB))
    assert L._card24_fit_target_argv(_card24(), {}, "qwen4exp", free) == want
    assert L._card24_fit_target_argv(want, {}, "qwen4exp", free) is None


@pytest.mark.parametrize(
    "cmd, arch, free",
    [
        (_card24("1740"), "qwen4exp", (24163,)),
        (_card24(), "gemma4", (24163,)),
        (_card24(), "nemochonk", (24163,)),
        (_card24(), "qwen4exp", (15900,)),
        (_card24(), "qwen4exp", (32100,)),
        (_card24(), "qwen4exp", (24163, 24163)),
        (_card24(), "qwen4exp", None),
        (_card24(spec = ()), "qwen4exp", (24163,)),
        (_card24(spec = MTP), "qwen4exp", (24163,)),
        (_card24(cache = ()), "qwen4exp", (24163,)),
        (_card24(fit = "off"), "qwen4exp", (24163,)),
        (_card24(ctx = "32768"), "qwen4exp", (24163,)),
        (_card24("1152", ubatch = "1536"), "qwen4exp", (23576,)),
        (_card24(model = Q4_24.replace("Q4_K_XL", "Q4_K_M")), "qwen4exp", (23800,)),
        (_card24(model = Q4_24.replace("35B-A3B", "235B-A22B")), "qwen4exp", (24163,)),
    ],
)
def test_other_24gb_launches_stay(cmd, arch, free):
    assert L._card24_fit_target_argv(cmd, {}, arch, free) is None


def test_24gb_leaves_the_dflash_setting_alone(monkeypatch):
    monkeypatch.setenv(L._DFLASH_CACHE_FIT_TARGET_ENV, "0")
    assert L._card24_fit_target_argv(_card24(), {}, "qwen4exp", (24163,)) is None


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_launch_plans(tmp_path):
    small = str(L._QWEN4_SMALL_CACHE_FIT_TARGET_MIB)
    want = {QWEN4.format(8): small, QWEN4.format(10): "1024", QWEN4.format(12): "1024"}
    want["rocm-linux|qwen4_35b_a3b_iq3xxs|v12|g4|r32|auto"] = "512"
    plans = H.plan_variants(tmp_path, [([*want], {}, {})])[0]
    assert {c: H.flag(plans[c][2], "--fit-target") for c in want} == want


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_text_only_retry_is_raised_too(tmp_path):
    cell = QWEN4.format(12)
    row = H.plan_variants(tmp_path, [([cell], {}, {"LAUNCH_PLAN_TEXTONLY_RETRY": "1"})])[0][cell][0]
    assert row["retry_via_start"]
    assert [H.flag(row[k], "--fit-target") for k in ("argv", "retry_argv")] == ["1024"] * 2


FLOOR = "LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB"
G16 = "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"
CARD16 = (16311,)


def _g16(
    model = G16,
    ctx = "135680",
    ubatch = "2048",
    ft = "512",
    spec = MTP,
    cache = CACHE,
    load = "none",
):
    argv = [
        "llama-server",
        "-m",
        model,
        "-c",
        ctx,
        "--ubatch-size",
        ubatch,
        "--fit",
        "on",
        "--fit-target",
        ft,
    ]
    return [*argv, "--load-mode", load, *spec, *cache]


@pytest.fixture
def linux(monkeypatch):
    monkeypatch.setattr(L, "_x86_64_linux", lambda: True)


def test_gemma_on_16gb_gets_its_reserve_and_the_floor(monkeypatch, linux):
    row = L._measured_reserve(_g16(), KEEP, "gemma4", CARD16)
    done = {**KEEP, FLOOR: str(row.grow_floor)}
    want = _g16(ft = str(row.fit_target))
    assert L._measured_reserve_argv(_g16(), done, "gemma4", CARD16) == want
    assert L._measured_reserve_argv(want, done, "gemma4", CARD16) is None
    assert L._measured_reserve_argv(_g16(), KEEP, "gemma4", CARD16) is None
    assert L._measured_reserve_argv(_g16(), {**KEEP, FLOOR: "0"}, "gemma4", CARD16) is None
    monkeypatch.setenv("UNSLOTH_MEASURED_RESERVE", "0")
    assert L._measured_reserve(_g16(), KEEP, "gemma4", CARD16) is None


def test_gemma_on_16gb_that_lends_nothing_gets_the_floor_alone(linux):
    q8 = [*_g16(), "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
    row = L._measured_reserve(q8, {}, "gemma4", CARD16)
    assert (row.fit_target, row.grow_floor) == (512, 288)
    assert L._measured_reserve_argv(q8, {FLOOR: "288"}, "gemma4", CARD16) is None
    # The same launch with f16 K/V (builds that cannot keep the cache while they lend) was not measured.
    assert L._measured_reserve(_g16(), {}, "gemma4", CARD16) is None
    assert L._measured_reserve(q8[:-2], {}, "gemma4", CARD16) is None


def test_gemma_on_a_tesla_t4_gets_the_same_floor(linux):
    q8 = [*_g16(ctx = "178176"), "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
    row = L._measured_reserve(q8, {}, "gemma4", (15360,))
    assert (row.fit_target, row.grow_floor) == (512, 288)
    assert L._measured_reserve(q8, {}, "gemma4", (14336,)) is None
    assert L._measured_reserve(_g16(), KEEP, "gemma4", (15360,)) is None


def test_the_measured_reserve_stays_off_on_windows(monkeypatch):
    monkeypatch.setattr(L, "_x86_64_linux", lambda: False)
    assert L._measured_reserve(_g16(), KEEP, "gemma4", CARD16) is None


@pytest.mark.parametrize(
    "cmd, env, arch, card",
    [
        (_g16(), KEEP, "gemma4", (12288,)),
        (_g16(), KEEP, "gemma4", (24576,)),
        (_g16(), KEEP, "gemma4", (0,)),
        (_g16(), KEEP, "gemma4", CARD16 * 2),
        (_g16(), KEEP, "gemma4", None),
        (_g16(), KEEP, "qwen4exp", CARD16),
        (_g16(ft = "1024"), KEEP, "gemma4", CARD16),
        (_g16(ctx = "65536"), KEEP, "gemma4", CARD16),
        (_g16(ubatch = "1536"), KEEP, "gemma4", CARD16),
        (_g16(spec = ()), KEEP, "gemma4", CARD16),
        (_g16(cache = ()), KEEP, "gemma4", CARD16),
        (_g16(load = "mmap"), KEEP, "gemma4", CARD16),
        (_g16(model = G16.replace("Q4_K_XL", "Q3_K_XL")), KEEP, "gemma4", CARD16),
    ],
)
def test_other_launches_keep_the_planned_reserve(linux, cmd, env, arch, card):
    assert L._measured_reserve(cmd, env, arch, card) is None


Q16 = "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
KV8_MAIN = ("--cache-type-k", "q8_0", "--cache-type-v", "q8_0")


def _q16(
    ft = "992",
    kv = KV8_MAIN,
    slots = "2",
    **kw,
):
    launch = {"model": Q16, "ctx": "167680", "ubatch": "1024", "load": "mmap", **kw}
    return [*_g16(ft = ft, **launch), *kv, "--parallel", slots]


def test_two_long_qwen4_chats_on_16gb_keep_256_mib_free(monkeypatch, linux):
    monkeypatch.setattr(L, "_is_wsl", lambda: False)

    def raised(
        cmd = None,
        arch = "qwen4exp",
        free = (15827,),
        sm = 120,
    ):
        return L._qwen4_long_chats_argv(cmd or _q16(), {}, arch, free, lambda: sm)

    assert raised() == _q16("1120")
    assert raised(_q16("1120")) is None
    for cmd in (
        _q16("512"),
        _q16("1024"),
        _q16(kv = ()),
        _q16(slots = "1"),
        _q16(slots = "4"),
        _q16(ctx = "65536"),
        _q16(ctx = "262144"),
        _q16(ubatch = "2048"),
        _q16(spec = ()),
        _q16(spec = DFLASH),
        _q16(cache = ()),
        _q16(model = Q16.replace("Q4_K_M", "Q4_K_XL")),
    ):
        assert raised(cmd) is None, cmd
    assert raised(arch = "gemma4") is None
    for sm in (86, 89, None):
        assert raised(sm = sm) is None, sm
    for free in ((15360,), (17409,), (15827, 15827), None):
        assert raised(free = free) is None, free
    with monkeypatch.context() as m:
        m.setattr(L, "_is_wsl", lambda: True)
        assert raised() is None
    with monkeypatch.context() as m:
        m.setattr(L, "_x86_64_linux", lambda: False)
        assert raised() is None
    monkeypatch.setenv("UNSLOTH_MEASURED_RESERVE", "0")
    assert raised() is None


def test_long_qwen4_chats_spawn_keeps_a_typed_fit_target_and_probes_no_other_launch(
    monkeypatch, linux
):
    monkeypatch.setattr(L, "_is_wsl", lambda: False)
    monkeypatch.delenv("LLAMA_ARG_FIT_TARGET", raising = False)
    probes = []
    b = object.__new__(L.LlamaCppBackend)
    b._architecture = "qwen4exp"
    b._mtp_draft_gpu_backend = lambda binary: "cuda"
    b._single_cuda_gpu_sm = lambda gpu: probes.append(gpu) or 120
    b._detected_gpu_free_mib = (15827,)
    b._detected_gpu_total_mib = (16311,)

    def target(
        cmd,
        user = (),
        typed = None,
    ):
        b._as_auto_fit_target = typed
        out = b._cache_fit_target_spawn_argv(cmd, {}, (0,), user)
        assert b._cache_fit_target_spawn_argv(out, {}, (0,), user) == out
        return out[out.index("--fit-target") + 1]

    assert target(_q16()) == "1120"
    assert probes == [0]
    assert target(_q16(), typed = 992) == "992"
    assert target(_q16(), user = ("--fit-target", "992")) == "992"
    target(_q16(ctx = "65536"))
    target(_q16(model = Q16.replace("Q4_K_M", "Q4_K_XL")))
    assert probes == [0]


# Qwen4 UD-Q4_K_XL without a drafter on an RTX 2080 Ti, or on a 12 GB card with as little free memory.
Q11 = "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
KV8 = ("--cache-type-k", "q8_0", "--cache-type-v", "q8_0")


def _q11(kv = KV8, **kw):
    return [*_g16(**{**dict(model = Q11, ctx = "131072", ubatch = "1024", spec = ()), **kw}), *kv]


@pytest.mark.parametrize("card", [8188, 10240, 11019, 11264, 12288])
def test_qwen4_on_11gb_gets_the_measured_reserve(linux, card):
    row = L._measured_reserve(_q11(), LEND, "qwen4exp", (card,))
    assert (row.fit_target, row.grow_floor) == (768, 344)
    env = {**LEND, FLOOR: "344"}
    want = _q11(ft = "768")
    assert L._measured_reserve_argv(_q11(), env, "qwen4exp", (card,)) == want
    assert L._measured_reserve_argv(_q11(), LEND, "qwen4exp", (card,)) is None


@pytest.mark.parametrize(
    "cmd, env, arch, card",
    [
        (_q11(), LEND, "qwen4exp", (6144,)),
        (_q11(), LEND, "qwen4exp", (16311,)),
        (_q11(), LEND, "nemochonk", (11264,)),
        (_q11(ctx = "32767"), {}, "qwen4exp", (11264,)),
        (_q11(ctx = "32768"), LEND, "qwen4exp", (8188,)),
        (_q11(ctx = "65535"), LEND, "qwen4exp", (8188,)),
        (_q11(ubatch = "1536"), LEND, "qwen4exp", (11264,)),
        (_q11(ft = "1024"), LEND, "qwen4exp", (12288,)),
        (_q11(spec = MTP), LEND, "qwen4exp", (12288,)),
        (_q11(spec = ("--spec-type", "draft-dflash")), LEND, "qwen4exp", (12288,)),
        (_q11(load = "mmap"), LEND, "qwen4exp", (11264,)),
        (_q11(model = Q11.replace("Q4_K_XL", "Q3_K_XL")), LEND, "qwen4exp", (11264,)),
    ],
)
def test_other_qwen4_launches_keep_the_planned_reserve(linux, cmd, env, arch, card):
    assert L._measured_reserve(cmd, env, arch, card) is None


@pytest.mark.parametrize(
    "ctx, reserve", [(32767, None), (65536, 768), (149760, 768), (163841, None)]
)
def test_experts_in_the_mapped_file_get_the_reserve_too(monkeypatch, linux, ctx, reserve):
    monkeypatch.setattr(L, "_is_wsl", lambda: False)
    cmd, env = _q11(ctx = str(ctx), load = "mmap"), {"LLAMA_MOE_CACHE_DEVICE": "0"}
    row = L._measured_reserve(cmd, env, "qwen4exp", (12288,))
    assert (row and (row.fit_target, row.grow_floor)) == (reserve and (reserve, 344))
    assert L._measured_reserve(cmd, {}, "qwen4exp", (12288,)) is None
    assert L._measured_reserve(cmd, env, "qwen4exp", (11264,)) is None
    assert L._measured_reserve(cmd, {**env, "LLAMA_KV_LEND": "8192"}, "qwen4exp", (12288,)) is None
    monkeypatch.setattr(L, "_is_wsl", lambda: True)
    assert L._measured_reserve(cmd, env, "qwen4exp", (12288,)) is None


@pytest.mark.parametrize("reads, floor", [(True, "288"), (False, None)])
def test_the_floor_needs_a_build_that_reads_it(monkeypatch, linux, reads, floor):
    b = object.__new__(L.LlamaCppBackend)
    b._architecture = "gemma4"
    b._detected_gpu_total_mib = CARD16
    monkeypatch.setattr(
        L, "_pin_opt_in_env", lambda cmd, env, **kw: env.update(KEEP) or ["LLAMA_KV_LEND"]
    )
    monkeypatch.setattr(b, "_mtp_draft_gpu_backend", lambda binary: "cuda", raising = False)
    monkeypatch.setattr(L, "_lib_reads_env", lambda *a: reads)
    env = b._pin_opt_in_spawn_env(_g16(), {}, (0,))
    assert env["LLAMA_KV_LEND"] == "8192" and env.get(FLOOR) == floor


@pytest.mark.parametrize(
    "cmd, env, reads, floor",
    [
        (_card24(), {}, True, "448"),
        (_card24(), {}, False, None),
        (_card24(), {FLOOR: "300"}, True, "300"),
        (_card24("1740"), {}, True, None),
        (_card24(ubatch = "1536"), {}, True, "448"),
        (_card24(ctx = "32768"), {}, True, "448"),
    ],
)
def test_qwen4_on_24gb_groups_prompts_with_the_measured_floor(
    monkeypatch, linux, cmd, env, reads, floor
):
    b = object.__new__(L.LlamaCppBackend)
    b._architecture, b._detected_gpu_free_mib = "qwen4exp", (24163,)
    b._detected_gpu_total_mib = (24576,)
    monkeypatch.setattr(L, "_pin_opt_in_env", lambda *a, **kw: [])
    monkeypatch.setattr(b, "_mtp_draft_gpu_backend", lambda binary: "cuda", raising = False)
    monkeypatch.setattr(L, "_lib_reads_env", lambda *a: reads)
    out = b._pin_opt_in_spawn_env(cmd, env, (0,)) or env
    assert out.get(FLOOR) == floor
    monkeypatch.setenv(L._MEASURED_RESERVE_SWITCH, "0")
    assert (b._pin_opt_in_spawn_env(cmd, env, (0,)) or env).get(FLOOR) == env.get(FLOOR)


def test_the_longer_qwen4_context_on_24gb_groups_prompts_with_its_own_floor(monkeypatch, linux):
    b = object.__new__(L.LlamaCppBackend)
    b._architecture, b._detected_gpu_free_mib = "qwen4exp", (24163,)
    b._detected_gpu_total_mib = (24576,)
    b._qsa_pool_inplace = True
    monkeypatch.setattr(L, "_pin_opt_in_env", lambda *a, **kw: [])
    monkeypatch.setattr(b, "_mtp_draft_gpu_backend", lambda binary: "cuda", raising = False)
    monkeypatch.setattr(L, "_lib_reads_env", lambda *a: True)
    env = b._pin_opt_in_spawn_env(_card24(ctx = "167168"), {}, (0,))
    assert (env.get(FLOOR), env.get("LLAMA_QSA_COMPACT_INDEXER")) == ("320", "1")
    assert not b._pin_opt_in_spawn_env(_card24(ctx = "167168", spec = ()), {}, (0,))


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_gemma_on_12gb_groups_its_prompts_only_with_the_larger_reserve(tmp_path):
    def card(free, *extra, **env):
        return dict(pin_oi_lib = True, free_mib = free, total_mib = 12178, extra_args = extra, env = env)

    on, off = ("896", "all", "288"), ("896", None, "304")
    want = {
        "ub1536": (card(11278), on),
        "ub1120": (card(10778), on),
        "ub2048": (card(11728), off),
        "slots4": (card(11278, "--parallel", "4"), off),
        "ft_arg": (card(11278, "--fit-target", "512"), ("512", None, None)),
        "ft_env": (card(11278, LLAMA_ARG_FIT_TARGET = "512"), ("512", None, None)),
        "ft_high": (card(11938, "--fit-target", "896"), on),
        "ft_env_loses": (card(11278, LLAMA_ARG_FIT_TARGET = "896"), ("512", None, None)),
        "ft_first_low": (card(11938, "--fit-target", "512,896"), ("512,896", None, None)),
        "ft_first_high": (card(11938, "--fit-target", "896,512"), ("896,512", "all", "288")),
    }
    cell = "cuda-linux|gemma4_26b_a4b_q4kxl|v12|g4|r32|"
    profiles = {**H.PROFILES, **{p: v[0] for p, v in want.items()}}
    plans = H.plan_variants(tmp_path, [([cell + p for p in want], {}, {})], profiles)[0]
    rows = {p: plans[cell + p][0] for p in want}
    got = {
        p: (
            H.flag(r["argv"], "--fit-target"),
            r["env_added"].get("LLAMA_MOE_LAYER_MAJOR_STRIDE"),
            r["env_added"].get(FLOOR),
        )
        for p, r in rows.items()
    }
    assert got == {p: v[1] for p, v in want.items()}


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_gemma_on_16gb_keeps_no_graph_per_draft_length(tmp_path):
    kept, off = "LLAMA_GRAPH_SMALL_CACHE_MOE", "UNSLOTH_GEMMA_FEWER_GRAPHS"
    lib = {"pin_oi_lib": True}
    profiles = {
        **H.PROFILES,
        "off": {**lib, "env": {off: "off"}},
        "user": {**lib, "env": {kept: "1"}},
        "nospec": {**lib, "spec": "off"},
    }
    cell = "cuda-linux|{}|v{}|g4|r64|{}".format
    gemma, qwen = "gemma4_26b_a4b_q4kxl", "qwen4_35b_a3b_q4kxl"
    want = {
        cell(gemma, 16, "pin_oi_lib"): "0",
        cell(gemma, 16, "off"): None,
        cell(gemma, 16, "user"): "1",
        cell(gemma, 16, "nospec"): None,
        cell(gemma, 8, "pin_oi_lib"): None,
        cell(gemma, 12, "pin_oi_lib"): None,
        cell(gemma, 24, "pin_oi_lib"): None,
        cell(qwen, 16, "pin_oi_lib"): None,
    }
    plans = {
        c: r[0] for c, r in H.plan_variants(tmp_path, [(list(want), {}, {})], profiles)[0].items()
    }
    assert {c: r["env_added"].get(kept) for c, r in plans.items()} == want
    on, today = (plans[cell(gemma, 16, p)] for p in ("pin_oi_lib", "off"))
    assert H.normalize(on["argv"], None) == H.normalize(today["argv"], None)
    before = {k: v for k, v in today["env_added"].items() if k != off}
    assert on["env_added"] == {**before, kept: "0"}


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_a_users_fit_target_gets_no_floor(tmp_path):
    lib = {"pin_oi_lib": True}
    profiles = {
        **H.PROFILES,
        "less_free": {**lib, "free_mib": 14800},
        "ft_arg": {**lib, "extra_args": ["--fit-target", "512"]},
        "ft_env": {**lib, "env": {"LLAMA_ARG_FIT_TARGET": "512"}},
    }
    cell = "cuda-linux|gemma4_26b_a4b_q4kxl|v16|g4|r64|"
    want = {
        "pin_oi_lib": ("576", "288"),
        "less_free": ("512", "288"),
        "ft_arg": ("512", None),
        "ft_env": ("512", None),
    }
    plans = H.plan_variants(tmp_path, [([cell + p for p in want], {}, {})], profiles)[0]
    rows = {p: plans[cell + p][0] for p in want}
    got = {
        p: (H.flag(r["argv"], "--fit-target"), r["env_added"].get(FLOOR)) for p, r in rows.items()
    }
    assert got == want


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_qwen4_q4_on_16_gb_moves_the_fit_target_and_both_limits_together(tmp_path):
    pool, graphs = "LLAMA_MOE_LAYER_MAJOR_POOL_MIB", "GGML_CUDA_GRAPH_RESERVE_MIB"
    switch = "UNSLOTH_MOE_PROMPT_FREE_FLOOR"
    profiles = {
        **H.PROFILES,
        "off": {"env": {switch: "0"}},
        "user512": {"env": {"LLAMA_ARG_FIT_TARGET": "512"}},
    }
    cell = "cuda-linux|qwen4_35b_a3b_q4kxl|v16|g4|r32|"
    ids = [cell + p for p in ("auto", "off", "user512")]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    plans = H.plan_variants(tmp_path, [(ids, {}, release)], profiles)[0]
    on, off, user = (plans[c][0] for c in ids)
    assert H.flag(off["argv"], "--fit-target") == "512"
    flags = ["", *off["argv"]]
    want = ["608" if f == "--fit-target" else x for f, x in zip(flags, off["argv"])]
    assert H.normalize(on["argv"], None) == H.normalize(want, None)
    today = {k: v for k, v in off["env_added"].items() if k != switch}
    prompts = {
        "LLAMA_MOE_PROMPT_CHAIN": "1",
        "LLAMA_MOE_EXPERTS_AT": "1",
        "LLAMA_MOE_PROMPT_CHAIN_LAYER": "1",
        "GGML_CUDA_HC_UPMIX": "3",
    }
    assert on["env_added"] == {**today, **prompts, pool: "288", graphs: "224"}
    assert H.flag(user["argv"], "--fit-target") != "608"
    assert user["env_added"].get(pool) == "192" and graphs not in user["env_added"]


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_qwen4_without_a_drafter_on_8_gb_keeps_416_mib_free(tmp_path):
    room = {"LLAMA_MOE_LAYER_MAJOR_POOL_MIB": "416", "GGML_CUDA_GRAPH_RESERVE_MIB": "416"}
    thin = {"cuda_card": ("NVIDIA GeForce RTX 4060", "8.9"), "total_mib": 8188, "width": 8}
    profiles = {
        **H.PROFILES,
        "x8": thin,
        "x8_off": {**thin, "env": {"UNSLOTH_MOE_PROMPT_FREE_FLOOR": "0"}},
        "x8_512": {**thin, "extra_args": ["--fit-target", "512"]},
        "x8_864": {**thin, "extra_args": ["--fit-target", "864"]},
    }
    cell = "cuda-linux|qwen4_35b_a3b_q4kxl|v08|g4|r64|"
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    ids = [cell + p for p in ("x8", "x8_off", "x8_512", "x8_864")]
    short = {
        "UNSLOTH_QWEN4_8GB_LONG_CONTEXT": "off"
    }  # the longer context: test_qwen4_8gb_64k_context.py
    plans = H.plan_variants(tmp_path, [(ids, short, release)], profiles)[0]
    auto, off, old, new = (
        (
            H.normalize(plans[i][0]["argv"], None),
            {k: v for k, v in plans[i][0]["env_added"].items() if not k.startswith("UNSLOTH_")},
        )
        for i in ids
    )
    assert H.flag(off[0], "--fit-target") == "512" and not room.keys() & off[1].keys()
    want = ["864" if f == "--fit-target" else x for f, x in zip(["", *off[0]], off[0])]
    assert auto == (want, {**off[1], **room})
    assert new == auto and old == off
    assert "--moe-cache-cpu-share" in old[0]


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_qwen4_mtp_short_draft_head(tmp_path):
    """Only with a build that reads it, only on the RTX 40 cards it was timed on."""
    names = ["LLAMA_MTP_DRAFT_HEAD_TYPE", "LLAMA_MTP_DRAFT_HEAD_AGAIN"]
    ti = {**H.PROFILES["auto"], "cuda_card": ("NVIDIA GeForce RTX 4060 Ti", "8.9")}
    ti.update(total_mib = 16303, free_mib = 15841)
    x90 = {**ti, "cuda_card": ("NVIDIA GeForce RTX 4090", "8.9"), "spec": "mtp"}
    x90.update(total_mib = 24564, free_mib = 24100)
    cards = {
        "ti": ti,
        "ti_typed": {**ti, "extra_args": ["--fit-target", "608"]},
        "ti_one": {**ti, "n_parallel": 1},
        "ada": {**ti, "cuda_card": ("NVIDIA RTX 6000 Ada Generation", "8.9"), "total_mib": 49140},
        "ti_env": {**ti, "env": {names[0]: "off"}},
        "ti_env_q2": {**ti, "env": {names[0]: "q2_K"}},
        "x80": {**ti, "cuda_card": ("NVIDIA GeForce RTX 5080", "12.0")},
        "x90": x90,
        "ada24": {
            **x90,
            "cuda_card": ("NVIDIA RTX 6000 Ada Generation", "8.9"),
            "total_mib": 49140,
        },
    }
    profiles = {**H.PROFILES, **cards}
    profiles.update({f"{k}_lib": {**v, "lib_names": names} for k, v in cards.items()})
    vram = {"x90": "v24", "ada": "v48", "ada24": "v48"}
    ids = {
        k + lib: f"cuda-linux|qwen4_35b_a3b_q4kxl_v35|{vram.get(k, 'v16')}|g4|r64|{k}{lib}"
        for k in cards
        for lib in ("", "_lib")
    }
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    plans = H.plan_variants(tmp_path, [(list(ids.values()), {}, release)], profiles)[0]
    got = {
        k: (H.normalize(plans[i][0]["argv"], None), plans[i][0]["env_added"])
        for k, i in ids.items()
    }
    head = {names[0]: "q2_K", names[1]: "64"}
    for k in cards:
        assert k.startswith("ti_env") or not head.keys() & got[k][1].keys()
    for k in (
        "x80",
        "ti_one",
        "ada",
        "ada24",
    ):  # never timed: one chat, a 48 GB card that other programs share
        assert got[f"{k}_lib"] == got[k]
    assert got["x90_lib"] == (got["x90"][0], {**got["x90"][1], **head})
    argv, env = got["ti"]
    assert H.flag(argv, "--fit-target") == "608" and "LLAMA_MOE_PROMPT_CHAIN" in env
    want = ["624" if f == "--fit-target" else x for f, x in zip(["", *argv], argv)]
    assert got["ti_lib"] == (want, {**env, **head})
    argv, env = got["ti_typed"]  # the number the user typed stays
    assert H.flag(argv, "--fit-target") == "608" and "LLAMA_MOE_PROMPT_CHAIN" in env
    assert got["ti_typed_lib"] == (argv, {**env, **head})
    # a drafter ubatch of 256 slowed long prompts
    for k in ("ti", "ti_typed", "ti_env", "ti_env_lib", "ti_env_q2"):
        assert H.flag(got[k][0], "--spec-draft-n-ubatch") is None


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_a_typed_reserve_on_rocm_never_drafts_without_the_room(tmp_path):
    profiles = {**H.PROFILES, "t512": {**H.PROFILES["auto"], "extra_args": ["--fit-target", "512"]}}
    cells = [
        f"rocm-linux|qwen4_35b_a3b_{c}|g4|r32|" for c in ("iq3xxs|v08", "q4kxl|v10", "q4kxl|v12")
    ]
    ids = [c + p for c in cells for p in ("auto", "t512")]
    plans = H.plan_variants(tmp_path, [(ids, {}, {"LAUNCH_PLAN_RELEASE": "1"})], profiles)[0]
    for cell in cells:
        auto, typed = (plans[cell + p][0] for p in ("auto", "t512"))
        assert H.flag(auto["argv"], "--spec-type") == "draft-mtp"
        assert "LLAMA_MOE_LAYER_MAJOR_POOL_MIB" in auto["env_added"]
        assert H.flag(typed["argv"], "--fit-target") == "512"
        assert H.flag(typed["argv"], "--spec-type") == "none", cell


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_qwen36_moves_the_fit_target_and_both_limits_together(tmp_path):
    limit, switch = "LLAMA_MOE_LAYER_MAJOR_POOL_MIB", "UNSLOTH_MOE_PROMPT_FREE_FLOOR"
    lib = {"pin_oi_lib": True}
    cards = {
        "10": ("v10|g4|r64", {}, "704", "320"),
        "11": ("v12|g4|r64", {"total_mib": 11264, "free_mib": 10900}, "704", "320"),
        "12": ("v12|g4|r64", {}, "640", "256"),
        "16": ("v16|g4|r32", {}, "704", "320"),
        "16desktop": ("v16|g4|r64", {"free_mib": 15053}, "640", "256"),
        "16busy": ("v16|g4|r64", {"free_mib": 13400}, "640", "256"),
        "mapped12": ("v12|g4|r32", {"avail_mib": 22 * 1024}, "640", "256"),
        "mapped10": ("v10|g4|r32", {"avail_mib": 22 * 1024}, "704", "320"),
        "24": ("v24|g4|r64", {}, None, None),
    }
    profiles = {**H.PROFILES}
    for name, (_, card, *_rest) in cards.items():
        profiles |= {
            f"on{name}": {**lib, **card},
            f"off{name}": {**lib, **card, "env": {switch: "0"}},
        }
    cell = "cuda-linux|qwen36_35b_a3b_q4kxl|{}|{}{}".format
    ids = [cell(v, p, name) for name, (v, *_) in cards.items() for p in ("on", "off")]
    plans = H.plan_variants(tmp_path, [(ids, {}, {})], profiles)[0]
    for name, (v, _, target, room) in cards.items():
        on, today = (plans[cell(v, p, name)][0] for p in ("on", "off"))
        if target is None:
            assert H.normalize(on["argv"], None) == H.normalize(today["argv"], None)
            assert limit not in on["env_added"]
            continue
        assert H.flag(today["argv"], "--fit-target") == "512"
        want = [
            target if before == "--fit-target" else x
            for before, x in zip(["", *today["argv"]], today["argv"])
        ]
        assert H.normalize(on["argv"], None) == H.normalize(want, None)
        before = {k: x for k, x in today["env_added"].items() if k != switch}
        assert limit not in before
        assert on["env_added"] == {**before, limit: room, "GGML_CUDA_GRAPH_RESERVE_MIB": room}


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_qwen36_keeps_a_users_fit_target(tmp_path):
    cell = "cuda-linux|qwen36_35b_a3b_q4kxl|v16|g4|r64|{}".format
    profiles = {**H.PROFILES}
    for ft in ("512", "1024"):
        profiles["user" + ft] = {"pin_oi_lib": True, "env": {"LLAMA_ARG_FIT_TARGET": ft}}
    ids = [cell("user512"), cell("user1024")]
    for id_, (row, *_) in H.plan_variants(tmp_path, [(ids, {}, {})], profiles)[0].items():
        assert H.flag(row["argv"], "--fit-target") != "704", id_
        assert "LLAMA_MOE_LAYER_MAJOR_POOL_MIB" not in row["env_added"], id_


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_qwen4_q4_on_radeon_needs_a_build_that_waits_for_freed_memory(tmp_path):
    switch = "UNSLOTH_MOE_PROMPT_FREE_FLOOR"
    r9700 = {"card": "AMD Radeon AI PRO R9700"}
    small = {**r9700, "free_mib": 11704, "total_mib": 12272}
    want = {
        "v12|g4|r64|small": (small, "512", "864", "416", "416"),
        "v16|g4|r64|r9700": (r9700, "1120", "1184", "544", "384"),
        "v16|g4|r32|rx9060": ({"card": "AMD Radeon RX 9060 XT"}, "1120", "1184", "544", "384"),
        "v16|g4|r64|rx7800": ({"card": "AMD Radeon RX 7800 XT"}, "1120", "1184", "544", "384"),
    }
    profiles, ids = {**H.PROFILES}, {}
    for key, (card, *_) in want.items():
        name = key.split("|")[-1]
        arms = {
            "new": card,
            "off": {**card, "env": {switch: "0"}},
            "env": {**card, "env": {"LLAMA_ARG_FIT_TARGET": "512"}},
            "user": {**card, "extra_args": ["--fit-target", "512"]},
        }
        for arm, profile in arms.items():
            profiles[name + arm] = profile
            ids[key, arm] = f"rocm-linux|qwen4_35b_a3b_q4kxl|{key}{arm}"
    no_wait = json.loads(json.dumps(H.load_release()))
    for group in no_wait["strings"]:
        group["has"] = [name for name in group["has"] if name != "GGML_HIP_FREE_WAIT_MS"]
    assert no_wait != H.load_release()
    old = tmp_path / "older_release.json"
    old.write_text(json.dumps(no_wait), encoding = "utf-8")
    runs = [(list(ids.values()), {}, {"LAUNCH_PLAN_RELEASE": path}) for path in ("1", str(old))]
    plans, older = H.plan_variants(tmp_path / "plans", runs, profiles)
    limits = ("LLAMA_MOE_LAYER_MAJOR_POOL_MIB", "GGML_CUDA_GRAPH_RESERVE_MIB")
    for key, (_, today, target, *room) in want.items():
        rows = {arm: plans[ids[key, arm]][0] for arm in ("new", "env", "off", "user")}
        rows["old"] = older[ids[key, "new"]][0]
        got = {arm: H.flag(row["argv"], "--fit-target") for arm, row in rows.items()}
        assert (got["new"], got["off"], got["old"]) == (target, today, today), key
        assert (got["env"], got["user"]) == (target, "512"), key
        for arm in ("new", "env"):
            assert [rows[arm]["env_added"].get(x) for x in limits] == room, (key, arm)
        assert not any(
            x in rows[arm]["env_added"] for x in limits for arm in ("off", "user", "old")
        ), key


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_qwen4_iq3_on_a_16_gb_radeon_keeps_room_in_a_full_context(tmp_path):
    r9700 = {"card": "AMD Radeon AI PRO R9700"}
    arms = {"iq3new": r9700, "iq3off": {**r9700, "env": {"UNSLOTH_MOE_PROMPT_FREE_FLOOR": "0"}}}
    cell = "rocm-linux|qwen4_35b_a3b_iq3xxs|v16|g4|r{}|{}".format
    ids = [cell(ram, arm) for ram in (32, 64) for arm in arms]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    plans = H.plan_variants(tmp_path, [(ids, {}, release)], {**H.PROFILES, **arms})[0]
    room = {"LLAMA_MOE_LAYER_MAJOR_POOL_MIB": "544", "GGML_CUDA_GRAPH_RESERVE_MIB": "384"}
    for ram in (32, 64):
        new, off = (plans[cell(ram, arm)][0] for arm in arms)
        assert H.flag(new["argv"], "--fit-target") == "992"
        assert H.normalize(new["argv"], None) == H.normalize(off["argv"], None), ram
        before = {k: v for k, v in off["env_added"].items() if k != "UNSLOTH_MOE_PROMPT_FREE_FLOOR"}
        assert not set(room) & set(before), ram
        assert new["env_added"] == {**before, **room}, ram


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_qwen4_q4_on_a_16_gb_r9700_uploads_beside_the_kernels_with_its_limits_only(tmp_path):
    switches = tuple(f"LLAMA_MOE_PROMPT_{x}" for x in ("CHAIN", "IDS_ONCE", "CHAIN_LAYER"))
    build = {"lib_names": ("GGML_HIP_FREE_WAIT_MS", *switches)}
    r9700 = {"card": "AMD Radeon AI PRO R9700", **build}
    cards = {
        "new": r9700,
        "off": {**r9700, "env": {"UNSLOTH_MOE_PROMPT_CHAIN": "0"}},
        "nofloor": {**r9700, "env": {"UNSLOTH_MOE_PROMPT_FREE_FLOOR": "0"}},
        "rx9060": {"card": "AMD Radeon RX 9060 XT", **build},
    }
    cell = "rocm-linux|qwen4_35b_a3b_{}|v16|g4|r{}|{}".format
    ids = [cell("q4kxl", 64, card) for card in cards]
    ids += [cell("q4kxl", 32, "new"), cell("iq3xxs", 64, "new")]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    plans = H.plan_variants(tmp_path, [(ids, {}, release)], {**H.PROFILES, **cards})[0]
    rows = {id_: plans[id_][0] for id_ in ids}
    got = {id_: [row["env_added"].get(x) for x in switches] for id_, row in rows.items()}
    # With 32 GB of RAM the model file stays mapped and the switches are set too.
    wanted = (ids[0], cell("q4kxl", 32, "new"))
    assert got == {id_: ["1"] * 3 if id_ in wanted else [None] * 3 for id_ in ids}
    new, off = rows[ids[0]], rows[ids[1]]
    assert H.normalize(new["argv"], None) == H.normalize(off["argv"], None)


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_qwen4_on_small_vulkan_cards_drafts_with_room_and_kept_buffer_plans(tmp_path):
    plans_env, switch = "GGML_ALLOC_PLANS", "UNSLOTH_ALLOC_PLANS"
    want = {
        ("q4kxl", "v08"): ("512", "960", "none", "draft-mtp"),
        ("q4kxl", "v10"): ("512", "1024", "none", "draft-mtp"),
        ("iq3xxs", "v08"): ("512", "960", "none", "draft-mtp"),
        ("q4kxl", "v12"): ("992", "992", "draft-mtp", "draft-mtp"),
        ("iq3xxs", "v10"): ("992", "992", "draft-mtp", "draft-mtp"),
    }
    plain = {("q4kxl", "v08"): "896", ("q4kxl", "v10"): "896", ("iq3xxs", "v08"): "896"}
    arms = {
        "vkroom": {},
        "vkoff": {"env": {switch: "0"}},
        "vknodraft": {"spec": "off"},
        "vkuser": {"env": {"LLAMA_ARG_FIT_TARGET": "600"}},
        "vkf16": {"kv": "f16"},
        "vkcache": {"extra_args": ("--moe-cache-mib", "auto")},
        "vkown": {"env": {plans_env: "1"}},
        "vkneutral": {"extra_args": ("--verbose",)},
        "vkownoff": {"env": {plans_env: "1", switch: "0"}},
        "vkbesideigpu": {"vk_igpu": (0, "AMD Radeon(TM) Graphics", 16000)},
        "vkapu": {"rocm_torch": "gfx1200", "rocm_igpu": "gfx1036"},
        "vkbusy": {"card": "AMD Radeon RX 6900 XT", "total_mib": 32752, "n_parallel": 1},
        "vknv": {"card": "NVIDIA GeForce RTX 3080"},
        "vknvoff": {"card": "NVIDIA GeForce RTX 3080", "env": {switch: "0"}},
        "vkintel": {"card": "Intel(R) Arc(TM) A750 Graphics"},
        "vkinteloff": {"card": "Intel(R) Arc(TM) A750 Graphics", "env": {switch: "0"}},
    }
    cell = "vulkan-linux|qwen4_35b_a3b_{}|{}|g4|r32|{}".format
    ids = [cell(quant, card, arm) for quant, card in want for arm in arms]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    plans = H.plan_variants(tmp_path, [(ids, {}, release)], {**H.PROFILES, **arms})[0]
    drop = ("--fit-target", "--spec-type", "--spec-draft-n-max", "--spec-draft-sampling")

    def rest(argv):
        argv = H.normalize(argv, None)
        return [a for i, a in enumerate(argv) if a not in drop and argv[i - 1] not in drop]

    for (quant, card), (today, target, spec, drafter) in want.items():
        rows = {arm: plans[cell(quant, card, arm)][0] for arm in arms}
        on, off, none = rows["vkroom"], rows["vkoff"], rows["vknodraft"]
        flags = {
            arm: (H.flag(row["argv"], "--fit-target"), H.flag(row["argv"], "--spec-type"))
            for arm, row in rows.items()
        }
        assert flags["vkoff"] == (today, spec), (quant, card)
        assert flags["vkroom"] == (target, drafter), (quant, card)
        assert on["env_added"].get(plans_env) == ("1" if target != today else None), (quant, card)
        assert rest(on["argv"]) == rest(off["argv"]), (quant, card)
        if (quant, card) in plain:
            assert flags["vknodraft"][0] == plain[quant, card], (quant, card)
            assert none["env_added"].get(plans_env) == "1", (quant, card)
            assert flags["vkapu"] == (None, drafter), (quant, card)
        for arm in ("vkown", "vkneutral"):
            assert flags[arm] == flags["vkroom"], (quant, card, arm)
        assert flags["vkownoff"] == flags["vkoff"], (quant, card)
        assert flags["vkbesideigpu"] == flags["vkroom"], (quant, card)
        if target != today:
            assert int(flags["vkbusy"][0]) == max(982, int(target)), (quant, card)
        for maker in ("vknv", "vkintel"):
            assert flags[maker] == flags[maker + "off"], (quant, card, maker)
            assert plans_env not in rows[maker]["env_added"], (quant, card, maker)
        for arm in ("vkoff", "vkf16", "vkcache"):
            assert plans_env not in rows[arm]["env_added"], (quant, card, arm)
        for arm in ("vkuser", "vkf16", "vkcache"):
            assert flags[arm][0] not in ("896", "960", "1024"), (quant, card, arm)


SMALL_RADEONS = {
    ("iq3xxs", "v08", 32): ("864", "416", "416", "2"),
    ("iq3xxs", "v08", 64): ("864", "416", "416", "2"),
    ("iq3xxs", "v10", 32): ("832", "416", "416", "1"),
    ("iq3xxs", "v12", 32): ("864", "512", "416", "2"),
    ("q4kxl", "v08", 32): ("912", "240", "416", None),
    ("q4kxl", "v10", 32): ("928", "416", "416", "2"),
    ("q4kxl", "v12", 32): ("864", "544", "416", "2"),
    ("q4kxl", "v08", 64): ("864", "416", "416", "2"),
    ("q4kxl", "v10", 64): ("864", "416", "416", "2"),
}


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_qwen4_on_small_radeons_keeps_room_and_drafts(tmp_path):
    wait = {"card": "AMD Radeon AI PRO R9700"}
    arms = {
        "small": wait,
        "smallchat": {**wait, "chat_only": True},
        "smallx8": {**wait, "amd_link_gbps": 15.752},
        "smallnodraft": {**wait, "env": {"UNSLOTH_QWEN4_MTP_ROCM": "0"}},
        "smalloff": {**wait, "env": {"UNSLOTH_MOE_PROMPT_FREE_FLOOR": "0"}},
        "smalloldlib": {**wait, "lib_without": ("GGML_HIP_FREE_WAIT_MS",)},
        "smallrx6000": {**wait, "card": "AMD Radeon RX 6700 XT", "chat_only": True},
        "smallrx7000": {**wait, "card": "AMD Radeon RX 7700 XT", "chat_only": True},
        "smallother": {**wait, "card": "AMD Radeon RX 7700S", "chat_only": True},
    }
    free = {"v08": 7842, "v10": 9872, "v12": 11891}
    for name, mib in free.items():
        busy = {**wait, "total_mib": 32752, "free_mib": mib, "n_parallel": 1}
        arms["busy" + name] = busy
        arms["busyoff" + name] = {**busy, "env": {"UNSLOTH_QWEN4_MTP_ROCM": "0"}}
    cell = "rocm-linux|qwen4_35b_a3b_{}|{}|g4|r{}|{}".format
    ids = [cell(*key, arm) for key in SMALL_RADEONS for arm in arms]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    plans = H.plan_variants(tmp_path, [(ids, {}, release)], {**H.PROFILES, **arms})[0]

    def drafts(row):
        assert (H.flag(row["argv"], "--spec-type") == "draft-mtp") == (
            "--spec-draft-n-max" in row["argv"]
        )
        return H.flag(row["argv"], "--spec-draft-n-max")

    for key, (target, floor, graphs, n_max) in SMALL_RADEONS.items():
        row = {arm: plans[cell(*key, arm)][0] for arm in arms}
        new, env = row["small"], row["small"]["env_added"]
        assert H.flag(new["argv"], "--fit-target") == target, key
        room = ("LLAMA_MOE_LAYER_MAJOR_POOL_MIB", "GGML_CUDA_GRAPH_RESERVE_MIB")
        assert [env.get(x) for x in room] == [floor, graphs], key
        assert drafts(new) == n_max, key
        assert H.normalize(row["smallchat"]["argv"], None) == H.normalize(new["argv"], None), key
        assert [row["smallchat"]["env_added"].get(x) for x in room] == [floor, graphs], key
        before = drafts(row["smalloff"])
        for arm in ("smallx8", "smallnodraft"):
            assert drafts(row[arm]) == before and room[0] in row[arm]["env_added"], (key, arm)
        for arm in ("smallrx6000", "smallrx7000"):
            assert H.flag(row[arm]["argv"], "--fit-target") == target, (key, arm)
            assert [row[arm]["env_added"].get(x) for x in room] == [floor, graphs], (key, arm)
            assert drafts(row[arm]) == n_max, (key, arm)
        for arm in ("smalloff", "smalloldlib", "smallother"):
            assert drafts(row[arm]) == before, (key, arm)
            assert H.flag(row[arm]["argv"], "--fit-target") == "512", (key, arm)
            assert not any(x in row[arm]["env_added"] for x in room), (key, arm)
        busy, plain = row["busy" + key[1]], row["busyoff" + key[1]]
        assert H.flag(busy["argv"], "--fit-target") == "982", key
        assert H.normalize(busy["argv"], None) == H.normalize(plain["argv"], None), key
        assert busy["env_added"].items() ^ plain["env_added"].items() <= {
            ("UNSLOTH_QWEN4_MTP_ROCM", "0")
        }, key
        for flag in ("-c", "--parallel", "--ubatch-size", "--cache-type-k", "--cache-ram"):
            assert H.flag(new["argv"], flag) == H.flag(row["smalloff"]["argv"], flag), (key, flag)


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_qwen4_on_small_radeons_drafts_only_with_the_room(tmp_path):
    card = {"card": "AMD Radeon AI PRO R9700"}
    floor, grow = "LLAMA_MOE_LAYER_MAJOR_POOL_MIB", "LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB"
    arms = {
        "own": card,
        "ownnone": {**card, "load_mode": "none"},
        **{"own" + mode: {**card, "load_mode": mode} for mode in ("mmap", "mlock", "dio")},
        "owngrow": {**card, "env": {grow: "256"}},
        "ownfloor": {**card, "env": {floor: "128"}},
        "owngraphs": {**card, "env": {"GGML_CUDA_GRAPH_RESERVE_MIB": "64"}},
    }
    cell = "rocm-linux|qwen4_35b_a3b_q4kxl|v10|g4|r64|{}".format
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    ids = [cell(arm) for arm in arms]
    plans = H.plan_variants(tmp_path, [(ids, {}, release)], {**H.PROFILES, **arms})[0]
    for arm in arms:
        argv = plans[cell(arm)][0]["argv"]
        drafts = H.flag(argv, "--spec-type") == "draft-mtp"
        assert drafts == (arm in ("own", "ownnone")), arm
        if drafts:
            assert H.flag(argv, "--fit-target") == "864", arm


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_a_radeon_card_keeps_room_whatever_is_free_on_it(tmp_path):
    base = {
        "card": "AMD Radeon AI PRO R9700",
        "rocm_torch": "gfx1201",
        "rocm_answered": True,
        "lib_names": ("GGML_HIP_FREE_WAIT_MS",),
        "ram_mib": 32268,
        "avail_mib": 28600,
    }
    cards = {8: 8176, 10: 10224, 12: 12272, 16: 16304, 20: 20464, 24: 24560}
    off = {"UNSLOTH_MOE_PROMPT_FREE_FLOOR": "0", "UNSLOTH_GEMMA_HIP_GROUP_GROWTH": "0"}
    models = ("qwen4_35b_a3b_q4kxl", "qwen4_35b_a3b_iq3xxs", "gemma4_26b_a4b_q4kxl")
    arms, ids, plain = {}, [], []
    for free in range(4200, 24001, 100):
        vram = next(gb for gb, total in cards.items() if total - 150 >= free)
        arms[f"f{free}"] = {**base, "total_mib": cards[vram], "free_mib": free}
        arms[f"p{free}"] = {**arms[f"f{free}"], "env": off}
        for model in models:
            cell = f"rocm-linux|{model}|v{vram}|g4|r32|"
            ids.append(f"{cell}f{free}")
            if free % 500 == 200:
                plain.append((f"{cell}f{free}", f"{cell}p{free}"))
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    todo = [*ids, *(p for _, p in plain)]
    plans = H.plan_variants(tmp_path, [(todo, {}, release)], {**H.PROFILES, **arms})[0]
    pool, grow = "LLAMA_MOE_LAYER_MAJOR_POOL_MIB", "LLAMA_MOE_LAYER_MAJOR_GROW_MIB"
    cached = 0
    for cid in ids:
        row = plans[cid][0]
        argv, env = row["argv"], row["env_added"]
        if H.flag(argv, "--moe-cache-mib") != "auto":
            continue
        cached += 1
        target = int(H.flag(argv, "--fit-target"))
        if "gemma4" in cid:
            assert target >= 880 and grow in env, (cid, target)
        else:
            lowest = 760 if int(cid.rsplit("|f", 1)[1]) <= 5056 else 832
            assert target >= lowest and (pool in env or target >= 1093), (cid, target)
            bare = env.get("LLAMA_MOE_LAYER_MAJOR_WHOLE_MAX") == "0"
            groups = 320 if H.flag(argv, "--ubatch-size") in (None, "512") else 384
            least = (240 if env.get(grow) in ("32", "112") else groups) if bare else 416
            assert int(env.get(pool, 416)) >= least, cid
    assert cached > 300
    for new, old in plain:
        for flag in ("-c", "--parallel", "--cache-type-k", "--ubatch-size", "--cache-ram"):
            have, want = (H.flag(plans[x][0]["argv"], flag) for x in (new, old))
            assert have == want, (new, flag)


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_qwen4_with_a_typed_context_keeps_more_room_on_a_free_16gb_radeon_card(tmp_path):
    card = {
        "rocm_torch": "gfx1200",
        "rocm_answered": True,
        "lib_names": ("GGML_HIP_FREE_WAIT_MS",),
        "ram_mib": 32268,
        "avail_mib": 28600,
        "total_mib": 16304,
        "free_mib": 15900,
        "card": "AMD Radeon RX 9060 XT",
    }
    arms = {f"typed{ctx}": {**card, "ctx": ctx} for ctx in (32768, 65536)}
    arms["small"] = {**card, "total_mib": 8176, "free_mib": 5000}
    arms |= {
        f"env{n}{arm}": {**arms[arm], "env": {"LLAMA_ARG_FIT_TARGET": n}}
        for n in ("864", "2048")
        for arm in arms
    }
    arms |= {f"small{ctx}": {**arms["small"], "ctx": ctx} for ctx in (40960, 65536)}
    arms |= {f"small_edge{ctx}": {**arms["small"], "ctx": ctx} for ctx in (59136, 59392)}
    q8 = ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
    arms["small_kv_arg"] = {**arms["small65536"], "extra_args": [*q8, "--no-kv-offload"]}
    arms["small_kv_env"] = {
        **arms["small65536"],
        "extra_args": q8,
        "env": {"LLAMA_ARG_KV_OFFLOAD": "0"},
    }
    typed768 = {**arms["env2048typed32768"], "extra_args": ["--fit-target", "768"]}
    ids = [
        f"rocm-linux|qwen4_35b_a3b_{quant}|v16|g4|r32|{arm}"
        for quant in ("q4kxl", "iq3xxs")
        for arm in arms
        if quant == "q4kxl" or not arm.startswith(("small4", "small6", "small_"))
    ]
    own = [f"rocm-linux|qwen4_35b_a3b_{quant}|v16|g4|r32|own" for quant in ("q4kxl", "iq3xxs")]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    profiles = {**H.PROFILES, **arms, "own": typed768}
    plans = H.plan_variants(tmp_path, [([*ids, *own], {}, release)], profiles)[0]
    for cid in own:
        assert H.flag(plans[cid][0]["argv"], "--fit-target") == "768", cid
    for cid in ids:
        row = plans[cid][0]
        env = row["env_added"]
        have = (
            H.flag(row["argv"], "--fit-target"),
            env.get("LLAMA_MOE_LAYER_MAJOR_POOL_MIB"),
            env.get("LLAMA_MOE_CACHE_DEVICE"),
        )
        small = ("864", "320", "1") if "iq3" in cid else ("760", "240", "1")
        if cid.endswith(("small40960", "edge59136", "kv_arg", "kv_env")):
            small = ("896", "240", "1")
        typed = ("1120" if "LLAMA_KV_LEND" in env else "1152", "384", "1")
        assert have == (small if "small" in cid.rsplit("|", 1)[1] else typed), cid


def test_a_renamed_qwen4_file_keeps_its_room_on_a_radeon_card(tmp_path, monkeypatch, linux):
    def text(value):
        return struct.pack("<Q", len(value)) + value.encode()

    def model(file, **names):
        path = tmp_path / file
        path.write_bytes(
            struct.pack("<4sIQQ", b"GGUF", 3, 0, len(names))
            + b"".join(
                text("general." + k) + struct.pack("<I", 8) + text(v) for k, v in names.items()
            )
        )
        return str(path)

    def target(
        path,
        free = 11200,
        have = "512",
        kv = "q8_0",
        rocm = True,
    ):
        cmd = [*_cmd(have, spec = ("--spec-type", "none")), "-m", path, "--ubatch-size", "1024"]
        cmd += ["--cache-type-k", kv, "--cache-type-v", kv]
        for floor in ("240", "384"):
            env = {FLOOR.replace("GROW_FLOOR", "POOL"): floor}
            out = L._prompt_free_floor_argv(cmd, env, "qwen4exp", [free], rocm = rocm)
            if out:
                return H.flag(out, "--fit-target")
        return None

    monkeypatch.setattr(L, "_lib_reads_env", lambda *args: True)
    plain = model("Qwen4-35B-A3B-UD-Q4_K_XL.gguf")
    renamed = [
        model("unsloth-Qwen4-35B-A3B-UD-Q4_K_XL.gguf", name = "Qwen4-35B-A3B"),
        model("mine.gguf", name = "My finetune", basename = "Qwen4 35B A3B"),
    ]
    for launch in ({}, {"free": 6500}, {"free": 15900, "kv": "f16"}, {"free": 9000, "kv": "f16"}):
        want = target(plain, **launch)
        assert want in ("912", "896", "1152", "1024"), launch
        assert [target(path, **launch) for path in renamed] == [want] * 2, launch
    for path in (
        model("Flash.gguf", name = "Qwen4-Flash-Next"),
        model("big.gguf", name = "Qwen4-350B-A3B"),
        model("none.gguf"),
        str(tmp_path / "missing.gguf"),
    ):
        assert target(path) is None, path
    assert target(renamed[0], have = "768") is None
    assert target(renamed[0], rocm = False) is None


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_gemma_with_a_desktop_on_a_16gb_radeon_card_takes_the_settings_of_the_free_card(tmp_path):
    card = {
        "card": "AMD Radeon RX 9060 XT",
        "rocm_torch": "gfx1200",
        "rocm_answered": True,
        "lib_names": ("GGML_HIP_FREE_WAIT_MS",),
        "ram_mib": 32268,
        "avail_mib": 28600,
        "total_mib": 16304,
    }
    off = {"env": {"UNSLOTH_GEMMA_HIP_AUTO": "0"}}
    arms = {f"free{n}": {**card, "free_mib": n} for n in (13300, 14300, 15000, 15900)}
    arms |= {f"{arm}off": {**arms[arm], **off} for arm in ("free14300", "free15000")}
    arms |= {f"free{n}": {**card, "free_mib": n} for n in (15394, 15395)}
    arms |= {f"ram{n}": {**arms["free15900"], "avail_mib": n} for n in (27752, 27753)}
    cell = "rocm-linux|gemma4_26b_a4b_q4kxl|v16|g4|r32|{}".format
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    ids = [cell(arm) for arm in arms]
    plans = H.plan_variants(tmp_path, [(ids, {}, release)], {**H.PROFILES, **arms})[0]
    row = {arm: plans[cell(arm)][0] for arm in arms}
    grow = {arm: r["env_added"].get("LLAMA_MOE_LAYER_MAJOR_GROW_MIB") for arm, r in row.items()}
    assert grow["free13300"] == "32" and grow["free15900"] == "352"
    for arm in ("free14300", "free15000"):
        new, old = row[arm]["argv"], row[arm + "off"]["argv"]
        assert H.flag(new, "--fit-target") == "1200" and grow[arm] == "352", arm
        assert H.flag(old, "--fit-target") == "944" and grow[arm + "off"] == "32", arm
        for flag in ("-c", "--parallel", "--cache-type-k", "--ubatch-size", "--cache-ram"):
            assert H.flag(new, flag) == H.flag(old, flag), (arm, flag)
        assert H.flag(new, "--cache-type-k") == "q8_0", arm
    edges = {
        "free15394": ("1200", "352", "q8_0", "none"),
        "free15395": ("1200", "352", None, "none"),
        "ram27752": ("944", "32", None, None),
        "ram27753": ("1200", "352", None, "none"),
    }
    for arm, want in edges.items():
        argv = row[arm]["argv"]
        mode = H.flag(argv, "--load-mode")
        have = (H.flag(argv, "--fit-target"), grow[arm], H.flag(argv, "--cache-type-k"), mode)
        assert have == want, arm


def test_radeon_link_counts_the_slowest_bridge(tmp_path):
    def device(path, **files):
        path.mkdir(parents = True, exist_ok = True)
        for name, text in files.items():
            (path / name).write_text(text + "\n")
        return path

    def link(speed, width):
        return {"max_link_speed": f"{speed} GT/s PCIe", "current_link_width": str(width)}

    def host(
        name,
        root_port,
        gib = 16,
        root = None,
    ):
        base = tmp_path / name
        port = device(base / "pci" / (root or "port"), **link(*root_port))
        card = device(
            port / "switch" / "card",
            vendor = "0x1002",
            mem_info_vram_total = str(gib << 30),
            **link("32.0", 16),
        )
        device(card.parent, **link("32.0", 16))
        entry = base / "drm" / f"card{len(list((base / 'drm').glob('*')))}"
        entry.mkdir(parents = True)
        (entry / "device").symlink_to(card)
        return str(base / "drm")

    read = L.LlamaCppBackend._amd_host_link_gbps
    assert read(host("x16", ("16.0", 16))) == pytest.approx(31.5, abs = 0.1)
    assert read(host("x8", ("16.0", 8))) == pytest.approx(15.75, abs = 0.1)
    assert read(host("odd", ("Unknown", 16))) is None
    assert read(str(tmp_path / "none")) is None
    host("igpu", ("16.0", 16))
    assert read(host("igpu", ("8.0", 1), gib = 1, root = "b")) == pytest.approx(31.5, abs = 0.1)
    host("two", ("16.0", 16))
    assert read(host("two", ("8.0", 1), root = "b")) is None


def test_nemochonk_keeps_the_small_ubatch_where_a_24gb_card_lends(monkeypatch):
    lends = L._nemochonk_card24_lends
    card = ([(0, 23736)], {0: 24564})
    monkeypatch.setattr(L, "_x86_64_linux", lambda: True)
    monkeypatch.setattr(L, "_is_wsl", lambda: False)
    assert lends("nemochonk", *card, 131072) is True
    assert lends("nemochonk", *card, 40960) is True
    for other in (
        ("qwen4exp", *card, 131072),
        ("nemochonk", *card, 32768),
        ("nemochonk", *card, None),
        ("nemochonk", [(0, 22000)], {0: 24564}, 131072),
        ("nemochonk", [(0, 23736)], {0: 32607}, 131072),
        ("nemochonk", [(0, 23736), (1, 23736)], {0: 24564, 1: 24564}, 131072),
        ("nemochonk", [], {}, 131072),
    ):
        assert lends(*other) is False, other
    # Other programs on the card: only the files that were timed.
    held, files = ([(0, 17500)], {0: 24564}), ("Nemo-UD-IQ2_XXS.gguf", "mtp-Nemo-Q8_0.gguf")
    assert lends("nemochonk", *held, 77568, *files) is True
    assert lends("nemochonk", [(0, 17408)], {0: 24564}, 77568, *files) is False
    assert lends("nemochonk", *held, 77568, "Nemo-UD-Q4_K_XL.gguf", files[1]) is False
    for total in (20475, 32607, 49140):
        assert lends("nemochonk", [(0, 17500)], {0: total}, 77568, *files) is False
    assert lends("nemochonk", *held, 77568, files[0], "mtp-Nemo-BF16.gguf") is False
    monkeypatch.setattr(L, "_x86_64_linux", lambda: False)
    assert lends("nemochonk", *card, 131072) is False


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_nemochonk_keeps_its_cache_on_a_pc_whose_free_ram_barely_holds_the_file(tmp_path):
    name = "nemochonk_95b_a7b_q4kxl"
    card = {"cuda_card": ("NVIDIA GeForce RTX 4090", "8.9"), "total_mib": 24564, "free_mib": 23736}
    arms = {
        f"{off}{gb}": {
            **card,
            "ram_mib": 130000,
            "avail_mib": gb * 1024,
            "n_parallel": 1,
            "ctx": 131072,
        }
        | ({"env": {"UNSLOTH_KV_LEND": "0"}} if off else {})
        for gb in range(40, 72, 2)
        for off in ("", "off")
    }
    cells = [f"cuda-linux|{name}|v24|g4|r64|{arm}" for arm in arms]
    got = H.plan_variants(tmp_path, [(cells, {})], arms)[0]
    plan = {cid.rsplit("|", 1)[1]: row for cid, row in got.items()}
    for gb in range(40, 72, 2):
        now, before = plan[str(gb)], plan[f"off{gb}"]
        cache = [H.flag(p[2], "--moe-cache-mib") for p in (now, before)]
        assert cache[0] or not cache[1], gb
        if H.flag(now[2], "--ubatch-size") != H.flag(before[2], "--ubatch-size"):
            assert now[0]["env_added"].get("LLAMA_KV_LEND") == "20480", gb


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_nemochonk_with_a_context_set_by_hand_gets_the_measured_24gb_launch(tmp_path):
    cell = "cuda-linux|nemochonk_95b_a7b_q4kxl|v24|g4|r128|hand"
    profile = {
        "cuda_card": ("NVIDIA GeForce RTX 4090", "8.9"),
        "total_mib": 24564,
        "free_mib": 23736,
        "ram_mib": 130172,
        "avail_mib": 114688,
        "ctx": 200000,
        "n_parallel": 1,
    }
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    own = cell.replace("|hand", "|hand2048")
    profiles = {"hand": profile, "hand2048": {**profile, "n_ubatch": 2048}}
    [plan] = H.plan_variants(tmp_path, [([cell, own], {}, release)], profiles = profiles)
    assert H.flag(plan[own][2], "--ubatch-size", "-ub") == "2048"
    argv = plan[cell][2].split() if isinstance(plan[cell][2], str) else list(plan[cell][2])
    value = lambda flag: argv[argv.index(flag) + 1]  # noqa: E731
    assert (value("-c"), value("--ubatch-size")) == ("200000", "1024")
    assert (value("--fit-target"), value("--spec-draft-n-ubatch")) == ("1815", "256")
