# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Auto starts Qwen4 on an 8 GB card with 65,536 tokens where it had 32,768: unused chat memory holds experts. Every
other launch, and every start after a failed one or a crash, stays."""

from __future__ import annotations

import _launch_plan_harness as H
import pytest

from core.inference import llama_cpp as L

pytestmark = pytest.mark.xdist_group("qwen4_8gb_64k_context")

RTX3070 = ("NVIDIA GeForce RTX 3070", "8.6")
RTX5060 = ("NVIDIA GeForce RTX 5060", "12.0")
LENDS = {
    "LLAMA_KV_LEND": "8192",
    "LLAMA_KV_LEND_KEEP": "2",
    "LLAMA_KV_LEND_SHRINK": "1",
    "LLAMA_KV_LEND_SHRINK_FIRST": "1",
    "LLAMA_KV_LEND_STEP": "8192",
    "LLAMA_KV_LEND_REPLY_ROOM": "1024",
    "LLAMA_SHARE_COMPUTE_BUFFERS": "0",
    "LLAMA_MOE_PROMPT_CHAIN": "1",
    "LLAMA_MOE_EXPERTS_AT": "1",
}
SWITCH = {"UNSLOTH_QWEN4_8GB_LONG_CONTEXT": "off"}


def _card(
    card = RTX3070,
    total = 8192,
    free = 7700,
    ram = 27000,
    gen = 4,
    os = "linux",
    model = "qwen4_35b_a3b_q4kxl_v35",
    **kw,
):
    profile = {"cuda_card": card, "total_mib": total, "free_mib": free, "avail_mib": ram, **kw}
    return gen, os, model, {"width": 16, **profile}


LONGER = {
    "rtx30": _card(),
    "pcie3": _card(gen = 3),
    "rtx40": _card(("NVIDIA GeForce RTX 4060", "8.9"), 8188, width = 8),
    "rtx50": _card(RTX5060, 8151, gen = 5, width = 8),
    "desktop": _card(free = 7250),
    "more_ram": _card(ram = 60000),
    "sampling": _card(extra_args = ["--temp", "0.7"]),
}
# CUDA counts the memory of other programs as free, nvidia-smi does not: (nvidia-smi, CUDA, --fit-target).
WINDOWS = {
    "windows_empty": (7700, 7078, None),
    "windows": (7300, 7078, "1058"),
    "windows_desktop": (6600, 7078, "1758"),
    "windows_busy": (6309, 7078, "2305"),  # Studio's own reserve, from 512 MiB of other programs on
}
# Two cards, one chosen: what CUDA reports for the other one must not count.
BUSY = {"os": "win", "gen": 5, "env": {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}, "width": 8}
LARGE = "NVIDIA GeForce RTX 3060|12288|12020|8.6"
WINDOWS_TWO = {
    "windows_first": _card(
        RTX5060, 8151, 6600, **BUSY, cuda_free_mib = 7078, second_gpu = LARGE, gpu_ids = [0]
    ),
    "windows_second": _card(
        ("NVIDIA GeForce RTX 3060", "8.6"),
        12288,
        12020,
        **BUSY,
        second_gpu = "NVIDIA GeForce RTX 5060|8151|6600|12.0",
        cuda_free2_mib = 7078,
        gpu_ids = [1],
    ),
}
SAME = {
    "windows_unread": _card(os = "win", free = 6600, cuda_free_mib = None),
    "windows_order": _card(
        RTX5060,
        8151,
        6600,
        **{**BUSY, "env": {"CUDA_DEVICE_ORDER": "FASTEST_FIRST"}},
        cuda_free_mib = 7078,
        second_gpu = LARGE,
        gpu_ids = [0],
    ),
    "less_free": _card(free = 7100),
    "rtx20": _card(("NVIDIA GeForce RTX 2070 SUPER", "7.5")),
    "slow_link": _card(width = 8, gen = 3),
    "larger_card": _card(("NVIDIA GeForce RTX 3080", "8.6"), 10240),
    "wsl": _card(wsl = True),
    "windows_less_free": _card(free = 5700, os = "win", cuda_free_mib = 7078),
    "windows_iq3": _card(os = "win", model = "qwen4_35b_a3b_iq3xxs_v35"),
    "windows_args": _card(os = "win", extra_args = ["-c", "32768"]),
    "windows_lent_by_hand": _card(os = "win", env = {"LLAMA_KV_LEND": "4096"}),
    "iq3": _card(model = "qwen4_35b_a3b_iq3xxs_v35"),
    "other_model": _card(model = "qwen36_35b_a3b_q4kxl"),
    "panel_ctx": _card(ctx = 32768),
    "panel_48k": _card(ctx = 49152),
    "panel_96k": _card(ctx = 98304),
    "panel_two": _card(n_parallel = 2),
    "panel_kv_f16": _card(kv = "f16"),
    "panel_ubatch_512": _card(n_ubatch = 512),
    "panel_drafter": _card(spec = "off"),
    "arg_ctx": _card(extra_args = ["-c", "32768"]),
    "arg_longer": _card(extra_args = ["-c", "65536", "-ctk", "q8_0", "-ctv", "q8_0"]),
    "arg_chats": _card(extra_args = ["-np", "1"]),
    "arg_ubatch": _card(extra_args = ["-ub", "1024"]),
    "arg_kv": _card(extra_args = ["-ctk", "q8_0", "-ctv", "q8_0"]),
    "arg_target": _card(extra_args = ["--fit-target", "864"]),
    "arg_mtp": _card(extra_args = ["--spec-type", "draft-mtp"]),
    "arg_mlock": _card(extra_args = ["--mlock"]),
    "env_ctx": _card(env = {"LLAMA_ARG_CTX_SIZE": "32768"}),
    "env_chats": _card(env = {"LLAMA_ARG_N_PARALLEL": "1"}),
    "env_floor": _card(env = {"LLAMA_MOE_LAYER_MAJOR_POOL_MIB": "416"}),
    "env_lend": _card(env = {"LLAMA_KV_LEND": "4096"}),
    "env_long": _card(env = {"UNSLOTH_QWEN4_LONG_CONTEXT": "0"}),
    "env_cache": _card(env = {"UNSLOTH_MOE_CACHE": "off"}),
}
# Auto's own values, typed.
OWN = {
    "chats": _card(n_parallel = 1),
    "kv": _card(kv = "q8_0"),
    "ubatch": _card(n_ubatch = 1024),
    "ctx_kv": _card(ctx = 65536, kv = "q8_0"),
    "windows_chats": _card(
        RTX5060, 8151, 7700, gen = 5, width = 8, os = "win", cuda_free_mib = 7078, n_parallel = 1
    ),
}
STARTS = {
    "lent": _card(RTX5060, 8151, ram = 60000, gen = 5, width = 8),
    "typed": _card(ctx = 65536),
    "windows_typed": _card(ctx = 65536, os = "win", free = 6600, cuda_free_mib = 7078),
    "windows_failed": _card(first_start_exits = True, os = "win"),
    "windows_crashed": _card(gpu_oom_restarts = 2, os = "win"),
    "failed": _card(first_start_exits = True),
    "typed_failed": _card(ctx = 65536, first_start_exits = True),
    "crashed": _card(gpu_oom_restarts = 2),
    "typed_crashed": _card(ctx = 65536, gpu_oom_restarts = 2),
}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    windows = {
        k: _card(RTX5060, 8151, smi, gen = 5, width = 8, os = "win", cuda_free_mib = cuda)
        for k, (smi, cuda, _) in WINDOWS.items()
    }
    cards = {**LONGER, **SAME, **OWN, **STARTS, **windows, **WINDOWS_TWO}
    ids = {
        k: f"cuda-{os}|{model}|v8|g{gen}|{'r64' if p['avail_mib'] > 40000 else 'r32'}|{k}"
        for k, (gen, os, model, p) in cards.items()
    }
    runs = [(list(ids.values()), env, {"LAUNCH_PLAN_RELEASE": "1"}) for env in ({}, SWITCH)]
    on, off = H.plan_variants(
        tmp_path_factory.mktemp("qwen4_8gb"), runs, {k: c[3] for k, c in cards.items()}
    )
    return {k: (on[i], off[i]) for k, i in ids.items()}


DRAFTS = (
    "llama-server -m /m/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf --parallel 1 -c 32768 --fit on --ubatch-size 1024 "
    "--fit-target 1024 --cache-type-k q8_0 --cache-type-v q8_0 --spec-type draft-mtp --moe-cache-mib auto"
).split()


@pytest.mark.skipif(not L._x86_64_linux(), reason = "native Linux on x86-64 only")
@pytest.mark.parametrize(
    "old, new, fits",
    [
        ("auto", "auto", True),
        ("UD-IQ2_S", "UD-IQ3_XXS", False),
        ("Qwen4-35B", "Qwen3.6-35B", False),
        ("32768", "40960", False),
        ("1024", "2048", False),
        ("q8_0", "f16", False),
        ("draft-mtp", "draft-dflash", False),
    ],
)
def test_the_small_files_keep_their_drafter(old, new, fits, monkeypatch):
    monkeypatch.setattr(L, "_is_wsl", lambda: False)
    argv = [a.replace(old, new) for a in DRAFTS]
    with_drafter, without, windows = L._QWEN4_8GB_64K_ROWS
    assert with_drafter.when(argv, {}) is fits and without.when(argv, {}) is False
    assert dict(with_drafter.sets)["LLAMA_MOE_LAYER_MAJOR_POOL_MIB"] == "288"
    if fits:
        grown = L._qwen4_8gb_64k_argv(argv)
        assert (H.flag(grown, "-c"), H.flag(grown, "--fit-target")) == ("65536", "1104")
        at = argv.index("--fit-target") + 1
        larger = L._qwen4_8gb_64k_argv([*argv[:at], "1280", *argv[at + 1 :]])
        assert H.flag(larger, "--fit-target") == "1280"


@pytest.mark.skipif(not L._x86_64_linux(), reason = "native Linux on x86-64 only")
def test_a_small_file_beside_a_desktop_keeps_more_memory_free(monkeypatch):
    """7,300 MiB free is too little for the drafter; 512 MiB of reserve left 128 MiB in 12 chats, as the launch before."""
    monkeypatch.setattr(L, "_is_wsl", lambda: False)
    argv = [a.replace("draft-mtp", "none").replace("1024", "512") for a in DRAFTS]
    argv[argv.index("--ubatch-size") + 1] = "1024"
    with_drafter, without, windows = L._QWEN4_8GB_64K_ROWS
    assert without.when(argv, {}) and not with_drafter.when(argv, {})
    grown = L._qwen4_8gb_64k_argv(argv)
    assert (H.flag(grown, "-c"), H.flag(grown, "--fit-target")) == ("65536", "704")
    room = ("LLAMA_MOE_LAYER_MAJOR_POOL_MIB", "GGML_CUDA_GRAPH_RESERVE_MIB")
    assert [dict(without.sets)[name] for name in room] == ["288", "224"]


def _other_ctx(argv):
    return [a for i, a in enumerate(argv) if argv[i - 1] != "-c"]


def _other_files(launch):
    """Without the values that differ in every run."""
    argv, env = launch
    own = {"--port", "--slot-save-path", "--api-key-file"}
    argv = [a for i, a in enumerate(argv[1:]) if argv[i] not in own and "/models/" not in a]
    return argv, {k: v for k, v in env.items() if k not in ("PATH", "LD_LIBRARY_PATH")}


@pytest.mark.parametrize("name", LONGER)
def test_the_context_doubles_and_lends(plans, name):
    on, off = plans[name]
    assert (H.flag(off[2], "-c"), H.flag(on[2], "-c")) == ("32768", "65536")
    assert _other_ctx(on[2]) == _other_ctx(off[2])
    assert on[0]["env_added"] == {**off[0]["env_added"], **LENDS}


@pytest.mark.parametrize("name", WINDOWS)
def test_windows_keeps_what_cuda_counts_too_much(plans, name):
    """With 6,600 MiB free in nvidia-smi the launch before left 12 MiB of the card, this one 634."""
    on, off = plans[name]
    assert (H.flag(off[2], "-c"), H.flag(on[2], "-c")) == ("32768", "65536")
    assert H.flag(on[2], "--fit-target") == WINDOWS[name][2]
    flags = ("--fit-target", "-c")
    rest = [[a for i, a in enumerate(x[2]) if not {a, x[2][i - 1]} & {*flags}] for x in (on, off)]
    assert rest[0] == rest[1]
    assert on[0]["env_added"] == {**off[0]["env_added"], **LENDS}


@pytest.mark.parametrize("name", WINDOWS_TWO)
def test_windows_reads_the_chosen_card(plans, name):
    (on, off), (alone, _) = plans[name], plans["windows_desktop"]
    assert (H.flag(off[2], "-c"), H.flag(on[2], "-c")) == ("32768", "65536")
    assert H.flag(on[2], "--fit-target") == H.flag(alone[2], "--fit-target") == "1758"


@pytest.mark.parametrize(
    "mask, reading, card, others",
    [
        (None, [7078], 0, 478),
        (None, [12020, 7078], 1, 478),
        (None, [7078, 12020], 0, 478),
        ("1", [7078], 1, 478),
        ("1,0", [7078, 12020], 1, 478),
        ("0", [6000], 0, -600),
        ("1", [7078], 0, None),
        (None, [7078], 1, None),
        ("0,1", [7078], 1, None),
        ("0,1", [7078], 0, None),
        ("GPU-unknown", [7078], 0, None),
        (None, [None, 12020], 0, None),
        (None, [0], 0, None),
        (None, [], 0, None),
        (None, None, 0, None),
    ],
)
def test_the_reading_is_of_the_chosen_card_or_none(mask, reading, card, others, monkeypatch):
    from utils.hardware import nvidia

    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setattr(nvidia, "get_cuda_free_mib", lambda: reading)
    b = L.LlamaCppBackend
    monkeypatch.setattr(b, "_active_gpu_visibility_mask", staticmethod(lambda: mask))
    monkeypatch.setattr(b, "_GPU_IDS_ARE_PCI_INDICES", True)
    assert b._cuda_counts_too_much_mib((card, 6600)) == others


@pytest.mark.parametrize("name", SAME)
def test_every_other_launch_stays(plans, name):
    on, off = plans[name]
    assert on[2] == off[2] and on[0]["env_added"] == off[0]["env_added"]


def test_the_lent_context_stays(plans):
    on, _ = plans["lent"]
    assert H.flag(on[2], "-c") == "131072" and on[0]["env_added"]["LLAMA_KV_LEND"] == "8192"


@pytest.mark.parametrize(
    "auto, typed",
    [("rtx30", "typed"), ("windows_desktop", "windows_typed")]
    + [("windows_empty" if k[0] == "w" else "rtx30", k) for k in OWN],
)
def test_typing_autos_own_values_is_autos_launch(plans, auto, typed):
    (auto, _), (own, _) = plans[auto], plans[typed]
    assert sorted(_other_files((own[2], {}))[0]) == sorted(_other_files((auto[2], {}))[0])
    assert own[0]["env_added"] == auto[0]["env_added"]


@pytest.mark.parametrize(
    "name, ctx", [("failed", "32768"), ("typed_failed", "65536"), ("windows_failed", "32768")]
)
def test_a_failed_start_is_followed_by_the_launch_from_before(plans, name, ctx):
    on, off = plans[name]
    assert on[2] == off[2] and on[0]["env_added"] == off[0]["env_added"]
    assert H.flag(on[2], "-c") == ctx


@pytest.mark.parametrize("name", ["crashed", "typed_crashed", "windows_crashed"])
def test_restarts_after_a_memory_crash_are_as_before(plans, name):
    on, off = ([_other_files(x) for x in p[0]["restarts"]] for p in plans[name])
    assert "LLAMA_KV_LEND" in plans[name][0][0]["env_added"]
    assert len(on) == 2 and on == off
    assert "LLAMA_KV_LEND" not in str(on)


def test_a_crash_with_the_drafter_is_recovered_as_from_the_launch_before():
    """With 65,536 tokens as the launch that crashed, Studio reloaded those without the drafter and without lending."""
    b = L.LlamaCppBackend()
    intent = L.GgufLoadIntent(gguf_path = "/m.gguf", model_identifier = "m")
    b._kv_cache_context_total, b._launched_argv = 65536, L._qwen4_8gb_64k_argv(DRAFTS)
    b._process_env = (None, {"LLAMA_KV_LEND": "8192"})
    for before, ctx, argv in (
        (None, 65536, b._launched_argv),
        ((32768, DRAFTS, {}), 32768, DRAFTS),
    ):
        b._before_lent_64k = before
        assert b._reload_without_drafter(intent)[0].n_ctx == ctx
        b._note_gpu_oom_strike(intent)
        assert (b._gpu_oom_crashed_ctx, b._gpu_oom_crashed_launch[0]) == (ctx, argv)
    assert b._gpu_oom_crashed_launch[1] == {}


def test_the_same_settings_keep_the_started_server(plans):
    on, off = plans["crashed"]
    assert on[0]["started"]["reused"] and off[0]["started"]["reused"]
