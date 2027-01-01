# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Inkling 2 Mini UD-Q3_K_XL on a 16 GB RTX 30, 40 or 50 beside a desktop keeps 96 MiB more free; no other launch changes."""

import os
import sys

import _launch_plan_harness as H
import pytest

import core.inference.llama_cpp as L

pytestmark = [
    pytest.mark.xdist_group("inkling_16gb_desktop_reserve"),
    pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness"),
]

SWITCH = "UNSLOTH_MEASURED_RESERVE"
# The RTX 50 start that lends chat memory has a test of its own.
NO_LENDING = {"UNSLOTH_KV_LEND": "off"}
# The Q3 file's own folder has no drafter: that of the Q4 cell lends it.
Q4 = "cuda-linux|inkling2_mini_q4kxl_dspark|v16|g4|r64"
DSPARK = "unsloth__Inkling-2-Mini-GGUF__dspark/dspark-Inkling-2-Mini-Q8_0.gguf"
Q3 = "inkling2_mini_q3kxl|v16|g4|r64"


def _card(
    name = "NVIDIA GeForce RTX 5080",
    cc = "12.0",
    free = 14463,
    total = 16303,
    **more,
):
    files = {"hide": ("mmproj-BF16.gguf",), "more_files": (DSPARK,)}
    return {"cuda_card": (name, cc), "total_mib": total, "free_mib": free, **files, **more}


RAISED = {
    "rtx_5080": _card(),
    "rtx_5060_ti": _card("NVIDIA GeForce RTX 5060 Ti", total = 16311),
    "rtx_4080": _card("NVIDIA GeForce RTX 4080", "8.9", total = 16376),
    "rtx_a4000": _card("NVIDIA RTX A4000", "8.6", total = 16376),
    "less_free": _card(free = 13600),
    "most_free": _card(free = 14700),
    "no_pictures": _card(disable_vision = True),
    "two_chats_set": _card(n_parallel = 2),
    "four_chats_set": _card(n_parallel = 4),
    "typed_ctx": _card(extra_args = ["-c", "152064"]),
    "set_16_bit_kv": _card(kv = "f16"),
}
# With more than 15 GiB free only a context set by hand starts it.
LONG = {
    "empty_card": _card(free = 15500, extra_args = ["-c", "156160"]),
    "empty_rtx_4080": _card(
        "NVIDIA GeForce RTX 4080", "8.9", 15361, 16376, extra_args = ["-c", "262144"]
    ),
}
STAYS = {
    "tesla_t4": ("cuda-linux|" + Q3, _card("Tesla T4", "7.5", total = 15360)),
    "rtx_4090_half_used": (
        "cuda-linux|" + Q3,
        _card("NVIDIA GeForce RTX 4090", "8.9", total = 24564),
    ),
    "windows": ("cuda-win|" + Q3, _card()),
    "wsl": ("cuda-linux|" + Q3, _card(wsl = True)),
    "another_launch": ("cuda-linux|" + Q3, _card(free = 13200)),
    "the_whole_model_fits": ("cuda-linux|" + Q3, _card(free = 15600)),
    "other_file": (Q4, _card()),
    "vulkan": ("vulkan-linux|" + Q3, _card()),
    "second_card": (
        "cuda-linux|" + Q3,
        _card(second_gpu = "NVIDIA GeForce RTX 3060|12288|12020|8.6"),
    ),
    "ctx_in_the_panel": ("cuda-linux|" + Q3, _card(ctx = 131072)),
    "after_a_memory_crash": ("cuda-linux|" + Q3, _card(oom_headroom_mib = 1024)),
    "typed_reserve": ("cuda-linux|" + Q3, _card(extra_args = ["--fit-target", "640"])),
    "reserve_variable": ("cuda-linux|" + Q3, _card(env = {"LLAMA_ARG_FIT_TARGET": "640"})),
    "short_ctx": ("cuda-linux|" + Q3, _card(extra_args = ["-c", "40960"])),
    "one_chat": ("cuda-linux|" + Q3, _card(n_parallel = 1)),
    "set_kv": ("cuda-linux|" + Q3, _card(kv = "q8_0")),
    "set_ubatch": ("cuda-linux|" + Q3, _card(n_ubatch = 1024)),
    "set_drafter": ("cuda-linux|" + Q3, _card(spec = "ngram-mod")),
    "lent_by_hand": ("cuda-linux|" + Q3, _card(env = {"LLAMA_KV_LEND": "40960"})),
}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    cells = {**STAYS, **{k: ("cuda-linux|" + Q3, p) for k, p in {**RAISED, **LONG}.items()}}
    cells["the_drafters_folder"] = (Q4, {})
    ids = {k: f"{cell}|ink16_{k}" for k, (cell, _p) in cells.items()}
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    runs = H.plan_variants(
        tmp_path_factory.mktemp("ink16"),
        [(list(ids.values()), env, release) for env in (NO_LENDING, {**NO_LENDING, SWITCH: "off"})],
        profiles = {f"ink16_{k}": p for k, (_c, p) in cells.items()},
    )
    # Each run links the files into a folder of its own.
    return [
        {
            k: ([os.path.basename(a) for a in run[i][2]], run[i][0]["env_added"])
            for k, i in ids.items()
        }
        for run in runs
    ]


@pytest.mark.parametrize("name", [*RAISED, *LONG])
def test_the_launch_keeps_more_free_and_all_else(plans, name):
    (argv, env), (off_argv, off_env) = (p[name] for p in plans)
    assert H.flag(off_argv, "--fit-target") == "640" and H.flag(argv, "--fit-target") == (
        "768" if name in LONG else "736"
    )
    at = argv.index("--fit-target") + 1
    assert argv[:at] + argv[at + 1 :] == off_argv[:at] + off_argv[at + 1 :]
    assert env == off_env


@pytest.mark.parametrize("name", STAYS)
def test_every_other_launch_stays(plans, name):
    assert plans[0][name] == plans[1][name]


def _cmd(**changes):
    flags = {
        "-m": "/models/Inkling-2-Mini-UD-Q3_K_XL.gguf",
        "--parallel": "2",
        "-c": "152064",
        "--fit": "on",
        "--fit-target": "640",
        "--cache-type-k": "q8_0",
        "--cache-type-v": "q8_0",
        "--spec-type": "draft-dspark",
        "--moe-cache-mib": "auto",
    }
    for name, value in changes.items():
        flag = f"-{name}" if len(name) == 1 else "--" + name.replace("_", "-")
        flags[flag] = value
    return ["llama-server", *(x for f, v in flags.items() if v is not None for x in (f, v))]


def test_only_the_launch_that_was_measured_is_raised(monkeypatch):
    monkeypatch.setattr(L, "_x86_64_linux", lambda: True)
    monkeypatch.setattr(L, "_is_wsl", lambda: False)
    monkeypatch.delenv(SWITCH, raising = False)
    probes = []

    def raised(
        cmd = None,
        env = None,
        arch = "inkling2_loop",
        free = (14463,),
        sm = 120,
    ):
        def probe():
            probes.append(0)
            return sm

        return L._inkling2_16gb_desktop_argv(cmd or _cmd(), env or {}, arch, free, probe)

    assert raised() == _cmd(fit_target = "736")
    assert raised(_cmd(ubatch_size = "512")) == _cmd(fit_target = "736", ubatch_size = "512")
    for change in ({"parallel": "4"}, {"c": "60000"}, {"cache_type_k": None, "cache_type_v": None}):
        assert raised(_cmd(**change)) == _cmd(fit_target = "736", **change), change
    probes.clear()
    for change in (
        {"m": "/models/Inkling-2-Mini-UD-Q4_K_XL.gguf"},
        {"fit": "off"},
        {"fit_target": "736"},
        {"fit_target": "1152"},
        {"spec_type": None},
        {"spec_type": "ngram-mod"},
        {"moe_cache_mib": None},
        {"ubatch_size": "1024"},
    ):
        assert raised(_cmd(**change)) is None, change
    for env in ({"LLAMA_KV_LEND": "40960"}, {"LLAMA_ARG_UBATCH": "1024"}):
        assert raised(env = env) is None, env
    assert raised(arch = "qwen4exp") is None
    for free in (None, (), (12000,), (17409,), (14463, 14463)):
        assert raised(free = free) is None, free
    lends = {"LLAMA_KV_LEND": "20480"}
    assert raised(free = (15360,), env = lends) is None
    assert not probes  # the card is only asked for this launch
    for free in ((15361,), (17408,)):
        assert raised(free = free) == raised(free = free, env = lends) == _cmd(fit_target = "768")
    assert all(raised(sm = sm) == _cmd(fit_target = "736") for sm in (86, 89))
    assert raised(sm = 75) is None and raised(sm = None) is None
    monkeypatch.setenv(SWITCH, "off")
    assert raised() is None
    monkeypatch.delenv(SWITCH)
    monkeypatch.setattr(L, "_is_wsl", lambda: True)
    assert raised() is None
    monkeypatch.setattr(L, "_is_wsl", lambda: False)
    monkeypatch.setattr(L, "_x86_64_linux", lambda: False)
    assert raised() is None
