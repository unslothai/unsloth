# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen4-35B-A3B on a 12 GB NVIDIA card: every file and K/V type gets more than 32,768 tokens on Auto."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _launch_plan_harness as H  # noqa: E402
import core.inference.llama_cpp as lc  # noqa: E402

SWITCH = "UNSLOTH_QWEN4_LONG_CONTEXT_ANY"
RELEASE = {"LAUNCH_PLAN_RELEASE": "1"}
# The planned launches are shared by the tests of one worker.
pytestmark = pytest.mark.xdist_group("test_qwen4_12gb_long_context.py")
MTP = ("--spec-type", "draft-mtp", "--spec-draft-n-max", "1")


def _kv(name):
    return ("--cache-type-k", name, "--cache-type-v", name)


def _cmd(*more, np = 1):
    return [
        "llama-server", "-m", "Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf", "--parallel", str(np),
        "--flash-attn", "on", "-c", "32768", "--fit", "on", "--load-mode", "none",
        "--moe-cache-mib", "auto", *more,
    ]  # fmt: skip


@pytest.fixture
def lend(monkeypatch):
    monkeypatch.setattr(lc, "_lib_has_bytes", lambda *_a: True)
    monkeypatch.setattr(lc, "_lib_reads_env", lambda *_a: True)
    monkeypatch.delenv(SWITCH, raising = False)

    def plan(
        cmd,
        env = None,
        total = 12288,
        free = 11488,
        ram = 41000,
        peak = 24.0,
    ):
        return lc._qwen4_lend_any_ctx(
            cmd,
            env or {},
            Path("lib"),
            total_mib = total,
            free_mib = free,
            available_mib = ram,
            host_peak_bytes = int(peak * 1024**3),
        )

    return plan


@pytest.mark.parametrize("kv", ["q4_0", "q8_0", "f16"])
def test_every_kv_type_is_lent(lend, kv):
    assert lend(_cmd(*MTP, *_kv(kv))) == (131072, 20480)


def test_a_long_saved_chat_must_fit_in_ram(lend):
    cmd = _cmd(*MTP, *_kv("q8_0"))
    got = [lend(cmd, peak = gib) for gib in (34, 34.8, 35.4, 36.4)]
    assert got == [(131072, 20480), (98304, 20480), (65536, 20480), None]


@pytest.mark.parametrize(
    "cmd, more",
    [
        (_cmd(*MTP, *_kv("q8_0")), {"free": 10499}),
        (_cmd(*MTP, *_kv("q8_0")), {"ram": 36 * 1024 - 1}),
        (_cmd(*MTP, *_kv("q8_0")), {"total": 10240}),
        (_cmd(*MTP, *_kv("q8_0")), {"total": 16380}),
        (_cmd(*MTP, *_kv("q8_0")), {"env": {"LLAMA_ARG_CTX_SIZE": "32768"}}),
        (_cmd(*MTP, *_kv("q8_0")), {"env": {"LLAMA_MOE_LAYER_MAJOR_POOL_MIB": "128"}}),
        (_cmd(*MTP, *_kv("q8_0"), np = 2), {}),
        (_cmd(*MTP, "--cache-type-k", "q8_0", "--cache-type-v", "f16"), {}),
        (_cmd("--spec-type", "none", *_kv("q8_0")), {}),
        (_cmd("--spec-type", "draft-dflash", *_kv("q8_0")), {}),
        (_cmd(*MTP, *_kv("q8_0"), "--no-kv-offload"), {}),
    ],
)
def test_other_launches_are_not_lent(lend, cmd, more):
    assert lend(cmd, **more) is None


def test_the_switch_turns_lending_off(lend, monkeypatch):
    monkeypatch.setenv(SWITCH, "off")
    assert lend(_cmd(*MTP, *_kv("q8_0"))) is None


@pytest.mark.parametrize(
    "shares, want",
    [
        # Measured with q8_0: 7 points wrote 0.96x, 10 points 0.90x.
        ({65536: 0.35, 98304: 0.32, 131072: 0.29}, 98304),
        ({65536: 0.38, 98304: 0.35, 131072: 0.33}, 131072),
        ({65536: 0.31, 98304: 0.24, 131072: 0.17}, 65536),
        ({65536: 0.20, 98304: 0.10, 131072: 0.00}, 0),
        ({65536: None, 98304: None, 131072: None}, 0),
    ],
)
def test_a_longer_context_costs_at_most_8_points_of_the_expert_cache(shares, want):
    assert lc._qwen4_longer_ctx(32768, 200000, 200001, 0.39, shares.get) == want


def test_a_longer_context_stays_below_the_limits_it_is_given():
    share = lambda _ctx: 0.39  # noqa: E731
    assert lc._qwen4_longer_ctx(32768, 120000, 200000, 0.39, share) == 98304
    assert lc._qwen4_longer_ctx(32768, 200000, 131072, 0.39, share) == 98304
    assert lc._qwen4_longer_ctx(32768, 200000, 65536, 0.39, share) == 0


def test_a_longer_plan_never_costs_a_chat_the_drafts_or_the_micro_batch():
    again = lc._LongerCtxPlan((1, 2, 1024), 131073, 1536)
    for plan in ((1, 2, 1024), (1, 3, 1024), (2, 2, 1024)):
        again.settle(plan, 131072)
    for plan in ((0, 2, 1024), (1, 1, 1024), (1, 0, 1024), (1, 2, 512)):
        with pytest.raises(lc._LongerCtxPlan) as shorter:
            again.settle(plan, 131072)
        assert shorter.value.args == ((1, 2, 1024), 131072, 1536)
        # No longer context left: today's plan starts whatever it has.
        again.settle(plan, 0)


def _flag(argv, name):
    return H.flag(argv, name)


QUANTS = ("iq3xxs", "q4kxl")
# "hide" has to name something for "rename" to work.
PLAIN = {"hide": ["-"], "rename": "Qwen4-35B-A3B-UD-Q4_K_M", "free_mib": 11883}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    card = {
        "cuda_card": ("NVIDIA GeForce RTX 3060", "8.6"),
        "total_mib": 12288,
        "free_mib": 11488,
        "ram_mib": 48000,
        "avail_mib": 41000,
    }
    small = {**card, "ram_mib": 31000, "avail_mib": 25600}
    profiles = {
        **{f"lend_{kv}": {**card, "kv": kv} for kv in ("q4_0", "q8_0", "f16")},
        **{f"plain_{kv}": {**small, "kv": kv} for kv in ("q4_0", "q8_0", "f16")},
        **{
            f"large_{kv}": {**card, "kv": kv, "ram_mib": 64000, "avail_mib": 56000}
            for kv in ("q4_0", "q8_0", "f16")
        },
        **{f"other_{kv}": {**card, **PLAIN, "kv": kv} for kv in ("q4_0", "q8_0", "f16")},
        # Files whose short launch is not timed: the same tensors under another name.
        **{
            f"plain_{name}": {**small, **PLAIN, **more}
            for name, more in {
                "other": {"kv": "q4_0"},
                "mtp": {"kv": "q4_0", "spec": "mtp", "depth": 1},
                "typed": {"kv": "q4_0", "ctx": 32768},
            }.items()
        },
        "same_typed": {**card, "ctx": 32768},
        "same_chats": {**card, "n_parallel": 4},
        "same_8gb": {
            **card,
            "cuda_card": ("NVIDIA GeForce RTX 3070", "8.6"),
            "total_mib": 8192,
            "free_mib": 7400,
        },
        "same_16gb": {
            **card,
            "cuda_card": ("NVIDIA GeForce RTX 4060 Ti", "8.9"),
            "total_mib": 16380,
            "free_mib": 15500,
        },
    }
    vram = lambda name: {"same_8gb": "v08", "same_16gb": "v16"}.get(name, "v12")  # noqa: E731
    ram = lambda name: "r32" if name.startswith("plain") else "r64"  # noqa: E731
    cells = {
        (
            os_name,
            quant,
            name,
        ): f"cuda-{os_name}|qwen4_35b_a3b_{quant}{'_v35' if 'rename' in profiles[name] else ''}|{vram(name)}|g4|{ram(name)}|{name}"
        for os_name in ("linux", "win")
        for quant in QUANTS
        for name in profiles
    }
    on, off = H.plan_variants(
        tmp_path_factory.mktemp("qwen4_12gb"),
        [([*cells.values()], {}, RELEASE), ([*cells.values()], {SWITCH: "off"}, RELEASE)],
        profiles,
    )
    return {key: (on[cid], off[cid]) for key, cid in cells.items()}


def test_no_plan_gets_shorter_or_loses_its_drafter(plans):
    longer = 0
    for key, (on, off) in plans.items():
        now, was = on[2], off[2]
        assert int(_flag(now, "-c")) >= int(_flag(was, "-c")), key
        for name in ("--parallel", "--spec-type"):
            assert _flag(now, name) == _flag(was, name), key
        if _flag(was, "--spec-draft-n-max"):
            assert int(_flag(now, "--spec-draft-n-max")) >= int(
                _flag(was, "--spec-draft-n-max")
            ), key
        longer += int(_flag(now, "-c")) > int(_flag(was, "-c"))
        if key[2].startswith("same"):
            assert now == was, key
    assert longer


@pytest.mark.parametrize(
    "os_name, kv",
    # 16 bit on Windows finds no room for a longer context of this file.
    [(o, kv) for o in ("linux", "win") for kv in ("q4_0", "q8_0", "f16")][:-1],
)
def test_a_48gb_pc_lends_with_the_settings_it_had(plans, os_name, kv):
    on, off = plans[os_name, "q4kxl", f"other_{kv}"]
    now, was = on[2], off[2]
    assert (_flag(was, "-c"), _flag(now, "-c")) == ("32768", "131072")
    for name in ("--ubatch-size", "--spec-draft-n-max", "--cache-type-k", "--cache-ram"):
        assert _flag(now, name) == _flag(was, name), name
    # Never less than the short launch keeps free.
    assert int(_flag(now, "--fit-target")) == max(1104, int(_flag(was, "--fit-target") or 0))
    env = on[0]["env_added"]
    assert env["LLAMA_KV_LEND"] == "20480"
    assert env["LLAMA_KV_LEND_KEEP"] == "2"
    assert env["LLAMA_MOE_LAYER_MAJOR_POOL_MIB"] == "288"
    assert env["GGML_CUDA_GRAPH_RESERVE_MIB"] == "224"
    assert "LLAMA_KV_LEND" not in off[0]["env_added"]


@pytest.mark.parametrize("quant", QUANTS)
@pytest.mark.parametrize("kv", ["q4_0", "q8_0", "f16"])
def test_the_timed_files_get_the_launch_of_a_larger_pc(plans, quant, kv):
    now, large = plans["linux", quant, f"lend_{kv}"][0], plans["linux", quant, f"large_{kv}"][0]
    flags = ("-c", "--ubatch-size", "--batch-size", "--fit-target", "--spec-draft-n-max")
    assert [_flag(now[2], f) for f in flags] == [_flag(large[2], f) for f in flags]
    assert now[0]["env_added"].get("LLAMA_KV_LEND") == large[0]["env_added"]["LLAMA_KV_LEND"]
    room = [e for e in large[0]["env_added"] if e.startswith(("LLAMA_MOE_", "GGML_CUDA_"))]
    assert {e: now[0]["env_added"].get(e) for e in room} == {
        e: large[0]["env_added"][e] for e in room
    }


@pytest.mark.parametrize("kv", ["q4_0", "q8_0", "f16"])
@pytest.mark.parametrize("os_name", ["linux", "win"])
@pytest.mark.parametrize("quant", QUANTS)
def test_a_32gb_pc_keeps_the_timed_launches_of_these_files(plans, os_name, quant, kv):
    on, off = plans[os_name, quant, f"plain_{kv}"]
    assert on[2] == off[2]


@pytest.mark.parametrize("os_name", ["linux", "win"])
def test_a_32gb_pc_gets_a_longer_context_without_lending(plans, os_name):
    on, off = plans[os_name, "q4kxl", "plain_other"]
    now, was = on[2], off[2]
    assert int(_flag(now, "-c")) > int(_flag(was, "-c")) == 32768
    assert _flag(now, "--ubatch-size") == "1024"
    assert _flag(now, "--spec-draft-n-max") == _flag(was, "--spec-draft-n-max")
    env = on[0]["env_added"]
    assert env["GGML_CUDA_GRAPH_RESERVE_MIB"] == "224"
    assert "LLAMA_KV_LEND" not in env


@pytest.mark.parametrize("os_name", ["linux", "win"])
def test_autos_own_drafter_set_by_hand_still_starts_autos_launch(plans, os_name):
    # Its smaller micro-batch once made the comparison keep the user's plan: no reserve, a third fewer experts.
    auto, _ = plans[os_name, "q4kxl", "plain_other"]
    named, _ = plans[os_name, "q4kxl", "plain_mtp"]
    for flag in ("-c", "--ubatch-size", "--spec-draft-n-max"):
        assert _flag(named[2], flag) == _flag(auto[2], flag), flag


def test_a_typed_context_of_a_32gb_pc_stays(plans):
    on, off = plans["linux", "q4kxl", "plain_typed"]
    for flag in ("-c", "--ubatch-size", "--spec-draft-n-max", "--fit-target", "--cache-type-k"):
        assert _flag(on[2], flag) == _flag(off[2], flag), flag
