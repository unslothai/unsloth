# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""r75 expert-first: Auto drops DSpark for DeepSeek-V4.1-Flash-1214 UD-IQ1_S spilled on one 32 GB or 24 GB CUDA card."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402

SWITCH = "UNSLOTH_DSV41_EXPERT_FIRST"
MODEL = "/m/dsv4/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf"
DRAFT = "/m/dsv4/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"
# FLEET4 dsv4 box: RTX 5090 32607 MiB, 241 GiB RAM; planner probe at the corrected Auto context.
GOOD = dict(
    architecture = "deepseek41",
    n_layers = 40,
    n_experts = 384,
    n_expert_used = 6,
    model_path = MODEL,
    draft_path = DRAFT,
    gpu_total_mib = [32607],
    n_detected_gpus = 1,
    host_ram_mib = 241 * 1024,
    expert_shares = (0.201, 0.126),
)


@pytest.fixture(autouse = True)
def _linux(monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", "linux")
    monkeypatch.delenv(SWITCH, raising = False)


def _ok(env = None, **kw):
    args = dict(GOOD)
    args.update(kw)
    return lc._dsv41_expert_first_ok(env = {} if env is None else env, **args)


def test_measured_case_on_by_default():
    assert _ok()
    assert _ok(env = {SWITCH: "1"})
    # 5090 cards report 31.8-32 GiB.
    assert _ok(gpu_total_mib = [31 * 1024])
    assert _ok(gpu_total_mib = [32 * 1024])


@pytest.mark.parametrize("value", ["0", "off", "false", "no"])
def test_kill_switch(value, monkeypatch):
    assert not _ok(env = {SWITCH: value})
    monkeypatch.setenv(SWITCH, value)
    assert not lc._dsv41_expert_first_ok(env = None, **GOOD)


SWITCH_24G = "UNSLOTH_DSV41_EXPERT_FIRST_24G"
# RTX 4090 host: probe 12.9% resident without DSpark vs 5.5% with it.
GOOD_24G = dict(gpu_total_mib = [24564], host_ram_mib = 251 * 1024, expert_shares = (0.129, 0.055))


def test_24g_card_on_by_default(monkeypatch):
    monkeypatch.delenv(SWITCH_24G, raising = False)
    assert _ok(**GOOD_24G)
    assert _ok(env = {SWITCH_24G: "1"}, **GOOD_24G)
    assert _ok(**dict(GOOD_24G, gpu_total_mib = [24576]))
    assert _ok(**dict(GOOD_24G, gpu_total_mib = [23 * 1024]))


@pytest.mark.parametrize("value", ["0", "off", "false", "no"])
def test_24g_kill_switch_keeps_the_32g_rule(value, monkeypatch):
    assert not _ok(env = {SWITCH_24G: value}, **GOOD_24G)
    monkeypatch.setenv(SWITCH_24G, value)
    assert not lc._dsv41_expert_first_ok(env = None, **dict(GOOD, **GOOD_24G))
    assert _ok(env = {SWITCH_24G: value})
    assert lc._dsv41_expert_first_ok(env = None, **GOOD)


def test_24g_card_follows_the_master_switch():
    assert not _ok(env = {SWITCH: "0"}, **GOOD_24G)


@pytest.mark.parametrize(
    "ctx, free, total, avail, env, want",
    [
        (131072, 23700, 24564, 241 * 1024, {}, True),
        (163840, 24109, 24564, 241 * 1024, {}, True),
        (189440, 24124, 24576, 251 * 1024, {}, True),
        (189440, 23552, 23552, 230 * 1024, {}, True),
        (189696, 24124, 24576, 251 * 1024, {}, False),  # past 4090 Auto fit ceiling (189440)
        (130816, 24109, 24564, 241 * 1024, {}, False),
        (131072, 22000, 24564, 241 * 1024, {}, False),  # occupied 24 GB card (< 23 GiB free)
        (131072, 23034, 23034, 241 * 1024, {}, False),  # L4 22.5 GiB
        (131072, 24109, 24564, 229 * 1024, {}, False),  # < 230 GiB available RAM
        (131072, 30000, 32607, 241 * 1024, {}, False),  # occupied 32 GB card stays < 31 GiB rule
        (161024, 32111, 32607, 241 * 1024, {}, False),  # 32 GB f16 Auto ceiling (160768) unchanged
        (131072, 24109, 24564, 241 * 1024, {SWITCH_24G: "0"}, False),
        (131072, 32111, 32607, 241 * 1024, {SWITCH_24G: "0"}, True),  # 32 GB unaffected
        (131072, 24109, None, 241 * 1024, {}, False),  # unknown card total stays off
        (131072, 24109, 0, 241 * 1024, {}, False),
        (
            131072,
            24109,
            24564,
            241 * 1024,
            {"UNSLOTH_DSV41_EXPERT_FIRST": "0"},
            True,
        ),  # master switch: caller
    ],
)
def test_24g_fixed_context_window_and_switches(ctx, free, total, avail, env, want):
    assert (
        lc._dsv41_fixed_expert_first_ok(
            requested_ctx = ctx,
            effective_ctx = ctx,
            gpu_free_mib = free,
            gpu_total_mib = total,
            host_available_mib = avail,
            env = env,
        )
        is want
    )


@pytest.mark.parametrize(
    "shares, want",
    [
        ((0.129, 0.055), True),
        ((0.10, 0.05), False),  # < 6 points back
        ((0.30, 0.16), False),  # the drafter already leaves >= 15% resident
        (None, False),
    ],
)
def test_24g_probe_threshold(shares, want):
    assert _ok(**dict(GOOD_24G, expert_shares = shares)) is want


@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_linux_only(platform, monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", platform)
    assert not _ok()


@pytest.mark.parametrize(
    "kw",
    [
        dict(architecture = "deepseek4"),
        dict(architecture = "qwen4moe"),
        dict(n_layers = 61),
        dict(n_experts = 256),
        dict(n_expert_used = 8),
        dict(architecture = None, n_layers = None, n_experts = None, n_expert_used = None),
        # Other quants spill differently: not measured.
        dict(model_path = MODEL.replace("UD-IQ1_S", "UD-IQ2_XXS")),
        dict(model_path = None),
        dict(draft_path = DRAFT.replace("Q8_0", "BF16")),
        dict(draft_path = None),
    ],
)
def test_other_models(kw):
    assert not _ok(**kw)


@pytest.mark.parametrize(
    "kw",
    [
        dict(gpu_total_mib = [23034]),  # L4 (22.5 GiB): not measured
        dict(gpu_total_mib = [16303]),  # 5070 Ti
        dict(gpu_total_mib = [49140]),  # 6000 Ada
        dict(gpu_total_mib = [97887]),  # RTX PRO 6000
        dict(gpu_total_mib = [32607, 32607]),
        dict(gpu_total_mib = [32607], n_detected_gpus = 2),
        dict(gpu_total_mib = []),
        dict(host_ram_mib = 128 * 1024),
        dict(host_ram_mib = None),
    ],
)
def test_other_hosts(kw):
    assert not _ok(**kw)


@pytest.mark.parametrize(
    "shares, want",
    [
        ((0.201, 0.126), True),
        ((0.20, 0.14), True),
        ((0.20, 0.15), False),  # drafter already leaves >= 15% resident
        ((0.18, 0.13), False),  # < 6 points back
        ((1.0, 1.0), False),  # resident either way
        (None, False),  # probe declined
    ],
)
def test_probe_threshold(shares, want):
    assert _ok(expert_shares = shares) is want


def test_planner_call_site_is_auto_only_and_keeps_ub_1024():
    src = inspect.getsource(lc.LlamaCppBackend)
    i = src.index("_dsv41_expert_first_ok(")
    gate = src[src.rindex("if (", 0, src.rindex("_sidecar_spill_expert_shares()", 0, i)) : i]
    # Explicit spec choices (DSpark, ngram, off) never reach it; only Auto with an engaged GPU DSpark does.
    for cond in (
        '_spec_canon_requested == "auto"',
        '_mtp_effective == "dspark"',
        "and _mtp_will_engage\n",
        "and not _draft_on_cpu\n",
        "not _target_fits_somewhere",
        "not explicit_ctx",
        "not _user_named_batch",
        "spec_draft_n_max is None",
        'gpu_memory_mode == "auto"',
        'server_caps.get("supports_ngram_mod")',
        '_moe_switch(_DSV41_EXPERT_FIRST_ENV) != "off"',
    ):
        assert cond in gate, cond
    assert "host_ram_mib = self._host_memory_capacity_mib()" in src[i : i + 1200]
    assert "if _dsv41_expert_first and _spill_n_ubatch == 2048:" in src
    assert "_spill_n_ubatch = 1024" in src
