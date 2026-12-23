# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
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


QWEN4 = "cuda-linux|qwen4_35b_a3b_iq3xxs|v{}|g4|r32|auto"


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_launch_plans(tmp_path):
    # 8 GB plans run without a drafter.
    want = {QWEN4.format(8): "512", QWEN4.format(10): "1024", QWEN4.format(12): "1024"}
    want["rocm-linux|qwen4_35b_a3b_iq3xxs|v12|g4|r32|auto"] = "512"
    plans = H.plan_variants(tmp_path, [([*want], {}, {})])[0]
    assert {c: H.flag(plans[c][2], "--fit-target") for c in want} == want


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_text_only_retry_is_raised_too(tmp_path):
    cell = QWEN4.format(12)
    row = H.plan_variants(tmp_path, [([cell], {}, {"LAUNCH_PLAN_TEXTONLY_RETRY": "1"})])[0][cell][0]
    assert row["retry_via_start"]
    assert [H.flag(row[k], "--fit-target") for k in ("argv", "retry_argv")] == ["1024"] * 2
