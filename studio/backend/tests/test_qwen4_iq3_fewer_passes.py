# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LLAMA_FIT_FEWER_PASSES=1 (unslothai/llama.cpp#655) for the 6 GB Qwen4 UD-IQ3_XXS weak-link CPU-expert plan."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402

# Studio's text-only 2060 6 GB plan (launch-plan golden cell cuda-linux|qwen4_35b_a3b_iq3xxs|v06|g3|r128|x8c48_txt).
_CMD = [
    "--parallel",
    "1",
    "--flash-attn",
    "on",
    "-c",
    "32768",
    "--fit",
    "on",
    "--fit-target",
    "512",
    "--spec-type",
    "none",
    "--load-mode",
    "none",
]
_ON = {"LLAMA_FIT_FEWER_PASSES": "1"}


def _env(
    cmd = None,
    env = None,
    **kw,
):
    args = dict(iq3 = True, gpu_backend = "cuda", single_gpu = True, switch_env = {})
    args.update(kw)
    return lc._qwen4_iq3_pass_env(
        {"A": "1"} if env is None else env, _CMD if cmd is None else cmd, **args
    )


@pytest.fixture(autouse = True)
def _linux(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")


def test_the_weak_link_iq3_plan_asks_for_fewer_passes():
    env = {"A": "1"}
    assert _env(env = env) == {"A": "1", **_ON}
    assert env == {"A": "1"}
    assert _env(switch_env = {"UNSLOTH_QWEN4_IQ3_PASSES": "1"}) == {"A": "1", **_ON}


@pytest.mark.parametrize("value", ["0", "off", "false", "no"])
def test_the_kill_switch(value):
    assert _env(switch_env = {"UNSLOTH_QWEN4_IQ3_PASSES": value}) is None


@pytest.mark.parametrize("value", ["0", "1", ""])
def test_an_inherited_value_wins(value):
    assert _env(env = {"LLAMA_FIT_FEWER_PASSES": value}) is None


@pytest.mark.parametrize(
    "kw",
    [
        {"gpu_backend": "rocm"},
        {"gpu_backend": "vulkan"},
        {"gpu_backend": "cpu"},
        {"single_gpu": False},
        {"iq3": False},
    ],
)
def test_not_on_other_backends_multi_gpu_or_quants(kw):
    assert _env(**kw) is None


def test_not_off_linux(monkeypatch):
    for platform in ("win32", "darwin"):
        monkeypatch.setattr(sys, "platform", platform)
        assert _env() is None


@pytest.mark.parametrize(
    "extra, env",
    [
        (["--ubatch-size", "512"], {}),
        (["-ub", "1024"], {}),
        (["-b", "2048"], {}),
        (["--batch-size=4096"], {}),
        (["--moe-cache-mib", "auto"], {}),
        (["--fit-target", "640"], {}),
        (["--fit", "off"], {}),
        (["--spec-type", "ngram-mod"], {}),
        (["--spec-type", "draft-mtp"], {}),
        ([], {"LLAMA_ARG_UBATCH": "512"}),
        ([], {"LLAMA_ARG_BATCH": "2048"}),
        (["--mmproj", "mmproj-F16.gguf"], {}),
        (["-mm", "mmproj-F16.gguf"], {}),
        (["--mmproj=mmproj-F16.gguf"], {}),
        (["--mmproj-url", "https://example.com/mmproj.gguf"], {}),
        ([], {"LLAMA_ARG_MMPROJ": "mmproj-F16.gguf"}),
    ],
)
def test_other_plans_and_named_sizes_keep_the_plan(extra, env):
    assert _env(cmd = [*_CMD, *extra], env = env) is None
