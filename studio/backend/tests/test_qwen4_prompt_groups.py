# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""--batch-size 3072 for the 12 GB Qwen4 UD-IQ3_XXS MTP plan at -ub 1536: two 1536-row passes per batch."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402

_CMD = [
    "--parallel",
    "1",
    "--flash-attn",
    "on",
    "-c",
    "32768",
    "--ubatch-size",
    "1536",
    "--fit",
    "on",
    "--spec-type",
    "draft-mtp",
    "--spec-draft-n-max",
    "2",
    "--mmproj",
    "mmproj-F16.gguf",
    "--load-mode",
    "none",
    "--no-mmproj-offload",
    "--moe-cache-mib",
    "auto",
]
_PAIR = ["--batch-size", "3072"]


def _batch(
    cmd = None,
    env = None,
    **kw,
):
    args = dict(qwen4_iq3 = True, gpu_backend = "cuda", single_gpu = True, switch_env = {})
    args.update(kw)
    return lc._qwen4_prompt_group_batch(
        _CMD if cmd is None else cmd, {} if env is None else env, **args
    )


@pytest.fixture(autouse = True)
def _linux(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")


def test_the_12gb_iq3_mtp_plan_gets_two_full_passes():
    assert _batch() == _PAIR
    assert _batch(switch_env = {"UNSLOTH_QWEN4_PROMPT_GROUPS": "1"}) == _PAIR
    assert _batch(cmd = [*_CMD, "-c", "16384"]) == _PAIR
    assert _batch(cmd = [c for c in _CMD if c not in ("--mmproj", "mmproj-F16.gguf")]) == _PAIR


@pytest.mark.parametrize("value", ["0", "off", "false", "no"])
def test_the_kill_switch(value):
    assert _batch(switch_env = {"UNSLOTH_QWEN4_PROMPT_GROUPS": value}) == []


@pytest.mark.parametrize(
    "extra, env",
    [
        (["-b", "2048"], {}),
        (["--batch-size=4096"], {}),
        (["--batch-size", "3072"], {}),
        ([], {"LLAMA_ARG_BATCH": "2048"}),
        ([], {"LLAMA_ARG_UBATCH": "1536"}),
    ],
)
def test_a_named_batch_wins(extra, env):
    assert _batch(cmd = [*_CMD, *extra], env = env) == []


@pytest.mark.parametrize(
    "kw",
    [
        {"gpu_backend": "rocm"},
        {"gpu_backend": "vulkan"},
        {"gpu_backend": "cpu"},
        {"single_gpu": False},
        {"qwen4_iq3": False},
    ],
)
def test_not_on_other_backends_multi_gpu_or_other_models(kw):
    assert _batch(**kw) == []


def test_not_off_linux(monkeypatch):
    for platform in ("win32", "darwin"):
        monkeypatch.setattr(sys, "platform", platform)
        assert _batch() == []


@pytest.mark.parametrize(
    "extra",
    [
        ["--ubatch-size", "1024"],
        ["--ubatch-size", "2048"],
        ["-ub", "512"],
        ["-c", "65536"],
        ["--parallel", "2"],
        ["--flash-attn", "off"],
        ["--spec-type", "none"],
        ["--spec-type", "draft-dflash", "--model-draft", "d.gguf"],
        ["--model-draft", "d.gguf"],
        ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"],
        ["--moe-cache-mib", "4096"],
        ["--load-mode", "mmap"],
    ],
)
def test_other_plans_keep_the_default_batch(extra):
    assert _batch(cmd = [*_CMD, *extra]) == []


def test_a_projector_on_the_gpu_keeps_the_default_batch():
    assert _batch(cmd = [c for c in _CMD if c != "--no-mmproj-offload"]) == []


def test_kv_types_from_the_environment():
    assert _batch(env = {"LLAMA_ARG_CACHE_TYPE_K": "q8_0"}) == []
