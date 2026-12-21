# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""_tensor_split_share_buffers_env: a --split-mode tensor launch pins LLAMA_SHARE_COMPUTE_BUFFERS=0, since the meta
backend loses graph reuse when a draft context shares the target's compute buffers. Layer split and single-GPU
launches keep llama.cpp's default, a user value wins, and UNSLOTH_TENSOR_SHARE_BUFFERS=1 leaves the env untouched."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

for _dir in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

import core.inference.llama_cpp as lc  # noqa: E402

SHARE = "LLAMA_SHARE_COMPUTE_BUFFERS"
SWITCH = "UNSLOTH_TENSOR_SHARE_BUFFERS"

# Studio main's 2-GPU argv for Qwen3.8-27B + MTP (paths shortened).
_BASE = (
    "/fake/llama-server -m Qwen3.8-27B.gguf -c 262144 --parallel 4 -fa on --kv-unified "
    "--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-sampling probabilistic"
).split()
_TENSOR = [*_BASE, "--split-mode", "tensor"]
_ENV = {"CUDA_VISIBLE_DEVICES": "0,1"}


def _apply(cmd, env = None):
    env = dict(_ENV if env is None else env)
    before = dict(env)
    out = lc._tensor_split_share_buffers_env(list(cmd), env)
    assert env == before, "the input env must not be mutated"
    return out


@pytest.mark.parametrize(
    "split",
    [
        ["--split-mode", "tensor"],
        ["-sm", "tensor"],
        ["--split-mode=tensor"],
        ["-sm", "layer", "-sm", "TENSOR"],  # last wins, case-insensitive
    ],
)
def test_tensor_split_pins_sharing_off(split):
    out = _apply([*_BASE, *split])
    assert out == {**_ENV, SHARE: "0"}


def test_tensor_split_from_env_twin():
    out = _apply(_BASE, {**_ENV, "LLAMA_ARG_SPLIT_MODE": "tensor"})
    assert out is not None and out[SHARE] == "0"


@pytest.mark.parametrize(
    "split",
    [
        [],  # single GPU / default layer split
        ["--split-mode", "layer"],
        ["--split-mode", "row"],
        ["--split-mode", "none"],
        ["-sm", "tensor", "-sm", "layer"],  # last wins
    ],
)
def test_non_tensor_launch_unchanged(split):
    assert _apply([*_BASE, *split]) is None


def test_single_gpu_launch_unchanged():
    assert _apply(_BASE, {"CUDA_VISIBLE_DEVICES": "0"}) is None


@pytest.mark.parametrize("value", ["1", "0", "", "2"])
def test_user_value_wins(value):
    assert _apply(_TENSOR, {**_ENV, SHARE: value}) is None


@pytest.mark.parametrize("value", ["1", "on", "true"])
def test_kill_switch_leaves_env_untouched(value):
    assert _apply(_TENSOR, {**_ENV, SWITCH: value}) is None


@pytest.mark.parametrize("value", ["0", "off", "", "auto"])
def test_kill_switch_other_values_keep_the_pin(value):
    out = _apply(_TENSOR, {**_ENV, SWITCH: value})
    assert out is not None and out[SHARE] == "0"


def test_empty_argv_unchanged():
    assert _apply([]) is None
