# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""On Vulkan, picking 8-bit or 4-bit K/V never leaves less context than 16-bit K/V."""

from __future__ import annotations

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import _launch_plan_harness as H  # noqa: E402
from core.inference.llama_cpp import (  # noqa: E402
    _INKLING2_VULKAN_CHUNKED_FIT_ENV,
    _INKLING2_VULKAN_QUANTIZED_FIT_ENV,
    _Inkling2BandedSupport,
)
from test_inkling2_banded_quant_kv import _inkling2_mini  # noqa: E402

pytestmark = pytest.mark.xdist_group("vulkan_quantized_kv_context")

VULKAN = _Inkling2BandedSupport("vulkan", False, False, True, True, True)
KV = ("f16", "q8", "q4")


@pytest.fixture(autouse = True)
def _switches_on(monkeypatch):
    monkeypatch.delenv(_INKLING2_VULKAN_QUANTIZED_FIT_ENV, raising = False)
    monkeypatch.delenv(_INKLING2_VULKAN_CHUNKED_FIT_ENV, raising = False)


def _price(
    kv,
    ctx,
    ub = 512,
    flash_attn = True,
):
    return _inkling2_mini(VULKAN)._compute_buffer_ctx_bytes(
        ctx, ub, kv, flash_attn = flash_attn, n_parallel = 4, kv_unified = True
    )


@pytest.mark.parametrize("kv", ["q8_0", "q4_0"])
@pytest.mark.parametrize("ctx", [65536, 111616, 283392, 1048576])
def test_inkling_quantized_cache_adds_one_layers_f16_copy(kv, ctx):
    width = _inkling2_mini(VULKAN)._attention_dequant_width()
    assert width > 0
    assert _price(kv, ctx) == _price("f16", ctx) + 2 * width * ctx


@pytest.mark.parametrize("ub", [256, 512, 1024])
def test_inkling_price_never_rises_above_the_old_one(monkeypatch, ub):
    ctxs = range(4096, 1_048_576, 30011)
    new = [_price("q8_0", c, ub) for c in ctxs]
    monkeypatch.setenv(_INKLING2_VULKAN_QUANTIZED_FIT_ENV, "0")
    old = [_price("q8_0", c, ub) for c in ctxs]
    assert all(n <= o for n, o in zip(new, old))
    assert old[0] == new[0]


def test_inkling_switch_restores_the_uncut_bias(monkeypatch):
    new = _price("q8_0", 262144)
    monkeypatch.setenv(_INKLING2_VULKAN_QUANTIZED_FIT_ENV, "0")
    assert _price("q8_0", 262144) >= 512 * (8 * 24 + 4) * 262144 > 4 * new


@pytest.fixture(scope = "module")
def replay(tmp_path_factory):
    old = os.environ.get("LAUNCH_PLAN_RELEASE")
    os.environ["LAUNCH_PLAN_RELEASE"] = "1"
    try:
        data = H.run_matrix(jobs = 2, only = "|vk_kv_", workdir = str(tmp_path_factory.mktemp("lp")))
    finally:
        if old is None:
            os.environ.pop("LAUNCH_PLAN_RELEASE")
        else:
            os.environ["LAUNCH_PLAN_RELEASE"] = old
    rows = {}
    for row in data["results"].values():
        assert row["argv"], row.get("error")
        c = row["cell"]
        rows[c["model"], c["vram_gb"], c["profile"][len("vk_kv_") :]] = row["argv"]
    return rows


def _num(argv, flag, default):
    return int(argv[argv.index(flag) + 1]) if flag in argv else default


def _launch(replay, model, vram, kv):
    argv = replay[model, vram, kv]
    return _num(argv, "-c", 0), _num(argv, "--parallel", 1), _num(argv, "--ubatch-size", 512)


@pytest.mark.parametrize("kv", ["q8", "q4"])
@pytest.mark.parametrize(
    "model, vram",
    [
        ("qwen4_35b_a3b_q4kxl", 24),
        ("qwen4_35b_a3b_q4kxl", 8),
        ("inkling2_mini_q4kxl", 24),
        ("inkling2_mini_q4kxl", 32),
        ("gemma4_26b_a4b_q4kxl", 12),
        ("qwen36_35b_a3b_q4kxl", 8),
    ],
)
def test_replay_quantized_kv_keeps_context_and_micro_batch(replay, model, vram, kv):
    ctx, slots, ub = _launch(replay, model, vram, "f16")
    new_ctx, new_slots, new_ub = _launch(replay, model, vram, kv)
    assert new_slots == slots
    assert new_ctx > ctx
    assert new_ub >= ub
