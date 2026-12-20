# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Inkling-2-Mini on the b13171 Vulkan build: the chunked path's scheduler copies scale with the micro-batch.

AMD CI gfx1151 (Radeon 8060S, ~100 GB pool), 4 slots, unified f16 cache, flash attention: 1M cells reserve
12542 MiB of compute at ub 512 and ask 49608 MiB at ub 1024 (``failed to allocate Vulkan0 buffer of size
52018217072``); the ROCm build at ub 1024 needs 6595 MiB.
"""

from __future__ import annotations

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from core.inference.llama_cpp import (  # noqa: E402
    _INKLING2_VULKAN_CHUNK_COPIES_ENV,
    _INKLING2_VULKAN_CHUNKED_FIT_ENV,
    _VK_MAX_TENSOR_BYTES,
    _Inkling2BandedSupport,
)
from test_inkling2_banded_quant_kv import _inkling2_mini  # noqa: E402

MIB = 1 << 20
VULKAN_B13171 = _Inkling2BandedSupport("vulkan", False, False, True, True, True)

# (n_ctx, ub, slots) -> Vulkan0 compute buffer MiB read from b13171 Vulkan logs (4 slots unified, f16, FA on).
MEASURED = {
    (1048576, 512, 4): 12542.33,
    (1048576, 1024, 4): 52018217072 / MIB,
    (262144, 1024, 4): 6402.85,
    (131072, 1024, 4): 3342.34,
    (251392, 512, 4): 3076.36,
}
# RX 7900 XTX (RADV NAVI31), same build and shape: priced above, not tightly (the chunk and block terms lead).
COVERED = {
    (65536, 512, 4): 913.33,
    (65536, 1024, 4): 1782.46,
    (65536, 8192, 4): 23049920640 / MIB,
}


@pytest.fixture(autouse = True)
def _switches_on(monkeypatch):
    monkeypatch.delenv(_INKLING2_VULKAN_CHUNK_COPIES_ENV, raising = False)
    monkeypatch.delenv(_INKLING2_VULKAN_CHUNKED_FIT_ENV, raising = False)


def _total_mib(
    b,
    ctx,
    ub,
    slots,
    unified = True,
):
    return (
        b._estimate_compute_buffer_bytes(n_ubatch = ub, n_parallel = slots)
        + b._compute_buffer_ctx_bytes(
            ctx, ub, "f16", flash_attn = True, n_parallel = slots, kv_unified = unified
        )
    ) / MIB


def test_full_attention_slots_follow_the_expanded_pattern():
    b = _inkling2_mini(VULKAN_B13171)
    assert b._inkling2_attention_slots() == (8, 40)
    b._sliding_window_pattern = []
    assert b._inkling2_attention_slots() == (0, 0)
    assert b._inkling2_vulkan_chunk_copy_bytes(1048576, 1024, 24, n_parallel = 4) == 0


@pytest.mark.parametrize("key", sorted(MEASURED))
def test_price_covers_every_vulkan_reading_without_much_slack(key):
    ctx, ub, slots = key
    est = _total_mib(_inkling2_mini(VULKAN_B13171), ctx, ub, slots)
    assert MEASURED[key] <= est <= MEASURED[key] * 1.25, (key, est)


@pytest.mark.parametrize("key", sorted(COVERED))
def test_price_covers_the_discrete_radv_readings(key):
    ctx, ub, slots = key
    assert _total_mib(_inkling2_mini(VULKAN_B13171), ctx, ub, slots) >= COVERED[key]


def test_a_chunked_sliding_cache_adds_its_copies():
    # ub 8192 over 4 slots: the 1024-cell window spans 12288 cells, past one 64-row tile per 2^29 elements.
    b = _inkling2_mini(VULKAN_B13171)
    copy = b._inkling2_vulkan_chunk_copy_bytes(65536, 8192, 24, n_parallel = 4, kv_unified = True)
    assert copy == (2 * 8 + 8) * 8192 * 65536 + (2 * 40 + 8) * 8192 * 12288
    # ub 1024 keeps the 5120-cell sliding cache in one call per layer.
    assert (
        b._inkling2_vulkan_chunk_copy_bytes(65536, 1024, 24, n_parallel = 4, kv_unified = True)
        == (2 * 8 + 8) * 1024 * 65536
    )


def test_the_old_price_missed_the_ub_1024_readings(monkeypatch):
    monkeypatch.setenv(_INKLING2_VULKAN_CHUNK_COPIES_ENV, "off")
    b = _inkling2_mini(VULKAN_B13171)
    assert _total_mib(b, 1048576, 1024, 4) < MEASURED[(1048576, 1024, 4)] / 3
    assert _total_mib(b, 262144, 1024, 4) < MEASURED[(262144, 1024, 4)]


def test_the_tensor_cap_doubles_the_copies():
    # The i32 distances [n_kv, ub] pass 0xFFFFFFFC bytes at 1M cells and ub 1024, not one 256-cell step below.
    b = _inkling2_mini(VULKAN_B13171)
    below, at = 1048576 - 256, 1048576
    assert 4 * below * 1024 <= _VK_MAX_TENSOR_BYTES < 4 * at * 1024
    copy = b._inkling2_vulkan_chunk_copy_bytes
    assert copy(below, 1024, 24, n_parallel = 4, kv_unified = True) == 24 * 1024 * below
    assert copy(at, 1024, 24, n_parallel = 4, kv_unified = True) == 48 * 1024 * at


@pytest.mark.parametrize("slots,unified", [(1, True), (2, True), (2, False), (4, True), (4, None)])
def test_ub_512_and_below_price_as_before(monkeypatch, slots, unified):
    b = _inkling2_mini(VULKAN_B13171)
    cases = [(c, ub) for c in range(4096, 1_100_000, 30011) for ub in (64, 256, 512)]

    def prices():
        return [
            b._compute_buffer_ctx_bytes(
                c, ub, "f16", flash_attn = True, n_parallel = slots, kv_unified = unified
            )
            for c, ub in cases
        ]

    on = prices()
    monkeypatch.setenv(_INKLING2_VULKAN_CHUNK_COPIES_ENV, "off")
    assert prices() == on


@pytest.mark.parametrize("unified", [True, False, None])
def test_rounding_a_context_down_to_256_never_raises_the_price_at_ub_1024(unified):
    b = _inkling2_mini(VULKAN_B13171)
    for ctx in range(4096, 1_100_000, 4099):
        down = ctx // 256 * 256
        assert b._compute_buffer_ctx_bytes(
            down, 1024, "f16", n_parallel = 4, kv_unified = unified
        ) <= b._compute_buffer_ctx_bytes(ctx, 1024, "f16", n_parallel = 4, kv_unified = unified)


@pytest.mark.parametrize(
    "support",
    [
        _Inkling2BandedSupport("cuda", True, True, True, True, True),
        _Inkling2BandedSupport("hip", True, False, True, True, True),
        _Inkling2BandedSupport("metal", False),
        _Inkling2BandedSupport("sycl", False, False, True, True, True),
        _Inkling2BandedSupport("cpu", False, False, True, True, True),
        _Inkling2BandedSupport("vulkan", False, False, False, False, False),
    ],
)
def test_other_backends_and_unknown_vulkan_builds_are_unchanged(monkeypatch, support):
    b = _inkling2_mini(support)
    b._inkling2_metal_indexed = False
    cases = [(c, ub, s) for c in (131072, 1048576) for ub in (512, 1024, 2048) for s in (1, 4)]
    on = [b._compute_buffer_ctx_bytes(c, ub, "f16", n_parallel = s) for c, ub, s in cases]
    monkeypatch.setenv(_INKLING2_VULKAN_CHUNK_COPIES_ENV, "off")
    assert [b._compute_buffer_ctx_bytes(c, ub, "f16", n_parallel = s) for c, ub, s in cases] == on


def test_the_chunked_fit_switch_still_turns_the_whole_price_off(monkeypatch):
    b = _inkling2_mini(VULKAN_B13171)
    monkeypatch.setenv(_INKLING2_VULKAN_CHUNKED_FIT_ENV, "off")
    off = b._compute_buffer_ctx_bytes(1048576, 1024, "f16", n_parallel = 4, kv_unified = True)
    monkeypatch.setenv(_INKLING2_VULKAN_CHUNK_COPIES_ENV, "off")
    assert b._compute_buffer_ctx_bytes(1048576, 1024, "f16", n_parallel = 4, kv_unified = True) == off


@pytest.fixture(scope = "module")
def replay(tmp_path_factory):
    import _launch_plan_harness as H
    data = H.run_matrix(jobs = 2, only = "|gfx1151_vk", workdir = str(tmp_path_factory.mktemp("lp")))
    return {
        (row["cell"]["group"], row["cell"]["model"], row["cell"]["profile"]): row
        for row in data["results"].values()
    }


def _flag(argv, name):
    return argv[argv.index(name) + 1] if name in argv else None


@pytest.mark.parametrize("group", ["vulkan-linux", "vulkan-win"])
def test_replay_inkling_keeps_1m_at_ub_512(replay, group):
    row = replay[(group, "inkling2_mini_q4kxl_dspark", "gfx1151_vk")]
    argv = row["argv"]
    assert argv, row.get("error")
    assert _flag(argv, "-c") == "1048576"
    assert _flag(argv, "--parallel") == "4"
    assert "--kv-unified" in argv
    assert _flag(argv, "--ubatch-size") is None, argv
    assert _flag(argv, "--spec-type") == "draft-dspark"


@pytest.mark.parametrize("group", ["vulkan-linux", "vulkan-win"])
def test_replay_kill_switch_restores_the_failing_plan(replay, group):
    argv = replay[(group, "inkling2_mini_q4kxl_dspark", "gfx1151_vk_off")]["argv"]
    assert _flag(argv, "-c") == "1048576"
    assert _flag(argv, "--ubatch-size") == "1024"
