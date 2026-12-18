# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""#24171: Inkling-2-Mini on an Arc Pro B70 (bundled b13171-mix Vulkan build), 180,224 context,
2 slots, f16 KV, ub 512. Studio priced the dense relative bias unchunked (17.19 GiB of compute)
where llama.cpp reserved 2,235 MiB, warned of a 77,056-token ceiling and moved the vision
projector to the CPU, while the server held every layer, the KV cache and the projector."""

from __future__ import annotations

import os
import re
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from core.inference.llama_cpp import (  # noqa: E402
    _INKLING2_BANDED_LEGACY,
    _INKLING2_VULKAN_CHUNKED_FIT_ENV,
    LlamaCppBackend,
    _Inkling2BandedSupport,
    _pad_kv_cells,
)
from test_inkling2_banded_quant_kv import _inkling2_mini  # noqa: E402

MIB = 1 << 20
CTX, SLOTS, UB = 180224, 2, 512
# Reporter's startup log (bundled b13171-mix-b01aa90, Vulkan0).
MEASURED_KV_MIB = 5632.00 + 400.00
MEASURED_COMPUTE_MIB = 2235.42
# Studio's Max Memory Usage panel before the fix: 17.19 GiB of compute buffers.
REPORTED_PANEL_COMPUTE_GIB = 17.19

VULKAN_B13171 = _Inkling2BandedSupport("vulkan", False, False, True, True, True)


def _compute_mib(
    b,
    ctx = CTX,
    *,
    kv = "f16",
    fa = True,
    slots = SLOTS,
    unified = True,
):
    return (
        b._estimate_compute_buffer_bytes(n_ubatch = UB, n_parallel = slots)
        + b._compute_buffer_ctx_bytes(
            ctx, UB, kv, flash_attn = fa, n_parallel = slots, kv_unified = unified
        )
    ) / MIB


@pytest.fixture(autouse = True)
def _switch_on(monkeypatch):
    monkeypatch.delenv(_INKLING2_VULKAN_CHUNKED_FIT_ENV, raising = False)


def test_kv_estimate_matches_the_reported_buffers():
    b = _inkling2_mini(VULKAN_B13171)
    kv = b._estimate_kv_cache_bytes(
        CTX, "f16", n_parallel = SLOTS, kv_unified = True, n_ubatch = UB, flash_attn = True
    )
    assert kv / MIB == pytest.approx(MEASURED_KV_MIB, abs = 1)


def test_unchunked_pricing_reproduces_the_reported_panel(monkeypatch):
    monkeypatch.setenv(_INKLING2_VULKAN_CHUNKED_FIT_ENV, "off")
    est = _compute_mib(_inkling2_mini(VULKAN_B13171)) / 1024
    assert est == pytest.approx(REPORTED_PANEL_COMPUTE_GIB, abs = 0.01)


def test_chunked_pricing_covers_the_measured_reserve_without_the_17_gib():
    est = _compute_mib(_inkling2_mini(VULKAN_B13171))
    assert MEASURED_COMPUTE_MIB <= est <= MEASURED_COMPUTE_MIB * 1.25


def test_chunk_is_whole_64_row_tiles_within_2_pow_29_elements():
    b = _inkling2_mini(VULKAN_B13171)
    # 2^29 / (180224 * 24) = 124 rows, so one 64-row tile per chunk.
    assert b._inkling2_chunk_elems(CTX, UB, 24, 1) == CTX * 64 * 24
    # 16K cells: 2^29 / (16384 * 24) = 1365 rows, so the whole ubatch in one chunk.
    assert b._inkling2_chunk_elems(16384, UB, 24, 1) == 16384 * UB * 24
    # A cache split per slot chunks each stream's cells.
    assert b._inkling2_chunk_elems(CTX, UB, 24, 2) == (CTX // 2) * 192 * 24


def test_unknown_layout_prices_the_larger_of_unified_and_per_slot():
    b = _inkling2_mini(VULKAN_B13171)
    for ctx in (32768, 131072, CTX, 524288):
        unknown = b._compute_buffer_ctx_bytes(ctx, UB, "f16", n_parallel = SLOTS)
        assert unknown == max(
            b._compute_buffer_ctx_bytes(ctx, UB, "f16", n_parallel = SLOTS, kv_unified = u)
            for u in (True, False)
        )


@pytest.mark.parametrize("unified", [True, False, None])
def test_rounding_a_fitted_context_down_to_256_never_raises_the_price(unified):
    b = _inkling2_mini(VULKAN_B13171)
    for ctx in range(4096, 1_100_000, 4099):
        down = ctx // 256 * 256
        assert b._compute_buffer_ctx_bytes(
            down, UB, "f16", n_parallel = SLOTS, kv_unified = unified
        ) <= b._compute_buffer_ctx_bytes(ctx, UB, "f16", n_parallel = SLOTS, kv_unified = unified)


def test_price_never_falls_below_the_chunk_llama_cpp_reserves():
    b = _inkling2_mini(VULKAN_B13171)
    for ctx in range(4096, 1_100_000, 7919):
        n_kv = _pad_kv_cells(ctx)
        rows = max(64, (1 << 29) // (n_kv * 24) // 64 * 64)
        floor = 8 * n_kv * min(UB, rows) * 24
        assert b._compute_buffer_ctx_bytes(ctx, UB, "f16", n_parallel = 1, kv_unified = True) >= floor


@pytest.mark.parametrize(
    "support",
    [
        _INKLING2_BANDED_LEGACY,
        _Inkling2BandedSupport("cuda", True, True, True, True, True),
        _Inkling2BandedSupport("cuda", True, True, True, True, False),
        _Inkling2BandedSupport("hip", True, False, True, True, True),
        _Inkling2BandedSupport("metal", False),
        _Inkling2BandedSupport("sycl", False, False, True, True, True),
        _Inkling2BandedSupport("cpu", False, False, True, True, True),
        # Vulkan without an identified build keeps the unchunked bound.
        _Inkling2BandedSupport("vulkan", False, False, False, False, False),
        _Inkling2BandedSupport("vulkan", False, False, True, False, False),
    ],
)
def test_other_backends_and_unknown_builds_are_unchanged(monkeypatch, support):
    b = _inkling2_mini(support)
    b._inkling2_metal_indexed = False
    cases = [
        (c, kv, fa, s)
        for c in (32768, CTX)
        for kv in ("f16", "q8_0")
        for fa in (True, False)
        for s in (1, 4)
    ]
    on = [
        b._compute_buffer_ctx_bytes(c, UB, kv, flash_attn = fa, n_parallel = s)
        for c, kv, fa, s in cases
    ]
    monkeypatch.setenv(_INKLING2_VULKAN_CHUNKED_FIT_ENV, "off")
    off = [
        b._compute_buffer_ctx_bytes(c, UB, kv, flash_attn = fa, n_parallel = s)
        for c, kv, fa, s in cases
    ]
    assert on == off


@pytest.mark.parametrize("kv,fa", [("q8_0", True), ("q4_0", True), ("f16", False)])
def test_vulkan_quantized_cache_or_no_flash_attention_keeps_the_unchunked_bound(kv, fa):
    b = _inkling2_mini(VULKAN_B13171)
    dense = UB * (8 * 24 + 4)
    assert b._compute_buffer_ctx_bytes(CTX, UB, kv, flash_attn = fa, n_parallel = SLOTS) >= dense * CTX


def test_only_inkling2_is_priced_this_way():
    b = _inkling2_mini(VULKAN_B13171)
    b._architecture = "llama"
    assert not b._compute_buffer_ctx_bytes(CTX, UB, "f16", n_parallel = SLOTS) > 1024 * MIB


# Whole planner replay: the B70 cell of the launch-plan harness (fixture GGUF headers, a fake
# Vulkan card with 28,200 MiB free), with and without the kill switch.
@pytest.fixture(scope = "module")
def replay(tmp_path_factory):
    import _launch_plan_harness as H
    data = H.run_matrix(jobs = 2, only = "|i24171", workdir = str(tmp_path_factory.mktemp("lp")))
    return {row["cell"]["profile"]: row for row in data["results"].values()}


def _ceiling(row):
    m = re.search(r"largest that fits is ([\d,]+)", row.get("warning") or "")
    return int(m.group(1).replace(",", "")) if m else None


def test_replay_unchunked_reproduces_the_report(replay):
    row = replay["i24171_off"]
    assert row["argv"], row.get("error")
    assert _ceiling(row) == 77056
    assert "--no-mmproj-offload" in row["argv"]


def test_replay_keeps_the_requested_load_and_vision_on_the_gpu(replay):
    row = replay["i24171"]
    argv = row["argv"]
    assert argv, row.get("error")
    assert row.get("warning") is None
    assert "--no-mmproj-offload" not in argv
    assert "--mmproj" in argv
    assert argv[argv.index("-c") + 1] == str(CTX)
    assert argv[argv.index("--parallel") + 1] == str(SLOTS)
    assert argv[argv.index("-ngl") + 1] == "-1"
