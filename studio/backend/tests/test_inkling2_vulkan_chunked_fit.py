# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""#24171: Inkling-2-Mini on an Arc Pro B70 (Vulkan b13171-mix), 180,224 context, 2 slots, f16 KV."""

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

pytestmark = pytest.mark.xdist_group("inkling2_vulkan_chunked_fit")

MIB = 1 << 20
CTX, SLOTS, UB = 180224, 2, 512
# Reporter's startup log (bundled b13171-mix-b01aa90, Vulkan0).
MEASURED_KV_MIB = 5632.00 + 400.00
MEASURED_COMPUTE_MIB = 2235.42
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
    assert b._inkling2_chunk_elems(CTX, UB, 24, 1) == CTX * 64 * 24
    assert b._inkling2_chunk_elems(16384, UB, 24, 1) == 16384 * UB * 24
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


@pytest.mark.parametrize("kv,fa", [("q8_0", False), ("q4_0", False), ("f16", False)])
def test_vulkan_without_flash_attention_keeps_the_unchunked_bound(kv, fa):
    b = _inkling2_mini(VULKAN_B13171)
    dense = UB * (8 * 24 + 4)
    assert b._compute_buffer_ctx_bytes(CTX, UB, kv, flash_attn = fa, n_parallel = SLOTS) >= dense * CTX


def test_only_inkling2_is_priced_this_way():
    b = _inkling2_mini(VULKAN_B13171)
    b._architecture = "llama"
    assert not b._compute_buffer_ctx_bytes(CTX, UB, "f16", n_parallel = SLOTS) > 1024 * MIB


def _fit(
    b,
    available_mib,
    *,
    requested = 400128,
    slots = SLOTS,
    unified = True,
):
    def cc(c):
        return b._compute_buffer_ctx_bytes(
            c, UB, "f16", flash_attn = True, n_parallel = slots, kv_unified = unified
        )

    return b._fit_context_to_vram(
        requested,
        available_mib,
        0,
        "f16",
        n_parallel = slots,
        kv_unified = unified,
        n_ubatch = UB,
        flash_attn = True,
        compute_ctx_bytes_fn = cc,
        budget_frac = 1.0,
    ), cc


def test_context_search_finds_a_fit_past_a_chunk_step(monkeypatch):
    # Price drops at chunk steps defeat plain bisection.
    # Windows with a CUDA build keeps more of the card free, which moves both numbers.
    monkeypatch.setattr(LlamaCppBackend, "_sysmem_fallback_risk", staticmethod(lambda *a: False))
    b = _inkling2_mini(VULKAN_B13171)
    assert _fit(b, 9000, requested = 300032)[0] == 185344
    monkeypatch.setattr(b, "_ctx_price_drops", lambda *a, **k: ())
    assert _fit(b, 9000, requested = 300032)[0] == 146432


@pytest.mark.parametrize("slots,unified", [(1, True), (2, True), (2, False), (4, False)])
def test_context_search_returns_the_largest_fitting_context(slots, unified):
    import core.inference.llama_cpp as L

    b = _inkling2_mini(VULKAN_B13171)
    _, cc = _fit(b, 0, slots = slots, unified = unified)
    kv = dict(n_parallel = slots, kv_unified = unified, n_ubatch = UB, flash_attn = True)
    table = [
        (c, b._estimate_kv_cache_bytes(c, "f16", **kv) + cc(c)) for c in range(8192, 400129, 256)
    ]
    for available in range(3000, 16000, 700):
        usable = L._vram_usable_mib(
            available,
            0,
            1.0,
            pooled = False,
            sysmem_fallback = L.LlamaCppBackend._sysmem_fallback_risk(),
        )
        want = max([c for c, t in table if t <= usable * MIB] or [8192])
        assert _fit(b, available, slots = slots, unified = unified)[0] == want


def test_largest_fitting_ctx_searches_every_span():
    price = {c: (c % 100) for c in range(0, 1000)}
    fits = lambda c: price[c] <= 40
    # Monotone within [0, 99], [100, 199], ...: the top span's best is 940.
    assert LlamaCppBackend._largest_fitting_ctx(0, 999, fits, range(100, 1000, 100)) == 940
    assert LlamaCppBackend._largest_fitting_ctx(0, 999, lambda c: c <= 517) == 517
    assert LlamaCppBackend._largest_fitting_ctx(5, 9, lambda c: False, (7,)) is None


@pytest.mark.parametrize(
    "support",
    [
        _Inkling2BandedSupport("cuda", True, True, True, True, True),
        _Inkling2BandedSupport("metal", False),
        _Inkling2BandedSupport("sycl", False, False, True, True, True),
    ],
)
def test_no_price_drops_off_vulkan(support):
    assert _inkling2_mini(support)._ctx_price_drops(2, UB) == ()


def test_no_price_drops_with_the_switch_off(monkeypatch):
    monkeypatch.setenv(_INKLING2_VULKAN_CHUNKED_FIT_ENV, "off")
    assert _inkling2_mini(VULKAN_B13171)._ctx_price_drops(2, UB) == ()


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
