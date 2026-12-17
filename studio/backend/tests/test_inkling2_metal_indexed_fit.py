# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Inkling 2 on a Metal build with indexed-bias flash attention (unslothai/llama.cpp#626) is priced at the
compute buffer it allocates, not at the dense f32 relative-bias fallback Metal never builds there.

Replays a 128 GB M5 Max: Inkling-2-Mini UD-Q4_K_XL, DSpark Q8_0 drafter, four unified slots, ub 512, F16 KV.
Studio priced 16.36 GB of weights, 32.7 GB of KV and a 6.24 GB DSpark reserve at 1,048,576 tokens, and refused
786,432 and 1,048,576 ("the largest that fits is 646,144"). Both served on that Mac: compute buffers (Metal +
CPU) of 1095 / 11687 / 15559 MiB at 65,536 / 786,432 / 1,048,576, peak wired 70.3 GiB at 1M, no swap growth.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = str(_TESTS_DIR.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)


def _load(module_name: str, file_name: str):
    spec = importlib.util.spec_from_file_location(module_name, _TESTS_DIR / file_name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_guard = _load("_metal_guard_for_inkling2_indexed_fit", "test_metal_explicit_context_guard.py")

import core.inference.llama_cpp as llama_cpp  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

MIB = 1024**2
GIB = 1024**3
FIT_SWITCH = "UNSLOTH_METAL_INKLING_INDEXED_FIT"
GGML_KILL = "GGML_METAL_FA_INDEXED_BIAS"
# Mac log, compute buffers (MTL0 + CPU) per context, MiB.
MEASURED_COMPUTE_MIB = {
    65536: 880.54 + 214.52,
    786432: 9360.54 + 2326.52,
    1048576: 12464.54 + 3094.52,
}
# Plan inputs from the same Mac: available 121.9 GiB, working set 110,100 MiB, so the 0.85 budget is
# 93,585 MiB (the "91 GB" its 645,120 warning names). The wired headroom is solved from the refusal:
# 110,100 MiB is what names exactly 646,144 on the base price.
BUDGET_128 = 93585 * MIB
WIRED_128 = 110100 * MIB
# 64 GB Mac: half of both.
BUDGET_64 = int(55050 * 0.85) * MIB
WIRED_64 = 55050 * MIB
NATIVE = 1048576
WEIGHTS = int(16.36 * GIB)
# DSpark reserve, 6.24 GiB at 1M: its 4 KiB per token of draft KV plus the rest flat.
DSPARK_PER_TOKEN = 4096
DSPARK = int(6.24 * GIB) - DSPARK_PER_TOKEN * 1048576
# F16 KV: 32 KiB per token plus the 720 MiB sliding-window cache.
KV_PER_TOKEN = 32768
KV_FIXED = 720 * MIB


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    for name in (FIT_SWITCH, GGML_KILL, "UNSLOTH_METAL_INKLING_FA"):
        monkeypatch.delenv(name, raising = False)


def _mini(*, backend = "metal", metal_indexed = True) -> LlamaCppBackend:
    """Inkling-2-Mini's attention shape: 48 layers, 24 query heads, 8 KV heads of 128."""
    b = LlamaCppBackend()
    b._architecture = "inkling2_loop"
    b._embedding_length = 3072
    b._n_heads = 24
    b._n_kv_heads = 8
    b._kv_key_length = 128
    b._kv_value_length = 128
    b._n_layers = 48
    b._inkling2_banded_support = llama_cpp._Inkling2BandedSupport(backend)
    b._inkling2_metal_indexed = metal_indexed
    return b


def _compute_mib(
    b: LlamaCppBackend,
    ctx: int,
    flash_attn: bool = True,
) -> float:
    return b._compute_buffer_ctx_bytes(ctx, 512, "f16", flash_attn = flash_attn, n_parallel = 4) / MIB


def _dense_mib(ctx: int) -> float:
    return 512 * (2 + 8 * 24 + 4) * ctx / MIB


class TestComputeEstimate:
    @pytest.mark.parametrize("ctx", sorted(MEASURED_COMPUTE_MIB))
    def test_it_covers_the_measured_buffers_without_the_dense_bias(self, ctx):
        priced = _compute_mib(_mini(), ctx)
        assert priced >= MEASURED_COMPUTE_MIB[ctx]
        assert priced <= MEASURED_COMPUTE_MIB[ctx] * 1.12

    def test_the_rate_scales_with_the_micro_batch(self):
        b = _mini()
        assert b._compute_buffer_ctx_bytes(NATIVE, 1024, "f16", flash_attn = True) == 2 * (
            b._compute_buffer_ctx_bytes(NATIVE, 512, "f16", flash_attn = True)
        )

    @pytest.mark.parametrize("value", ["0", "off", "false"])
    def test_the_kill_switch_restores_the_dense_estimate(self, monkeypatch, value):
        monkeypatch.setenv(FIT_SWITCH, value)
        assert _compute_mib(_mini(), NATIVE) == pytest.approx(_dense_mib(NATIVE))

    def test_llama_cpps_own_kill_switch_restores_it_too(self, monkeypatch):
        monkeypatch.setenv(GGML_KILL, "0")
        assert _compute_mib(_mini(), NATIVE) == pytest.approx(_dense_mib(NATIVE))

    def test_a_metal_build_without_626_keeps_the_dense_estimate(self):
        assert _compute_mib(_mini(metal_indexed = False), NATIVE) == pytest.approx(_dense_mib(NATIVE))

    def test_flash_attention_off_keeps_the_dense_estimate(self):
        dense_no_fa = 512 * (4 + 8 * 24 + 4 + 24 * 4) * NATIVE / MIB
        assert _compute_mib(_mini(), NATIVE, flash_attn = False) == pytest.approx(dense_no_fa)

    @pytest.mark.parametrize("backend", ["vulkan", "sycl"])
    def test_other_dense_backends_are_unchanged(self, backend):
        assert _compute_mib(_mini(backend = backend), NATIVE) == pytest.approx(_dense_mib(NATIVE))

    @pytest.mark.parametrize("has_626", [True, False])
    def test_an_unprobed_backend_reads_the_metal_library_once(self, monkeypatch, has_626):
        calls = []

        def probe(binary = None):
            calls.append(binary)
            return has_626

        monkeypatch.setattr(llama_cpp, "_metal_build_has_indexed_bias_fa", probe)
        b = _mini()
        b._inkling2_metal_indexed = None
        expected = MEASURED_COMPUTE_MIB[NATIVE] if has_626 else _dense_mib(NATIVE)
        assert _compute_mib(b, NATIVE) == pytest.approx(expected, rel = 0.12)
        assert _compute_mib(b, NATIVE) == pytest.approx(expected, rel = 0.12)
        assert len(calls) == 1


class _InklingPlanned(LlamaCppBackend):
    """The guard harness zeroes the compute buffer; keep Inkling-2-Mini's real one."""

    _shape: LlamaCppBackend

    @property
    def _compute_buffer_ctx_bytes(self):
        return self._shape._compute_buffer_ctx_bytes

    @_compute_buffer_ctx_bytes.setter
    def _compute_buffer_ctx_bytes(self, _value):
        pass


def _plan(
    tmp_path,
    monkeypatch,
    n_ctx,
    *,
    budget,
    wired,
    dspark = True,
):
    b = _InklingPlanned()
    b._shape = _mini()
    return _guard._launch(
        tmp_path,
        monkeypatch,
        n_ctx = n_ctx,
        backend = b,
        real_fit = True,
        budget_bytes = budget,
        wired_bytes = wired,
        weights_bytes = WEIGHTS + KV_FIXED + (DSPARK if dspark else 0),
        kv_per_token = KV_PER_TOKEN + (DSPARK_PER_TOKEN if dspark else 0),
        native = NATIVE,
    )


def _refused(tmp_path, monkeypatch, n_ctx, **kw):
    try:
        captured = _plan(tmp_path, monkeypatch, n_ctx, **kw)
    except RuntimeError as exc:
        assert "unified memory" in str(exc)
        named = re.search(r"largest that fits is ([\d,]+)", str(exc))
        return int(named.group(1).replace(",", "")) if named else 0
    assert _guard._ctx_values(captured["cmd"])[-1] == str(n_ctx)
    return None


class TestM5Max128Replay:
    @pytest.mark.parametrize("n_ctx", [786432, 1048576])
    def test_the_served_contexts_are_admitted(self, tmp_path, monkeypatch, n_ctx):
        assert _refused(tmp_path, monkeypatch, n_ctx, budget = BUDGET_128, wired = WIRED_128) is None

    def test_1m_is_priced_under_the_unified_budget(self, tmp_path, monkeypatch):
        captured = _plan(tmp_path, monkeypatch, NATIVE, budget = BUDGET_128, wired = WIRED_128)
        # No "loading anyway" warning: the full window sits under the 85% budget with 2 GiB to spare.
        assert not captured["backend"].last_load_warning
        priced = (
            WEIGHTS + KV_FIXED + DSPARK + (KV_PER_TOKEN + DSPARK_PER_TOKEN) * NATIVE
        ) / MIB + _compute_mib(_mini(), NATIVE)
        assert priced + 2048 <= BUDGET_128 / MIB

    @pytest.mark.parametrize("value", ["0", "off"])
    def test_the_kill_switch_refuses_as_before(self, tmp_path, monkeypatch, value):
        monkeypatch.setenv(FIT_SWITCH, value)
        ceiling = _refused(tmp_path, monkeypatch, NATIVE, budget = BUDGET_128, wired = WIRED_128)
        # The Mac's refusal named 646,144.
        assert ceiling == 646144


class TestSmallerMacs:
    @pytest.mark.parametrize("n_ctx", [786432, 1048576])
    def test_a_64gb_mac_still_refuses(self, tmp_path, monkeypatch, n_ctx):
        # Under-charge the drafter (none) so the refusal stands on the target alone.
        ceiling = _refused(
            tmp_path, monkeypatch, n_ctx, budget = BUDGET_64, wired = WIRED_64, dspark = False
        )
        assert ceiling is not None and ceiling < 786432

    def test_what_a_64gb_mac_admits_still_covers_the_measured_rate(self, tmp_path, monkeypatch):
        ceiling = _refused(tmp_path, monkeypatch, NATIVE, budget = BUDGET_64, wired = WIRED_64)
        # Price the admitted ceiling at the measured 1M compute rate scaled down, plus 2 GiB free.
        measured_rate = MEASURED_COMPUTE_MIB[NATIVE] / NATIVE
        need = (
            WEIGHTS + KV_FIXED + DSPARK + (KV_PER_TOKEN + DSPARK_PER_TOKEN) * ceiling
        ) / MIB + measured_rate * ceiling
        assert need + 2048 <= WIRED_64 / MIB

    # Below 36 GB the weights alone pass the wired limit, which this guard leaves to the others.
    @pytest.mark.parametrize("ram_gb", [36, 48])
    def test_smaller_macs_refuse_786k(self, tmp_path, monkeypatch, ram_gb):
        ws = int(ram_gb * 1024 * 0.75)
        assert (
            _refused(
                tmp_path,
                monkeypatch,
                786432,
                budget = int(ws * 0.85) * MIB,
                wired = ws * MIB,
                dspark = False,
            )
            is not None
        )
