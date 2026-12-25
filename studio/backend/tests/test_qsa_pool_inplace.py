# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen4 with one indexer key per KV cell: only the measured 24 GB launch turns the saving into context."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import _launch_plan_harness as H  # noqa: E402
import core.inference.llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

_ENV = "LLAMA_QSA_POOL_INPLACE"
_FIX = "LLAMA_QSA_POOL_PAD_RESUME"
_COMPACT = "LLAMA_QSA_COMPACT_INDEXER"
_FLOOR = "LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB"
_SWITCH = "UNSLOTH_QWEN4_QSA_POOL_INPLACE"
_Q4 = "/m/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"


@pytest.fixture
def _card24(monkeypatch):
    """A build that reads every switch but ``unread``, on x86-64 Linux with CUDA."""

    def ask(
        unread = None,
        linux = True,
        model = _Q4,
        gpus = ((0, 24163),),
        backends = ("cuda", "cpu"),
        **env,
    ):
        monkeypatch.setattr(lc, "_x86_64_linux", lambda: linux)
        monkeypatch.setattr(lc, "_llama_lib_dir", lambda b: b)
        monkeypatch.setattr(lc, "_lib_reads_env", lambda d, g, name: name != unread)
        return lc._card24_one_key("/x/llama-server", backends, model, gpus, env)

    return ask


def test_the_measured_card_and_build_may_keep_one_key(_card24):
    assert _card24() is True


@pytest.mark.parametrize(
    "case",
    [
        dict(linux = False),
        dict(gpus = ((0, 15900),)),
        dict(gpus = ((0, 32100),)),
        dict(gpus = ((0, 24163), (1, 24163))),
        dict(gpus = ()),
        dict(backends = ("hip", "cpu")),
        dict(backends = ("vulkan", "cpu")),
        dict(model = _Q4.replace("Q4_K_XL", "IQ3_XXS")),
        dict(model = None),
        {_SWITCH: "off"},
        {_ENV: "0"},
        {_ENV: "1"},
        {_FIX: "0"},
        # Without the compact indexer or the floor the longer context left 245 MiB free.
        dict(UNSLOTH_QWEN4_QSA_COMPACT = "off"),
        {_COMPACT: "0"},
        {_FLOOR: "128"},
        dict(UNSLOTH_MEASURED_RESERVE = "0"),
        dict(LLAMA_ARG_FIT_TARGET = "512"),
        dict(UNSLOTH_DFLASH_CACHE_FIT_TARGET_MIB = "1024"),
        dict(unread = _ENV),
        # Without this fix writing slows down in a long chat.
        dict(unread = _FIX),
        dict(unread = "LLAMA_QSA_COMPACT_ALLFIT"),
        dict(unread = _FLOOR),
    ],
)
def test_every_other_card_build_or_switch_keeps_two_keys(_card24, case):
    assert _card24(**case) is False


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_only_the_measured_launch_gets_more_context(tmp_path):
    """Each launch against the same one with the change turned off."""

    def card(free, **more):
        return dict(free_mib = free, **more)

    longer = {
        "desktop": card(23851),
        "headless": card(24163),
        # The longer context, priced without the compact indexer, once cost these the 2048 micro-batch and its reserve.
        "free24228": card(24228),
        "one_slot": card(23576, n_parallel = 1),
    }
    same = {
        "q8_kv": card(22900),
        "four_slots_auto": card(24400),
        # f16 holds 131,072 tokens here: the saving must not step it to a q8_0 cache.
        "four_slots": card(23576, n_parallel = 4),
        "six_slots": card(23576, n_parallel = 6),
        # Without the drafter Auto plans four slots here: compared at today's price, as before.
        "drafter_edge": card(24244),
        "weak_link": card(23576, width = 2),
        "batch": card(24163, n_batch = 2048),
        "context": card(24163, ctx = 160000),
        "asked": card(24163, env = {_ENV: "1"}),
    }
    cells = [f"cuda-linux|qwen4_35b_a3b_q4kxl|v24|g4|r64|{p}" for p in (*longer, *same)]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    now, off = H.plan_variants(
        tmp_path,
        [(cells, {}, release), (cells, {_SWITCH: "off"}, release)],
        {**H.PROFILES, **longer, **same},
    )
    got = {}
    for cell in cells:
        (a, _, argv), (b, _, before) = now[cell], off[cell]
        env, env_before = a["env_added"], {**b["env_added"]}
        env_before.pop(_SWITCH, None)
        ctx, ctx_before = (int(H.flag(x, "-c")) for x in (argv, before))
        if ctx != ctx_before:
            assert 1.07 < ctx / ctx_before < 1.12, cell
            assert env_before[_FLOOR] == "448", cell
            env_before |= {_ENV: "1", _COMPACT: "1", _FLOOR: "320"}
            before[before.index("-c") + 1] = str(ctx)
        assert (argv, env) == (before, env_before), cell
        got[cell.rsplit("|", 1)[1]] = ctx > ctx_before
    assert got == {**dict.fromkeys(longer, True), **dict.fromkeys(same, False)}


def _backend(
    inplace,
    arch = "qwen4exp",
    ratios = None,
):
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    backend._architecture = arch
    backend._indexer_key_length = 128
    backend._compress_ratios = [0, 0, 0, 4] * 10 + [4] if ratios is None else ratios
    backend._qsa_pool_inplace = inplace
    return backend


def test_the_price_halves_only_for_qwen4_blocks_llama_cpp_packs():
    pair = _backend(False)._indexer_kv_bytes_per_cell(10, 2.0)
    assert pair == 10 * 128 * 2 * 2.0
    assert _backend(True)._indexer_kv_bytes_per_cell(10, 2.0) == pair / 2
    assert _backend(True, ratios = 4)._indexer_kv_bytes_per_cell(10, 2.0) == pair / 2
    assert _backend(True, ratios = [0, 16])._indexer_kv_bytes_per_cell(10, 2.0) == pair
    assert _backend(True, arch = "nemochonk")._indexer_kv_bytes_per_cell(10, 2.0) == pair
    # No block compression: one key per cell either way.
    assert _backend(True, ratios = [0, 0])._indexer_kv_bytes_per_cell(10, 2.0) == pair / 2


@pytest.mark.parametrize("once", [False, True])
def test_one_key_shrinks_the_cache_and_not_the_compute_buffer(monkeypatch, once):
    """llama.cpp, 197,376 cells, two slots: cache 512 -> 256 MiB."""
    monkeypatch.setattr(lc, "_qsa_pool_reserve_unshared", lambda *a: once)
    pair, one = _backend(False), _backend(True)
    cache = pair._indexer_kv_bytes_per_cell(10, 1.0625)
    assert cache * 197376 / 2**20 == pytest.approx(512, abs = 0.02)
    assert one._indexer_kv_bytes_per_cell(10, 1.0625) == cache / 2
    scratch = [b._qsa_compute_bytes_per_cell(1024, n_parallel = 2) for b in (pair, one)]
    assert scratch[0] == scratch[1]
