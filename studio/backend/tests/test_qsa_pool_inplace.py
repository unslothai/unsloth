# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen4 with one indexer key per KV cell: only a server that reads the switch gets it, and only then is it priced."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import core.inference.llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

_ENV = "LLAMA_QSA_POOL_INPLACE"
_FIX = "LLAMA_QSA_POOL_PAD_RESUME"
_SWITCH = "UNSLOTH_QWEN4_QSA_POOL_INPLACE"


@pytest.fixture
def _lib(tmp_path, monkeypatch):
    monkeypatch.setattr(lc, "_llama_lib_dir", lambda b: tmp_path)

    def write(marker):
        names = {True: (_ENV, _FIX), "slow": (_ENV,), False: ()}[marker]
        (tmp_path / "libllama.so").write_bytes(b"x\0" + b"".join(n.encode() + b"\0" for n in names))

    return write


@pytest.mark.parametrize(
    "env, marker, backends, on",
    [
        ({}, True, {"cuda", "cpu"}, True),
        ({}, True, {"hip", "cpu"}, False),
        ({}, True, {"vulkan", "cpu"}, False),
        ({}, True, {"cpu"}, False),
        ({}, True, set(), False),
        ({}, False, {"cuda"}, False),
        # The switch without the fix for long chats: only when the user asks for it.
        ({}, "slow", {"cuda"}, False),
        ({_ENV: "1"}, "slow", {"cuda"}, True),
        ({_SWITCH: "off"}, True, {"cuda"}, False),
        ({_ENV: "0"}, True, {"cuda"}, False),
        ({_ENV: "1"}, True, {"cpu"}, True),
        ({_ENV: "1", _SWITCH: "off"}, True, {"cuda"}, True),
        # An older build ignores the variable and keeps two keys: never price it at one.
        ({_ENV: "1"}, False, {"cuda"}, False),
    ],
)
def test_the_build_the_backend_and_the_user_decide(_lib, monkeypatch, env, marker, backends, on):
    _lib(marker)
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    assert lc._qsa_pool_inplace("/x/llama-server", backends, env) is on


def test_windows_keeps_two_keys_unless_the_user_asks(_lib, monkeypatch):
    _lib(True)
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: False)
    assert lc._qsa_pool_inplace("/x/llama-server", {"cuda"}, {}) is False
    assert lc._qsa_pool_inplace("/x/llama-server", {"cuda"}, {_ENV: "1"}) is True


Q4 = "/m/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"


@pytest.fixture
def _card24(monkeypatch):
    """A build that reads every switch, on x86-64 Linux with CUDA."""
    missing = set()
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    monkeypatch.setattr(lc, "_llama_lib_dir", lambda b: b)
    monkeypatch.setattr(lc, "_lib_reads_env", lambda d, g, name: name not in missing)

    def ask(
        *unread,
        model = Q4,
        gpus = ((0, 24163),),
        backends = ("cuda", "cpu"),
        **env,
    ):
        missing.clear()
        missing.update(unread)
        return lc._card24_one_key("/x/llama-server", backends, model, gpus, env)

    return ask


def test_the_measured_24gb_launch_is_planned_with_one_key(_card24):
    assert _card24() is True
    assert _card24(gpus = ((0, 23576),)) is True


@pytest.mark.parametrize(
    "case",
    [
        dict(gpus = ((0, 15900),)),
        dict(gpus = ((0, 32100),)),
        dict(gpus = ((0, 24163), (1, 24163))),
        dict(gpus = ()),
        dict(backends = ("hip", "cpu")),
        dict(model = Q4.replace("Q4_K_XL", "IQ3_XXS")),
        dict(model = None),
        {_SWITCH: "off"},
        {_ENV: "0"},
        # Without the compact indexer or the floor the longer context left 245 MiB free.
        dict(UNSLOTH_QWEN4_QSA_COMPACT = "off"),
        dict(LLAMA_QSA_COMPACT_INDEXER = "0"),
        dict(LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB = "128"),
        dict(UNSLOTH_MEASURED_RESERVE = "0"),
        dict(LLAMA_ARG_FIT_TARGET = "512"),
        dict(UNSLOTH_DFLASH_CACHE_FIT_TARGET_MIB = "1024"),
    ],
)
def test_every_other_launch_keeps_two_keys(_card24, case):
    assert _card24(**case) is False


@pytest.mark.parametrize(
    "name",
    [_ENV, _FIX, "LLAMA_QSA_COMPACT_ALLFIT", "LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB"],
)
def test_a_build_without_one_of_the_switches_keeps_two_keys(_card24, name):
    assert _card24(name) is False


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


def test_a_fresh_backend_prices_the_pair():
    assert LlamaCppBackend()._qsa_pool_inplace is False


def test_the_saving_never_trades_a_q8_plan_for_less_context():
    """RTX 4090, UD-Q4_K_XL with vision: f16 129,024 -> 141,824 and q8_0 198,400 -> 214,016 tokens."""
    floor = lc._QWEN4_KV_F16_ENOUGH_CTX
    for inplace, f16, q8 in ((False, 129024, 198400), (True, 141824, 214016)):
        reach = {None: f16, "q8_0": q8}
        picked, _ = lc._kv_step_pick(
            reach.get, 262144, ("q8_0",), f16_enough = lc._f16_enough_ctx(floor, inplace)
        )
        assert picked == "q8_0"
    # A plan that kept f16 with the pair keeps it with one key.
    assert lc._f16_enough_ctx(floor, True) <= 1.1 * floor
    assert lc._f16_enough_ctx(floor, False) == floor


def test_the_cache_price_and_the_scratch_price_are_separate(monkeypatch):
    """One key per cell shrinks the KV cache only; pools reserved once shrink the compute buffer only.
    llama.cpp, 197,376 cells, two slots: cache 512 -> 256 MiB, compute buffer 828 -> 821 MiB."""
    monkeypatch.setattr(lc, "_qsa_pool_reserve_unshared", lambda *a: once)

    def prices(inplace):
        b = _backend(inplace)
        return b._indexer_kv_bytes_per_cell(10, 1.0625), b._qsa_compute_bytes_per_cell(
            1024, n_parallel = 2
        )

    once = False
    pair, one_key = prices(False), prices(True)
    assert pair[0] * 197376 / 2**20 == pytest.approx(511.99, abs = 0.02)
    assert one_key == (pair[0] / 2, pair[1])
    once = True
    assert prices(False)[0] == pair[0]
    assert prices(True)[0] == one_key[0]
    assert prices(True)[1] == prices(False)[1] < pair[1]
