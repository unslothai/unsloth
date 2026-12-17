# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LLAMA_QSA_POOL_RESERVE_UNSHARED (default on): libllama reserves a unified cache's Qwen4 QSA pool list once, not once
per slot. Studio prices the per-slot scorer scratch once when the bundled libllama reads it, unless the switch is 0."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

_ENV = "LLAMA_QSA_POOL_RESERVE_UNSHARED"


def _qwen4() -> LlamaCppBackend:
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    backend._architecture = "qwen4exp"
    backend._indexer_key_length = 128
    backend._compress_ratios = [0, 0, 0, 4] * 10 + [4]
    backend._n_layers = 41
    backend._nextn_predict_layers = 1
    return backend


def _per_slot(ub: int) -> int:
    return -(-(6 * ub + 4 * 128 + 4) // 4) + 4 + LlamaCppBackend._QSA_CTX_COMPUTE_SLACK_PER_SLOT


@pytest.fixture
def _lib(tmp_path, monkeypatch):
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"")
    monkeypatch.setattr(
        LlamaCppBackend, "_find_llama_server_binary", staticmethod(lambda **k: str(binary))
    )
    monkeypatch.setattr(lc, "_llama_lib_dir", lambda b: tmp_path)
    return tmp_path


@pytest.mark.parametrize("ub", [512, 2048])
@pytest.mark.parametrize("n_parallel", [1, 4])
def test_off_is_unchanged(_lib, monkeypatch, ub, n_parallel):
    (_lib / "libllama.so").write_bytes(b"..." + _ENV.encode() + b"\0...")
    monkeypatch.setenv(_ENV, "0")
    got = _qwen4()._qsa_compute_bytes_per_cell(ub, n_parallel = n_parallel)
    assert got == n_parallel * _per_slot(ub) + LlamaCppBackend._QSA_CTX_COMPUTE_SLACK_PER_CELL


@pytest.mark.parametrize("ub", [512, 2048])
@pytest.mark.parametrize("value", [None, "1", ""])
def test_on_prices_the_pools_once(_lib, monkeypatch, ub, value):
    (_lib / "libllama.so").write_bytes(b"..." + _ENV.encode() + b"\0...")
    if value is None:
        monkeypatch.delenv(_ENV, raising = False)
    else:
        monkeypatch.setenv(_ENV, value)
    b = _qwen4()
    one = b._qsa_compute_bytes_per_cell(ub, n_parallel = 1)
    assert b._qsa_compute_bytes_per_cell(ub, n_parallel = 4) == one
    monkeypatch.setenv(_ENV, "0")
    four = b._qsa_compute_bytes_per_cell(ub, n_parallel = 4)
    assert four - one == 3 * _per_slot(ub)
    # 1M cells x 4 slots: the saving the plan can spend (ub 512 ~2.6 GiB, ub 2048 ~9.2 GiB).
    saved_gib = (four - one) * 1048576 / 1024**3
    assert (2.5 if ub == 512 else 9.0) < saved_gib < (2.8 if ub == 512 else 9.5)


@pytest.mark.parametrize("value", ["0", " 0 "])
def test_zero_turns_it_off(_lib, monkeypatch, value):
    (_lib / "libllama.so").write_bytes(b"..." + _ENV.encode() + b"\0...")
    monkeypatch.setenv(_ENV, value)
    assert not lc._qsa_pool_reserve_unshared()


@pytest.mark.parametrize("value", [None, "1", "", "true"])
def test_default_on_when_libllama_carries_it(_lib, monkeypatch, value):
    (_lib / "libllama.so").write_bytes(b"..." + _ENV.encode() + b"\0...")
    if value is None:
        monkeypatch.delenv(_ENV, raising = False)
    else:
        monkeypatch.setenv(_ENV, value)
    assert lc._qsa_pool_reserve_unshared()


def test_a_libllama_without_the_pin_keeps_the_per_slot_price(_lib, monkeypatch):
    (_lib / "libllama.so").write_bytes(b"...LLAMA_QSA_KPOOL_REUSE\0...")
    monkeypatch.delenv(_ENV, raising = False)
    b = _qwen4()
    assert b._qsa_compute_bytes_per_cell(512, n_parallel = 4) == 4 * _per_slot(512) + (
        LlamaCppBackend._QSA_CTX_COMPUTE_SLACK_PER_CELL
    )


def test_no_binary_fails_closed(monkeypatch):
    monkeypatch.setattr(
        LlamaCppBackend, "_find_llama_server_binary", staticmethod(lambda **k: None)
    )
    monkeypatch.delenv(_ENV, raising = False)
    assert not lc._qsa_pool_reserve_unshared()


def test_non_qsa_models_stay_zero(_lib, monkeypatch):
    (_lib / "libllama.so").write_bytes(b"..." + _ENV.encode() + b"\0...")
    monkeypatch.delenv(_ENV, raising = False)
    b = _qwen4()
    b._architecture = "qwen35moe"
    assert b._qsa_compute_bytes_per_cell(512, n_parallel = 4) == 0
