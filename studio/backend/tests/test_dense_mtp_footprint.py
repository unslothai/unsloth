# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A dense / hybrid target of an arch llama.cpp rolls back by replay (rs_replay) allocates no rollback
copies of the recurrent state for its in-file MTP head (prebuilt b12966, Qwen3.8-27B IQ4_XS on a T4: RS
buffer 150 MiB per slot with or without MTP 2), so its reserve no longer prices them;
UNSLOTH_MTP_ROLLBACK_RESERVE=on restores them. Snapshot archs and separate drafters keep paying them."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_llama_cpp_placement import (  # noqa: E402
    _hybrid_reserve_backend,
    _recorded_mtp_reserve,
)

import core.inference.llama_cpp as lc  # noqa: E402


def _embedded_mtp_reserve(
    tmp_path,
    monkeypatch,
    env = None,
    arch = "qwen35",
):
    if env is not None:
        monkeypatch.setenv(lc._MTP_ROLLBACK_RESERVE_ENV, env)
    tmp_path.mkdir(parents = True, exist_ok = True)
    backend, gguf, _sidecar = _hybrid_reserve_backend(tmp_path)
    read = backend._read_gguf_metadata

    def read_with_arch(path):
        read(path)
        backend._architecture = arch

    backend._read_gguf_metadata = read_with_arch
    charged = _recorded_mtp_reserve(
        backend,
        gguf,
        speculative_type = "auto",
        n_ctx = 8192,
        n_parallel = 4,
        extra_args = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"],
    )
    return backend, set(charged)


def test_an_in_file_head_on_a_dense_hybrid_prices_no_rollback_copies(tmp_path, monkeypatch):
    backend, charged = _embedded_mtp_reserve(tmp_path / "now", monkeypatch)
    _backend, old = _embedded_mtp_reserve(tmp_path / "on", monkeypatch, env = "on")
    rollback = backend._mamba_recurrent_state_bytes(n_parallel = 4) * 2
    assert rollback > 0
    assert len(charged) == 1 and len(old) == 1
    # The kill switch restores exactly the rollback copies.
    assert max(old) - max(charged) == rollback


def test_a_snapshot_rollback_arch_keeps_its_rollback_copies(tmp_path, monkeypatch):
    # nemotron_h rolls back from n_rs_seq snapshots (no rs_replay in llama.cpp), so the copies stay priced.
    backend, charged = _embedded_mtp_reserve(tmp_path / "now", monkeypatch, arch = "nemotron_h")
    _backend, old = _embedded_mtp_reserve(tmp_path / "on", monkeypatch, env = "on", arch = "nemotron_h")
    assert charged == old


def test_the_small_spill_share_sits_between_the_measured_points():
    # q4_0 at 32K planned 4.2% (MTP pays), q8_0 7.9% (it does not).
    assert 0.042 <= lc._SMALL_SPILL_MTP_FRAC < 0.079
