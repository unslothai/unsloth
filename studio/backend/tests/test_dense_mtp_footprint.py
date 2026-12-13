# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A dense / hybrid in-file MTP head on an rs_replay arch prices no rollback copies; UNSLOTH_MTP_ROLLBACK_RESERVE=on restores them."""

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
    assert max(old) - max(charged) == rollback


def test_a_snapshot_rollback_arch_keeps_its_rollback_copies(tmp_path, monkeypatch):
    backend, charged = _embedded_mtp_reserve(tmp_path / "now", monkeypatch, arch = "nemotron_h")
    _backend, old = _embedded_mtp_reserve(tmp_path / "on", monkeypatch, env = "on", arch = "nemotron_h")
    assert charged == old


def test_the_small_spill_share_sits_between_the_measured_points():
    assert 0.042 <= lc._SMALL_SPILL_MTP_FRAC < 0.079
