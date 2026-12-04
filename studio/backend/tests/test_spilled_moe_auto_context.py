# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Auto context of a MoE whose routed experts spill to host RAM: sized on the weights that stay on the GPU, not the
fixed offload floor."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_llama_cpp_placement as placement  # noqa: E402, I001
from test_llama_cpp_placement import (  # noqa: F401, E402 -- fixtures by name
    _discrete_linux_host,
    _moe_cache_host,
    _pinned_host_ram,
)

import core.inference.llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

MIB = 1024**2
GIB = 1024**3


def test_the_spilled_moe_context_search():
    auto = lc._spilled_moe_auto_ctx
    kv = lambda c: c * 30_000
    # Nothing beyond the floor qualifies when the dense weights take the card.
    assert auto(8192, 1 << 20, 10 * GIB, 10 * GIB, kv, kv) == 8192
    # The share binds first: a quarter of 24 GiB at 30 kB per cell.
    ctx = auto(8192, 1 << 20, 24 * GIB, 4 * GIB, kv, kv)
    assert ctx % 256 == 0 and kv(ctx) <= 6 * GIB < kv(ctx + 256)
    # Then the budget: dense weights leave less than the share.
    ctx = auto(8192, 1 << 20, 24 * GIB, 21 * GIB, kv, kv)
    assert 4 * GIB + kv(ctx) <= 24 * GIB + 1 and 21 * GIB + kv(ctx) <= 24 * GIB < 21 * GIB + kv(
        ctx + 256
    )
    # Never past the ceiling, never below the floor.
    assert auto(8192, 65536, 80 * GIB, 1 * GIB, kv, kv) == 65536
    assert auto(8192, 4096, 80 * GIB, 1 * GIB, kv, kv) == 8192


_TABLE_TENSORS = {
    "per_layer_token_embd.weight": int(11 * GIB),
    "token_embd.weight": int(0.25 * GIB),
    "output.weight": int(0.4 * GIB),
}


def _spilled_moe(
    tmp_path,
    *,
    moe = True,
    expert_gib = 20,
    n_ctx = 0,
    kv_per_cell = 25 * 1024,
):
    """A 33 GiB MoE with an 11 GiB lookup table in host RAM, on a 24 GiB card with 64 GiB of RAM."""
    backend, gguf = placement._moe_backend(
        tmp_path, size_gib = 33, memory = [(0, 23_900, 24_576)], moe = moe
    )
    backend._context_length = 1048576
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda n, *a, **k: int(n) * kv_per_cell
    backend._available_system_memory_mib = lambda: 64 * 1024
    backend._gguf_tensor_scan = lambda _path: (
        "qwen4exp",
        dict(_TABLE_TENSORS),
        int(expert_gib * GIB) if moe else 0,
    )
    caps = dict(LlamaCppBackend.probe_server_capabilities.__func__(LlamaCppBackend, None))
    caps.update(placement._CACHE_CAPS_ON)
    backend.probe_server_capabilities = lambda _binary = None: caps
    cmd = placement._launch(backend, gguf, n_ctx = n_ctx)["cmd"]
    return backend, cmd


def _ctx(cmd):
    return int(cmd[cmd.index("-c") + 1])


def test_a_spilling_moe_gets_a_context_beyond_the_offload_floor(tmp_path, _moe_cache_host):
    backend, cmd = _spilled_moe(tmp_path)

    assert cmd[cmd.index("--fit") + 1] == "on", cmd
    ctx = _ctx(cmd)
    assert lc._AUTO_OFFLOAD_CTX < ctx <= 1048576, cmd
    # The context's own bytes stay within its share of the card.
    assert ctx * 25 * 1024 <= lc._SPILLED_MOE_CTX_SHARE * 24_576 * MIB


@pytest.mark.parametrize(
    "kwargs",
    [dict(moe = False), dict(expert_gib = 0)],
    ids = ["dense", "experts_unpriced"],
)
def test_the_offload_floor_stays_elsewhere(tmp_path, _moe_cache_host, kwargs):
    _backend, cmd = _spilled_moe(tmp_path, **kwargs)
    assert _ctx(cmd) == lc._AUTO_OFFLOAD_CTX, cmd


def test_an_explicit_context_is_kept(tmp_path, _moe_cache_host):
    _backend, cmd = _spilled_moe(tmp_path, n_ctx = 16384)
    assert _ctx(cmd) == 16384, cmd


def test_the_share_is_one_constant(tmp_path, _moe_cache_host, monkeypatch):
    _, wide = _spilled_moe(tmp_path)
    monkeypatch.setattr(lc, "_SPILLED_MOE_CTX_SHARE", lc._SPILLED_MOE_CTX_SHARE / 2)
    _, narrow = _spilled_moe(tmp_path)
    assert lc._AUTO_OFFLOAD_CTX < _ctx(narrow) < _ctx(wide)
