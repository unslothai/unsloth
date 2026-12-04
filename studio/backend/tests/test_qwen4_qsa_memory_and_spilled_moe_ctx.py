# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen4 (qwen4exp) memory pricing: the QSA indexer cache and scratch, the standalone MTP head, and the Auto context
of a MoE whose routed experts spill to host RAM.

Cache sizes follow llama.cpp's layout (llama-memory-hybrid-idx.cpp) at 4 unified slots, f16 KV, flash attention on;
the compute-scratch rates are llama-server's sched_reserve lines for a Qwen4 GGUF on CUDA."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_llama_cpp_placement as placement  # noqa: E402, I001
from test_kv_cache_estimation import _make_gguf_bytes  # noqa: E402
from test_llama_cpp_placement import (  # noqa: F401, E402 -- fixtures by name
    _discrete_linux_host,
    _moe_cache_host,
    _pinned_host_ram,
)

import core.inference.llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

MIB = 1024**2
GIB = 1024**3

# The Qwen4 MoE config defaults of huggingface/transformers#51678: 3 Gated DeltaNet layers per QSA layer, 2 KV heads of
# 256, a 256-wide indexer key; the MTP head file repeats the trunk's block_count plus its one NextN block.
QWEN4 = {
    "block_count": 40,
    "context_length": 1048576,
    "embedding_length": 2048,
    "attention.head_count": 16,
    "attention.head_count_kv": 2,
    "attention.key_length": 256,
    "attention.value_length": 256,
    "attention.indexer.head_count": 4,
    "attention.indexer.key_length": 256,
    "full_attention_interval": 4,
    "expert_count": 512,
    "expert_used_count": 10,
    "ssm.inner_size": 4096,
    "ssm.state_size": 128,
    "ssm.group_count": 16,
    "ssm.conv_kernel": 4,
}


def _gguf(tmp_path, name, arch, fields):
    kv = {"general.architecture": arch, **{f"{arch}.{k}": v for k, v in fields.items()}}
    path = tmp_path / name
    path.write_bytes(_make_gguf_bytes(arch, kv))
    return str(path)


def _backend(
    tmp_path,
    arch = "qwen4exp",
    **fields,
):
    b = LlamaCppBackend()
    b._read_gguf_metadata(_gguf(tmp_path, f"{arch}.gguf", arch, {**QWEN4, **fields}))
    return b


def _mtp_head(tmp_path):
    return _gguf(
        tmp_path, "mtp.gguf", "qwen4exp", {**QWEN4, "block_count": 41, "nextn_predict_layers": 1}
    )


def test_the_indexer_key_length_is_read(tmp_path):
    assert _backend(tmp_path)._indexer_key_length == 256


def test_the_target_kv_prices_the_qsa_indexer_cache(tmp_path):
    b = _backend(tmp_path)
    kv = b._estimate_kv_cache_bytes(262144, "f16", n_parallel = 4)
    recurrent = b._mamba_recurrent_state_bytes(4)
    # 10 QSA layers x 262144 cells: K and V of 2 x 256 at f16 (5120 MiB), then the raw and pooled indexer keys of 256
    # at f16 (2560 MiB).
    assert kv - recurrent == (5120 + 2560) * MIB
    # A quantized cache quantizes the indexer keys too.
    q8 = b._estimate_kv_cache_bytes(262144, "q8_0", n_parallel = 4) - recurrent
    assert q8 == pytest.approx((5120 + 2560) * MIB * 34 / 64, rel = 1e-6)


@pytest.mark.parametrize("arch", ["qwen35moe", "qwen3next"])
def test_other_hybrids_price_no_indexer(tmp_path, arch):
    """An indexer key length alone adds nothing outside the archs llama.cpp gives an indexer cache."""
    with_key = _backend(tmp_path, arch = arch)
    plain = LlamaCppBackend()
    plain._read_gguf_metadata(
        _gguf(
            tmp_path,
            "plain.gguf",
            arch,
            {k: v for k, v in QWEN4.items() if not k.startswith("attention.indexer")},
        )
    )
    assert with_key._estimate_kv_cache_bytes(262144, "f16", n_parallel = 4) == (
        plain._estimate_kv_cache_bytes(262144, "f16", n_parallel = 4)
    )
    assert with_key._compute_buffer_ctx_bytes(262144, 512) == plain._compute_buffer_ctx_bytes(
        262144, 512
    )


def test_a_standalone_mtp_head_prices_its_own_block_only(tmp_path):
    b = _backend(tmp_path)
    draft = b._mtp_draft_kv_bytes(262144, drafter_path = _mtp_head(tmp_path), n_parallel = 4)
    # The MTP context caches blk.40 alone: 512 MiB of K/V and 256 MiB of indexer keys.
    assert draft == (512 + 256) * MIB
    # Before, the head file's 41 blocks priced the whole trunk, about ten times this.
    assert draft * 8 < b._estimate_kv_cache_bytes(262144, "f16", n_parallel = 4)


def test_a_full_draft_model_still_prices_all_its_layers(tmp_path):
    """No NextN blocks: a separate draft model keeps every layer's cache, as before."""
    b = _backend(tmp_path)
    full = _gguf(tmp_path, "draft.gguf", "qwen4exp", QWEN4)
    assert b._mtp_draft_kv_bytes(262144, drafter_path = full, n_parallel = 4) == (
        LlamaCppBackend._draft_backend_for(b, full)._estimate_kv_cache_bytes(
            262144, "f16", n_parallel = 4
        )
    )


@pytest.mark.parametrize(
    "ub, short, long, short_mib, long_mib",
    [(512, 65536, 262144, 348, 1227), (2048, 32768, 131072, 750, 2341)],
)
def test_the_context_scratch_covers_the_indexer_scores(
    tmp_path, ub, short, long, short_mib, long_mib
):
    """sched_reserve grows ~9 bytes per cell and micro-batch row, not the 2 of the f16 mask alone."""
    b = _backend(tmp_path)
    measured = (long_mib - short_mib) * MIB / (long - short)
    estimated = (b._compute_buffer_ctx_bytes(long, ub) - b._compute_buffer_ctx_bytes(short, ub)) / (
        long - short
    )
    assert measured <= estimated <= measured * 1.25


def test_the_drafter_scratch_scores_the_context_too(tmp_path):
    b = _backend(tmp_path)
    head = _mtp_head(tmp_path)
    short = b._mtp_draft_compute_bytes(65536, drafter_path = head, n_ubatch = 512)
    long = b._mtp_draft_compute_bytes(262144, drafter_path = head, n_ubatch = 512)
    # MTP sched_reserve: 284 MiB at 65536 cells, 968 MiB at 262144.
    assert (long - short) >= (968 - 284) * MIB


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


_QWEN4_TENSORS = {
    "per_layer_token_embd.weight": int(10.73 * GIB),
    "token_embd.weight": int(0.27 * GIB),
    "output.weight": int(0.39 * GIB),
}


def _spilled_qwen4(
    tmp_path,
    *,
    moe = True,
    expert_gib = 19.9,
    n_ctx = 0,
    kv_per_cell = 25 * 1024,
):
    """Q4_K_XL-sized Qwen4 (33.2 GiB, a 10.7 GiB table in host RAM) on a 24 GiB card with 64 GiB of RAM."""
    backend, gguf = placement._moe_backend(
        tmp_path, size_gib = 33.2, memory = [(0, 23_900, 24_576)], moe = moe
    )
    backend._context_length = 1048576
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda n, *a, **k: int(n) * kv_per_cell
    backend._available_system_memory_mib = lambda: 64 * 1024
    backend._gguf_tensor_scan = lambda _path: (
        "qwen4exp",
        dict(_QWEN4_TENSORS),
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
    backend, cmd = _spilled_qwen4(tmp_path)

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
    _backend, cmd = _spilled_qwen4(tmp_path, **kwargs)
    assert _ctx(cmd) == lc._AUTO_OFFLOAD_CTX, cmd


def test_an_explicit_context_is_kept(tmp_path, _moe_cache_host):
    _backend, cmd = _spilled_qwen4(tmp_path, n_ctx = 16384)
    assert _ctx(cmd) == 16384, cmd


def test_the_share_is_one_constant(tmp_path, _moe_cache_host, monkeypatch):
    _, wide = _spilled_qwen4(tmp_path)
    monkeypatch.setattr(lc, "_SPILLED_MOE_CTX_SHARE", lc._SPILLED_MOE_CTX_SHARE / 2)
    _, narrow = _spilled_qwen4(tmp_path)
    assert lc._AUTO_OFFLOAD_CTX < _ctx(narrow) < _ctx(wide)
