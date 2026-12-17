# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Auto sizes a spilling MoE's context from what stays resident. DeepSeek-V4.1-Flash UD-IQ1_S (217 GB, of
which a 103 GB Engram lookup table llama.cpp reads lazily from disk) on a unified-memory GPU got an 8192
context: with no host-input discount on a shared-memory device, the whole table counted as dense weights,
so nothing was left for context (AMD gfx1151 128 GB Vulkan, RTX Spark)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_llama_cpp_placement as placement  # noqa: E402

from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

GIB = 1024**3
_NAMED = {
    "per_layer_token_embd.weight": int(103.0 * GIB),
    "token_embd.weight": int(0.51 * GIB),
    "output.weight": int(0.51 * GIB),
}
# Free MiB and RAM of the two reports: gfx1151 (Vulkan iGPU, 128 GB) and RTX Spark (integrated CUDA).
GFX1151 = dict(vulkan = True, memory = [(0, 101_668, 0)], ram_gib = 120, integrated_cuda = False)
SPARK = dict(vulkan = False, memory = [(0, 50_225, 65_536)], ram_gib = 64, integrated_cuda = True)


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    monkeypatch.delenv("UNSLOTH_AUTO_CTX_EXCLUDE_LAZY", raising = False)
    monkeypatch.setattr(LlamaCppBackend, "_INTEGRATED_CUDA_IDS", {})


def _auto_ctx(tmp_path, *, vulkan, memory, ram_gib, integrated_cuda):
    if integrated_cuda:
        LlamaCppBackend._INTEGRATED_CUDA_IDS[LlamaCppBackend._integrated_cuda_mask_key()] = {0}
    backend, gguf = placement._backend(tmp_path, vulkan = vulkan, memory = memory)
    backend._get_gguf_size_bytes = lambda p: int(217.0 * GIB) if "model" in str(p) else 1024
    backend._n_layers = 43
    backend._n_experts = 256
    backend._leading_dense_block_count = 0
    backend._supports_reasoning = True
    backend._can_estimate_kv = lambda: True
    # DeepSeek-V4.1's compressed caches: about 0.2 GB at 8K.
    backend._estimate_kv_cache_bytes = lambda n_ctx, *a, **k: int(n_ctx * 25 * 1024)
    backend._context_length = 1048576
    backend._available_system_memory_mib = lambda: int(ram_gib * 1024)
    backend._gguf_tensor_scan = lambda _p: ("deepseek41", dict(_NAMED), int(106 * GIB))
    caps = dict(LlamaCppBackend.probe_server_capabilities.__func__(LlamaCppBackend, None))
    caps.update(placement._CACHE_CAPS_ON)
    caps.update(supports_lazy_mode = True, lazy_mode_flag = "--lazy-mode")
    backend.probe_server_capabilities = lambda _b = None: caps
    cmd = placement._launch(backend, gguf, n_ctx = 0)["cmd"]
    return int(cmd[cmd.index("-c") + 1]), backend


@pytest.mark.parametrize(
    "box", [GFX1151, SPARK], ids = ["gfx1151-vulkan-igpu", "spark-integrated-cuda"]
)
def test_auto_context_is_sized_from_the_resident_part(tmp_path, box):
    ctx, backend = _auto_ctx(tmp_path, **box)
    assert ctx >= 32768, ctx
    # The context it picked still fits: KV is a small share of the unified pool.
    assert backend._estimate_kv_cache_bytes(ctx) < 0.25 * box["memory"][0][1] * 1024 * 1024


@pytest.mark.parametrize(
    "box", [GFX1151, SPARK], ids = ["gfx1151-vulkan-igpu", "spark-integrated-cuda"]
)
def test_kill_switch_restores_the_old_context(tmp_path, monkeypatch, box):
    monkeypatch.setenv("UNSLOTH_AUTO_CTX_EXCLUDE_LAZY", "0")
    ctx, _backend = _auto_ctx(tmp_path, **box)
    assert ctx == 8192


def test_an_explicit_context_is_unchanged(tmp_path):
    box = dict(GFX1151)
    backend, gguf = placement._backend(tmp_path, vulkan = True, memory = box["memory"])
    backend._get_gguf_size_bytes = lambda p: int(217.0 * GIB) if "model" in str(p) else 1024
    backend._n_layers = 43
    backend._n_experts = 256
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda n_ctx, *a, **k: int(n_ctx * 25 * 1024)
    backend._context_length = 1048576
    backend._gguf_tensor_scan = lambda _p: ("deepseek41", dict(_NAMED), int(106 * GIB))
    cmd = placement._launch(backend, gguf, n_ctx = 131072)["cmd"]
    assert cmd[cmd.index("-c") + 1] == "131072"
