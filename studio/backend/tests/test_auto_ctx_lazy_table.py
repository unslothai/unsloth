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

import core.inference.llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

GIB = 1024**3
_REAL_KV_PROBE = lc._kv_host_fallback_available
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
    monkeypatch.delenv("LLAMA_KV_HOST_FALLBACK", raising = False)
    monkeypatch.setattr(LlamaCppBackend, "_INTEGRATED_CUDA_IDS", {})
    # A llama.cpp with #502 (Vulkan K/V host fallback) unless a test says otherwise.
    monkeypatch.setattr(lc, "_kv_host_fallback_available", lambda _binary, env = None: True)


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


def _no_kv_host_fallback(monkeypatch):
    # The shipped b13171-mix-b01aa90 build: no LLAMA_KV_HOST_FALLBACK in libllama.
    monkeypatch.setattr(lc, "_kv_host_fallback_available", lambda _binary, env = None: False)


def test_vulkan_without_the_kv_host_fallback_keeps_the_old_context(tmp_path, monkeypatch):
    # Without llama.cpp#502 a 1M x4 Vulkan plan puts a K cache layer past one 4 GiB SET_ROWS and the
    # load falls to the CPU, so the Vulkan plan stays where it was.
    _no_kv_host_fallback(monkeypatch)
    ctx, _backend = _auto_ctx(tmp_path, **GFX1151)
    assert ctx == 8192


def test_integrated_cuda_does_not_need_the_kv_host_fallback(tmp_path, monkeypatch):
    _no_kv_host_fallback(monkeypatch)
    ctx, _backend = _auto_ctx(tmp_path, **SPARK)
    assert ctx >= 32768, ctx


def _fake_server(tmp_path, payload: bytes) -> str:
    server = tmp_path / "llama-server"
    server.write_bytes(b"\x7fELF" + payload)
    return str(server)


def test_the_marker_is_read_from_the_build(tmp_path):
    marked = tmp_path / "with"
    plain = tmp_path / "without"
    marked.mkdir()
    plain.mkdir()
    with_502 = _fake_server(marked, b"\0LLAMA_KV_HOST_FALLBACK\0")
    without = _fake_server(plain, b"\0LLAMA_MOE_CACHE_PROMPT_REUSE\0")
    real = _REAL_KV_PROBE
    assert real(with_502, env = {}) is True
    assert real(without, env = {}) is False
    assert real(None, env = {}) is False
    # llama.cpp reads LLAMA_KV_HOST_FALLBACK with atoi: 0 turns the fallback off, so the load would abort.
    assert real(with_502, env = {"LLAMA_KV_HOST_FALLBACK": "0"}) is False
    assert real(with_502, env = {"LLAMA_KV_HOST_FALLBACK": "1"}) is True
    # A shared-library build carries it in libllama beside the server.
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "libllama.so").write_bytes(b"\x7fELF\0LLAMA_KV_HOST_FALLBACK\0")
    assert real(_fake_server(shared, b"\0libllama.so\0"), env = {}) is True


@pytest.mark.parametrize(
    "payload, want_old",
    [(b"\0LLAMA_KV_HOST_FALLBACK\0", False), (b"\0", True)],
    ids = ["502", "b13171"],
)
def test_vulkan_plan_follows_the_marker_in_the_build(tmp_path, monkeypatch, payload, want_old):
    real = _REAL_KV_PROBE
    build = tmp_path / "build"
    build.mkdir()
    server = _fake_server(build, payload)
    seen = []

    def _probe(binary, env = None):
        seen.append(binary)
        return real(server, env = env)

    monkeypatch.setattr(lc, "_kv_host_fallback_available", _probe)
    ctx, _backend = _auto_ctx(tmp_path, **GFX1151)
    assert seen, "the Vulkan plan never asked for the #502 marker"
    assert (ctx == 8192) is want_old, ctx
