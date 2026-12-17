# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""DeepSeek-V4.1 Auto sizing from measured llama.cpp coefficients, and the unified-memory margin.

Measured (llama.cpp, DSV4.1 graph, -fa on, --kv-unified, 1040768 context, ub 512):
  compute buffer 5884 MiB at -np 1 and 11985 MiB at -np 4 (CPU sweep); 11997 MiB on CUDA0 for the
  real UD-IQ1_S at 4 slots (RTX 3090); ub 64 at -np 1: 2515 MiB. So compute ~ n_ctx * (2049 B per
  stream + 7.58 B per ubatch token).
  compressed KV (CSA + HCA) 1270 + 1270 MiB per stream on the sweep model; 7623.75 + 5082.5 MiB for
  4 streams on the real model (about 3.35 GB, 3200 B per token, per stream).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_llama_cpp_placement as placement  # noqa: E402

from core.inference import llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

GIB = 1024**3
MIB = 1024**2
CTX_1M = 1_040_768
# Real UD-IQ1_S, 4 streams: CSA 7623.75 + HCA 5082.5 MiB over 1040768 cells.
KV_BYTES_PER_TOK_PER_STREAM = (7623.75 + 5082.5) * MIB / 4 / CTX_1M
_NAMED = {
    "per_layer_token_embd.weight": int(103.0 * GIB),
    "token_embd.weight": int(0.51 * GIB),
    "output.weight": int(0.51 * GIB),
}
EXPERTS = int(106 * GIB)
MODEL = int(217.0 * GIB)
GFX1151 = dict(vulkan = True, memory = [(0, 101_668, 0)], ram_gib = 120, integrated_cuda = False)
SPARK = dict(vulkan = False, memory = [(0, 50_225, 65_536)], ram_gib = 64, integrated_cuda = True)
SMALL_SPARK = dict(vulkan = False, memory = [(0, 24_000, 65_536)], ram_gib = 64, integrated_cuda = True)


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    for k in (
        "UNSLOTH_AUTO_CTX_EXCLUDE_LAZY",
        "UNSLOTH_UNIFIED_FIT_MARGIN_MIB",
        "UNSLOTH_DSV41_STREAM_COMPUTE",
    ):
        monkeypatch.delenv(k, raising = False)
    monkeypatch.setattr(LlamaCppBackend, "_INTEGRATED_CUDA_IDS", {})
    # The gfx1151 replays ran on a llama.cpp with #502 (Vulkan K/V host fallback).
    monkeypatch.setattr(lc, "_kv_host_fallback_available", lambda _binary, env = None: True)


def _dsv41(backend):
    backend._architecture = "deepseek41"
    backend._embedding_length = 4096
    return backend


def _compute_mib(
    n_ctx,
    n_parallel,
    ub = 512,
):
    b = _dsv41(LlamaCppBackend.__new__(LlamaCppBackend))
    return b._compute_buffer_ctx_bytes(n_ctx, ub, n_parallel = n_parallel) / MIB


def test_compute_covers_the_measured_four_slot_buffer():
    # 11997 MiB measured on the 3090 and 11985 MiB on the sweep, at 1M and 4 slots.
    assert _compute_mib(CTX_1M, 4) >= 11997
    # Not wildly above it either: within the 2 GiB flat plus 5% headroom.
    assert _compute_mib(CTX_1M, 4) <= 11997 * 1.05 + 2048 + 64


def test_compute_grows_with_the_streams():
    four, eight = _compute_mib(CTX_1M, 4), _compute_mib(CTX_1M, 8)
    # Each extra stream adds 2049 B per token: about 2 GiB per slot at 1M.
    assert eight - four >= 4 * 2049 * CTX_1M / MIB


def test_one_slot_keeps_the_measured_chord():
    # The chord was measured at the default slots; one slot never prices below it.
    b = _dsv41(LlamaCppBackend.__new__(LlamaCppBackend))
    chord = b._DSV41_CTX_COMPUTE_FLAT_BYTES + b._DSV41_CTX_COMPUTE_BYTES_PER_TOK * CTX_1M
    assert b._compute_buffer_ctx_bytes(CTX_1M, 512, n_parallel = 1) == int(chord)


def test_stream_compute_kill_switch(monkeypatch):
    monkeypatch.setenv("UNSLOTH_DSV41_STREAM_COMPUTE", "0")
    assert _compute_mib(CTX_1M, 4) == _compute_mib(CTX_1M, 1)


@pytest.mark.parametrize(
    "pool, want",
    [
        (101_668, 2048.0),
        (65_536, 2048.0),
        (204_800, 4096.0),
        (0, 2048.0),
        (24_576, 1024.0),
        (16_384, 1024.0),
        (8_192, 819.2),
    ],
)
def test_unified_margin_tiers(pool, want):
    assert lc._unified_fit_margin_mib(pool, env = {}) == want


def test_unified_margin_knob():
    assert (
        lc._unified_fit_margin_mib(101_668, env = {"UNSLOTH_UNIFIED_FIT_MARGIN_MIB": "4096"}) == 4096
    )
    assert lc._unified_fit_margin_mib(101_668, env = {"UNSLOTH_UNIFIED_FIT_MARGIN_MIB": "0"}) == 0


def _auto(
    tmp_path,
    *,
    vulkan,
    memory,
    ram_gib,
    integrated_cuda,
    n_ctx = 0,
    mmproj_bytes = 0,
    drafter = False,
):
    if integrated_cuda:
        LlamaCppBackend._INTEGRATED_CUDA_IDS[LlamaCppBackend._integrated_cuda_mask_key()] = {0}
    backend, gguf = placement._backend(tmp_path, vulkan = vulkan, memory = memory)
    _dsv41(backend)
    backend._get_gguf_size_bytes = lambda p: (
        DRAFT if "dspark" in str(p) else MODEL if "model" in str(p) else 1024
    )
    backend._n_layers = 43
    backend._n_experts = 256
    backend._leading_dense_block_count = 0
    backend._supports_reasoning = True
    backend._can_estimate_kv = lambda: True

    def kv(
        n_ctx,
        *a,
        n_parallel = 1,
        **k,
    ):
        return int(n_ctx * KV_BYTES_PER_TOK_PER_STREAM * max(1, int(n_parallel or 1)))

    backend._estimate_kv_cache_bytes = kv
    backend._context_length = 1048576
    backend._available_system_memory_mib = lambda: int(ram_gib * 1024)
    backend._gguf_tensor_scan = lambda _p: ("deepseek41", dict(_NAMED), EXPERTS)
    caps = dict(LlamaCppBackend.probe_server_capabilities.__func__(LlamaCppBackend, None))
    caps.update(placement._CACHE_CAPS_ON)
    caps.update(supports_lazy_mode = True, lazy_mode_flag = "--lazy-mode")
    caps.update(supports_fit_target = True, supports_fit_ctx = True)
    if drafter:
        caps.update(supports_dspark = True, supports_kv_unified = True)
        caps.setdefault("spec_draft_n_max_flag", "--spec-draft-n-max")
    backend.probe_server_capabilities = lambda _b = None: caps
    if mmproj_bytes:
        mmproj = tmp_path / "mmproj-F16.gguf"
        mmproj.write_bytes(b"GGUF")
        backend._resolve_launch_mmproj_path = lambda **kwargs: str(mmproj)
        backend._mmproj_vram_bytes = lambda _path: mmproj_bytes
    kw = {}
    if drafter:
        path = tmp_path / "dspark-model-Q8_0.gguf"
        path.write_bytes(b"draft")
        kw = dict(speculative_type = "dspark", dspark_draft_path = str(path))
    cmd = placement._launch(backend, gguf, n_ctx = n_ctx, **kw)["cmd"]
    return cmd, backend


def _flag(
    cmd,
    name,
    default = None,
):
    return cmd[cmd.index(name) + 1] if name in cmd else default


@pytest.mark.parametrize(
    "box",
    [GFX1151, SPARK, SMALL_SPARK],
    ids = ["gfx1151-vulkan-igpu", "spark-integrated-cuda", "spark-24g-free"],
)
def test_auto_context_fits_measured_kv_and_compute_with_the_margin(tmp_path, box):
    cmd, backend = _auto(tmp_path, **box)
    ctx = int(_flag(cmd, "-c"))
    slots = int(_flag(cmd, "--parallel", "1"))
    free = box["memory"][0][1]
    pool = box["memory"][0][2] or free
    margin = lc._unified_fit_margin_mib(pool, env = {})
    dense = MODEL - EXPERTS - _NAMED["per_layer_token_embd.weight"]
    kv = KV_BYTES_PER_TOK_PER_STREAM * ctx * slots
    compute = backend._compute_buffer_ctx_bytes(ctx, None, n_parallel = slots)
    assert ctx >= 32768, ctx
    assert (dense + kv + compute) / MIB + margin <= free, (ctx, slots)
    # The child's fitter keeps the same margin free.
    assert float(_flag(cmd, "--fit-target", "0")) >= margin


def test_margin_kill_switch_restores_the_old_fit_target(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_UNIFIED_FIT_MARGIN_MIB", "0")
    cmd, _backend = _auto(tmp_path, **GFX1151)
    assert float(_flag(cmd, "--fit-target", "0")) < 2048


def test_discrete_nvidia_keeps_its_margin(tmp_path, monkeypatch):
    # A discrete card is not a unified pool: the same launch with the knob at 0 is byte-identical.
    def run(env_value):
        if env_value is None:
            monkeypatch.delenv("UNSLOTH_UNIFIED_FIT_MARGIN_MIB", raising = False)
        else:
            monkeypatch.setenv("UNSLOTH_UNIFIED_FIT_MARGIN_MIB", env_value)
        backend, gguf = placement._backend(tmp_path, vulkan = False, memory = [(0, 22_000, 24_576)])
        cmd = list(placement._launch(backend, gguf, n_ctx = 0)["cmd"])
        cmd[cmd.index("--port") + 1] = "PORT"
        return [t for t in cmd if "llama_api_key" not in t]

    assert run(None) == run("0")


def test_an_explicit_context_is_kept(tmp_path):
    cmd, _backend = _auto(tmp_path, n_ctx = CTX_1M, **SPARK)
    assert _flag(cmd, "-c") == str(CTX_1M)


# gfx1151 (Vulkan, 128 GB): the device free is the 100 GiB GTT heap, not system RAM.
GTT_FREE_MIB = 101_668
# DSpark Q8_0 drafter as b_vast's CUDA0 breakdown measured it (7602 MiB weights + 94 MiB).
DRAFT = int(7696 * MIB)
MMPROJ = int(1291 * MIB)


@pytest.mark.parametrize("ram_gib", [120, 60], ids = ["ram-above-gtt", "ram-below-gtt"])
def test_gfx1151_plan_fits_the_gtt_heap_and_ram_with_the_margin(tmp_path, ram_gib):
    box = dict(GFX1151, ram_gib = ram_gib)
    cmd, backend = _auto(tmp_path, mmproj_bytes = MMPROJ, **box)
    ctx = int(_flag(cmd, "-c"))
    slots = int(_flag(cmd, "--parallel", "1"))
    cap = min(GTT_FREE_MIB, ram_gib * 1024)
    margin = lc._unified_fit_margin_mib(GTT_FREE_MIB, env = {})
    dense = MODEL - EXPERTS - _NAMED["per_layer_token_embd.weight"]
    kv = KV_BYTES_PER_TOK_PER_STREAM * ctx * slots
    compute = backend._compute_buffer_ctx_bytes(ctx, None, n_parallel = slots)
    projector = 0 if "--no-mmproj-offload" in cmd else MMPROJ
    assert ctx >= 32768, ctx
    assert (dense + kv + compute + projector) / MIB + margin <= cap, (ctx, slots)
    # The child's fitter reads only the GTT heap: it keeps the margin plus what RAM cannot back.
    assert float(_flag(cmd, "--fit-target", "0")) >= margin + max(0, GTT_FREE_MIB - ram_gib * 1024)


def test_ram_cap_kill_switch(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_UNIFIED_RAM_CAP", "0")
    cmd, _backend = _auto(tmp_path, **dict(GFX1151, ram_gib = 60))
    assert float(_flag(cmd, "--fit-target", "0")) < 2048 + (GTT_FREE_MIB - 60 * 1024)


def test_unreadable_ram_keeps_the_gtt_budget():
    assert lc._unified_ram_cap_mib(True, None, env = {}) is None
    assert lc._unified_ram_cap_mib(True, 0, env = {}) is None
    assert lc._unified_ram_cap_mib(False, 61440, env = {}) is None
    # Less the host-side allowance (CPU compute buffer, server), and a CPU-pinned projector.
    assert lc._unified_ram_cap_mib(True, 61440, env = {}) == 61440 - 2560
    assert lc._unified_ram_cap_mib(True, 61440, env = {}, extra_host_mib = 1547) == 61440 - 2560 - 1547
    assert lc._unified_ram_cap_mib(True, 61440, env = {"UNSLOTH_UNIFIED_HOST_SIDE_MIB": "0"}) == 61440


def test_gfx1151_gtt_replay_with_drafter_and_projector(tmp_path):
    """The gfx1151 plan input: one Vulkan device, 101668 MiB free, total 0 (the GTT heap)."""
    cmd, backend = _auto(tmp_path, mmproj_bytes = MMPROJ, drafter = True, **GFX1151)
    ctx = int(_flag(cmd, "-c"))
    slots = int(_flag(cmd, "--parallel", "1"))
    dense = MODEL - EXPERTS - _NAMED["per_layer_token_embd.weight"]
    kv = KV_BYTES_PER_TOK_PER_STREAM * ctx * slots
    compute = backend._compute_buffer_ctx_bytes(ctx, None, n_parallel = slots)
    # Counted whether or not the plan launches them: the drafter at its file size, the projector.
    total_mib = (dense + kv + compute + DRAFT + MMPROJ) / MIB
    reserve = GTT_FREE_MIB - lc._vram_usable_mib(GTT_FREE_MIB, 0, lc._CTX_FIT_VRAM_FRACTION)
    assert ctx >= 32768, ctx
    assert total_mib <= GTT_FREE_MIB - max(reserve, 2048), (ctx, slots, total_mib)
    assert _flag(cmd, "--fit-target") == "2048"
    # The drafter's reserve rides on top of the margin, the last --fit-target the child reads.
    last = [cmd[i + 1] for i, t in enumerate(cmd) if t == "--fit-target"][-1]
    assert "--model-draft" in cmd and float(last) >= 2048 + 8 * 1024
    # Classified as the shared pool: the same free on a discrete Vulkan card keeps the old margin.
    discrete = dict(GFX1151, memory = [(0, GTT_FREE_MIB, 131_072)])
    (tmp_path / "discrete").mkdir()
    cmd_d, _b = _auto(tmp_path / "discrete", mmproj_bytes = MMPROJ, drafter = True, **discrete)
    assert "2048" not in [cmd_d[i + 1] for i, t in enumerate(cmd_d) if t == "--fit-target"]
