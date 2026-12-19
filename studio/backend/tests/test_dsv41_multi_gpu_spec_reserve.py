# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""DeepSeek-V4.1-Flash + DSpark on three 16 GB A2 cards: Auto speculation keeps a per-card drafter
reserve in --fit-target even on a llama.cpp whose fit ladder sizes the drafter itself."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_dsv41_measured_auto_sizing as dsv41  # noqa: E402
import test_llama_cpp_placement as placement  # noqa: E402

from core.inference import llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

MIB = 1024**2
KILL = "UNSLOTH_FIT_LADDER_MULTI_GPU_SIDECAR_RESERVE"
# An idle headless A2: 15,356 MiB total as nvidia-smi reports it.
A2 = (15_000, 15_356)
# dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf
DRAFT = 7_976_914_912


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    for k in (
        KILL,
        "UNSLOTH_FIT_LADDER_SKIPS_SIDECAR_RESERVE",
        "LLAMA_FIT_SIDECAR_SPILL",
        "LLAMA_ARG_DEVICE",
        "LLAMA_ARG_SPLIT_MODE",
        "LLAMA_ARG_FIT_TARGET",
        "UNSLOTH_DSV41_STREAM_COMPUTE",
    ):
        monkeypatch.delenv(k, raising = False)
    monkeypatch.setattr(LlamaCppBackend, "_INTEGRATED_CUDA_IDS", {})
    monkeypatch.setattr(lc, "_kv_host_fallback_available", lambda _binary, env = None: True)
    monkeypatch.setattr(
        LlamaCppBackend, "_total_system_memory_mib", staticmethod(lambda: 528 * 1024)
    )


def _plan(
    tmp_path,
    monkeypatch,
    *,
    gpus,
    spec = "auto",
    ladder = True,
):
    tmp_path.mkdir(parents = True, exist_ok = True)
    monkeypatch.setattr(lc, "_fitter_spills_sidecars", lambda _binary: ladder)
    memory = [(i, *A2) for i in range(gpus)]
    backend, gguf = placement._backend(tmp_path, vulkan = False, memory = memory)
    dsv41._dsv41(backend)
    backend._get_gguf_size_bytes = lambda p: (
        DRAFT if "dspark" in str(p) else dsv41.MODEL if "model" in str(p) else 1024
    )
    backend._n_layers = 43
    backend._n_experts = 256
    backend._leading_dense_block_count = 0
    backend._supports_reasoning = True
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda n_ctx, *a, n_parallel = 1, **k: int(
        n_ctx * dsv41.KV_BYTES_PER_TOK_PER_STREAM * max(1, int(n_parallel or 1))
    )
    backend._context_length = 1048576
    backend._available_system_memory_mib = lambda: 512 * 1024
    backend._gguf_tensor_scan = lambda _p: ("deepseek41", dict(dsv41._NAMED), dsv41.EXPERTS)
    caps = dict(LlamaCppBackend.probe_server_capabilities.__func__(LlamaCppBackend, None))
    caps.update(placement._CACHE_CAPS_ON)
    caps.update(supports_fit_target = True, supports_fit_ctx = True)
    caps.update(supports_dspark = True, supports_kv_unified = True)
    caps.setdefault("spec_draft_n_max_flag", "--spec-draft-n-max")
    backend.probe_server_capabilities = lambda _b = None: caps
    kw = dict(n_ctx = 0, speculative_type = spec)
    if spec != "off":
        draft = tmp_path / "dspark-model-Q8_0.gguf"
        draft.write_bytes(b"draft")
        kw["dspark_draft_path"] = str(draft)
    cmd = placement._launch(backend, gguf, **kw)["cmd"]
    return list(cmd)


def _fit_targets(cmd):
    return [cmd[i + 1] for i, t in enumerate(cmd) if t == "--fit-target"]


def _no_port(cmd):
    out = list(cmd)
    if "--port" in out:
        out[out.index("--port") + 1] = "PORT"
    return [t for t in out if "api-key" not in t and "api_key" not in t]


def test_three_a2_cards_keep_a_per_card_drafter_reserve(tmp_path, monkeypatch):
    cmd = _plan(tmp_path, monkeypatch, gpus = 3)
    assert "--model-draft" in cmd and "draft-dspark" in cmd
    margins = _fit_targets(cmd)
    assert margins, cmd
    per_card = [float(m) for m in margins[-1].split(",")]
    assert len(per_card) == 3, margins
    base = min(per_card)
    floor = lc._VRAM_FLOOR_RESERVE_MIB
    # Every card keeps at least the small-card margin, and the cards together hold the whole
    # drafter on top of it, so the target cannot fill the room the drafter loads into.
    assert all(m >= floor for m in per_card), per_card
    assert sum(m - floor for m in per_card) >= DRAFT / MIB, per_card
    # No card is asked to keep more free than it has.
    assert max(per_card) < A2[0], per_card
    assert base < max(per_card)


def test_kill_switch_hands_the_drafter_to_the_ladder(tmp_path, monkeypatch):
    monkeypatch.setenv(KILL, "0")
    cmd = _plan(tmp_path, monkeypatch, gpus = 3)
    assert "--model-draft" in cmd
    assert all("," not in m for m in _fit_targets(cmd)), _fit_targets(cmd)
    assert all(float(m) < 1024 for m in _fit_targets(cmd)), _fit_targets(cmd)


def test_a_build_without_the_ladder_is_unchanged(tmp_path, monkeypatch):
    on = _no_port(_plan(tmp_path / "on", monkeypatch, gpus = 3, ladder = False))
    monkeypatch.setenv(KILL, "0")
    off = _no_port(_plan(tmp_path / "off", monkeypatch, gpus = 3, ladder = False))
    assert [t.replace(str(tmp_path / "on"), "") for t in on] == [
        t.replace(str(tmp_path / "off"), "") for t in off
    ]
    assert "," in _fit_targets(on)[-1]


@pytest.mark.parametrize("ladder", [True, False], ids = ["ladder", "no-ladder"])
def test_one_card_is_unchanged(tmp_path, monkeypatch, ladder):
    on = _no_port(_plan(tmp_path / "on", monkeypatch, gpus = 1, ladder = ladder))
    monkeypatch.setenv(KILL, "0")
    off = _no_port(_plan(tmp_path / "off", monkeypatch, gpus = 1, ladder = ladder))
    assert [t.replace(str(tmp_path / "on"), "") for t in on] == [
        t.replace(str(tmp_path / "off"), "") for t in off
    ]


def test_speculation_off_is_unchanged(tmp_path, monkeypatch):
    on = _no_port(_plan(tmp_path / "on", monkeypatch, gpus = 3, spec = "off"))
    monkeypatch.setenv(KILL, "0")
    off = _no_port(_plan(tmp_path / "off", monkeypatch, gpus = 3, spec = "off"))
    assert "--model-draft" not in on
    assert [t.replace(str(tmp_path / "on"), "") for t in on] == [
        t.replace(str(tmp_path / "off"), "") for t in off
    ]


@pytest.mark.parametrize(
    "value, want",
    [(None, True), ("1", True), ("0", False), ("off", False), ("false", False)],
)
def test_kill_switch_values(value, want):
    env = {} if value is None else {KILL: value}
    assert lc._multi_gpu_sidecar_reserve_enabled(env) is want
