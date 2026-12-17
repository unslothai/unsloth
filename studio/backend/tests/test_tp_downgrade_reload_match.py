# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A tensor-parallel launch downgraded to layer split (or manual --fit / CPU) must record the drop
and preserve the caller's requested extra_args so identical repeat requests reuse the live server
instead of reloading it on every turn."""

from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import _sidecar_fit_helpers as h  # noqa: E402
from core.inference import llama_cpp as lc  # noqa: E402

TWO_24G = ((0, 24_142, 24_576), (1, 24_142, 24_576))
ONE_SHORT = ((0, 24_142, 24_576), (1, 400, 24_576))


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("UNSLOTH_TP_DOWNGRADE_MATCH", raising = False)
    monkeypatch.delenv("UNSLOTH_TP_KEEP_EXPLICIT_CTX", raising = False)
    for key in [k for k in os.environ if k.startswith("LLAMA_ARG_")]:
        monkeypatch.delenv(key, raising = False)


def _tp_backend(
    tmp_path,
    *,
    gguf_bytes = 20 * h.GIB,
    memory = TWO_24G,
    kv_per_tok = 64 * 1024,
):
    backend, gguf = h.cards(tmp_path, memory = memory)
    backend._get_gguf_size_bytes = lambda _path: gguf_bytes
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda n_ctx, *a, **kw: int(n_ctx) * kv_per_tok
    backend._context_length = 1048576
    return backend, gguf


@pytest.mark.parametrize(
    "case, gguf_gib, memory, load_kw",
    [
        (
            "explicit-ctx-short",
            20,
            TWO_24G,
            {"n_ctx": 262144, "n_parallel": 4, "tensor_parallel": True},
        ),
        (
            "weights-over-pool",
            60,
            TWO_24G,
            {"n_ctx": 32768, "n_parallel": 2, "tensor_parallel": True},
        ),
        (
            "fewer-than-two-usable-gpus",
            12,
            ONE_SHORT,
            {"n_ctx": 32768, "n_parallel": 2, "tensor_parallel": True},
        ),
        (
            "manual-auto-fit",
            20,
            TWO_24G,
            {
                "n_ctx": 32768,
                "n_parallel": 2,
                "tensor_parallel": True,
                "gpu_memory_mode": "manual",
                "gpu_layers": -1,
            },
        ),
        (
            "manual-zero-layers",
            20,
            TWO_24G,
            {
                "n_ctx": 8192,
                "n_parallel": 1,
                "tensor_parallel": True,
                "gpu_memory_mode": "manual",
                "gpu_layers": 0,
            },
        ),
    ],
)
def test_downgraded_tensor_parallel_load_reuses_identical_repeat_intent(
    tmp_path, case, gguf_gib, memory, load_kw
):
    backend, gguf = _tp_backend(tmp_path, gguf_bytes = gguf_gib * h.GIB, memory = memory)
    cmds = h.spawns(backend, gguf, healthy = lambda _i, _cmd: True, **load_kw)
    assert cmds.loaded and len(cmds) == 1, case
    assert h.last(cmds[0], "--split-mode") != "tensor", case
    assert backend._tensor_parallel is False
    assert backend._arch_gate_dropped_tensor_parallel is True

    intent = backend._last_load_intent
    assert intent is not None and intent.tensor_parallel is True
    assert backend._runtime_matches_intent(intent, None) is True, case
    assert backend.adopt_load_intent_if_matched(intent) is True, case


@pytest.mark.parametrize(
    "load_kw",
    [
        {"n_ctx": 262144, "n_parallel": 4, "extra_args": ("--split-mode", "tensor")},
        {
            "n_ctx": 32768,
            "n_parallel": 2,
            "gpu_memory_mode": "manual",
            "gpu_layers": -1,
            "extra_args": ("--split-mode", "tensor"),
        },
        {
            "n_ctx": 8192,
            "n_parallel": 1,
            "gpu_memory_mode": "manual",
            "gpu_layers": 0,
            "extra_args": ("--split-mode", "tensor"),
        },
    ],
    ids = ["auto-explicit-ctx", "manual-fit", "manual-cpu-zero"],
)
def test_passthrough_split_mode_tensor_strips_from_child_but_matches_repeat(tmp_path, load_kw):
    backend, gguf = _tp_backend(tmp_path, gguf_bytes = 20 * h.GIB, memory = TWO_24G)
    cmds = h.spawns(backend, gguf, healthy = lambda _i, _cmd: True, **load_kw)
    assert cmds.loaded and len(cmds) == 1
    assert h.last(cmds[0], "--split-mode") != "tensor"
    assert backend.requested_extra_args == ["--split-mode", "tensor"]
    assert "--split-mode" not in (backend._extra_args or [])

    intent = backend._last_load_intent
    assert intent is not None
    assert backend._runtime_matches_intent(intent, ["--split-mode", "tensor"]) is True
    assert backend.adopt_load_intent_if_matched(intent) is True
    inherited = replace(intent, extra_args = None, extra_args_inherited = True)
    assert backend._runtime_matches_intent(inherited, backend._extra_args) is True


def test_direction_and_non_tp_loads_never_falsely_dedupe(tmp_path):
    # 1. Downgraded multi-GPU layer load still reloads when user turns Tensor Parallelism OFF.
    backend, gguf = _tp_backend(tmp_path, gguf_bytes = 20 * h.GIB, memory = TWO_24G)
    cmds = h.spawns(
        backend,
        gguf,
        healthy = lambda _i, _cmd: True,
        n_ctx = 262144,
        n_parallel = 4,
        tensor_parallel = True,
    )
    assert cmds.loaded
    intent = backend._last_load_intent
    assert backend._runtime_matches_intent(replace(intent, tensor_parallel = False), None) is False

    # 2. Plain layer load records no drop, so turning Tensor Parallelism ON reloads.
    plain_dir = tmp_path / "plain"
    plain_dir.mkdir()
    b_plain, g_plain = _tp_backend(plain_dir, gguf_bytes = 20 * h.GIB, memory = TWO_24G)
    cmds_p = h.spawns(
        b_plain,
        g_plain,
        healthy = lambda _i, _cmd: True,
        n_ctx = 32768,
        n_parallel = 2,
        tensor_parallel = False,
    )
    assert cmds_p.loaded
    assert b_plain._arch_gate_dropped_tensor_parallel is False
    assert (
        b_plain._runtime_matches_intent(
            replace(b_plain._last_load_intent, tensor_parallel = True), None
        )
        is False
    )

    # 3. Surviving TP load records no drop, and manual 2-GPU passthrough keeps requested_extra_args.
    surv_dir = tmp_path / "surv"
    surv_dir.mkdir()
    b_surv, g_surv = _tp_backend(
        surv_dir, gguf_bytes = 12 * h.GIB, memory = TWO_24G, kv_per_tok = 16 * 1024
    )
    b_surv._effective_gpu_count = lambda _ids = None: 2
    cmds_s = h.spawns(
        b_surv,
        g_surv,
        healthy = lambda _i, _cmd: True,
        n_ctx = 32768,
        n_parallel = 2,
        gpu_memory_mode = "manual",
        gpu_layers = 99,
        extra_args = ("--split-mode", "tensor"),
    )
    assert cmds_s.loaded and h.last(cmds_s[0], "--split-mode") == "tensor"
    assert b_surv._tensor_parallel is True
    assert b_surv._arch_gate_dropped_tensor_parallel is False
    assert b_surv.requested_extra_args == ["--split-mode", "tensor"]
    assert b_surv.adopt_load_intent_if_matched(b_surv._last_load_intent) is True


def test_kill_switch_restores_unrecorded_drop(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_TP_DOWNGRADE_MATCH", "0")
    backend, gguf = _tp_backend(tmp_path, gguf_bytes = 20 * h.GIB, memory = TWO_24G)
    cmds = h.spawns(
        backend,
        gguf,
        healthy = lambda _i, _cmd: True,
        n_ctx = 262144,
        n_parallel = 4,
        tensor_parallel = True,
    )
    assert cmds.loaded
    assert backend._arch_gate_dropped_tensor_parallel is False


def test_explicit_tensor_parallel_change_still_reloads(tmp_path):
    # Downgraded passthrough load: dropping the --split-mode tensor extras is a new request.
    backend, gguf = _tp_backend(tmp_path, gguf_bytes = 20 * h.GIB, memory = TWO_24G)
    cmds = h.spawns(
        backend,
        gguf,
        healthy = lambda _i, _cmd: True,
        n_ctx = 32768,
        n_parallel = 2,
        gpu_memory_mode = "manual",
        gpu_layers = -1,
        extra_args = ("--split-mode", "tensor"),
    )
    assert cmds.loaded and backend._arch_gate_dropped_tensor_parallel is True
    intent = backend._last_load_intent
    assert backend._runtime_matches_intent(intent, ["--split-mode", "tensor"]) is True
    tp_off = replace(intent, extra_args = (), tensor_parallel = False)
    assert backend._runtime_matches_intent(tp_off, []) is False
    assert backend.adopt_load_intent_if_matched(tp_off) is False

    # A surviving tensor-parallel server must reload when the user turns tensor parallelism off.
    surv_dir = tmp_path / "surv"
    surv_dir.mkdir()
    b_surv, g_surv = _tp_backend(
        surv_dir, gguf_bytes = 12 * h.GIB, memory = TWO_24G, kv_per_tok = 16 * 1024
    )
    b_surv._effective_gpu_count = lambda _ids = None: 2
    cmds_s = h.spawns(
        b_surv,
        g_surv,
        healthy = lambda _i, _cmd: True,
        n_ctx = 32768,
        n_parallel = 2,
        gpu_memory_mode = "manual",
        gpu_layers = 99,
        extra_args = ("--split-mode", "tensor"),
    )
    assert cmds_s.loaded and b_surv._tensor_parallel is True
    s_intent = b_surv._last_load_intent
    s_off = replace(s_intent, extra_args = (), tensor_parallel = False)
    assert b_surv._runtime_matches_intent(s_off, []) is False
    s_inherit_off = replace(
        s_intent, extra_args = None, extra_args_inherited = False, tensor_parallel = False
    )
    assert b_surv._runtime_matches_intent(s_inherit_off, None) is False


def test_kill_switch_keeps_repeat_unmatched(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_TP_DOWNGRADE_MATCH", "0")
    backend, gguf = _tp_backend(tmp_path, gguf_bytes = 20 * h.GIB, memory = TWO_24G)
    cmds = h.spawns(
        backend,
        gguf,
        healthy = lambda _i, _cmd: True,
        n_ctx = 262144,
        n_parallel = 4,
        tensor_parallel = True,
    )
    assert cmds.loaded
    assert backend._runtime_matches_intent(backend._last_load_intent, None) is False
