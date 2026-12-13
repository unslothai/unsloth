# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A Vulkan child that dies in the warmup run at a context Studio picked is relaunched at half
that context (#21380); a typed context, a CUDA build and an OOM are left to their own rungs."""

from __future__ import annotations

import pytest

import core.inference.llama_cpp as lc

from . import _sidecar_fit_helpers as h

# 0xC0000409: what the Windows child in #21380 exited with.
WIN_FAST_FAIL = 3221226505
FITS = 262144
# The tail of the log in #21380: every buffer allocated, then the warmup run kills the child.
WARMUP_CRASH = [
    "I llama_context: n_ctx = 496384",
    "I llama_kv_cache: size = 5150.47 MiB (496384 cells, 10 layers, 4/1 seqs), K (q8_0), V (q8_0)",
    "I sched_reserve:    Vulkan0 compute buffer size = 2758.79 MiB",
    "I cmn  common_init_: warming up the model with an empty run - please wait ...",
]
NOT_WARMUP = [
    "I llama_context: n_ctx = 496384",
    "I sched_reserve:    Vulkan0 compute buffer size = 2758.79 MiB",
]
WARMUP_OOM = WARMUP_CRASH + [
    "E alloc_tensor_range: failed to allocate Vulkan0 buffer of size 4294967296",
]


@pytest.fixture(autouse = True)
def _studio_home(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio_home"))


def _ctx(cmd):
    return int(cmd[cmd.index("-c") + 1])


def _memory_failure(text):
    return lc.LlamaCppBackend._is_gpu_memory_start_failure(text)


# ---- the detector, on the log text from the report ----


def test_warmup_crash_halves_the_launched_context():
    assert (
        lc._halved_ctx_after_vulkan_warmup_crash(
            ["llama-server", "-c", "496384"], "\n".join(WARMUP_CRASH), True, _memory_failure
        )
        == 248064
    )


def test_a_crash_before_warmup_is_not_this_rung():
    assert (
        lc._halved_ctx_after_vulkan_warmup_crash(
            ["llama-server", "-c", "496384"], "\n".join(NOT_WARMUP), True, _memory_failure
        )
        is None
    )


def test_a_clean_nonzero_exit_is_not_a_device_loss():
    assert (
        lc._halved_ctx_after_vulkan_warmup_crash(
            ["llama-server", "-c", "496384"], "\n".join(WARMUP_CRASH), False, _memory_failure
        )
        is None
    )


def test_an_allocation_failure_after_warmup_is_left_to_the_oom_rung():
    assert (
        lc._halved_ctx_after_vulkan_warmup_crash(
            ["llama-server", "-c", "496384"], "\n".join(WARMUP_OOM), True, _memory_failure
        )
        is None
    )


def test_no_halving_below_the_floor_or_without_a_context():
    floor = lc._CTX_HALVE_FLOOR
    out = "\n".join(WARMUP_CRASH)
    assert (
        lc._halved_ctx_after_vulkan_warmup_crash(
            ["llama-server", "-c", str(floor * 2 - 256)], out, True, _memory_failure
        )
        is None
    )
    assert (
        lc._halved_ctx_after_vulkan_warmup_crash(["llama-server"], out, True, _memory_failure)
        is None
    )


def test_the_report_exit_code_is_a_hard_crash():
    assert lc.LlamaCppBackend._is_signal_crash(WIN_FAST_FAIL)


# ---- through the load path ----


def _load(
    tmp_path,
    *,
    vulkan = True,
    extra_args = None,
    auto_derived = True,
    out = WARMUP_CRASH,
):
    backend, gguf = h.cuda_backend(tmp_path, memory = [(0, 400_000, 400_000)], vulkan = vulkan)
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda n_ctx, *a, **kw: n_ctx * 1024
    backend._context_length = 1048576
    cmds = h.spawns(
        backend,
        gguf,
        healthy = lambda i, cmd: _ctx(cmd) <= FITS,
        crash = lambda i, cmd: None if _ctx(cmd) <= FITS else WIN_FAST_FAIL,
        stdout = lambda i, cmd: () if _ctx(cmd) <= FITS else out,
        n_ctx = 1048576,
        max_seq_length_auto_derived = auto_derived,
        extra_args = extra_args,
    )
    return backend, cmds


def test_a_vulkan_warmup_crash_at_a_studio_context_comes_up_halved(tmp_path):
    backend, cmds = _load(tmp_path)
    assert cmds, "no llama-server launch"
    assert _ctx(cmds[0]) > FITS, "the planner already picked a context that fits"
    assert cmds.loaded is True
    assert _ctx(cmds[-1]) <= FITS
    sizes = [_ctx(c) for c in cmds]
    assert any(b <= a // 2 for a, b in zip(sizes, sizes[1:]))
    assert backend._effective_context_length == _ctx(cmds[-1])


def test_warmup_halving_stops_after_two(tmp_path):
    # A crash no context fixes: two halvings, then the load is left to the other rungs.
    backend, gguf = h.cuda_backend(tmp_path, memory = [(0, 400_000, 400_000)], vulkan = True)
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda n_ctx, *a, **kw: n_ctx * 1024
    backend._context_length = 1048576
    never = h.spawns(
        backend,
        gguf,
        healthy = lambda i, cmd: False,
        crash = lambda i, cmd: WIN_FAST_FAIL,
        stdout = lambda i, cmd: WARMUP_CRASH,
        n_ctx = 1048576,
        max_seq_length_auto_derived = True,
    )
    assert never.loaded is not True
    first = _ctx(never[0])
    halved = {_ctx(c) for c in never if _ctx(c) < first}
    assert 1 <= len(halved) <= lc._CTX_WARMUP_HALVE_MAX


def test_a_typed_context_is_never_halved(tmp_path):
    _, cmds = _load(tmp_path, extra_args = ["-c", "1048576"])
    assert cmds
    assert all(_ctx(c) == 1048576 for c in cmds)


def test_a_cuda_warmup_crash_is_not_halved_by_this_rung(tmp_path):
    _, cmds = _load(tmp_path, vulkan = False)
    assert cmds
    first = _ctx(cmds[0])
    assert all(_ctx(c) == first for c in cmds)
