# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""gfx1151 Vulkan, DeepSeek-V4.1-Flash at -c 1040768 -np 4: llama-server aborted with "pre-allocated
tensor (cache_k_l20 (reshaped) (view)) in a buffer (Vulkan0) that cannot run the operation
(SET_ROWS)". The layer's K cache (5082 MiB over 4 streams) is past Vulkan's 4 GiB storage buffer.
Studio retried with flash attention off, without the drafter, with the projector on the CPU, text
only, and finally on the CPU ("GPU acceleration is disabled for this model session"). None of those
changes the cache. Now it steps down: --kv-unified, then --no-kv-offload (KV in system memory,
layers on the GPU), then fewer slots only when Studio chose them; never a shorter context."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import _sidecar_fit_helpers as h  # noqa: E402
from core.inference import llama_cpp as lc  # noqa: E402

# b_amdci logs_lin_iq1s_u213_1m_x4, the child's abort.
SET_ROWS = (
    "/home/runner/work/llama.cpp/llama.cpp/src/ggml/src/ggml-backend.cpp:1492: pre-allocated tensor "
    "(cache_k_l20 (reshaped) (view)) in a buffer (Vulkan0) that cannot run the operation (SET_ROWS)"
)
# unslothai/llama.cpp#502 backstop and warning.
PR502_FATAL = (
    "layer 20 K cache (5082.50 MiB, 4 streams) cannot be written on Vulkan0: one write covers the "
    "whole layer, which this backend does not support at this size; use fewer --parallel slots or a "
    "smaller context"
)
PR502_IGNORES_UNIFIED = (
    "layer 20 K cache (5082.50 MiB, 4 streams) cannot be written on Vulkan0: one write covers the "
    "whole layer, which this backend does not support at this size; this cache type does not honor "
    "--kv-unified yet, use fewer --parallel slots or a smaller context"
)
PR502_WARNING = (
    "llama_kv_cache: layer 20 K cache (5082.50 MiB, 4 streams) cannot be written on Vulkan0: one "
    "write covers the whole layer, keeping this layer's cache in system memory "
    "(LLAMA_KV_HOST_FALLBACK=0 to keep it on the device); to keep it on the device, use fewer "
    "--parallel slots or a smaller context"
)


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    monkeypatch.delenv("UNSLOTH_KV_WRITE_STEPDOWN", raising = False)


def _load(
    tmp_path,
    *,
    crash_unless,
    output = SET_ROWS,
    **intent,
):
    backend, gguf = h.cuda_backend(tmp_path, vulkan = True)

    def bad(cmd):
        return not crash_unless(cmd) and "none" not in cmd

    return h.spawns(
        backend,
        gguf,
        healthy = lambda i, cmd: not bad(cmd),
        crash = lambda i, cmd: -6 if bad(cmd) else None,
        stdout = lambda i, cmd: (output,) if bad(cmd) else ("model loaded",),
        **intent,
    )


def test_gfx1151_213_replay_keeps_vulkan_and_the_context(tmp_path):
    cmds = _load(
        tmp_path,
        crash_unless = lambda cmd: "--no-kv-offload" in cmd,
        n_ctx = 1040768,
        n_parallel = 4,
    )
    assert cmds.loaded
    assert len(cmds) == 2, [c[-4:] for c in cmds]
    first, second = cmds
    assert "--no-kv-offload" in second and "none" not in second
    assert h.last(second, "-c") == h.last(first, "-c") == "1040768"
    assert h.last(second, "--parallel") == h.last(first, "--parallel") == "4"
    assert h.last(second, "--flash-attn") == h.last(first, "--flash-attn")


def test_pr502_backstop_message_steps_down_too(tmp_path):
    cmds = _load(
        tmp_path,
        crash_unless = lambda cmd: "--no-kv-offload" in cmd,
        output = PR502_FATAL,
        n_ctx = 1040768,
        n_parallel = 4,
    )
    assert cmds.loaded and "--no-kv-offload" in cmds[1]


def test_kill_switch_keeps_the_old_rungs(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_KV_WRITE_STEPDOWN", "0")
    cmds = _load(
        tmp_path,
        crash_unless = lambda cmd: "--no-kv-offload" in cmd,
        n_ctx = 1040768,
        n_parallel = 4,
    )
    assert not any("--no-kv-offload" in c for c in cmds)


def test_other_crashes_do_not_take_the_kv_rungs(tmp_path):
    cmds = _load(
        tmp_path,
        crash_unless = lambda cmd: h.last(cmd, "--flash-attn") == "off",
        output = "ggml/src/ggml-cuda/fattn.cu:42: GGML_ASSERT(false) failed",
        n_ctx = 65536,
    )
    assert not any("--no-kv-offload" in c for c in cmds)


@pytest.mark.parametrize(
    "line, want",
    [
        (SET_ROWS, ("20", "Vulkan0", False)),
        (PR502_FATAL, ("20", "Vulkan0", False)),
        (PR502_IGNORES_UNIFIED, ("20", "Vulkan0", True)),
        (PR502_WARNING, None),
        ("pre-allocated tensor (blk.3.ffn_up) in a buffer (Vulkan0) cannot run MUL_MAT", None),
    ],
)
def test_failure_detection(line, want):
    got = lc._kv_write_failure("noise\n" + line + "\nmore")
    if want is None:
        assert got is None
    else:
        assert (got["layer"], got["device"], got["ignores_unified"]) == want


BASE = ["llama-server", "-m", "m.gguf", "--parallel", "4", "-c", "1040768"]


def _step(
    cmd,
    failure = None,
    **kw,
):
    args = dict(slots = 4, slots_from_default = False, supports_kv_unified = True, host_room_for_kv = True)
    args.update(kw)
    return lc._kv_write_stepdown(cmd, {}, failure or {"ignores_unified": False}, **args)


def test_ladder_order_and_never_a_shorter_context():
    cmd, what, slots = _step(BASE)
    assert "--kv-unified" in cmd and slots == 4 and "unified" in what
    cmd, what, slots = _step(cmd)
    assert cmd[-1] == "--no-kv-offload" and slots == 4
    assert _step(cmd) is None  # the user's 4 slots are kept
    cmd, what, slots = _step(cmd, slots_from_default = True)
    assert h.last(cmd, "--parallel") == "2" and slots == 2
    assert h.last(cmd, "-c") == "1040768"


def test_a_cache_that_ignores_kv_unified_goes_to_host_memory():
    cmd, what, _ = _step(BASE, {"ignores_unified": True})
    assert "--kv-unified" not in cmd and cmd[-1] == "--no-kv-offload"


def test_no_host_room_skips_kv_offload():
    unified = [*BASE, "--kv-unified"]
    assert _step(unified, host_room_for_kv = False) is None
    cmd, _, slots = _step(unified, host_room_for_kv = False, slots_from_default = True)
    assert "--no-kv-offload" not in cmd and slots == 2


def test_a_users_kv_offload_choice_is_kept():
    unified = [*BASE, "--kv-unified", "--no-kv-offload"]
    assert _step(unified) is None


def test_a_users_kv_offload_or_unified_flag_is_not_overridden():
    # An appended --no-kv-offload / inserted --kv-unified would last-win over (or lose to) the user's.
    assert _step([*BASE, "--kv-unified", "--kv-offload"]) is None
    cmd, _, _ = _step([*BASE, "--no-kv-unified"])
    assert cmd[-1] == "--no-kv-offload" and "--kv-unified" not in cmd
    assert (
        lc._kv_write_stepdown(
            [*BASE, "--kv-unified"],
            {"LLAMA_ARG_KV_OFFLOAD": "1"},
            {"ignores_unified": False},
            slots = 4,
            slots_from_default = False,
            supports_kv_unified = True,
            host_room_for_kv = True,
        )
        is None
    )


def test_recorded_kv_unified_follows_the_stepped_down_argv(tmp_path, monkeypatch):
    real = lc._kv_write_stepdown

    def no_unified(cmd, *a, **kw):
        out, what, slots = real(cmd, *a, **kw)
        return [*out, "--no-kv-unified"], what, slots

    monkeypatch.setattr(lc, "_kv_write_stepdown", no_unified)
    backend, gguf = h.cuda_backend(tmp_path, vulkan = True)
    cmds = h.spawns(
        backend,
        gguf,
        healthy = lambda i, cmd: i > 0,
        crash = lambda i, cmd: -6 if i == 0 else None,
        stdout = lambda i, cmd: (SET_ROWS,) if i == 0 else ("model loaded",),
        n_ctx = 1040768,
        n_parallel = 4,
    )
    assert cmds.loaded and len(cmds) == 2
    assert "--kv-unified" in cmds[0] and cmds[1][-1] == "--no-kv-unified"
    assert backend._kv_cache_unified is False
