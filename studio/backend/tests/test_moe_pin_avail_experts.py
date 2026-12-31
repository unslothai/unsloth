# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import _sidecar_fit_helpers as h  # noqa: E402
import test_llama_cpp_placement as placement  # noqa: E402
from test_llama_cpp_placement import (  # noqa: F401, E402 -- fixtures by name
    _discrete_linux_host,
    _moe_cache_host,
    _pinned_host_ram,
)
from test_spilled_moe_auto_context import _flag, _rocm_without_torch  # noqa: E402

import core.inference.llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

MIB = 1024**2
GIB = 1024**3

# Verbatim llama.cpp r14.2 system-memory fit refusal.
R142_SYSMEM_REFUSAL = [
    "0.01.479.518 E common_fit_check_shortfall: the model does not fit at this context size: "
    "system memory: this placement needs 31308 MiB (KV cache, compute buffers, weights) of "
    "19082 MiB available, keeping 1024 MiB free. Lower the context size (-c), use fewer "
    "parallel slots, free device or system memory, or lower --fit-target",
    "0.01.481.415 E common_fit_refuses_load: not loading the model: system memory: this "
    "placement needs 31308 MiB (KV cache, compute buffers, weights) of 19082 MiB available, "
    "keeping 1024 MiB free. Lower the context size (-c), use fewer parallel slots, free "
    "device or system memory, or lower --fit-target",
    "0.01.481.421 E srv    load_model: failed to load model, '/m/Qwen4-35B-A3B.gguf'",
]

VRAM_ONLY_REFUSAL = [
    "E common_fit_params: the model does not fit at this context size: 1015 MiB short on CUDA0 at n_ubatch 64",
    "E common_init_from_params: not loading the model: 1015 MiB short on CUDA0 at n_ubatch 64",
]


@pytest.fixture(autouse = True)
def _clean_env(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio_home"))
    monkeypatch.delenv(lc._MOE_PIN_AVAIL_EXPERTS_ENV, raising = False)


def _qwen4_24g_plan(
    tmp_path,
    monkeypatch,
    *,
    avail_gib: float,
    total_gib: float,
    n_ctx: int = 0,
    speculative_type: str = "auto",
):
    _rocm_without_torch(monkeypatch, "cuda_lib")
    monkeypatch.setattr(lc, "_ggml_cuda_toolkit", lambda *a, **k: (13, 1))
    monkeypatch.setattr(lc, "_llama_lib_reuses_pageable_moe_cache", lambda *a, **k: True)
    monkeypatch.setattr(
        LlamaCppBackend, "_host_memory_capacity_mib", staticmethod(lambda: int(total_gib * 1024))
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "_enumerated_gpu_devices",
        classmethod(lambda cls, *a, **k: ["CPU", "CUDA0"]),
    )
    backend, gguf = placement._moe_backend(
        tmp_path,
        size_gib = 34,
        memory = [(0, 23_714, 24_109)],
        moe = True,
    )
    backend._architecture = "qwen4exp"
    backend._n_experts = 256
    backend._expert_used_count = 8
    backend._context_length = 1048576
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda n, *a, **k: int(n) * 27 * 1024
    backend._available_system_memory_mib = lambda: int(avail_gib * 1024)
    backend._gguf_tensor_scan = lambda _path: (
        "qwen4exp",
        {"per_layer_token_embd.weight": int(11.0 * GIB)},
        int(20.4 * GIB),
    )
    caps = dict(LlamaCppBackend.probe_server_capabilities.__func__(LlamaCppBackend, None))
    caps.update(placement._CACHE_CAPS_ON)
    backend.probe_server_capabilities = lambda _binary = None: caps
    out = placement._launch(
        backend,
        gguf,
        model_identifier = "unsloth/Qwen4-35B-A3B-GGUF",
        n_ctx = n_ctx,
        speculative_type = speculative_type,
    )
    return backend, out["cmd"]


@pytest.mark.parametrize(
    "n_ctx, spec",
    [(0, "auto"), (32768, "none"), (32768, "auto")],
    ids = ["auto_ctx", "c32k_spec_off_b000", "c32k_spec_auto_p004"],
)
def test_c2_22_6_gib_host_keeps_mmap_when_20_4_gib_experts_exceed_avail_ram(
    tmp_path, _moe_cache_host, monkeypatch, n_ctx, spec
):
    # Pinned experts + server + headroom exceed the available RAM, so stay on mmap.
    _backend, cmd = _qwen4_24g_plan(
        tmp_path,
        monkeypatch,
        avail_gib = 22.6,
        total_gib = 32.0,
        n_ctx = n_ctx,
        speculative_type = spec,
    )
    assert _flag(cmd, "--load-mode") != "none", cmd
    assert _flag(cmd, "--moe-cache-mib") is not None, cmd


def test_kill_switch_restores_stock_shortfall_only_pinning(tmp_path, _moe_cache_host, monkeypatch):
    monkeypatch.setenv(lc._MOE_PIN_AVAIL_EXPERTS_ENV, "0")
    _backend, cmd = _qwen4_24g_plan(
        tmp_path,
        monkeypatch,
        avail_gib = 22.6,
        total_gib = 32.0,
        n_ctx = 32768,
        speculative_type = "none",
    )
    assert _flag(cmd, "--load-mode") == "none", cmd


def test_32gb_desktop_with_27_5_gib_avail_keeps_pin_and_caps_prompt_cache_to_real_experts(
    tmp_path, _moe_cache_host, monkeypatch
):
    _backend, cmd = _qwen4_24g_plan(
        tmp_path,
        monkeypatch,
        avail_gib = 27.5,
        total_gib = 32.0,
        n_ctx = 32768,
        speculative_type = "none",
    )
    assert _flag(cmd, "--load-mode") == "none", cmd
    assert _flag(cmd, "--moe-cache-mib") == "auto", cmd
    cram = int(_flag(cmd, "--cache-ram"))
    # Pinned experts + cram + 1 GiB server + 2 GiB headroom must fit in available RAM.
    assert 20.4 * 1024 + cram + 1024 + 2048 <= 27.5 * 1024 + 64, cmd


def test_64gb_desktop_keeps_pin_and_full_prompt_cache(tmp_path, _moe_cache_host, monkeypatch):
    _backend, cmd = _qwen4_24g_plan(
        tmp_path,
        monkeypatch,
        avail_gib = 57.0,
        total_gib = 64.0,
        n_ctx = 32768,
        speculative_type = "none",
    )
    assert _flag(cmd, "--load-mode") == "none", cmd
    assert _flag(cmd, "--moe-cache-mib") == "auto", cmd


def test_fit_refused_system_memory_detector():
    assert lc._fit_refused_system_memory("\n".join(R142_SYSMEM_REFUSAL), {}) is True
    assert lc._fit_refused_system_memory("\n".join(VRAM_ONLY_REFUSAL), {}) is False
    assert (
        lc._fit_refused_system_memory(
            "\n".join(R142_SYSMEM_REFUSAL), {lc._MOE_PIN_AVAIL_EXPERTS_ENV: "0"}
        )
        is False
    )


def _spilled_fit_retry_load(
    tmp_path,
    monkeypatch,
    *,
    auto_ctx: bool,
    user_load_mode = None,
    extra_args = None,
):
    _rocm_without_torch(monkeypatch, "cuda_lib")
    monkeypatch.setattr(lc, "_llama_lib_reuses_pageable_moe_cache", lambda *a, **k: True)
    # Windows pins weights only with room for what the server grows into, and at most 40% of the RAM.
    total_gib, avail_gib = (128, 96) if lc.sys.platform == "win32" else (64, 28)
    monkeypatch.setattr(
        LlamaCppBackend, "_host_memory_capacity_mib", staticmethod(lambda: total_gib * 1024)
    )
    backend, gguf = h.cuda_backend(tmp_path, memory = [(0, 23_714, 24_109)])
    backend._get_gguf_size_bytes = lambda _p: 34 * GIB
    backend._available_system_memory_mib = lambda: avail_gib * 1024
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda n_ctx, *a, **kw: n_ctx * 1024
    backend._context_length = 1048576
    caps = dict(LlamaCppBackend.probe_server_capabilities.__func__(LlamaCppBackend, None))
    caps.update(h.CAPS)
    caps.update(placement._CACHE_CAPS_ON)
    backend.probe_server_capabilities = lambda _binary = None: caps
    return h.spawns(
        backend,
        gguf,
        healthy = lambda _i, cmd: _flag(cmd, "--load-mode") != "none",
        crash = lambda _i, cmd: 1 if _flag(cmd, "--load-mode") == "none" else None,
        stdout = lambda _i, cmd: R142_SYSMEM_REFUSAL if _flag(cmd, "--load-mode") == "none" else (),
        n_ctx = 131072 if auto_ctx else 32768,
        max_seq_length_auto_derived = auto_ctx,
        load_mode = user_load_mode,
        extra_args = extra_args,
    )


def test_explicit_ctx_recovers_by_dropping_managed_load_mode_none(tmp_path, monkeypatch):
    cmds = _spilled_fit_retry_load(tmp_path, monkeypatch, auto_ctx = False)
    assert len(cmds) == 2, cmds
    assert _flag(cmds[0], "--load-mode") == "none"
    assert _flag(cmds[1], "--load-mode") is None
    assert _flag(cmds[1], "-c") == "32768"
    assert cmds.loaded is True


def test_auto_ctx_recovers_at_full_context_without_halving(tmp_path, monkeypatch):
    cmds = _spilled_fit_retry_load(tmp_path, monkeypatch, auto_ctx = True)
    assert len(cmds) == 2, cmds
    assert _flag(cmds[0], "--load-mode") == "none"
    assert _flag(cmds[1], "--load-mode") is None
    assert _flag(cmds[1], "-c") == _flag(cmds[0], "-c")
    assert cmds.loaded is True


def test_user_owned_load_mode_none_is_never_stripped(tmp_path, monkeypatch):
    cmds = _spilled_fit_retry_load(tmp_path, monkeypatch, auto_ctx = False, user_load_mode = "none")
    assert len(cmds) == 1
    assert _flag(cmds[0], "--load-mode") == "none"
    assert not cmds.loaded


@pytest.mark.skipif(sys.platform == "win32", reason = "plays a start on Linux")
@pytest.mark.parametrize(
    "machine,modes",
    [
        ("x86_64", ["none", "mmap+mlock"]),
        ("aarch64", ["mmap+mlock"]),
    ],
)
def test_keep_model_in_memory_locks_the_weights_unless_the_driver_does(
    tmp_path, monkeypatch, machine, modes
):
    import platform

    import utils.model_memory_settings as mms

    monkeypatch.setattr(mms, "capture_model_memory_settings", lambda publish: (True, False))
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(platform, "machine", lambda: machine)
    monkeypatch.setattr(
        placement,
        "_launch",
        lambda backend, gguf, model_identifier, **kw: {
            "cmd": h.spawns(
                backend,
                gguf,
                healthy = lambda _i, cmd: _flag(cmd, "--load-mode") != "none",
                crash = lambda _i, cmd: 1 if _flag(cmd, "--load-mode") == "none" else None,
                stdout = lambda _i, cmd: (
                    R142_SYSMEM_REFUSAL if _flag(cmd, "--load-mode") == "none" else ()
                ),
                **kw,
            )
        },
    )
    _backend, cmds = _qwen4_24g_plan(
        tmp_path, monkeypatch, avail_gib = 58.0, total_gib = 64.0, n_ctx = 32768
    )
    assert (_flag(cmds[0], "--moe-cache-mib") is not None) == (modes[0] == "none"), cmds
    assert [_flag(cmd, "--load-mode") for cmd in cmds] == modes, cmds
    assert cmds.loaded is True
