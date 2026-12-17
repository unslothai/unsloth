# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import subprocess
import sys
import threading

from dataclasses import replace

import pytest

import core.inference.llama_cpp as llama_cpp
from core.inference.llama_cpp import GgufLoadIntent, LlamaCppBackend

FOUND = "0.00.100.000 I ggml_cuda_init: found 3 ROCm devices (Total VRAM: 147456 MiB):"
READY = "7.55.772.989 I srv  server_run_i: model loaded"
LOAD_OOM = [
    "7.54.782.754 E ggml_backend_cuda_buffer_type_alloc_buffer: allocating 120.00 MiB on device 2: "
    "cudaMalloc failed: out of memory",
    "7.54.782.757 E ggml_backend_buft_alloc_buffer_n_default: failed to allocate ROCm2 buffer of size 125829120",
]
ROCM_OOM = [
    "21.55.142.608 E ROCm error: out of memory",
    "21.55.142.614 E   current device: 2, in function cublas_handle at "
    "/home/runner/work/llama.cpp/llama.cpp/llama.cpp/ggml/src/ggml-cuda/common.cuh:1620",
    "21.55.142.615 E   hipMalloc(&cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device])",
]
ARGV = [
    "/x/llama-server",
    "-m",
    "/m/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf",
    "--parallel",
    "4",
    "--flash-attn",
    "on",
    "-c",
    "1040768",
    "--fit",
    "on",
    "--kv-unified",
    "--fit-ctx",
    "1040768",
    "--fit-target",
    "512",
    "--model-draft",
    "/m/dspark.gguf",
    "--spec-type",
    "draft-dspark",
    "--mmproj",
    "/m/mmproj-F16.gguf",
]
INTENT = GgufLoadIntent(
    gguf_path = "/m.gguf",
    model_identifier = "m",
    n_ctx = 1040768,
    n_parallel = 4,
    gpu_memory_mode = "manual",
)


@pytest.fixture(autouse = True)
def _studio_home(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio_home"))
    for k in (
        "UNSLOTH_OOM_RESPAWN_PER_DEVICE",
        "UNSLOTH_ROCM_BLAS_MARGIN_MIB",
        "UNSLOTH_GPU_OOM_MAX_RESPAWNS",
        "UNSLOTH_GPU_OOM_FALLBACK",
        "LLAMA_ARG_DEVICE",
        "LLAMA_ARG_RPC",
    ):
        monkeypatch.delenv(k, raising = False)


def _fitt(cmd):
    return cmd[len(cmd) - 1 - cmd[::-1].index("--fit-target") + 1]


def _dead_child(lines, args):
    code = "".join(f"print({line!r}, flush = True)\n" for line in lines)
    proc = subprocess.Popen(
        [sys.executable, "-c", code or "pass"], stdout = subprocess.PIPE, text = True
    )
    proc.wait(timeout = 30)
    proc.args = list(args)
    return proc


def _drain(backend, proc):
    backend._process = proc
    backend._stdout_thread = threading.Thread(target = backend._drain_stdout, daemon = True)
    backend._stdout_thread.start()
    backend._stdout_thread.join(timeout = 30)


def _flag(cmd, name):
    return cmd[cmd.index(name) + 1] if name in cmd else None


def _recovering_backend(hip = True, n_gpus = 3):
    backend = LlamaCppBackend()
    backend._model_identifier = "unsloth/DeepSeek-V4.1-Flash-1214-GGUF"
    backend._server_socket_is_open = lambda: False
    spawned = []

    def fake_load_model(intent):
        planned = LlamaCppBackend._fit_target_margin_mib(
            auto_fit = True, fit_target_delta_mib = backend._gpu_oom_headroom_mib(intent)
        )
        cmd = list(ARGV)
        cmd[cmd.index("--fit-target") + 1] = str(int(planned))
        cmd[cmd.index("-c") + 1] = cmd[cmd.index("--fit-ctx") + 1] = str(intent.n_ctx)
        cmd[cmd.index("--parallel") + 1] = str(intent.n_parallel)
        if intent.speculative_type == "off":
            for flag in ("--model-draft", "--spec-type"):
                at = cmd.index(flag)
                del cmd[at : at + 2]
        if intent.gpu_layers >= 0:
            cmd += ["-ngl", str(intent.gpu_layers)]
        backend._speculative_type = _flag(cmd, "--spec-type")
        backend._gpu_offload_layers = (43, 44)
        backend._effective_parallel_slots = intent.n_parallel
        backend._detected_gpu_count = n_gpus
        hook = getattr(backend, "_device_fit_target_argv", None)
        if hook is not None:
            cmd = hook(cmd, {}, None)
        spawned.append(cmd)
        _drain(backend, _dead_child([FOUND, *LOAD_OOM, READY, *ROCM_OOM], cmd))
        backend._healthy = True
        backend._last_load_intent = intent
        return True

    backend.load_model = fake_load_model
    return backend, spawned


@pytest.fixture
def hip_binary(monkeypatch):
    monkeypatch.setattr(llama_cpp, "_bundled_hip_present", lambda _d: True)
    monkeypatch.setattr(llama_cpp, "_llama_lib_dir", lambda b: __import__("pathlib").Path("/x"))


def _run(backend, spawned, n):
    backend.load_model(INTENT)
    results = []
    for _ in range(n):
        results.append(backend._respawn_if_dead())
    return [_fitt(c) for c in spawned], results


def test_drain_reads_the_oom_device_and_the_device_count():
    backend = LlamaCppBackend()
    proc = _dead_child([FOUND, *LOAD_OOM, READY, *ROCM_OOM], ARGV)
    _drain(backend, proc)
    assert backend._gpu_oom_process is proc
    assert backend._gpu_oom_device == (proc, 2)
    assert backend._child_gpu_count == (proc, 3)


def test_startup_oom_device_is_not_a_served_oom():
    backend = LlamaCppBackend()
    proc = _dead_child([FOUND, *LOAD_OOM, "0.1 E   current device: 1, in function x", READY], ARGV)
    _drain(backend, proc)
    assert getattr(backend, "_gpu_oom_process", None) is not proc
    assert getattr(backend, "_gpu_oom_device", None) is None


def test_discussion_213_respawns_grow_the_crashed_device_then_fall_back(hip_binary):
    backend, spawned = _recovering_backend()
    margins, results = _run(backend, spawned, 8)
    assert margins[0] == "1024"
    assert margins[1:4] == ["1024,1024,2048", "1024,1024,4096", "1024,1024,8192"]
    # Past the cap: drafter off, then fewer GPU layers. The user's explicit context and
    # --parallel are never reduced (discussion 213: a chosen 1M context is sized, not shrunk).
    assert margins[4:] == ["1024,1024,16384"] * 2
    assert "--model-draft" in spawned[3] and "--model-draft" not in spawned[4]
    for cmd in spawned:
        assert (_flag(cmd, "-c"), _flag(cmd, "--fit-ctx"), _flag(cmd, "--parallel")) == (
            "1040768",
            "1040768",
            "4",
        )
    assert _flag(spawned[4], "-ngl") is None and _flag(spawned[5], "-ngl") == "32"
    assert results == [True] * 5 + [False] * 3
    assert "32 GPU layers" in backend.last_load_warning


@pytest.mark.parametrize(
    "auto_ctx, from_default, want",
    [
        (False, True, ("1040768", "2")),
        (True, False, ("520384", "4")),
        (True, True, ("520384", "2")),
    ],
    ids = ["explicit-ctx-default-slots", "studio-ctx-explicit-slots", "studio-picks-both"],
)
def test_only_studio_picks_shrink(hip_binary, auto_ctx, from_default, want):
    backend, spawned = _recovering_backend()
    backend.load_model(
        replace(INTENT, max_seq_length_auto_derived = auto_ctx, n_parallel_from_default = from_default)
    )
    backend._kv_cache_context_total = 1040768
    for _ in range(5):
        backend._respawn_if_dead()
    assert (_flag(spawned[5], "-c"), _flag(spawned[5], "--parallel")) == want


def test_fallback_kill_switch_stops_at_the_cap(hip_binary, monkeypatch):
    monkeypatch.setenv("UNSLOTH_GPU_OOM_FALLBACK", "0")
    backend, spawned = _recovering_backend()
    _margins, results = _run(backend, spawned, 5)
    assert results == [True, True, True, False, False]
    assert all("--model-draft" in c for c in spawned)


def test_single_rocm_gpu_keeps_its_margin(hip_binary):
    backend, spawned = _recovering_backend(n_gpus = 1)
    backend.load_model(INTENT)
    assert _fitt(spawned[0]) == "512"


def test_kill_switches_restore_the_uniform_growth(hip_binary, monkeypatch):
    monkeypatch.setenv("UNSLOTH_OOM_RESPAWN_PER_DEVICE", "0")
    monkeypatch.setenv("UNSLOTH_ROCM_BLAS_MARGIN_MIB", "0")
    monkeypatch.setenv("UNSLOTH_GPU_OOM_MAX_RESPAWNS", "0")
    backend, spawned = _recovering_backend()
    margins, results = _run(backend, spawned, 5)
    assert margins == ["512", "1536", "2560", "3584", "3584", "3584"]
    assert all("--model-draft" in c for c in spawned)
    assert all(results)


def test_cuda_child_gets_no_blas_reserve_but_per_device_growth(monkeypatch):
    monkeypatch.setattr(llama_cpp, "_bundled_hip_present", lambda _d: False)
    monkeypatch.setattr(llama_cpp, "_llama_lib_dir", lambda b: __import__("pathlib").Path("/x"))
    backend, spawned = _recovering_backend()
    margins, _ = _run(backend, spawned, 2)
    assert margins == ["512", "512,512,1536", "512,512,3072"]


@pytest.mark.parametrize(
    "cmd_tail, env, kw, want",
    [
        (["--fit-target", "512"], {}, dict(hip_child = True, n_devices = 3), "1024"),
        (["--fit-target", "512"], {}, dict(hip_child = True, n_devices = 1), "512"),
        (["--fit-target", "512"], {}, dict(hip_child = False, n_devices = 3), "512"),
        (["--fit-target", "512,2048"], {}, dict(hip_child = True, n_devices = 2), "1024,2560"),
        (["--fit", "off", "--fit-target", "512"], {}, dict(hip_child = True, n_devices = 3), "512"),
        (
            ["--fit-target", "1536"],
            {},
            dict(hip_child = False, n_devices = 0, oom_margins = {0: 2048}, uniform_headroom_mib = 1024),
            "2048,512",
        ),
        (
            ["--device", "ROCm1,ROCm2", "--fit-target", "512"],
            {},
            dict(hip_child = True, n_devices = 3, oom_margins = {1: 4096}),
            "1024",
        ),
        (["--fit-target", "abc"], {}, dict(hip_child = True, n_devices = 3), "abc"),
    ],
    ids = [
        "rocm-scalar",
        "rocm-1gpu",
        "cuda-3gpu",
        "rocm-list",
        "fit-off",
        "device0",
        "device-flag",
        "garbage",
    ],
)
def test_fit_target_device_argv(cmd_tail, env, kw, want):
    cmd = ["/x/llama-server", *cmd_tail]
    assert _fitt(llama_cpp._fit_target_device_argv(cmd, env, **kw)) == want


def test_blas_margin_env(monkeypatch):
    monkeypatch.setenv("UNSLOTH_ROCM_BLAS_MARGIN_MIB", "256")
    cmd = ["/x/llama-server", "--fit-target", "512"]
    assert _fitt(llama_cpp._fit_target_device_argv(cmd, {}, hip_child = True, n_devices = 3)) == "768"


def test_no_fit_target_flag_is_left_alone():
    cmd = ["/x/llama-server", "-m", "/m.gguf"]
    assert llama_cpp._fit_target_device_argv(cmd, {}, hip_child = True, n_devices = 3) == cmd


def test_unload_clears_the_device_margins_and_respawn_count(hip_binary):
    backend, spawned = _recovering_backend()
    _run(backend, spawned, 1)
    assert backend._gpu_oom_device_margins is not None
    backend.unload_model()
    assert backend._gpu_oom_device_margins is None
    assert backend._gpu_oom_respawns is None


def _real_spawn_cmd(
    tmp_path,
    intent = None,
    backend_hook = None,
):
    from . import _sidecar_fit_helpers as h
    from .test_llama_cpp_gpu_oom_respawn import _spawn_cmd

    backend, gguf = h.cards(tmp_path)
    backend._model_identifier = "test"
    intent = intent or GgufLoadIntent(gguf_path = str(gguf), model_identifier = "test", n_ctx = 8192)
    if backend_hook is not None:
        backend_hook(backend, intent)
    return h.margins(_spawn_cmd(backend, intent)), backend, intent


def test_real_load_spawn_carries_the_rocm_reserve(tmp_path, hip_binary, monkeypatch):
    monkeypatch.setenv("UNSLOTH_ROCM_BLAS_MARGIN_MIB", "0")
    off, _b, _i = _real_spawn_cmd(tmp_path)
    monkeypatch.delenv("UNSLOTH_ROCM_BLAS_MARGIN_MIB")
    on, backend, _i = _real_spawn_cmd(tmp_path)
    assert on == [m + 512 for m in off]
    assert h_margins(backend._launched_argv) == on


def test_real_recovery_spawn_grows_only_the_crashed_device(tmp_path, monkeypatch):
    monkeypatch.setattr(llama_cpp, "_bundled_hip_present", lambda _d: False)
    base, _b, _i = _real_spawn_cmd(tmp_path)

    def crashed_on_device_1(backend, intent):
        proc = type("P", (), {"args": ["/fake/llama-server", "--fit-target", str(base[0])]})()
        backend._gpu_oom_device = (proc, 1)
        backend._note_gpu_oom_strike(intent, proc)
        key = backend._metal_oom_key(intent)
        backend._gpu_oom_recovery = (
            key,
            dict(backend._gpu_oom_device_margins[1]),
            backend._gpu_oom_headroom_mib(intent),
        )

    with llama_cpp._automatic_recovery_load():
        grown, _b, _i = _real_spawn_cmd(tmp_path, backend_hook = crashed_on_device_1)
    (b,) = base
    assert grown == [b, max(b * 2, b + 1024)]


def h_margins(cmd):
    from . import _sidecar_fit_helpers as h
    return h.margins(cmd)


def test_a_non_oom_respawn_keeps_the_device_margin(hip_binary):
    backend, spawned = _recovering_backend()
    backend.load_model(INTENT)
    assert backend._respawn_if_dead()
    grown = _fitt(spawned[-1])
    backend._process = _dead_child([FOUND, READY], spawned[-1])
    real_load = backend.load_model

    def quiet_load(intent):
        hook = backend._device_fit_target_argv
        cmd = list(spawned[-1])
        cmd[cmd.index("--fit-target") + 1] = str(
            int(
                LlamaCppBackend._fit_target_margin_mib(
                    auto_fit = True, fit_target_delta_mib = backend._gpu_oom_headroom_mib(intent)
                )
            )
        )
        spawned.append(hook(cmd, {}, None))
        backend._healthy = True
        return True

    backend.load_model = quiet_load
    assert backend._respawn_if_dead()
    backend.load_model = real_load
    assert _fitt(spawned[-1]) == grown == "1024,1024,2048"


def test_a_user_fit_target_keeps_its_value_off_the_struck_device(tmp_path, hip_binary):
    def crashed_on_device_1(backend, intent):
        proc = type("P", (), {"args": ["/fake/llama-server", "--fit-target", "8192"]})()
        backend._gpu_oom_device = (proc, 1)
        backend._note_gpu_oom_strike(intent, proc)
        backend._gpu_oom_recovery = (
            backend._metal_oom_key(intent),
            dict(backend._gpu_oom_device_margins[1]),
            backend._gpu_oom_headroom_mib(intent),
        )

    from . import _sidecar_fit_helpers as h

    _b, gguf = h.cards(tmp_path)
    intent = GgufLoadIntent(
        gguf_path = str(gguf),
        model_identifier = "test",
        n_ctx = 8192,
        extra_args = ("--fit-target", "8192"),
    )
    plain, _b, _i = _real_spawn_cmd(tmp_path, intent = intent)
    assert plain == [8192]
    with llama_cpp._automatic_recovery_load():
        grown, _b, _i = _real_spawn_cmd(tmp_path, intent = intent, backend_hook = crashed_on_device_1)
    assert grown == [8192, 16384]


@pytest.mark.parametrize(
    "margins, child_ids, want",
    [
        ({("p", 2): 4096.0}, (2,), {0: 4096.0}),
        ({("p", 2): 4096.0}, (0, 1, 2), {2: 4096.0}),
        ({("p", 2): 4096.0}, (0, 1), {}),
        ({("p", 2): 4096.0}, None, {}),
        ({("o", 1): 2048.0}, None, {1: 2048.0}),
        ({("o", 1): 2048.0}, (0, 1), {}),
        ({("p", 2): 4096.0, ("p", 5): 2048.0}, (5, 2), {1: 4096.0, 0: 2048.0}),
    ],
)
def test_oom_margins_follow_the_physical_gpu(margins, child_ids, want):
    assert llama_cpp._oom_margins_for_child(margins, child_ids) == want


def test_a_widened_mask_keeps_the_margin_on_the_gpu_that_ran_out(monkeypatch):
    monkeypatch.setattr(llama_cpp, "_bundled_hip_present", lambda _d: False)
    backend = LlamaCppBackend()
    backend._model_identifier = "m"
    backend._child_gpu_physical_ids = (2,)
    crashed = ["/x/llama-server", "--fit", "on", "--fit-target", "1024"]
    proc = type("P", (), {"args": crashed})()
    backend._gpu_oom_device = (proc, 0)
    backend._note_gpu_oom_strike(INTENT, proc)
    backend._gpu_oom_recovery = (
        backend._metal_oom_key(INTENT),
        dict(backend._gpu_oom_device_margins[1]),
        backend._gpu_oom_headroom_mib(INTENT),
    )
    planned = ["/x/llama-server", "--fit", "on", "--fit-target", "2048"]
    assert _fitt(backend._device_fit_target_argv(planned, {}, (0, 1, 2))) == "1024,1024,2048"
    assert _fitt(backend._device_fit_target_argv(planned, {}, (0, 1))) == "2048"


def test_windows_hip_bundle_is_a_hip_child(tmp_path):
    assert not llama_cpp._bundled_hip_backend(str(tmp_path))
    (tmp_path / "ggml-hip.dll").write_bytes(b"MZ")
    assert llama_cpp._bundled_hip_backend(str(tmp_path))


def test_an_unattributed_oom_restores_the_uniform_growth(monkeypatch):
    monkeypatch.setattr(llama_cpp, "_bundled_hip_present", lambda _d: False)
    backend = LlamaCppBackend()
    backend._model_identifier = "m"
    first = type("P", (), {"args": ["/x/llama-server", "--fit", "on", "--fit-target", "1024"]})()
    backend._gpu_oom_device = (first, 0)
    backend._note_gpu_oom_strike(INTENT, first)
    assert backend._gpu_oom_device_margins is not None
    second = type("P", (), {"args": ["/x/llama-server", "--fit", "on", "--fit-target", "2048"]})()
    backend._note_gpu_oom_strike(INTENT, second)
    assert backend._gpu_oom_device_margins is None


def test_the_context_fallback_halves_the_served_context():
    # A Studio-derived context halves what the crashed child served (fitting may have cut it).
    backend = LlamaCppBackend()
    backend._gpu_oom_fallback_stage = 1
    backend._gpu_oom_respawns = 4
    backend._kv_cache_context_total = 16384
    backend._effective_parallel_slots = 1
    asked = GgufLoadIntent(
        gguf_path = "/m.gguf",
        model_identifier = "m",
        n_ctx = 131072,
        n_parallel = 1,
        max_seq_length_auto_derived = True,
    )
    smaller, _notice = backend._gpu_oom_fallback(asked)
    assert smaller.n_ctx == 8192 and smaller.max_seq_length_auto_derived
    # An Auto context (0) halves what was served and stays Studio's for the next fit.
    backend._gpu_oom_fallback_stage = 1
    auto, _notice = backend._gpu_oom_fallback(
        replace(asked, n_ctx = 0, max_seq_length_auto_derived = False)
    )
    assert (auto.n_ctx, auto.max_seq_length_auto_derived) == (8192, True)
    # The same context chosen by the user is never reduced; no other fallback is left here.
    backend._gpu_oom_fallback_stage = 1
    assert backend._gpu_oom_fallback(replace(asked, max_seq_length_auto_derived = False)) is None
