# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""#25647: a --load-mode none the user chose was replaced by mmap on every load larger than the free
RAM. It now stays, with a warning. The automatic mode and page-locks are still memory-mapped.
Also #25596: Qwen4 with a quantized KV cache on Vulkan launches with LLAMA_QSA_VIEW=0."""

from __future__ import annotations

import os
import shutil

import pytest

import core.inference.llama_cpp as llama_cpp_module
from core.inference.llama_cpp import LlamaCppBackend

from .test_llama_cpp_placement import (  # noqa: F401 -- fixtures by name
    _backend,
    _launch,
    _launch_with_vulkan_cpu_replay,
    _pinned_host_available_ram,
    _pinned_host_ram,
    _vulkan_cpu_replay_backend,
)

GIB = 1024**3
NONE = ["--load-mode", "none"]
MANUAL = {"gpu_memory_mode": "manual", "gpu_layers": 41}
KEPT = "kept the load mode you chose"


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    for name in ("UNSLOTH_ALLOW_HOST_OFFLOAD", "LLAMA_ARG_LOAD_MODE", "LLAMA_QSA_VIEW"):
        monkeypatch.delenv(name, raising = False)


def _host(
    tmp_path,
    monkeypatch,
    *,
    igpu = True,
    avail_gb = 26,
    commit_gb = 64,
    platform = "win32",
):
    """The reporter's PC: Qwen4-35B-A3B UD-Q4_K_M (22 GiB and a 10.7 GiB lookup table) on an
    integrated GPU that shares 32 GB of RAM. ``igpu`` off: the same model beside an 8 GB card."""
    memory = [(0, 28 * 1024, 0)] if igpu else [(0, 8 * 1024, 8 * 1024)]
    backend, gguf = _backend(tmp_path, vulkan = igpu, memory = memory)
    backend._launch_host_shortfall_message = LlamaCppBackend._launch_host_shortfall_message.__get__(
        backend
    )
    named = {
        "per_layer_token_embd.weight": int(10.73 * GIB),
        "blk.0.ffn_up_exps.weight": 22 * GIB,
    }
    backend._get_gguf_size_bytes = lambda _path: sum(named.values())
    backend._gguf_tensor_scan = lambda _path: ("qwen4exp", dict(named), 0)
    caps = dict(LlamaCppBackend.probe_server_capabilities.__func__(LlamaCppBackend, None))
    caps.update(
        supports_load_mode = True,
        supports_load_mode_auto = True,
        supports_lazy_mode = True,
        lazy_mode_flag = "--lazy-mode",
    )
    monkeypatch.setattr(LlamaCppBackend, "probe_server_capabilities", lambda *a, **k: caps)
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: avail_gb * 1024)
    )
    monkeypatch.setattr(LlamaCppBackend, "_cgroup_available_memory_mib", staticmethod(lambda: None))
    monkeypatch.setattr(llama_cpp_module.sys, "platform", platform)
    # shutil.which needs the real winapi module under a faked win32.
    monkeypatch.setattr(shutil, "which", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        llama_cpp_module, "_windows_host_commit_headroom_mib", lambda: commit_gb * 1024
    )
    monkeypatch.setattr(llama_cpp_module, "_windows_pagefile_state", lambda: None)
    return backend, gguf


def _modes(cmd, flag):
    return [cmd[i + 1] for i, tok in enumerate(cmd) if tok == flag and i + 1 < len(cmd)]


@pytest.mark.parametrize(
    "platform",
    [
        "win32",
        # The Linux launch path calls os.uname, which Windows does not have.
        pytest.param(
            "linux", marks = pytest.mark.skipif(not hasattr(os, "uname"), reason = "needs os.uname")
        ),
    ],
)
@pytest.mark.parametrize("igpu", [True, False], ids = ["igpu", "card"])
@pytest.mark.parametrize(
    "asked",
    [{"load_mode": "none"}, {"extra_args": NONE}, {"extra_args": ["--no-mmap"]}],
    ids = ["setting", "extra-args", "no-mmap"],
)
def test_a_chosen_none_stays_with_a_warning(tmp_path, monkeypatch, asked, igpu, platform):
    backend, gguf = _host(
        tmp_path, monkeypatch, igpu = igpu, avail_gb = 26 if igpu else 12, platform = platform
    )

    cmd = _launch(backend, gguf, **MANUAL, **asked)["cmd"]

    assert _modes(cmd, "--load-mode") == ["none"] or "--no-mmap" in cmd, cmd
    # The lookup table was left on auto, which keeps it in RAM on an integrated GPU.
    assert _modes(cmd, "--lazy-mode") == (["on"] if igpu else []), cmd
    warning = backend.last_load_warning or ""
    assert warning.count(KEPT) == 1, warning
    assert "memory-mapped, so" not in warning and "memory mapping instead" not in warning
    assert backend._memory_state == (False, True)


def test_the_environment_twin_is_a_choice_too(tmp_path, monkeypatch):
    backend, gguf = _host(tmp_path, monkeypatch)
    monkeypatch.setenv("LLAMA_ARG_LOAD_MODE", "none")

    launched = _launch(backend, gguf, **MANUAL)

    assert launched["env"].get("LLAMA_ARG_LOAD_MODE") == "none"
    assert "--load-mode" not in launched["cmd"], launched["cmd"]


def test_a_chosen_lazy_mode_is_left_alone(tmp_path, monkeypatch):
    backend, gguf = _host(tmp_path, monkeypatch)

    cmd = _launch(backend, gguf, **MANUAL, extra_args = [*NONE, "--lazy-mode", "off"])["cmd"]

    assert _modes(cmd, "--load-mode") == ["none"], cmd
    assert _modes(cmd, "--lazy-mode") == ["off"], cmd


@pytest.mark.parametrize("asked", [None, "mlock"], ids = ["auto", "mlock"])
def test_auto_and_a_page_lock_are_mapped_as_before(tmp_path, monkeypatch, asked):
    backend, gguf = _host(tmp_path, monkeypatch, avail_gb = 16)

    cmd = _launch(backend, gguf, **MANUAL, load_mode = asked)["cmd"]

    assert _modes(cmd, "--load-mode")[-1:] == ["mmap"], cmd
    assert _modes(cmd, "--lazy-mode") == ["on"], cmd
    assert KEPT not in (backend.last_load_warning or "")


def test_windows_without_the_commit_for_it_still_maps(tmp_path, monkeypatch):
    """Kept there, the pre-check would refuse the load outright instead of loading it."""
    backend, gguf = _host(tmp_path, monkeypatch, igpu = False, avail_gb = 12, commit_gb = 13)

    cmd = _launch(backend, gguf, **MANUAL, load_mode = "none")["cmd"]

    assert not _modes(cmd, "--load-mode"), cmd
    assert "memory mapping instead" in (backend.last_load_warning or "")


@pytest.mark.parametrize("free_gb", [8, 24], ids = ["oversized-on-the-gpu", "fits-on-the-gpu"])
def test_the_cpu_replay_keeps_it_too(tmp_path, monkeypatch, free_gb):
    backend, gguf = _vulkan_cpu_replay_backend(
        tmp_path, monkeypatch, gguf_gb = 20.0, free_mib = free_gb * 1024, avail_mib = 12 * 1024
    )

    captured = _launch_with_vulkan_cpu_replay(backend, gguf, extra_args = NONE)

    assert all(_modes(cmd, "--load-mode") == ["none"] for cmd in captured["cmds"]), captured["cmds"]
    warning = backend.last_load_warning or ""
    assert warning.count(KEPT) == 1 and "memory-mapped, so" not in warning, warning


@pytest.mark.parametrize("commit_gb, kept", [(64, True), (14, False)], ids = ["room", "short"])
def test_the_cpu_replay_on_windows_needs_the_commit_for_it(tmp_path, monkeypatch, commit_gb, kept):
    """The card held the model, so only the CPU replay can run out of commit; mapped it still loads."""
    backend, gguf = _vulkan_cpu_replay_backend(
        tmp_path, monkeypatch, gguf_gb = 20.0, free_mib = 24 * 1024, avail_mib = 12 * 1024
    )
    backend._gguf_read_bytes = lambda _path: 20 * GIB
    monkeypatch.setattr(llama_cpp_module.sys, "platform", "win32")
    monkeypatch.setattr(shutil, "which", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        llama_cpp_module, "_windows_host_commit_headroom_mib", lambda: commit_gb * 1024
    )
    monkeypatch.setattr(llama_cpp_module, "_windows_pagefile_state", lambda: None)

    env: dict = {}
    replay, _cwd, note = backend._prepare_cpu_fallback_launch(
        "/fake/llama-server",
        ["/fake/llama-server", "-m", gguf, "-c", "4096", *NONE],
        env,
        {"found": True},
        avail_mib = 12 * 1024,
    )

    assert _modes(replay, "--load-mode") == (["none"] if kept else []), replay
    assert (KEPT if kept else "memory mapping instead") in note


@pytest.mark.parametrize(
    "arch, argv, env, lib, off",
    [
        ("qwen4exp", ["--cache-type-k", "q8_0"], {}, b"LLAMA_QSA_VIEW\0", True),
        ("qwen4exp", ["-ctk", "q4_0", "-ctv", "q4_0"], {}, b"LLAMA_QSA_VIEW\0", True),
        ("qwen4exp", ["--cache-type-k-draft", "q8_0"], {}, b"LLAMA_QSA_VIEW\0", True),
        ("qwen4exp", [], {"LLAMA_ARG_CACHE_TYPE_K": "q8_0"}, b"LLAMA_QSA_VIEW\0", True),
        ("qwen4exp", [], {}, b"LLAMA_QSA_VIEW\0", False),
        ("qwen4exp", ["--cache-type-k", "f16"], {}, b"LLAMA_QSA_VIEW\0", False),
        ("qwen4exp", ["--cache-type-k", "bf16"], {}, b"LLAMA_QSA_VIEW\0", True),
        ("qwen4exp", ["-ctk", "q8_0"], {"LLAMA_QSA_VIEW": "1"}, b"LLAMA_QSA_VIEW\0", False),
        ("qwen4exp", ["-ctk", "q8_0"], {}, b"LLAMA_QSA_VIEW\0LLAMA_QSA_VIEW_CHECK\0", False),
        ("qwen4exp", ["-ctk", "q8_0"], {}, b"an older build", False),
        ("gemma4", ["-ctk", "q8_0"], {}, b"LLAMA_QSA_VIEW\0", False),
    ],
)
def test_qwen4_with_a_quantized_cache_scores_on_the_gpu(tmp_path, arch, argv, env, lib, off):
    server = tmp_path / "llama-server"
    server.write_bytes(b"")
    for name in ("libllama.so", "libllama.dylib", "llama.dll"):
        (tmp_path / name).write_bytes(lib)

    assert llama_cpp_module._vulkan_qsa_view_off([str(server), *argv], env, arch) is off


_AMD, _INTEL = "AMD Radeon(TM) 8060S Graphics", "Intel(R) Arc(TM) 140T GPU (16GB)"


@pytest.mark.parametrize(
    "names, argv, env, off",
    [
        ([_AMD], [], {}, False),
        ([_AMD, "AMD Radeon Pro W6800 (RADV NAVI21)"], [], {}, False),
        ([_INTEL], [], {}, True),
        (["NVIDIA GeForce RTX 5090"], [], {}, True),
        ([_AMD, _INTEL], [], {}, True),
        ([_AMD, _INTEL], ["--device", "Vulkan0"], {}, False),
        ([_AMD, _INTEL], ["--device", "Vulkan1"], {}, True),
        ([_AMD, _INTEL], [], {"LLAMA_ARG_DEVICE": "Vulkan0"}, False),
        ([_AMD, _INTEL], ["--device", "Vulkan0", "--device-draft", "Vulkan1"], {}, True),
        ([""], [], {}, True),
        ([], ["--device", "Vulkan0"], {}, True),
    ],
)
def test_amd_cards_keep_the_faster_path(tmp_path, names, argv, env, off):
    server = tmp_path / "llama-server"
    server.write_bytes(b"")
    for name in ("libllama.so", "libllama.dylib", "llama.dll"):
        (tmp_path / name).write_bytes(b"LLAMA_QSA_VIEW\0")
    devices = [{"index": i, "name": name} for i, name in enumerate(names)]
    cmd = [str(server), "-ctk", "q8_0", *argv]

    assert llama_cpp_module._vulkan_qsa_view_off(cmd, env, "qwen4exp", devices) is off


def test_the_launch_hands_over_the_devices_it_already_read(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(
        llama_cpp_module, "_vulkan_qsa_view_off", lambda *args: bool(seen.append(args[3]))
    )
    backend, gguf = _backend(tmp_path, vulkan = True, memory = [(0, 24 * 1024, 24 * 1024)])
    rows = [{"index": 0, "name": _AMD}]
    real = llama_cpp_module._load_probe_memo_get
    monkeypatch.setattr(
        llama_cpp_module,
        "_load_probe_memo_get",
        lambda kind, binary: rows if kind == "vulkan" else real(kind, binary),
    )

    _launch(backend, gguf)

    assert seen == [rows]


@pytest.mark.parametrize("vulkan", [True, False])
def test_the_switch_reaches_the_vulkan_child_only(tmp_path, monkeypatch, vulkan):
    monkeypatch.setattr(
        llama_cpp_module, "_vulkan_qsa_view_off", lambda *_a, **_kw: True, raising = False
    )
    backend, gguf = _backend(tmp_path, vulkan = vulkan, memory = [(0, 24 * 1024, 24 * 1024)])

    launched = _launch(backend, gguf)

    assert launched["env"].get("LLAMA_QSA_VIEW") == ("0" if vulkan else None)
