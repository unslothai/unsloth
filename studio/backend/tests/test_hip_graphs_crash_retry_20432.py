# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A Windows HIP crash in HIP graphs respawns with GGML_CUDA_DISABLE_GRAPHS=1 before MTP is dropped (#20432)."""

from __future__ import annotations

import inspect
import sys
import time
import types as _types
from pathlib import Path

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

_loggers_stub = _types.ModuleType("loggers")
_loggers_stub.get_logger = lambda name: __import__("logging").getLogger(name)
sys.modules.setdefault("loggers", _loggers_stub)

import core.inference.llama_cpp as llama_cpp  # noqa: E402
from core.inference.llama_cpp import GgufLoadIntent, LlamaCppBackend  # noqa: E402

HEAP_CORRUPTION = 0xC0000374


class _Crashed:
    def __init__(
        self,
        binary,
        code = HEAP_CORRUPTION,
    ):
        self.args = [str(binary), "-m", "model.gguf"]
        self.returncode = code

    def poll(self):
        return self.returncode

    def terminate(self):
        pass

    def kill(self):
        pass

    def wait(self, timeout = None):
        return self.returncode


@pytest.fixture
def hip_build(tmp_path, monkeypatch):
    bin_dir = tmp_path / "build-rocm" / "bin"
    bin_dir.mkdir(parents = True)
    (bin_dir / "ggml-hip.dll").write_bytes(b"")
    binary = bin_dir / "llama-server.exe"
    binary.write_bytes(b"")
    monkeypatch.setattr(llama_cpp.sys, "platform", "win32")
    monkeypatch.setattr(llama_cpp, "_llama_lib_dir", lambda b: Path(b).parent)
    return binary


def _armed(proc, env):
    b = LlamaCppBackend()
    b._mtp_runtime_fallback_active = True
    b._process = proc
    b._process_env = (proc, env)
    b._healthy = True
    b._last_load_intent = GgufLoadIntent(
        model_identifier = "unsloth/Qwen4-35B-A3B-GGUF",
        speculative_type = "auto",
    )
    return b


def _recover(b, monkeypatch):
    loads = []
    monkeypatch.setattr(b, "load_model", lambda intent: loads.append(intent) or True)
    assert b._maybe_recover_from_mtp_crash(RuntimeError("peer closed")) is True
    deadline = time.monotonic() + 5
    while (not loads or b._mtp_runtime_fallback_in_progress) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert len(loads) == 1
    return loads[0]


GRAPH_ABORT_LOG = (
    "ROCm error: invalid argument\n"
    "  current device: 0, in function ggml_cuda_graph_evaluate_and_capture at ggml-cuda.cu:3000\n"
    "  cudaGraphLaunch(cuda_ctx->cuda_graph->instance, cuda_ctx->stream())\n"
    "D:/a/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu:110: ROCm error"
)
# Over-committed card (AMD CI, gfx1151): dies the same way with graphs off.
LOW_VRAM_LOG = (
    "ROCm error: unspecified launch failure\n"
    "  current device: 0, in function ggml_backend_cuda_synchronize at ggml-cuda.cu:2900\n"
    "  hipStreamSynchronize(cuda_ctx->stream())\n"
    "D:/a/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu:110: ROCm error"
)


@pytest.mark.parametrize(
    "code, log",
    [
        (HEAP_CORRUPTION, ""),
        (HEAP_CORRUPTION - (1 << 32), ""),
        (0xC0000005, "I sched_graph_realloc: graph reallocation: nodes = 86"),
        (0xC0000409, GRAPH_ABORT_LOG),
    ],
)
def test_hip_graph_crash_names_the_build(hip_build, code, log):
    got = LlamaCppBackend._hip_graph_crash_dir(_Crashed(hip_build, code), {}, log)
    assert got in (str(hip_build.parent), str(hip_build.parent).lower())


@pytest.mark.parametrize(
    "case",
    [
        "graphs_already_off",
        "not_hip",
        "clean_exit",
        "not_windows",
        "no_env",
        "abort_without_log",
        "low_vram_abort",
        "low_vram_heap",
        "oom_logged",
        "graph_in_build_path",
    ],
)
def test_hip_graph_crash_dir_declines(hip_build, monkeypatch, case):
    proc, env, log = _Crashed(hip_build), {}, ""
    if case == "graphs_already_off":
        env = {"GGML_CUDA_DISABLE_GRAPHS": "1"}
    elif case == "not_hip":
        (hip_build.parent / "ggml-hip.dll").unlink()
    elif case == "clean_exit":
        proc = _Crashed(hip_build, 0)
    elif case == "not_windows":
        monkeypatch.setattr(llama_cpp.sys, "platform", "linux")
    elif case == "no_env":
        env = None
    elif case == "abort_without_log":
        proc = _Crashed(hip_build, 0xC0000409)
    elif case == "low_vram_abort":
        proc, log = _Crashed(hip_build, 0xC0000409), LOW_VRAM_LOG
    elif case == "low_vram_heap":
        log = LOW_VRAM_LOG
    elif case == "graph_in_build_path":
        proc = _Crashed(hip_build, 0xC0000409)
        log = LOW_VRAM_LOG.replace("ggml-cuda.cu:2900", "D:/graphs/llama.cpp/ggml-cuda.cu:2900")
    elif case == "oom_logged":
        log = "E ggml_backend_cuda_buffer_type_alloc_buffer: allocating 512 MiB: out of memory"
    assert LlamaCppBackend._hip_graph_crash_dir(proc, env, log) is None


def test_first_hip_graph_crash_keeps_mtp_and_turns_graphs_off(hip_build, monkeypatch):
    b = _armed(_Crashed(hip_build), {})
    intent = _recover(b, monkeypatch)
    assert intent.speculative_type == "auto"
    assert b._spec_fallback_reason != "runtime_error"
    # The same intent must not be adopted as the dead server's state.
    assert not b.is_loaded
    assert b._hip_graphs_off_dirs == {LlamaCppBackend._hip_graph_crash_dir(b._process, {})}


def test_crash_with_graphs_already_off_drops_mtp(hip_build, monkeypatch):
    b = _armed(_Crashed(hip_build), {"GGML_CUDA_DISABLE_GRAPHS": "1"})
    intent = _recover(b, monkeypatch)
    assert intent.speculative_type == "off"
    assert b._spec_fallback_reason == "runtime_error"
    assert not b._hip_graphs_off_dirs


def test_vulkan_or_cuda_crash_still_drops_mtp(hip_build, monkeypatch):
    (hip_build.parent / "ggml-hip.dll").unlink()
    b = _armed(_Crashed(hip_build), {})
    assert _recover(b, monkeypatch).speculative_type == "off"


def test_plain_respawn_turns_graphs_off_too(hip_build, monkeypatch):
    proc = _Crashed(hip_build, 0xC0000005)
    b = _armed(proc, {})
    b._mtp_runtime_fallback_active = False
    monkeypatch.setattr(b, "_died_of_gpu_oom", lambda p: False)
    monkeypatch.setattr(b, "load_model", lambda intent: True)
    assert b._respawn_if_dead() is True
    assert b._hip_graphs_off_dirs == {LlamaCppBackend._hip_graph_crash_dir(proc, {})}


def test_low_vram_abort_still_drops_mtp(hip_build, monkeypatch):
    b = _armed(_Crashed(hip_build, 0xC0000409), {})
    b._stdout_lines = LOW_VRAM_LOG.splitlines()
    assert _recover(b, monkeypatch).speculative_type == "off"
    assert not b._hip_graphs_off_dirs


def test_graph_launch_abort_keeps_mtp(hip_build, monkeypatch):
    b = _armed(_Crashed(hip_build, 0xC0000409), {})
    b._stdout_lines = GRAPH_ABORT_LOG.splitlines()
    assert _recover(b, monkeypatch).speculative_type == "auto"
    assert b._hip_graphs_off_dirs


def test_launch_env_sets_disable_graphs_for_a_crashed_build():
    src = inspect.getsource(LlamaCppBackend.load_model)
    i = src.index("in self._hip_graphs_off_dirs")
    assert 'env["GGML_CUDA_DISABLE_GRAPHS"] = "1"' in src[i : i + 400]
    # Set after the inherited-env scrubs, so nothing downstream strips it.
    assert src.index("env.update(_key_env)") < i


def test_llama_update_clears_graphs_off_dirs_only_when_replaced():
    import utils.llama_cpp_update as upd

    src = inspect.getsource(upd)
    i = src.index("llama._llama_update_in_progress = False")
    assert "if runtime_replaced:\n" in src[i : i + 300]
    assert "llama._hip_graphs_off_dirs.clear()" in src[i : i + 300]
    i = src.index("runtime_replaced = not (")
    assert "new_backend == marker_backend(prior_marker)" in src[i : i + 300]
    assert "new_tag == prior_tag" in src[i : i + 300]


def test_hip_crash_is_not_read_as_an_outside_stop(hip_build, monkeypatch):
    b = _armed(_Crashed(hip_build), {})
    monkeypatch.setattr(b, "_respawn_if_dead", lambda: pytest.fail("crash read as a stop"))
    assert _recover(b, monkeypatch).speculative_type == "auto"
    assert b._hip_graphs_off_dirs


def test_outside_stop_respawns_without_turning_graphs_off(hip_build, monkeypatch):
    b = _armed(_Crashed(hip_build, 1), {})
    respawned = []
    monkeypatch.setattr(b, "_respawn_if_dead", lambda: respawned.append(1) or True)
    monkeypatch.setattr(b, "load_model", lambda intent: pytest.fail("stop must not reload"))
    started = b._maybe_recover_from_mtp_crash(RuntimeError("peer closed"))
    deadline = time.monotonic() + 5
    while started and not respawned and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not b._hip_graphs_off_dirs
    assert not b._mtp_runtime_fallback_in_progress


def test_second_crash_pins_the_served_context(hip_build, monkeypatch):
    b = _armed(_Crashed(hip_build), {"GGML_CUDA_DISABLE_GRAPHS": "1"})
    b._kv_cache_context_total = 32768
    intent = _recover(b, monkeypatch)
    assert intent.speculative_type == "off"
    assert intent.n_ctx == 32768


def test_replacement_dying_during_graphs_off_reload_still_drops_mtp(hip_build, monkeypatch):
    b = _armed(_Crashed(hip_build), {})
    loads = []

    def _load(intent):
        loads.append(intent)
        if len(loads) == 1:
            # Dies before the reload returns, so its watchdog finds the claim held.
            again = _Crashed(hip_build)
            b._process = again
            b._process_env = (again, {"GGML_CUDA_DISABLE_GRAPHS": "1"})
        return True

    monkeypatch.setattr(b, "load_model", _load)
    assert b._maybe_recover_from_mtp_crash(RuntimeError("peer closed")) is True
    deadline = time.monotonic() + 10
    while len(loads) < 2 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert [x.speculative_type for x in loads] == ["auto", "off"]
