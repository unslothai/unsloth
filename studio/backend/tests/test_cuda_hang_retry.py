# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A CUDA launch that hung (ggml-org/llama.cpp#27330) is restarted with GGML_CUDA_DISABLE_GRAPHS=1, once and only there."""

from __future__ import annotations

import subprocess
import threading
import time
from unittest.mock import patch

import pytest

import core.inference.llama_cpp as lc
import routes.inference as inference_route
from core.inference.llama_cpp import GgufLoadIntent, LlamaCppBackend

from . import _sidecar_fit_helpers as h

OFF = "GGML_CUDA_DISABLE_GRAPHS"
BINARY = "/fake/llama-server"
_REAL_POPEN = subprocess.Popen


def _hang(src, device = 0):
    return [
        "2.20.802.266 E CUDA error: the launch timed out and was terminated",
        f"2.20.802.485 E   current device: {device}, in function ggml_backend_cuda_set_tensor_async at {src}:3436",
        "2.20.802.487 E   cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cuda_ctx->stream())",
        f"{src}:143: CUDA error",
    ]


# ggml's abort: SIGABRT with a backtrace on Linux, 0xC0000409 on Windows.
LINUX = (
    -6,
    _hang("/home/runner/work/ggml-cuda.cu") + ["libggml-base.so.1(ggml_abort+0x152)"] * 300,
)
WINDOWS = (0xC0000409, _hang("D:\\a\\ggml\\src\\ggml-cuda\\ggml-cuda.cu"))
OTHER_ERROR = [
    x.replace("the launch timed out and was terminated", "unspecified launch failure")
    for x in LINUX[1]
]


class _Server:
    """Stand-in llama-server: runs until crash() gives it an exit code and its last lines."""

    pid = 2**31 - 1
    stdout = ()

    def __init__(self, args):
        self.args, self.returncode = list(args), None

    def crash(self, backend, end):
        self.returncode, lines = end
        backend._stdout_lines.extend(lines)

    def poll(self):
        return self.returncode

    def wait(self, timeout = None):
        return self.returncode

    terminate = kill = lambda self: None


@pytest.fixture
def studio(tmp_path, monkeypatch):
    """A loaded backend and the environment of each llama-server it started."""
    for name in (OFF, "UNSLOTH_CUDA_HANG_RETRY"):
        monkeypatch.delenv(name, raising = False)
    backend, gguf = h.cards(tmp_path)
    backend._model_identifier = "test"
    monkeypatch.setattr(backend, "_server_socket_is_open", lambda: False)
    monkeypatch.setattr(backend, "_start_mtp_crash_watchdog", lambda: None)
    envs = []

    def popen(cmd, **kwargs):
        if not cmd or str(cmd[0]) != BINARY:
            return _REAL_POPEN(cmd, **kwargs)
        envs.append({k: v for k, v in kwargs["env"].items() if k != "PYTEST_CURRENT_TEST"})
        return _Server(cmd)

    intent = GgufLoadIntent(gguf_path = str(gguf), model_identifier = "test", n_ctx = 8192)
    with patch.object(subprocess, "Popen", side_effect = popen):
        assert backend.load_model(intent)
        yield backend, envs, intent


@pytest.mark.parametrize("end", [LINUX, WINDOWS], ids = ["linux", "windows"])
def test_a_hung_launch_restarts_without_graphs_until_the_user_loads_again(studio, monkeypatch, end):
    backend, envs, intent = studio
    assert OFF not in envs[-1]
    backend._process.crash(backend, end)
    assert backend._respawn_if_dead()
    assert len(envs) == 2 and envs[-1][OFF] == "1"
    changed = {k for k in {*envs[0], *envs[1]} if envs[0].get(k) != envs[1].get(k)}
    assert changed == {OFF}
    warning = backend.last_load_warning
    assert "without recorded CUDA graphs" in warning and "UNSLOTH_CUDA_HANG_RETRY=0" in warning
    # Hangs again with graphs off: no loop, and the chat says why.
    backend._process.crash(backend, end)
    assert not backend._respawn_if_dead() and not backend._respawn_if_dead()
    assert len(envs) == 2 and not backend.is_loaded
    monkeypatch.setattr(inference_route, "get_llama_cpp_backend", lambda: backend)
    lost = RuntimeError("Lost connection to llama-server")
    assert inference_route._friendly_error(lost) == backend._CUDA_HANG_AGAIN
    # So does the next message, and nothing reads the dead server as a load in progress.
    assert inference_route._no_model_loaded_detail("No model") == backend._CUDA_HANG_AGAIN
    assert not backend.is_active
    # The user loads the same model again: a new server, graphs on.
    assert backend.load_model(intent)
    assert len(envs) == 3 and OFF not in envs[-1]
    assert inference_route._friendly_error(lost) == inference_route._LOST_CONNECTION_MSG
    assert inference_route._no_model_loaded_detail("No model").startswith("No model")
    # A later crash of another kind keeps graphs on.
    backend._process.crash(backend, (-11, ["segmentation fault"]))
    assert backend._respawn_if_dead()
    assert OFF not in envs[-1]


@pytest.mark.parametrize(
    "end",
    [
        (-11, []),
        (-6, OTHER_ERROR),
        (-9, ["llama: the launch timed out and was terminated, he said"]),
        (0xC0000409, [x.replace("CUDA error", "ROCm error") for x in WINDOWS[1]]),
    ],
    ids = ["segfault", "other_cuda_error", "text_only", "radeon"],
)
def test_a_normal_crash_restarts_as_today(studio, end):
    backend, envs, _ = studio
    backend._process.crash(backend, end)
    assert backend._respawn_if_dead()
    assert envs[1] == envs[0]
    assert "without recorded CUDA graphs" not in (backend.last_load_warning or "")


@pytest.mark.parametrize("name, value", [("UNSLOTH_CUDA_HANG_RETRY", "0"), (OFF, "0")])
def test_the_switch_and_a_value_of_the_user_are_kept(studio, monkeypatch, name, value):
    backend, envs, intent = studio
    monkeypatch.setenv(name, value)
    backend.unload_model()
    assert backend.load_model(intent)
    backend._process.crash(backend, LINUX)
    assert backend._respawn_if_dead()
    assert envs[-1].get(OFF) == envs[-2].get(OFF) == (value if name == OFF else None)


def test_a_user_load_during_the_stop_stays_loaded(monkeypatch):
    monkeypatch.delenv("UNSLOTH_CUDA_HANG_RETRY", raising = False)
    b = LlamaCppBackend()
    b._last_load_intent = GgufLoadIntent(model_identifier = "test", speculative_type = "auto")
    b._cuda_graphs_off = (BINARY, None)
    dead, new = _Server([BINARY]), _Server([BINARY])
    b._process, b._process_env = dead, (dead, {OFF: "1"})
    b._mtp_runtime_fallback_active = b._healthy = True
    dead.crash(b, LINUX)

    def user_load():
        with b._serial_load_lock:
            b._process, b._process_env, b._healthy = new, (new, {}), True
            b._cuda_graphs_off = b.cuda_hang_stopped = None

    user = threading.Thread(target = user_load)

    class _Drain:
        def join(self, timeout = None):
            if user.ident is None:
                user.start()
            user.join(0.3)

    b._stdout_thread = _Drain()
    assert b._maybe_recover_from_mtp_crash(RuntimeError("peer closed"))
    end = time.monotonic() + 10
    while b._mtp_runtime_fallback_in_progress and time.monotonic() < end:
        time.sleep(0.02)
    user.join(5)
    assert b._process is new and b.is_loaded and b.cuda_hang_stopped is None


def test_only_the_card_that_hung(studio):
    backend, _, _ = studio
    backend._child_gpu_physical_ids = (3, 1)
    backend._process.crash(backend, (-6, _hang("ggml-cuda.cu", device = 1)))
    backend._cuda_graphs_off = backend._cuda_hang_of(backend._process)
    assert backend._cuda_graphs_off[1] == 1
    assert not backend._cuda_graphs_off_for(BINARY, (1,)), "a load by the user"
    with lc._automatic_recovery_load():
        assert backend._cuda_graphs_off_for(BINARY, (1, 2))
        assert not backend._cuda_graphs_off_for(BINARY, (3,))
        assert not backend._cuda_graphs_off_for("/other/build/llama-server", (1,))


def test_the_first_hang_keeps_mtp_and_the_second_stops(monkeypatch):
    monkeypatch.delenv("UNSLOTH_CUDA_HANG_RETRY", raising = False)
    b, loads = LlamaCppBackend(), []
    b._last_load_intent = GgufLoadIntent(model_identifier = "test", speculative_type = "auto")
    monkeypatch.setattr(b, "load_model", lambda intent: loads.append(intent) or True)

    def crash(env):
        b._process = _Server([BINARY])
        b._process_env = (b._process, env)
        b._mtp_runtime_fallback_active = b._healthy = True
        b._process.crash(b, LINUX)
        n = len(loads)
        assert b._maybe_recover_from_mtp_crash(RuntimeError("peer closed"))
        end = time.monotonic() + 5
        while b._mtp_runtime_fallback_in_progress and time.monotonic() < end:
            time.sleep(0.02)
        return [intent.speculative_type for intent in loads[n:]]

    assert crash({}) == ["auto"]
    assert b._cuda_graphs_off is not None and "without recorded CUDA graphs" in b._last_load_warning
    assert crash({OFF: "1"}) == []
    assert b.cuda_hang_stopped and not b._respawn_if_dead()
