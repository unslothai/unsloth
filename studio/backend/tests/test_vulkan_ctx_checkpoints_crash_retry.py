# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A Windows Vulkan access violation on a discrete AMD card before the first finished request
respawns once with --ctx-checkpoints 0 and keeps it for that model."""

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

ACCESS_VIOLATION = 0xC0000005
BINARY = r"C:\studio\llama.cpp\build-vulkan\bin\llama-server.exe"


class _Crashed:
    def __init__(
        self,
        code = ACCESS_VIOLATION,
        extra = (),
    ):
        self.args = [BINARY, "-m", r"C:\models\Qwen3.8-27B-Q4_K_M.gguf", "-c", "32768", *extra]
        self.returncode = code
        self.stdout = iter(())

    def poll(self):
        return self.returncode

    def terminate(self):
        pass

    def kill(self):
        pass

    def wait(self, timeout = None):
        return self.returncode


@pytest.fixture(autouse = True)
def windows(monkeypatch):
    monkeypatch.setattr(llama_cpp.sys, "platform", "win32")


def _armed(
    proc,
    env = None,
    *,
    mtp = False,
    flag = "--ctx-checkpoints",
):
    b = LlamaCppBackend()
    b._mtp_runtime_fallback_active = mtp
    b._process = proc
    b._process_env = (proc, {} if env is None else env)
    b._healthy = True
    b._vulkan_amd_ckpt_flag = flag
    b._last_load_intent = GgufLoadIntent(
        model_identifier = "unsloth/Qwen3.8-27B-GGUF",
        speculative_type = "auto" if mtp else None,
    )
    return b


@pytest.mark.parametrize("code", [ACCESS_VIOLATION, ACCESS_VIOLATION - (1 << 32)])
@pytest.mark.parametrize("extra", [(), ("--ctx-checkpoints", "12"), ("-ctxcp=4",)])
def test_first_request_access_violation_names_the_model(code, extra):
    assert code in (3221225477, -1073741819)
    proc = _Crashed(code, extra)
    key = _armed(proc)._vulkan_ckpt_crash_key(proc)
    assert key == LlamaCppBackend._ctx_checkpoints_off_key(proc.args)


@pytest.mark.parametrize(
    "case",
    [
        "not_armed",  # CUDA, ROCm, iGPU and shared-memory loads never arm
        "linux",
        "macos",
        "heap_corruption",
        "abort",
        "clean_exit",
        "after_first_request",
        "checkpoints_already_0",
        "env_checkpoints_0",
        "already_retried",
        "not_the_launched_child",
    ],
)
def test_crash_key_declines(monkeypatch, case):
    proc, env, flag = _Crashed(), {}, "--ctx-checkpoints"
    if case == "not_armed":
        flag = None
    elif case == "linux":
        monkeypatch.setattr(llama_cpp.sys, "platform", "linux")
    elif case == "macos":
        monkeypatch.setattr(llama_cpp.sys, "platform", "darwin")
    elif case == "heap_corruption":
        proc = _Crashed(0xC0000374)
    elif case == "abort":
        proc = _Crashed(0xC0000409)
    elif case == "clean_exit":
        proc = _Crashed(0)
    elif case == "checkpoints_already_0":
        proc = _Crashed(extra = ("--ctx-checkpoints", "0"))
    elif case == "env_checkpoints_0":
        env = {"LLAMA_ARG_CTX_CHECKPOINTS": "0"}
    b = _armed(proc, env, flag = flag)
    if case == "after_first_request":
        b._served_process = proc
    elif case == "already_retried":
        b._ctx_checkpoints_off_keys.add(LlamaCppBackend._ctx_checkpoints_off_key(proc.args))
    elif case == "not_the_launched_child":
        b._process_env = (_Crashed(), {})
    assert b._vulkan_ckpt_crash_key(proc) is None


def _rows(*rows):
    return lambda binary = None: [
        {"index": i, "is_igpu": igpu, "type_known": known, "name": name}
        for i, (name, igpu, known) in enumerate(rows)
    ]


@pytest.mark.parametrize(
    "rows, pins, want",
    [
        ((("AMD Radeon AI PRO R9700", False, True),), None, True),
        ((("AMD Radeon RX 9070 XT", False, True), ("AMD Radeon(TM) 890M", True, True)), [0], True),
        ((("AMD Radeon(TM) 8060S Graphics", True, True),), None, False),  # Strix Halo iGPU
        ((("NVIDIA GeForce RTX 5090", False, True),), None, False),
        ((("Intel(R) Arc(TM) B580 Graphics", False, True),), None, False),
        ((("AMD Radeon RX 9070 XT", False, False),), None, False),  # type unread
        ((("", False, True),), None, False),  # name unread
        ((), None, False),
    ],
)
def test_arming_needs_every_target_to_be_a_discrete_amd_card(monkeypatch, rows, pins, want):
    monkeypatch.setattr(LlamaCppBackend, "_run_vulkan_probe", staticmethod(_rows(*rows)))
    assert LlamaCppBackend._vulkan_targets_are_amd_discrete(BINARY, pins) is want


def test_arming_is_windows_vulkan_and_not_shared_memory_only():
    src = inspect.getsource(LlamaCppBackend.load_model)
    i = src.index("self._vulkan_amd_ckpt_flag = (")
    arm = src[i : i + 700]
    for gate in (
        'sys.platform == "win32"',
        "and is_vulkan_backend",
        "not self._offload_target_shares_system_memory(",
        "self._vulkan_targets_are_amd_discrete(",
        "else None",
    ):
        assert gate in arm


@pytest.mark.parametrize(
    "extra",
    [(), ("--ctx-checkpoints", "12"), ("-ctxcp", "8", "--swa-checkpoints", "4"), ("-ctxcp=4",)],
)
def test_retry_argv_has_checkpoints_0_exactly_once(extra):
    base = _Crashed().args
    out = LlamaCppBackend._with_ctx_checkpoints_off([*base, *extra, "--jinja"], "--ctx-checkpoints")
    assert out == [*base, "--jinja", "--ctx-checkpoints", "0"]
    assert sum(a in ("-ctxcp", "--ctx-checkpoints", "--swa-checkpoints") for a in out) == 1
    assert not any(a.startswith("-ctxcp=") for a in out)


def test_plain_respawn_retries_once_with_checkpoints_off(monkeypatch):
    proc = _Crashed()
    b = _armed(proc)
    loads = []
    monkeypatch.setattr(b, "_died_of_gpu_oom", lambda p: False)
    monkeypatch.setattr(b, "load_model", lambda intent: loads.append(intent) or True)
    assert b._respawn_if_dead() is True
    assert b._ctx_checkpoints_off_keys == {LlamaCppBackend._ctx_checkpoints_off_key(proc.args)}
    assert loads == [b._last_load_intent]
    # The respawned child runs with checkpoints off; its own crash is not retried again.
    again = _Crashed(extra = ("--ctx-checkpoints", "0"))
    b._process, b._process_env, b._healthy = again, (again, {}), True
    assert b._respawn_if_dead() is True
    assert len(b._ctx_checkpoints_off_keys) == 1
    assert b._vulkan_ckpt_crash_key(again) is None


@pytest.mark.parametrize("served", [False, True])
def test_plain_respawn_after_a_served_request_keeps_checkpoints(monkeypatch, served):
    proc = _Crashed()
    b = _armed(proc)
    if served:
        b._served_process = proc
    monkeypatch.setattr(b, "_died_of_gpu_oom", lambda p: False)
    monkeypatch.setattr(b, "load_model", lambda intent: True)
    assert b._respawn_if_dead() is True
    assert bool(b._ctx_checkpoints_off_keys) is not served


def test_launch_rewrites_argv_for_a_crashed_model():
    src = inspect.getsource(LlamaCppBackend.load_model)
    i = src.index("in self._ctx_checkpoints_off_keys")
    assert "self._with_ctx_checkpoints_off(run_cmd, _ckpt_flag)" in src[i : i + 400]
    # Before the argv is recorded and spawned, so every launch rung gets it.
    assert i < src.index("Starting llama-server: ", i) < src.index("subprocess.Popen(", i)


def _recover(b, monkeypatch):
    loads = []
    monkeypatch.setattr(b, "load_model", lambda intent: loads.append(intent) or True)
    assert b._maybe_recover_from_mtp_crash(RuntimeError("peer closed")) is True
    deadline = time.monotonic() + 5
    while (not loads or b._mtp_runtime_fallback_in_progress) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert len(loads) == 1
    return loads[0]


def test_mtp_crash_keeps_mtp_and_turns_checkpoints_off(monkeypatch):
    b = _armed(_Crashed(), mtp = True)
    intent = _recover(b, monkeypatch)
    assert intent.speculative_type == "auto"
    assert not b.is_loaded
    assert len(b._ctx_checkpoints_off_keys) == 1


def test_mtp_crash_with_checkpoints_already_off_drops_mtp(monkeypatch):
    b = _armed(_Crashed(extra = ("--ctx-checkpoints", "0")), mtp = True)
    assert _recover(b, monkeypatch).speculative_type == "off"
    assert not b._ctx_checkpoints_off_keys


@pytest.mark.parametrize("healthy", [True, False])
def test_only_a_request_after_publish_counts_as_served(healthy):
    proc = _Crashed()
    proc.stdout = iter(["slot      release: id  0 | task 0 | stop processing: n_tokens = 9\n"])
    b = _armed(proc)
    b._healthy = healthy  # Studio's own probes run before publish
    b._drain_stdout()
    assert (b._served_process is proc) is healthy
