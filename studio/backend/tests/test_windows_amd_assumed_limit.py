# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""AMD graphics that share the RAM, on a PC size where Windows' limit is assumed, not measured: the first start stays as
it is, and only an abort like the one past the measured limit brings the assumed one. The crash is simulated."""

import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from unittest.mock import patch

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_llama_cpp_placement as placement  # noqa: E402

import core.inference.llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import GgufLoadIntent, LlamaCppBackend as B  # noqa: E402

MIB = 1024 * 1024
OWN, SHARED, RAM = 512, 51_200, 64_000  # 64 GB PC that lends 80%
FREE = int((OWN + SHARED) * 0.95) - 1024
LIMIT = OWN + int(RAM * lc._WINDOWS_AMD_SHARED_OF_RAM)
ABORT = 0xC0000409
SILENT = "0.11.787.368 I cmn  common_init_: warming up the model with an empty run - please wait ... (--no-warmup to disable)"
PINNED = "0.11.782.326 W ggml_vulkan: Failed to allocate pinned memory\n"


@pytest.fixture
def pc(tmp_path, monkeypatch):
    """load(outcomes) -> the argv of every start; an outcome is (exit code, log), none left = it comes up."""
    import utils.hardware.hardware as hw

    monkeypatch.setattr(lc, "studio_root", lambda: tmp_path / "home")
    monkeypatch.delenv(lc._WINDOWS_AMD_COUNTS_OTHERS_ENV, raising = False)
    row = {
        "index": 0,
        "name": "AMD Radeon(TM) 890M Graphics",
        "total_mib": OWN + SHARED,
        "free_mib": FREE,
    }
    monkeypatch.setattr(B, "_run_vulkan_probe", staticmethod(lambda binary = None: [dict(row)]))
    own = staticmethod(lambda *a, **k: OWN * MIB)
    monkeypatch.setattr(B, "_igpu_dedicated_memory_bytes", own)
    monkeypatch.setattr(hw, "windows_amd_others_bytes", lambda card_bytes = None: 500 * MIB)
    monkeypatch.setattr(B, "_other_servers_running", lambda self: False)
    ram = {"mib": RAM}
    monkeypatch.setattr(B, "_total_system_memory_mib", staticmethod(lambda: ram["mib"]))
    monkeypatch.setattr(B, "_available_system_memory_mib", staticmethod(lambda: ram["mib"] - 9_000))
    real_net = B._net_of_windows_amd_others

    def net(self, *args, **kwargs):
        # Windows for this rule alone: the rest of the load runs as on the test host.
        with patch.object(lc.sys, "platform", "win32"):
            return real_net(self, *args, **kwargs)

    monkeypatch.setattr(B, "_net_of_windows_amd_others", net)
    driver = {"driver_version": "32.0.31007.1017"}
    monkeypatch.setattr(hw, "_windows_amd_adapter_records_or_none", lambda *a: {1: dict(driver)})

    def load(
        outcomes = (),
        *,
        size_mib = 40_000,
        cancel_event = None,
        **settings,
    ):
        backend, gguf = placement._backend(tmp_path, vulkan = True, memory = [(0, FREE, 0)])
        if cancel_event is not None:
            backend._cancel_event = cancel_event
        os.utime(gguf, ns = (load.model_mtime, load.model_mtime))
        backend._get_gguf_size_bytes = lambda _path: size_mib * MIB
        caps = {"supports_fit_target": True, "supports_fit_ctx": True, "supports_kv_unified": True}
        backend.probe_server_capabilities = lambda _binary = None: dict(caps)
        spawned, outcomes = [], list(outcomes)

        def fake_popen(cmd, **kwargs):
            if not cmd or str(cmd[0]) != "/fake/llama-server":
                return placement._REAL_POPEN(cmd, **kwargs)
            spawned.append(list(cmd))
            i = len(spawned) - 1
            rc, out = outcomes[i] if i < len(outcomes) else (None, "")
            return type(
                "Process",
                (),
                {
                    "pid": 2**31 - 1,
                    "stdout": iter([line + "\n" for line in out.splitlines()]),
                    "returncode": rc,
                    "poll": lambda self: rc,
                    "terminate": lambda self: None,
                    "wait": lambda self, timeout = None: rc or 0,
                    "kill": lambda self: None,
                },
            )()

        def health(timeout, **_kw):
            i = len(spawned) - 1
            if i < len(outcomes):
                backend._stdout_lines = outcomes[i][1].splitlines()
                return False
            return True

        backend._wait_for_health = health
        intent = GgufLoadIntent(gguf_path = str(gguf), model_identifier = "test", **settings)
        with patch.object(subprocess, "Popen", side_effect = fake_popen):
            try:
                loaded, error = backend.load_model(intent), None
            except RuntimeError as e:
                loaded, error = False, e
        return spawned, loaded, error

    load.ram, load.driver, load.model_mtime = ram, driver, 1_700_000_000 * 10**9
    load.home = tmp_path / "home"
    return load


def _fit(cmd):
    return cmd[cmd.index("--fit") + 1] if "--fit" in cmd else "on"


def _target(cmd):
    return float(cmd[cmd.index("--fit-target") + 1]) if "--fit-target" in cmd else 0.0


def test_a_first_start_that_works_stays_as_it_is(pc):
    spawned, loaded, _ = pc()
    assert loaded and len(spawned) == 1 and _fit(spawned[0]) == "off"
    assert not (pc.home / lc._WINDOWS_AMD_LIMITS_FILE).exists()


def test_the_start_after_a_silent_abort_has_the_assumed_limit_and_is_remembered(pc):
    spawned, loaded, _ = pc([(ABORT, SILENT)])
    assert loaded and len(spawned) == 2
    assert _fit(spawned[0]) == "off"
    # 40000 MiB and their buffers do not fit within the limit: llama.cpp fills the GPU no further than that.
    assert _fit(spawned[1]) == "on" and FREE + 1024 - _target(spawned[1]) <= LIMIT - 500
    again, loaded, _ = pc()
    assert loaded and [_target(c) for c in again] == [_target(spawned[1])]


def test_a_warning_is_no_cause(pc):
    spawned, loaded, _ = pc([(ABORT, PINNED + SILENT)])
    assert loaded and _target(spawned[1]) > 6_000


def test_another_model_and_another_pc_do_not_inherit_it(pc):
    pc([(ABORT, SILENT)])
    assert _fit(pc(size_mib = 39_500)[0][0]) == "off"
    pc.ram["mib"] = 60_000
    assert _fit(pc()[0][0]) == "off"


@pytest.mark.parametrize(
    "code, log",
    [
        (ABORT, SILENT + "\nD:/a/ggml/src/ggml.c:1: GGML_ASSERT(a) failed"),
        (ABORT, SILENT + "\n0.11.790.001 E llama_model_load: error loading model"),
        (0xC0000005, SILENT),
        (1, SILENT),
    ],
)
def test_another_cause_keeps_todays_second_start(pc, code, log):
    spawned, _, _ = pc([(code, log)])
    assert _target(spawned[1]) < 6_000
    assert not (pc.home / lc._WINDOWS_AMD_LIMITS_FILE).exists()


def test_a_small_model_keeps_todays_second_start(pc):
    spawned, _, _ = pc([(ABORT, SILENT)], size_mib = 20_000)
    assert len(spawned) == 2 and _target(spawned[1]) < 6_000


def test_no_more_starts_than_today_when_nothing_helps(pc, monkeypatch):
    never = [(ABORT, SILENT)] * 20
    ours, loaded, error = pc(never)
    assert not loaded and error is not None
    assert not (pc.home / lc._WINDOWS_AMD_LIMITS_FILE).exists()
    monkeypatch.setenv(lc._WINDOWS_AMD_COUNTS_OTHERS_ENV, "0")
    today, _, _ = pc(never)
    assert len(ours) <= len(today) == 4


def test_a_context_of_the_user_stays(pc):
    spawned, loaded, _ = pc([(ABORT, SILENT)], n_ctx = 8192)
    assert loaded and [c[c.index("-c") + 1] for c in spawned] == ["8192", "8192"]


@pytest.mark.parametrize("changed", ["driver", "llama.cpp", "model", "windows"])
def test_a_change_gets_todays_first_start_again(pc, monkeypatch, changed):
    build = ["b1"]
    monkeypatch.setattr(B, "_binary_revision", staticmethod(lambda binary: tuple(build)))
    pc([(ABORT, SILENT)])
    assert _fit(pc()[0][0]) == "on"
    if changed == "driver":
        pc.driver["driver_version"] = "32.0.32015.2008"
    elif changed == "llama.cpp":
        build[0] = "b2"
    elif changed == "model":
        pc.model_mtime += 10**9
    else:
        monkeypatch.setattr(lc.platform, "version", lambda: "10.0.99999")
    spawned, loaded, _ = pc([(ABORT, SILENT)])
    assert loaded and [_fit(c) for c in spawned] == ["off", "on"]
    assert _fit(pc()[0][0]) == "on"
    assert len(json.loads((pc.home / lc._WINDOWS_AMD_LIMITS_FILE).read_text())) == 1


def test_a_limit_that_did_not_help_is_not_remembered(pc):
    spawned, loaded, _ = pc([(ABORT, SILENT), (ABORT, SILENT)])
    assert len(spawned) == 3
    assert not (pc.home / lc._WINDOWS_AMD_LIMITS_FILE).exists()


def test_planning_again_does_not_undo_an_unload(pc):
    cleared = []

    class Cancel(threading.Event):
        def clear(self):
            cleared.append(getattr(lc._ASSUMED_LIMIT_PLAN, "active", False))
            super().clear()

    spawned, loaded, _ = pc([(ABORT, SILENT)], cancel_event = Cancel())
    assert loaded and len(spawned) == 2 and cleared == [False]
