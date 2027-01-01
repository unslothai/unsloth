# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import inspect
import sys
import types
from pathlib import Path

import pytest

import core.inference.llama_cpp as llama_cpp_module
from core.inference.llama_cpp import (
    LlamaCppBackend,
    _WINDOWS_GPU_COMMIT_HEADROOM_WARN_MIB,
    _WindowsPagefile,
)

_GB = 1024**3
_MIB = 1024
_CARD = [(0, int(15.5 * _MIB))]


@pytest.fixture(autouse = True)
def _legacy_warn_threshold(monkeypatch):
    # These tests assume a 4 GiB threshold; the shipped 1 GiB one is pinned below.
    monkeypatch.setattr(llama_cpp_module, "_WINDOWS_GPU_COMMIT_HEADROOM_WARN_MIB", 4096)


def _backend(
    model_gb = 20.0,
    kv_gb = 1.5,
    compute_gb = 0.5,
    backends = ("cuda",),
):
    backend = object.__new__(LlamaCppBackend)
    backend._last_load_warning = None
    backend._gguf_read_bytes = lambda _path: int(model_gb * _GB)
    backend._lazy_read_host_bytes = lambda *a, **k: 0
    backend.probe_server_capabilities = lambda *a, **k: {}
    backend._unloaded_nextn_bytes = lambda _path: 0
    backend._estimate_kv_cache_bytes = lambda n_ctx, cache_type = None, **k: (
        int(kv_gb * _GB) if n_ctx else 0
    )
    backend._estimate_compute_buffer_bytes = lambda **k: int(compute_gb * _GB)
    backend._compute_buffer_ctx_bytes = lambda *a, **k: 0
    backend._context_length = 83456
    backend._gguf_tensor_scan = lambda _path: ("qwen3moe", {}, 0)
    backend._installed_ggml_backends = lambda binary = None: frozenset({"base", "cpu", *backends})
    return backend


def _cmd(*extra):
    return ["llama-server", "-m", "model.gguf", "-c", "83456", *extra]


@pytest.fixture
def windows(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(LlamaCppBackend, "_integrated_cuda_gpu_ids", staticmethod(lambda: set()))
    monkeypatch.setattr(
        LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: set())
    )
    monkeypatch.setattr(
        llama_cpp_module, "_windows_pagefile_state", lambda: _WindowsPagefile("custom", 0)
    )


def _notice(
    backend,
    headroom_mib,
    cmd = None,
    gpus = _CARD,
    **kwargs,
):
    return backend._windows_gpu_commit_prelaunch_notice(
        cmd or _cmd(),
        gpus,
        {},
        binary = "llama-server.exe",
        commit_headroom_mib = headroom_mib,
        **kwargs,
    )


class TestPreLaunchWarning:
    def test_gpu_share_that_exhausts_the_headroom_is_warned_before_launch(self, windows):
        # 15.5 GiB free less the 1 GiB fit margin puts 14.5 GiB on the GPU.
        msg = _notice(_backend(), 15 * _MIB)
        assert msg is not None
        assert "14.5 GiB on the GPU" in msg
        assert "15.0 GiB of commit is free" in msg and "0.2 GiB would be left" in msg
        assert "Loading anyway" in msg
        assert "Let Windows manage the page file size, or raise it by at least 4 GiB" in msg
        assert "Virtual memory" in msg
        assert "\u2014" not in msg

    def test_fully_resident_load_is_priced_by_what_it_puts_on_the_gpu(self, windows):
        backend = _backend(model_gb = 8.0)
        msg = _notice(backend, 12 * _MIB, gpus = [(0, 31 * _MIB)])
        assert msg is not None and "10.0 GiB on the GPU" in msg
        assert _notice(backend, 15 * _MIB, gpus = [(0, 31 * _MIB)]) is None

    def test_private_host_bytes_count_too(self, windows):
        # --no-mmap copies what the card cannot hold into private memory.
        msg = _notice(_backend(), 22 * _MIB, cmd = _cmd("--no-mmap"))
        assert msg is not None and "in system RAM" in msg
        assert _notice(_backend(), 22 * _MIB) is None

    def test_room_left_means_no_warning(self, windows):
        # Fully resident: 10 GiB on the GPU, nothing private.
        backend, gpus = _backend(model_gb = 8.0), [(0, 31 * _MIB)]
        room = 10 * _MIB + llama_cpp_module._WINDOWS_GPU_COMMIT_HEADROOM_WARN_MIB
        assert _notice(backend, room, gpus = gpus) is None
        assert _notice(backend, room - 1, gpus = gpus) is not None

    def test_unreadable_headroom_never_warns(self, windows, monkeypatch):
        monkeypatch.setattr(llama_cpp_module, "_windows_host_commit_headroom_mib", lambda: None)
        assert _notice(_backend(), None) is None

    def test_headroom_is_read_when_not_passed(self, windows, monkeypatch):
        monkeypatch.setattr(
            llama_cpp_module, "_windows_host_commit_headroom_mib", lambda: 15 * _MIB
        )
        assert _notice(_backend(), None) is not None

    @pytest.mark.parametrize("platform", ["linux", "darwin"])
    def test_not_windows_never_warns(self, windows, monkeypatch, platform):
        monkeypatch.setattr(sys, "platform", platform)
        assert _notice(_backend(), 1 * _MIB) is None

    def test_integrated_or_unified_gpus_are_left_to_their_own_paths(self, windows, monkeypatch):
        assert _notice(_backend(), 1 * _MIB, shared_gpu_ids = {0}) is None
        assert _notice(_backend(), 1 * _MIB, integrated_gpu_ids = frozenset({0})) is None
        monkeypatch.setattr(LlamaCppBackend, "_integrated_cuda_gpu_ids", staticmethod(lambda: {0}))
        assert _notice(_backend(), 1 * _MIB) is None

    def test_cpu_only_child_or_build_is_skipped(self, windows):
        assert _notice(_backend(), 1 * _MIB, child_has_no_gpu = True) is None
        assert _notice(_backend(backends = ()), 1 * _MIB) is None
        assert _notice(_backend(backends = ("vulkan",)), 1 * _MIB) is not None

    def test_kv_kept_on_the_host_is_not_gpu_commit(self, windows):
        backend = _backend(model_gb = 8.0, kv_gb = 6.0)
        on_gpu = _notice(backend, 18 * _MIB, gpus = [(0, 31 * _MIB)])
        assert on_gpu is not None and "14.5 GiB on the GPU" in on_gpu
        off_gpu = _notice(backend, 18 * _MIB, cmd = _cmd("--no-kv-offload"), gpus = [(0, 31 * _MIB)])
        # The KV moves to private host memory: still commit, but no longer GPU commit.
        assert off_gpu is not None and "8.5 GiB on the GPU" in off_gpu

    def test_a_failed_estimate_never_fails_the_load(self, windows):
        backend = _backend()

        def boom(_path):
            raise OSError("unreadable GGUF")

        backend._gguf_read_bytes = boom
        assert _notice(backend, 1 * _MIB) is None


class TestPageFile:
    def test_system_managed_growth_that_covers_the_load_suppresses_it(self, windows, monkeypatch):
        monkeypatch.setattr(
            llama_cpp_module,
            "_windows_pagefile_state",
            lambda: _WindowsPagefile("system", 40 * _MIB),
        )
        assert _notice(_backend(), 15 * _MIB) is None

    def test_system_managed_growth_that_falls_short_is_worded_for_it(self, windows, monkeypatch):
        monkeypatch.setattr(
            llama_cpp_module,
            "_windows_pagefile_state",
            lambda: _WindowsPagefile("system", 2 * _MIB),
        )
        msg = _notice(_backend(), 15 * _MIB)
        assert msg is not None
        assert "Windows manages the page file size here" in msg and "2.0 GiB more" in msg
        assert "at least 2 GiB larger" in msg
        assert "Let Windows manage" not in msg

    def test_custom_size_that_can_still_grow_counts_that_growth(self, windows, monkeypatch):
        monkeypatch.setattr(
            llama_cpp_module,
            "_windows_pagefile_state",
            lambda: _WindowsPagefile("custom", 3 * _MIB),
        )
        msg = _notice(_backend(), 15 * _MIB)
        assert msg is not None and "raise it by at least 1 GiB" in msg

    @pytest.mark.parametrize("state", [None, _WindowsPagefile("none", 0)])
    def test_unreadable_or_no_page_file_keeps_the_plain_advice(self, windows, monkeypatch, state):
        monkeypatch.setattr(llama_cpp_module, "_windows_pagefile_state", lambda: state)
        msg = _notice(_backend(), 15 * _MIB)
        assert msg is not None and "Let Windows manage the page file size" in msg

    @pytest.mark.parametrize(
        ("lines", "want"),
        [
            (["?:\\pagefile.sys"], [("?:\\pagefile.sys", None)]),
            (["C:\\pagefile.sys 0 0"], [("C:\\pagefile.sys", None)]),
            (["C:\\pagefile.sys"], [("C:\\pagefile.sys", None)]),
            (
                ["C:\\pagefile.sys 4096 8192", "D:\\pagefile.sys 1024 1024"],
                [("C:\\pagefile.sys", 8192), ("D:\\pagefile.sys", 1024)],
            ),
            ([""], []),
            ([], []),
        ],
    )
    def test_paging_files_entries(self, lines, want):
        assert llama_cpp_module._parse_paging_files(lines) == want

    def _registry(
        self,
        monkeypatch,
        paging_files,
        automatic = None,
        in_use = None,
    ):
        values = {"PagingFiles": (paging_files, 7)}
        if in_use is not None:
            values["ExistingPageFiles"] = (in_use, 7)
        if automatic is not None:
            values["AutomaticManagedPagefile"] = (automatic, 4)

        class _Key:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        def query(_key, name):
            if name not in values:
                raise FileNotFoundError(name)
            return values[name]

        fake = types.SimpleNamespace(
            HKEY_LOCAL_MACHINE = object(), OpenKey = lambda *a: _Key(), QueryValueEx = query
        )
        monkeypatch.setitem(sys.modules, "winreg", fake)

    def _disk(
        self,
        monkeypatch,
        current_mib,
        total_mib,
        free_mib,
        ram_mib = 32 * _MIB,
    ):
        monkeypatch.setattr(llama_cpp_module, "_windows_total_ram_mib", lambda: ram_mib)
        monkeypatch.setattr(
            llama_cpp_module,
            "_windows_pagefile_disk",
            lambda path, drive: (current_mib, total_mib, free_mib),
        )

    def test_system_managed_grows_to_three_times_ram_within_volume_and_free_space(
        self, monkeypatch
    ):
        monkeypatch.setattr(sys, "platform", "win32")
        self._registry(monkeypatch, ["?:\\pagefile.sys"])
        # 32 GiB of RAM gives a 96 GiB maximum, under the volume's total / 8; 4 GiB is used.
        self._disk(monkeypatch, 4 * _MIB, 1024 * _MIB, 500 * _MIB)
        state = llama_cpp_module._windows_pagefile_state()
        assert state == _WindowsPagefile("system", 92 * _MIB)
        self._disk(monkeypatch, 4 * _MIB, 256 * _MIB, 500 * _MIB)
        assert llama_cpp_module._windows_pagefile_state().growth_mib == 28 * _MIB
        # Free disk space caps it, keeping 1 GB free.
        self._disk(monkeypatch, 4 * _MIB, 1024 * _MIB, 11 * _MIB)
        assert llama_cpp_module._windows_pagefile_state().growth_mib == 10 * _MIB

    def test_fixed_size_cannot_grow(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "win32")
        self._registry(monkeypatch, ["C:\\pagefile.sys 4096 4096"])
        self._disk(monkeypatch, 4 * _MIB, 1024 * _MIB, 500 * _MIB)
        assert llama_cpp_module._windows_pagefile_state() == _WindowsPagefile("custom", 0)

    @pytest.mark.parametrize(
        "drives, paging_files, growth, held",
        [
            ({"C:": (4, 400, 100)}, ["?:\\pagefile.sys"], 46, 0),
            ({"C:": (4, 2000, 150)}, ["?:\\pagefile.sys"], 92, 0),
            # #28524: 27 GB free of 400, growth to 1 GB of free space is 26 GB, 7 GB of it leave 20 GB.
            ({"C:": (2, 400, 27)}, ["?:\\pagefile.sys"], 26, 19),
            ({"C:": (2, 80, 14)}, ["?:\\pagefile.sys"], 8, 4),
            ({"C:": (4, 400, 8)}, ["?:\\pagefile.sys"], 7, 7),
            ({"C:": (0, 400, 3), "D:": (4, 1000, 300)}, ["D:\\pagefile.sys 0 0"], 92, 0),
            ({"C:": (0, 400, 300), "D:": (4, 1000, 25)}, ["D:\\pagefile.sys 0 0"], 24, 19),
            (
                {"C:": (2, 400, 27), "D:": (0, 1000, 300)},
                ["C:\\pagefile.sys 0 0", "D:\\pagefile.sys 0 0"],
                26 + 96,
                19,
            ),
            (
                {"C:": (2, 400, 27), "D:": (0, 1000, 22)},
                ["C:\\pagefile.sys 0 0", "D:\\pagefile.sys 1024 16384"],
                26 + 16,
                19 + 14,
            ),
            ({"C:": (8, 400, 3)}, ["C:\\pagefile.sys 8192 8192"], 0, 0),
        ],
    )
    def test_growth_that_would_fill_the_drive_is_held_back(
        self, monkeypatch, drives, paging_files, growth, held
    ):
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setenv("SystemDrive", "C:")
        self._registry(monkeypatch, paging_files)
        monkeypatch.setattr(llama_cpp_module, "_windows_total_ram_mib", lambda: 32 * _MIB)
        monkeypatch.setattr(
            llama_cpp_module,
            "_windows_pagefile_disk",
            lambda path, drive: tuple(v * _MIB for v in drives[drive]),
        )
        state = llama_cpp_module._windows_pagefile_state()
        assert (state.growth_mib, state.held_back_mib) == (growth * _MIB, held * _MIB)
        assert not state.partly_unread

    @pytest.mark.parametrize(
        "drive, held, below",
        [
            ((4, 2000, 150), 0, 0),
            ((2, 400, 27), 9, 0),
            ((2, 80, 14), 0, 0),
            ((2, 80, 4), 3, 1),
            ((4, 400, 8), 7, 2),
        ],
    )
    def test_locked_weights_may_use_half_of_the_free_space(self, monkeypatch, drive, held, below):
        monkeypatch.setattr(sys, "platform", "win32")
        self._registry(monkeypatch, ["?:\\pagefile.sys"])
        monkeypatch.setattr(llama_cpp_module, "_windows_total_ram_mib", lambda: 32 * _MIB)
        monkeypatch.setattr(
            llama_cpp_module, "_windows_pagefile_disk", lambda *a: tuple(v * _MIB for v in drive)
        )
        state = llama_cpp_module._windows_pagefile_state()
        assert (state.lock_held_back_mib, state.lock_below_mib) == (held * _MIB, below * _MIB)

    def test_a_page_file_on_a_missing_drive_is_partly_unread(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "win32")
        self._registry(monkeypatch, ["D:\\pagefile.sys 0 0"])
        monkeypatch.setattr(llama_cpp_module, "_windows_total_ram_mib", lambda: 16 * _MIB)
        monkeypatch.setattr(llama_cpp_module, "_windows_pagefile_disk", lambda *a: None)
        assert llama_cpp_module._windows_pagefile_state() == _WindowsPagefile("system", 0, True)
        self._disk(monkeypatch, 4 * _MIB, 1024 * _MIB, 500 * _MIB, ram_mib = 0)
        assert llama_cpp_module._windows_pagefile_state().partly_unread

    @pytest.mark.parametrize(
        "paging_files, in_use, found, growth",
        [
            (["?:\\pagefile.sys"], ["\\??\\D:\\pagefile.sys"], "D", 44),
            (["?:\\pagefile.sys"], ["\\??\\C:\\pagefile.sys"], "C", 44),
            (["?:\\pagefile.sys"], "\\??\\D:\\pagefile.sys", "D", 44),
            (["?:\\pagefile.sys"], None, "C", 44),
            (["?:\\pagefile.sys"], [], "C", 44),
            (
                ["?:\\pagefile.sys"],
                ["\\??\\C:\\pagefile.sys", "\\??\\D:\\pagefile.sys", "\\??\\C:\\swapfile.sys"],
                "CD",
                88,
            ),
            # A file with its own drive is not counted twice.
            (
                ["C:\\pagefile.sys 4096 4096", "?:\\pagefile.sys"],
                ["\\??\\C:\\pagefile.sys", "\\??\\D:\\pagefile.sys"],
                "CD",
                44,
            ),
        ],
    )
    def test_the_drive_that_windows_chose(self, monkeypatch, paging_files, in_use, found, growth):
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setenv("SystemDrive", "C:")
        self._registry(monkeypatch, paging_files, in_use = in_use)
        monkeypatch.setattr(llama_cpp_module, "_windows_total_ram_mib", lambda: 16 * _MIB)
        monkeypatch.setattr(
            llama_cpp_module,
            "_windows_pagefile_disk",
            lambda path, drive: (4 * _MIB, 400 * _MIB, 200 * _MIB) if drive[0] in found else None,
        )
        state = llama_cpp_module._windows_pagefile_state()
        assert state == _WindowsPagefile("system", growth * _MIB)

    def test_an_unread_page_file_is_logged_once(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "win32")
        said = []
        monkeypatch.setattr(llama_cpp_module, "_PAGEFILE_UNREAD_SAID", set())
        monkeypatch.setattr(
            llama_cpp_module.logger, "warning", lambda text, *args: said.append(text % args)
        )
        self._registry(monkeypatch, ["?:\\pagefile.sys"], in_use = ["\\??\\E:\\pagefile.sys"])
        monkeypatch.setattr(llama_cpp_module, "_windows_total_ram_mib", lambda: 16 * _MIB)
        monkeypatch.setattr(llama_cpp_module, "_windows_pagefile_disk", lambda *a: None)
        for _ in range(3):
            assert llama_cpp_module._windows_pagefile_state().partly_unread
        assert len(said) == 1 and "E:\\pagefile.sys" in said[0]

    def test_no_page_file(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "win32")
        self._registry(monkeypatch, [""])
        assert llama_cpp_module._windows_pagefile_state() == _WindowsPagefile("none", 0)

    def test_unreadable_registry_or_other_os_is_none(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "win32")

        def denied(*a):
            raise PermissionError("access denied")

        monkeypatch.setitem(
            sys.modules,
            "winreg",
            types.SimpleNamespace(HKEY_LOCAL_MACHINE = object(), OpenKey = denied),
        )
        assert llama_cpp_module._windows_pagefile_state() is None
        monkeypatch.setattr(sys, "platform", "linux")
        assert llama_cpp_module._windows_pagefile_state() is None


class TestAdviceOnce:
    _PRE = "Pre-launch GPU commit warning."

    def _loaded(
        self,
        monkeypatch,
        measured,
        warning = None,
    ):
        backend = object.__new__(LlamaCppBackend)
        backend._last_load_warning = warning
        monkeypatch.setattr(
            LlamaCppBackend,
            "_windows_gpu_commit_measurement",
            staticmethod(lambda pid, binary: measured),
        )
        return backend

    @pytest.mark.parametrize(
        ("cmd", "gib"), [(["--cache-ram", "2048"], 6), (["--cache-ram", "0"], 4), (["-m", "x"], 12)]
    )
    def test_a_load_that_works_names_only_what_is_left(self, monkeypatch, cmd, gib):
        logged = []
        monkeypatch.setattr(
            llama_cpp_module.logger, "warning", lambda text, *a: logged.append(text)
        )
        backend = self._loaded(monkeypatch, (14_950, 600))
        backend._settle_gpu_commit_notices(None, 1234, "llama-server.exe", cmd)
        assert f"raise it by at least {gib} GiB" in logged[0]
        assert backend._last_load_warning == (
            "Windows has only 0.6 GB of memory left to promise (RAM plus page file), so other programs "
            "may fail to start."
        )

    def test_the_line_joins_an_earlier_notice(self, monkeypatch):
        backend = self._loaded(monkeypatch, (14_950, 600), warning = "Another load notice.")
        backend._settle_gpu_commit_notices(None, 1234, "llama-server.exe")
        assert backend._last_load_warning.startswith("Another load notice. Windows has only 0.6 GB")

    def test_measurement_with_room_withdraws_the_estimate(self, monkeypatch):
        other = "Another load notice."
        backend = self._loaded(monkeypatch, (14_950, 9_000), warning = f"{other} {self._PRE}")
        backend._settle_gpu_commit_notices(self._PRE, 1234, "llama-server.exe")
        assert backend._last_load_warning == other
        backend = self._loaded(monkeypatch, (14_950, 9_000), warning = self._PRE)
        backend._settle_gpu_commit_notices(self._PRE, 1234, "llama-server.exe")
        assert backend._last_load_warning is None

    def test_unmeasured_load_keeps_the_estimate(self, monkeypatch):
        backend = self._loaded(monkeypatch, None, warning = self._PRE)
        backend._settle_gpu_commit_notices(self._PRE, 1234, "llama-server.exe")
        assert backend._last_load_warning == self._PRE
        backend = self._loaded(monkeypatch, (14_950, None), warning = self._PRE)
        backend._settle_gpu_commit_notices(self._PRE, 1234, "llama-server.exe")
        assert backend._last_load_warning == self._PRE


def test_load_model_warns_before_the_spawn_and_settles_after_the_load():
    src = inspect.getsource(LlamaCppBackend.load_model)
    check = src.index("self._windows_gpu_commit_prelaunch_notice(")
    # After the refusal (which may stop the load) and before anything spawns.
    assert src.index("self._windows_host_commit_refusal(") < check
    assert check < src.index("_last_spawn_cmd = list(cmd)")
    assert check < src.index("self._settle_gpu_commit_notices(")
    # A CPU replay holds no GPU memory, so it drops the warning.
    assert "self._withdraw_load_warning_note(_gpu_commit_prelaunch)" in src


def test_load_model_logs_the_prelaunch_estimate_and_settles_it(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent))
    from test_llama_cpp_placement import _backend as _placement_backend, _launch

    backend, gguf = _placement_backend(tmp_path, vulkan = False, memory = [(0, 24_000, 24_000)])
    warning = "GPU commit pre-launch warning for the test."
    seen = {}

    def prelaunch(
        cmd,
        reachable_gpus,
        env = None,
        **kwargs,
    ):
        # The first plan starts; a later one is only compared.
        seen.setdefault("cmd", list(cmd))
        seen["binary"] = kwargs.get("binary")
        return warning

    def settle(prelaunch_note, pid, binary, cmd):
        seen["settled"] = (prelaunch_note, pid, binary)
        seen["settled_cmd"] = list(cmd)
        seen["warning_at_settle"] = backend._last_load_warning

    backend._windows_gpu_commit_prelaunch_notice = prelaunch
    backend._settle_gpu_commit_notices = settle

    captured = _launch(backend, gguf)

    assert seen["cmd"] == captured["cmd"]
    assert seen["binary"] == "/fake/llama-server"
    assert seen["settled"] == (warning, 2**31 - 1, "/fake/llama-server")
    assert seen["settled_cmd"] == captured["cmd"]
    assert warning not in (seen["warning_at_settle"] or "")
    assert warning not in (backend._last_load_warning or "")
    assert backend.prelaunch_load_notice is None


def test_prelaunch_notice_is_dropped_on_withdraw_and_on_the_next_load():
    backend = object.__new__(LlamaCppBackend)
    note = "Pre-launch GPU commit warning."
    backend._last_load_warning = note
    backend._prelaunch_load_notice = note
    backend._withdraw_load_warning_note(note)
    assert backend.prelaunch_load_notice is None and backend._last_load_warning is None
    backend._prelaunch_load_notice = note
    backend._begin_load_warnings()
    assert backend.prelaunch_load_notice is None


@pytest.mark.parametrize(
    "phase, notice, expected",
    [
        ("mmap", "Pre-launch GPU commit warning.", "Pre-launch GPU commit warning."),
        ("fit", "Pre-launch GPU commit warning.", "Pre-launch GPU commit warning."),
        ("ready", "Pre-launch GPU commit warning.", None),
        ("mmap", None, None),
    ],
)
def test_load_progress_carries_the_prelaunch_warning_while_loading(
    monkeypatch, phase, notice, expected
):
    import asyncio

    import routes.inference as route

    class _Llama:
        prelaunch_load_notice = notice

        def load_progress(self):
            return {"phase": phase, "bytes_loaded": 1, "bytes_total": 2, "fraction": 0.5}

    monkeypatch.setattr(route.model_slots, "visible_loading", lambda: None)
    monkeypatch.setattr(route, "_peek_inference_backend", lambda: None)
    monkeypatch.setattr(route, "get_llama_cpp_backend", lambda: _Llama())
    resp = asyncio.run(route.get_load_progress(current_subject = "user"))
    assert resp.phase == phase
    assert resp.warning == expected


class TestDiscreteCommitCap:
    def _cap(
        self,
        monkeypatch,
        rows,
        headroom,
        growth = 0,
        integrated = (),
        platform = "win32",
    ):
        monkeypatch.setattr(sys, "platform", platform)
        monkeypatch.setattr(
            LlamaCppBackend, "_integrated_cuda_gpu_ids", staticmethod(lambda: set(integrated))
        )
        monkeypatch.setattr(llama_cpp_module, "_windows_host_commit_headroom_mib", lambda: headroom)
        monkeypatch.setattr(
            llama_cpp_module,
            "_windows_pagefile_state",
            lambda: _WindowsPagefile("custom" if growth else "none", growth),
        )
        monkeypatch.setattr(LlamaCppBackend, "_WINDOWS_COMMIT_FIT_HEADROOM_MIB", {})
        monkeypatch.setattr(LlamaCppBackend, "_WINDOWS_COMMIT_FREE_MIB", {})
        return LlamaCppBackend._cap_windows_discrete_commit_rows(list(rows))

    def test_reported_load_is_capped_to_leave_commit_free(self, monkeypatch):
        headroom = int(15.2 * _MIB)
        rows = self._cap(monkeypatch, [(0, 15_872, 16_303)], headroom)
        budget = headroom - llama_cpp_module._WINDOWS_GPU_COMMIT_CAP_RESERVE_MIB
        assert rows == [(0, budget, 16_303)]
        # llama.cpp's fitter reads the driver's free memory: the gap goes to --fit-target.
        assert LlamaCppBackend._WINDOWS_COMMIT_FIT_HEADROOM_MIB == {0: 15_872 - budget}
        assert LlamaCppBackend._WINDOWS_COMMIT_FREE_MIB == {0: budget}

    def test_room_or_page_file_growth_leaves_the_rows_alone(self, monkeypatch):
        assert self._cap(monkeypatch, [(0, 15_872, 16_303)], 17_000) == [(0, 15_872, 16_303)]
        assert LlamaCppBackend._WINDOWS_COMMIT_FIT_HEADROOM_MIB == {}
        rows = self._cap(monkeypatch, [(0, 15_872, 16_303)], int(15.2 * _MIB), growth = 20_000)
        assert rows == [(0, 15_872, 16_303)]

    def test_each_card_is_capped_on_its_own(self, monkeypatch):
        # The probe runs before the load picks its cards: a card chosen alone keeps the full budget.
        budget = 12_096 - llama_cpp_module._WINDOWS_GPU_COMMIT_CAP_RESERVE_MIB
        rows = self._cap(monkeypatch, [(0, 16_000, 16_303), (1, 6_000, 8_000)], 12_096)
        assert rows == [(0, budget, 16_303), (1, 6_000, 8_000)]
        assert LlamaCppBackend._WINDOWS_COMMIT_FIT_HEADROOM_MIB == {0: 16_000 - budget}

    def test_integrated_rows_linux_and_opt_out_are_untouched(self, monkeypatch):
        rows = [(0, 15_872, 16_303)]
        assert self._cap(monkeypatch, rows, 1_000, integrated = {0}) == rows
        assert self._cap(monkeypatch, rows, 1_000, platform = "linux") == rows
        monkeypatch.setenv("UNSLOTH_WINDOWS_GPU_COMMIT_CAP", "0")
        assert self._cap(monkeypatch, rows, 1_000) == rows

    def test_unread_commit_keeps_the_rows(self, monkeypatch):
        rows = [(0, 15_872, 16_303)]
        assert self._cap(monkeypatch, rows, None) == rows


def test_every_nvidia_probe_path_applies_the_commit_cap():
    src = inspect.getsource(LlamaCppBackend._get_gpu_memory)
    assert src.count("_cap_windows_discrete_commit_rows(") == 3
    assert src.count("_widen_integrated_cuda_rows(") == 3


def test_shipped_threshold_and_cap_reserve_are_1_gib():
    # The fixture above patches the notice threshold: read the source.
    src = Path(llama_cpp_module.__file__).read_text(encoding = "utf-8")
    assert "\n_WINDOWS_GPU_COMMIT_HEADROOM_WARN_MIB = 1024\n" in src
    assert llama_cpp_module._WINDOWS_GPU_COMMIT_CAP_RESERVE_MIB == 1024
