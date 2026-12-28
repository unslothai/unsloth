# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_llama_cpp_placement import (  # noqa: E402
    LlamaCppBackend,
    _backend_non_vulkan,
    _launch,
)
from core.inference import gpu_idle_clocks as gic  # noqa: E402
from core.inference import llama_cpp  # noqa: E402

_P8_IDLE = "{i}, P8, 405, 10501, 0x0000000000000001"
_P2_BUSY = "{i}, P2, 10251, 10501, 0x0000000000000000"


def _rows(*lines):
    return gic.parse_clock_rows("\n".join(lines))


def test_parse_reads_issue_values_and_na():
    rows = _rows(_P8_IDLE.format(i = 0), "1, [N/A], [N/A], [N/A], [N/A]", "bad line")
    assert rows[0] == gic.ClockRow(0, 8, 405.0, 10501.0, 1)
    assert rows[1] == gic.ClockRow(1, None, None, None, None)
    assert len(rows) == 2


@pytest.mark.parametrize(
    "line, stuck",
    [
        (_P8_IDLE, True),
        (_P2_BUSY, False),
        ("{i}, P8, 405, 10501, 0x0000000000000004", False),
        ("{i}, P0, 3996, 3996, 0x0000000000000001", False),
        ("{i}, P5, 9000, 10501, 0x1", False),
        ("{i}, P8, [N/A], [N/A], 0x1", True),
    ],
)
def test_is_idle_clocked(line, stuck):
    assert gic.is_idle_clocked(_rows(line.format(i = 0))[0]) is stuck


def test_needs_two_and_half_of_the_split():
    four = [0, 1, 2, 3]
    all_idle = _rows(*(_P8_IDLE.format(i = i) for i in four))
    assert gic.idle_clocked_gpus(all_idle, four) == four
    half = _rows(
        _P8_IDLE.format(i = 0), _P8_IDLE.format(i = 1), _P2_BUSY.format(i = 2), _P2_BUSY.format(i = 3)
    )
    assert gic.idle_clocked_gpus(half, four) == [0, 1]
    one = _rows(_P8_IDLE.format(i = 0), *(_P2_BUSY.format(i = i) for i in (1, 2, 3)))
    assert gic.idle_clocked_gpus(one, four) == []
    assert gic.idle_clocked_gpus(all_idle, [0]) == []


@pytest.mark.parametrize(
    "kwargs, watch",
    [
        (dict(platform = "win32", backends = {"cuda", "cpu"}, gpu_ids = [0, 1, 2, 3]), True),
        (dict(platform = "win32", backends = {"cuda"}, gpu_ids = [0]), False),
        (dict(platform = "win32", backends = {"cuda"}, gpu_ids = None), False),
        (dict(platform = "linux", backends = {"cuda"}, gpu_ids = [0, 1]), False),
        (dict(platform = "win32", backends = {"vulkan"}, gpu_ids = [0, 1]), False),
        (dict(platform = "win32", backends = {"cuda", "hip"}, gpu_ids = [0, 1]), False),
        (dict(platform = "win32", backends = {"cuda"}, gpu_ids = [0, 1], cpu_only = True), False),
        (
            dict(
                platform = "win32",
                backends = {"cuda"},
                gpu_ids = [0, 1],
                env = {gic.IDLE_CLOCK_CHECK_ENV: "0"},
            ),
            False,
        ),
    ],
)
def test_should_watch(kwargs, watch):
    kwargs.setdefault("env", {})
    assert gic.should_watch(**kwargs) is watch


def test_decoded_tokens_reads_slots_shapes():
    assert gic.decoded_tokens(None) is None
    assert gic.decoded_tokens([{"is_processing": False, "next_token": [{"n_decoded": 9}]}]) is None
    assert gic.decoded_tokens([{"is_processing": True, "next_token": [{"n_decoded": 0}]}]) is None
    busy = {"id": 0, "id_task": 4, "is_processing": True, "next_token": [{"n_decoded": 7}]}
    assert gic.decoded_tokens([busy]) == {(0, 4): 7}
    assert gic.decoded_tokens([{**busy, "next_token": {"n_decoded": 3}}]) == {(0, 4): 3}


def _slots(n, task = 1):
    return [{"id": 0, "id_task": task, "is_processing": True, "next_token": [{"n_decoded": n}]}]


def _monitor(slot_reads, rows, warnings):
    reads = iter(slot_reads)
    return gic.IdleClockMonitor(
        gpu_ids = [0, 1, 2, 3],
        read_slots = lambda: next(reads),
        query_rows = lambda ids: rows,
        on_warning = warnings.append,
        alive = lambda: True,
    )


def test_warns_once_while_decoding_at_p8():
    warnings = []
    rows = _rows(*(_P8_IDLE.format(i = i) for i in range(4)))
    mon = _monitor([_slots(10), _slots(12)], rows, warnings)
    assert mon.step() is True
    assert len(warnings) == 1
    msg = warnings[0]
    assert "GPUs 0,1,2,3" in msg and "P-state" in msg and "-lmc" in msg and "fewer GPUs" in msg
    assert gic.IDLE_CLOCK_CHECK_ENV in msg
    assert "—" not in msg
    # Measured on Windows to leave the cards in P5/P8, so it must not be suggested.
    assert "Prefer maximum" not in msg
    assert gic.KEEPALIVE_FILL_ENV not in msg
    for flag in ("-lgc", "-lmc", "-rgc", "-rmc"):
        assert f"nvidia-smi -i 0,1,2,3 {flag}" in msg


def test_idle_server_between_requests_never_warns():
    warnings = []
    rows = _rows(*(_P8_IDLE.format(i = i) for i in range(4)))
    idle = [{"id": 0, "is_processing": False, "next_token": [{"n_decoded": 50}]}]
    assert _monitor([idle], rows, warnings).step() is None
    assert _monitor([_slots(10), _slots(10)], rows, warnings).step() is None
    assert _monitor([_slots(10), idle], rows, warnings).step() is None
    # Task 1 ended and task 2 started during the query: the GPUs may have idled in between.
    assert _monitor([_slots(10, task = 1), _slots(20, task = 2)], rows, warnings).step() is None
    assert warnings == []


def test_normal_clocks_are_clean():
    warnings = []
    rows = _rows(*(_P2_BUSY.format(i = i) for i in range(4)))
    assert _monitor([_slots(10), _slots(13)], rows, warnings).step() is False
    assert warnings == []


def test_run_stops_after_clean_checks_and_failures():
    calls = []
    mon = gic.IdleClockMonitor(
        gpu_ids = [0, 1],
        read_slots = lambda: _slots(len(calls) * 5 + 1),
        query_rows = lambda ids: calls.append(ids)
        or _rows(_P2_BUSY.format(i = 0), _P2_BUSY.format(i = 1)),
        on_warning = lambda m: pytest.fail("no warning expected"),
        alive = lambda: True,
        interval_s = 0.0,
        max_clean_checks = 3,
    )
    mon.run()
    assert len(calls) == 3

    failing = gic.IdleClockMonitor(
        gpu_ids = [0, 1],
        read_slots = lambda: _slots(5),
        query_rows = lambda ids: None,
        on_warning = lambda m: pytest.fail("no warning expected"),
        alive = lambda: True,
        interval_s = 0.0,
    )
    failing.run()


def test_query_is_read_only_nvidia_smi(monkeypatch):
    seen = []

    def fake_run(argv, **kwargs):
        seen.append(list(argv))
        out = "0, P8, 405, 10501, 0x0000000000000001\n1, P8, 405, 10501, 0x0000000000000001\n"
        if "clocks_event_reasons.active" in argv[1]:
            return subprocess.CompletedProcess(argv, 2, "", "Field not valid")
        return subprocess.CompletedProcess(argv, 0, out, "")

    from utils.hardware import gpu_query

    monkeypatch.setattr(gpu_query, "run_nvidia_smi", fake_run)
    rows = gic.query_clock_rows([1, 0])
    assert [r.index for r in rows] == [0, 1]
    assert len(seen) == 2
    for argv in seen:
        assert argv[1].startswith("--query-gpu=")
        assert argv[-2:] == ["-i", "0,1"]
        assert not any(a in ("-lgc", "-lmc", "-rgc", "-rmc", "-ac", "-pl", "-pm") for a in argv)


def _watched_on_windows(
    tmp_path,
    monkeypatch,
    picked,
    n_gpus = 2,
    **load_kwargs,
):
    memory = [(i, 20_000, 24_000) for i in range(n_gpus)]
    backend, gguf = _backend_non_vulkan(tmp_path, memory = memory)
    backend._select_gpus = lambda *args, **kwargs: (list(picked), False)
    started = []
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        LlamaCppBackend,
        "_installed_ggml_backends",
        staticmethod(lambda binary = None: frozenset({"cuda", "cpu"})),
    )
    monkeypatch.setattr(
        gic.IdleClockMonitor, "start", lambda self: started.append(self.gpu_ids) or self
    )
    _launch(backend, gguf, **load_kwargs)
    return backend, started


def test_load_starts_watch_on_windows_layer_split(tmp_path, monkeypatch):
    backend, started = _watched_on_windows(tmp_path, monkeypatch, [0, 1], gpu_ids = [0, 1])
    assert started == [[0, 1]]
    assert backend._idle_clock_monitor is not None


@pytest.mark.parametrize(
    "lib, env, offered",
    [
        (b"\0GGML_CUDA_KEEPALIVE_FILL\0", None, True),
        (b"\0GGML_CUDA_KEEPALIVE_FILL\0", "1", False),
        (b"\0GGML_CUDA_KEEPALIVE\0", None, False),
    ],
)
def test_warning_offers_the_wait_fill_only_when_the_build_has_it(
    tmp_path, monkeypatch, lib, env, offered
):
    (tmp_path / "ggml-cuda.dll").write_bytes(lib)
    monkeypatch.setattr(llama_cpp, "_llama_lib_dir", lambda binary: tmp_path)
    monkeypatch.delenv(gic.KEEPALIVE_FILL_ENV, raising = False)
    if env is not None:
        monkeypatch.setenv(gic.KEEPALIVE_FILL_ENV, env)
    backend, _started = _watched_on_windows(tmp_path, monkeypatch, [0, 1], gpu_ids = [0, 1])
    monitor = backend._idle_clock_monitor
    monitor._read_slots = iter([_slots(10), _slots(12)]).__next__
    monitor._query_rows = lambda ids: _rows(*(_P8_IDLE.format(i = i) for i in range(2)))
    assert monitor.step() is True
    assert (f"{gic.KEEPALIVE_FILL_ENV}=1" in monitor.warned) is offered
    assert ("experimental" in monitor.warned) is offered


def test_auto_watches_only_the_cards_it_picked(tmp_path, monkeypatch):
    _backend, started = _watched_on_windows(tmp_path, monkeypatch, [1, 2], n_gpus = 4)
    assert started == [[1, 2]]
    _backend, started = _watched_on_windows(tmp_path, monkeypatch, [0], n_gpus = 4)
    assert started == []


@pytest.mark.parametrize(
    "load_kwargs",
    [
        dict(gpu_ids = [0, 1], gpu_memory_mode = "manual", gpu_layers = 0),
        dict(gpu_memory_mode = "auto", extra_args = ["--device", "none"]),
        dict(gpu_ids = [0, 1], gpu_memory_mode = "auto", extra_args = ["--split-mode", "none"]),
    ],
)
def test_no_watch_when_the_child_runs_off_the_split(tmp_path, monkeypatch, load_kwargs):
    _backend, started = _watched_on_windows(tmp_path, monkeypatch, [0, 1], **load_kwargs)
    assert started == []


@pytest.mark.parametrize(
    "mask, fallback, expected",
    [
        (None, [3, 1, 1], [3, 1]),
        ("2,0", [0, 1, 2, 3], [2, 0]),
        ("-1", [0, 1], []),
        ("", [0, 1], []),
        ("GPU-1234,GPU-5678", [0, 1], []),
    ],
)
def test_child_gpu_ids(mask, fallback, expected):
    assert gic.child_gpu_ids(mask, fallback) == expected


@pytest.mark.parametrize(
    "argv, split",
    [
        (["llama-server", "-m", "x.gguf", "--gpu-layers", "99"], True),
        (["llama-server", "-ngl", "0"], False),
        (["llama-server", "-sm", "none"], False),
        (["llama-server", "--split-mode", "row"], True),
    ],
)
def test_argv_splits_layers_on_gpus(argv, split):
    assert gic.argv_splits_layers_on_gpus(argv) is split


@pytest.mark.parametrize(
    "argv, expected",
    [
        (["llama-server"], [1, 3, 5]),
        # Ordinals index the child's mask, not physical ids.
        (["llama-server", "--device", "CUDA0"], [3]),
        (["llama-server", "-dev", "CUDA0,CUDA2"], [1, 3]),
        (["llama-server", "--device=none"], []),
        (["llama-server", "--device", "Vulkan0,Vulkan1"], []),
        (["llama-server", "--device", "CUDA7"], []),
        (["llama-server", "--tensor-split", "1,0,1"], [1, 3]),
        (["llama-server", "-ts", "1,1"], [1, 3, 5]),
        (["llama-server", "--tensor_split", "1,0,0"], [3]),
    ],
)
def test_participating_gpu_ids(argv, expected):
    assert gic.participating_gpu_ids(argv, [3, 5, 1]) == expected


def test_slot_read_errors_do_not_use_the_failure_budget():
    calls = []

    def read_slots():
        raise OSError("connection refused")

    mon = gic.IdleClockMonitor(
        gpu_ids = [0, 1],
        read_slots = read_slots,
        query_rows = lambda ids: calls.append(ids),
        on_warning = lambda m: pytest.fail("no warning expected"),
        alive = lambda: True,
    )
    for _ in range(5):
        assert mon.step() is None
    assert calls == []


def test_warning_surfaces_in_status_and_clears_on_next_load(tmp_path):
    backend, _gguf = _backend_non_vulkan(tmp_path, memory = [(0, 20_000, 24_000)])
    backend._idle_clock_warning = "GPUs 0,1 stayed in a low-power state"
    assert "low-power state" in (backend.last_load_warning or "")
    backend._begin_load_warnings()
    assert backend.last_load_warning is None


def test_no_watch_on_linux(tmp_path, monkeypatch):
    backend, gguf = _backend_non_vulkan(tmp_path, memory = [(0, 20_000, 24_000), (1, 20_000, 24_000)])
    backend._select_gpus = lambda *args, **kwargs: ([0, 1], False)
    monkeypatch.setattr(sys, "platform", "linux")
    with patch.object(gic.IdleClockMonitor, "start", side_effect = AssertionError("started")):
        _launch(backend, gguf, gpu_ids = [0, 1])
    assert backend._idle_clock_monitor is None
