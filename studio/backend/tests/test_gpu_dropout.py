# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from types import SimpleNamespace

import pytest

from utils.hardware import gpu_dropout, nvidia

A = "0, GPU-aaaa, 00000000:01:00.0, NVIDIA GeForce RTX 3060"
B = "1, GPU-bbbb, 00000000:0A:00.0, NVIDIA GeForce RTX 3060"
C = "2, GPU-cccc, 00000000:0B:00.0, NVIDIA GeForce RTX 3060"
C_CARD = {"name": "NVIDIA GeForce RTX 3060", "pci_id": "00000000:0B:00.0"}


@pytest.fixture
def poll(monkeypatch):
    clock = {"now": 1000.0}
    calls = []
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising = False)
    monkeypatch.setattr(gpu_dropout, "_seen", {})
    monkeypatch.setattr(gpu_dropout, "_suspects", {})
    monkeypatch.setattr(gpu_dropout, "_drops", {})
    monkeypatch.setattr(gpu_dropout, "_checked_at", None)
    monkeypatch.setattr(
        gpu_dropout,
        "time",
        SimpleNamespace(monotonic = lambda: clock["now"], time = lambda: clock["now"]),
    )

    def read(*rows, code = 0, stderr = "", wait = 30.0):
        def run_smi(*args, **kwargs):
            calls.append(args)
            return SimpleNamespace(returncode = code, stdout = "\n".join(rows), stderr = stderr)

        monkeypatch.setattr(nvidia, "run_smi", run_smi)
        clock["now"] += wait
        return gpu_dropout.dropouts()

    read.calls = calls
    return read


def test_a_drop_is_timed_from_the_first_missed_read_and_kept_after_the_return(poll):
    assert poll(A, B, C) == []  # 1030
    assert poll(A, B) == []  # 1060
    lost = {**C_CARD, "lost_at": 1060.0, "returned_at": None}
    assert poll(A, B) == [lost]
    assert poll(A, B) == [lost]
    back = {**lost, "returned_at": 1150.0}
    assert poll(A, B, C) == [back]
    assert poll(A, B) == [back]
    assert poll(A, B) == [{**C_CARD, "lost_at": 1180.0, "returned_at": None}]


def test_one_missed_read_leaves_no_trace(poll):
    poll(A, B, C)
    poll(A, B)
    assert poll(A, B, C) == []
    assert poll(A, B) == []


def test_an_error_naming_the_lost_card_counts_without_any_rows(poll):
    poll(A, B, C)
    lost = "Unable to determine the device handle for GPU0000:0B:00.0: GPU is lost."
    poll(stderr = lost, code = 15)
    (drop,) = poll(stderr = lost, code = 15)
    assert (drop["pci_id"], drop["returned_at"]) == (C_CARD["pci_id"], None)


@pytest.mark.parametrize("code", [0, 6, 9, 255])
def test_losing_every_card_or_the_driver_is_not_a_dropout(poll, code):
    poll(A, B)
    for _ in range(3):
        assert poll(code = code) == []


def test_a_card_hidden_from_studio_is_never_reported(poll, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,GPU-bb")
    poll(A, B, C)
    poll(A)
    assert [card["pci_id"] for card in poll(A)] == ["00000000:0A:00.0"]


def test_fast_polling_does_not_run_nvidia_smi_each_time(poll):
    for _ in range(20):
        poll(A, B, wait = 1.0)
    assert len(poll.calls) == 1


def test_a_missing_nvidia_smi_is_silent(monkeypatch, poll):
    poll(A, B)

    def absent(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(nvidia, "run_smi", absent)
    monkeypatch.setattr(gpu_dropout, "_checked_at", None)
    assert gpu_dropout.dropouts() == []


@pytest.mark.parametrize(("rows", "reads"), [((A,), 1), ((A, B), 4)])
def test_the_background_watch_leaves_a_lone_card_asleep(poll, monkeypatch, rows, reads):
    poll(*rows)
    poll.calls.clear()
    monkeypatch.setattr(gpu_dropout, "_CHECK_EVERY_S", 0.0)
    waits = iter([False, False, False, True])
    gpu_dropout._watch(SimpleNamespace(wait = lambda timeout: next(waits)))
    assert len(poll.calls) == reads
