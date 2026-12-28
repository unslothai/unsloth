# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import subprocess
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
    monkeypatch.setattr(gpu_dropout, "_hidden", set())
    monkeypatch.setattr(gpu_dropout, "_suspects", {})
    monkeypatch.setattr(gpu_dropout, "_drops", {})
    monkeypatch.setattr(gpu_dropout, "_most_listed", 0)
    monkeypatch.setattr(gpu_dropout, "_next_check", 0.0)
    monkeypatch.setattr(
        gpu_dropout,
        "time",
        SimpleNamespace(monotonic = lambda: clock["now"], time = lambda: clock["now"]),
    )

    def read(
        *rows,
        code = 0,
        stderr = "",
        wait = 30.0,
    ):
        def run_smi(*args, **kwargs):
            calls.append(args)
            return SimpleNamespace(returncode = code, stdout = "\n".join(rows), stderr = stderr)

        monkeypatch.setattr(nvidia, "run_smi", run_smi)
        clock["now"] += wait
        gpu_dropout.check()
        return gpu_dropout.dropouts()

    read.calls, read.clock = calls, clock
    return read


def test_a_drop_is_timed_from_the_first_missed_read_and_kept_after_the_return(poll):
    assert poll(A, B, C) == []
    assert poll(A, B) == []
    lost = {**C_CARD, "lost_at": 1060.0, "returned_at": None}
    assert poll(A, B) == [lost]
    assert poll(A, B) == [lost]
    back = {**lost, "returned_at": 1150.0}
    assert poll(A, B, C) == [back]
    assert poll(A, B) == [back]
    assert poll(A, B) == [{**C_CARD, "lost_at": 1180.0, "returned_at": None}]


LOST = "Unable to determine the device handle for {}: GPU is lost."


@pytest.mark.parametrize("card", ["GPU0000:0B:00.0", "GPU2: 0000:0B:00.0"])
@pytest.mark.parametrize("rows", [(), (A, B)])
def test_an_error_naming_the_lost_card_counts_on_old_and_new_drivers(poll, card, rows):
    poll(A, B, C)
    poll(*rows, stderr = LOST.format(card), code = 15)
    (drop,) = poll(*rows, stderr = LOST.format(card), code = 15)
    assert (drop["pci_id"], drop["returned_at"]) == (C_CARD["pci_id"], None)


def test_an_error_about_one_card_does_not_bring_another_back(poll):
    poll(A, B, C)
    poll(A, B)
    poll(A, B)
    for _ in range(2):
        drops = poll(stderr = LOST.format("GPU1: 0000:0A:00.0"), code = 15)
    assert [(d["pci_id"][-7:], d["returned_at"]) for d in drops] == [
        ("0B:00.0", None),
        ("0A:00.0", None),
    ]


@pytest.mark.parametrize("code", [0, 9])
def test_losing_every_card_or_the_driver_is_not_a_dropout(poll, code):
    poll(A, B)
    for _ in range(3):
        assert poll(code = code) == []


def test_a_card_hidden_from_studio_is_never_reported(poll, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,GPU-bb")
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    poll(A, B, C)
    poll(A)
    assert [card["pci_id"] for card in poll(A)] == ["00000000:0A:00.0"]


def test_a_hidden_card_that_inherits_a_visible_index_stays_hidden(poll, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    poll(A, B, C)
    b = B.replace("1,", "0,", 1)
    poll(b, C.replace("2,", "1,", 1))
    poll(b)
    assert poll(b) == []


@pytest.mark.parametrize(
    ("mask", "order"), [("0", "FASTEST_FIRST"), ("MIG-1b2c3d4e", "PCI_BUS_ID")]
)
def test_a_mask_nvidia_smi_cannot_match_watches_every_card(poll, monkeypatch, mask, order):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    monkeypatch.setenv("CUDA_DEVICE_ORDER", order)
    poll(A, B, C)
    poll(A, B)
    assert [card["pci_id"] for card in poll(A, B)] == [C_CARD["pci_id"]]


def _watch_reads(
    poll,
    monkeypatch,
    rounds = 3,
):
    poll.calls.clear()

    def wait(timeout):
        poll.clock["now"] += timeout
        return next(waits)

    waits = iter([False] * rounds + [True])
    gpu_dropout._watch(SimpleNamespace(wait = wait))
    return len(poll.calls)


def test_the_background_watch_leaves_only_a_lone_card_asleep(poll, monkeypatch):
    poll(A)
    assert _watch_reads(poll, monkeypatch) == 0
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    poll(A, B)
    assert _watch_reads(poll, monkeypatch) == 3


def test_the_watch_hurries_only_to_confirm_a_drop(poll):
    waits = []
    poll(code = 9)
    assert gpu_dropout._watch_wait_s() == 900.0
    for rows in [(A, B, C), (A, B), (A, B), (A, B), (A, B, C)]:
        poll(*rows)
        waits.append(gpu_dropout._watch_wait_s())
    assert waits == [60.0, 30.0, 60.0, 60.0, 60.0]


def test_a_lone_card_is_read_off_the_request_thread(poll, monkeypatch):
    poll(A)
    started = []
    monkeypatch.setattr(
        gpu_dropout.threading,
        "Thread",
        lambda **kwargs: SimpleNamespace(start = lambda: started.append(kwargs["target"])),
    )
    gpu_dropout.dropouts()
    poll.clock["now"] += 30
    gpu_dropout.dropouts()
    assert started == [gpu_dropout.check]


@pytest.mark.parametrize("drops", [[], [{**C_CARD, "lost_at": 1.0, "returned_at": None}]])
def test_the_system_info_carries_drops_only_when_there_are_some(monkeypatch, drops):
    import main

    monkeypatch.setattr(main, "_system_gpu_cache", None)
    monkeypatch.setattr(gpu_dropout, "dropouts", lambda: drops)
    gpu, _ = main._get_cached_system_gpu_info(gpu_dropout.logger)
    assert gpu.get("dropouts", []) == drops and ("dropouts" in gpu) == bool(drops)


def test_a_failed_first_read_is_retried(poll, monkeypatch):
    poll(code = 255)
    assert _watch_reads(poll, monkeypatch) == 3


def test_a_hung_nvidia_smi_is_not_started_again_each_minute(poll, monkeypatch):
    poll(A, B)
    started = []

    def hang(*args, timeout, **kwargs):
        started.append(timeout)
        raise subprocess.TimeoutExpired("nvidia-smi", timeout)

    monkeypatch.setattr(nvidia, "run_smi", hang)
    _watch_reads(poll, monkeypatch, rounds = 14)
    assert len(started) == 1


def test_a_host_without_nvidia_smi_ends_the_watch(poll, monkeypatch):
    tried = []

    def absent(*args, **kwargs):
        tried.append(args)
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(nvidia, "run_smi", absent)
    _watch_reads(poll, monkeypatch)
    assert (len(tried), gpu_dropout.dropouts()) == (1, [])
