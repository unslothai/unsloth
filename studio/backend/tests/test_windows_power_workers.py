# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Studio's own Python workers (training, export, chat with Transformers, speech, data recipes) keep the fast cores."""

import multiprocessing
import re
import sys
from pathlib import Path

import pytest
import utils.windows_power as P
from utils.native_path_leases import run_without_native_path_secret

BACKEND = Path(__file__).resolve().parents[1]


def _worker(queue):
    dll = P._kernel32()
    queue.put(P._controlled(dll, dll.GetCurrentProcess()))


@pytest.mark.skipif(sys.platform != "win32", reason = "calls the Windows API")
@pytest.mark.parametrize("switch", [None, "0"])
def test_a_worker_runs_at_full_speed_from_its_start(switch, monkeypatch):
    if P.saving_power():
        pytest.skip("on battery Windows decides")
    monkeypatch.delenv(P.SWITCH, raising = False)
    if switch is not None:
        monkeypatch.setenv(P.SWITCH, switch)
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    worker = context.Process(target = run_without_native_path_secret, args = (_worker, queue))
    worker.start()
    try:
        assert queue.get(timeout = 60) is (switch is None)
    finally:
        worker.join(30)


def test_the_shared_entry_asks_before_the_work_starts(monkeypatch):
    order = []
    monkeypatch.setattr(P, "full_speed_without_window", lambda: order.append("speed"))
    run_without_native_path_secret(lambda: order.append("work"))
    assert order == ["speed", "work"]


def test_a_failure_does_not_stop_the_worker(monkeypatch):
    def broken():
        raise OSError("refused")

    monkeypatch.setattr(P, "full_speed_without_window", broken)
    assert run_without_native_path_secret(lambda: 3) == 3


def test_every_spawned_worker_uses_the_shared_entry():
    """A new `Process(target = ...)` that goes around it would run on the slow cores again."""
    around = set()
    for path in BACKEND.rglob("*.py"):
        if "tests" not in path.relative_to(BACKEND).parts:
            text = path.read_text(encoding = "utf-8")
            for target in re.findall(r"\.Process\(\s*(?:#[^\n]*\n\s*)*target = ([\w.]+)", text):
                if target != "run_without_native_path_secret":
                    around.add((path.name, target))
    # Its default target calls the shared entry itself.
    assert around == {("diffusion_training_service.py", "self._target")}
