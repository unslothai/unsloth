# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import sys
from types import SimpleNamespace

import pytest

from utils import idle_memory

MB = 1 << 20


def _run(
    monkeypatch,
    sizes,
    busy = (),
    after = 60 * MB,
    model = False,
):
    """One size (MB) per check; `busy` names the checks before which the server worked. Returns the checks that gave back."""
    check = -1
    cpu = 0.0
    resident = 0
    given = []

    class Over(BaseException):
        pass

    async def sleep(seconds):
        nonlocal check, cpu, resident
        check += 1
        if check == len(sizes):
            raise Over
        if sizes[check] is not None:
            resident = sizes[check] * MB
        cpu += seconds * (0.5 if check in busy else 0.015)

    def give_back():
        nonlocal resident
        given.append(check)
        resident = after

    monkeypatch.setattr(idle_memory, "_give_back", lambda: give_back)
    monkeypatch.setattr(idle_memory, "_a_model_waits", lambda: model)
    monkeypatch.setattr(idle_memory, "_resident_bytes", lambda: resident)
    monkeypatch.setattr(idle_memory.time, "process_time", lambda: cpu)
    monkeypatch.setattr(idle_memory.asyncio, "sleep", sleep)
    with pytest.raises(Over):
        asyncio.run(idle_memory.return_idle_memory())
    return given


def test_an_idle_server_gives_its_memory_back_once(monkeypatch):
    assert _run(monkeypatch, [740] + [None] * 9) == [1]


def test_a_busy_server_keeps_its_memory_until_it_rests(monkeypatch):
    assert _run(monkeypatch, [740] + [None] * 9, busy = range(4)) == [5]


def test_it_gives_back_again_only_after_a_page_took_much_more(monkeypatch):
    assert _run(monkeypatch, [740, None, 150, None, None, 700, None, None]) == [1, 5]


def test_memory_in_use_stays(monkeypatch):
    assert _run(monkeypatch, [6000] * 6) == []
    assert _run(monkeypatch, [740] * 6, model = True) == []


@pytest.mark.parametrize(
    "status, loading, waits",
    [({"loaded": True}, (), True), ({"loaded": False}, ("org/a",), True), ({}, (), False)],
)
def test_a_loaded_image_model_counts_as_in_use(monkeypatch, status, loading, waits):
    from core.inference import media_keepwarm

    engine = SimpleNamespace(status = lambda: status, loading_repo_ids = lambda: loading)
    monkeypatch.setattr(
        media_keepwarm, "_ENGINES", {"diffusion": lambda: engine, "video": lambda: None}
    )
    monkeypatch.delitem(sys.modules, "core.inference.stt_sidecar", raising = False)
    assert idle_memory._a_model_waits() is waits


def test_a_failure_does_not_end_the_watch(monkeypatch):
    tried = []

    def fail():
        tried.append(1)
        raise OSError("refused")

    sleeps = iter(range(5))

    async def sleep(_):
        if next(sleeps, None) is None:
            raise KeyboardInterrupt

    monkeypatch.setattr(idle_memory, "_give_back", lambda: fail)
    monkeypatch.setattr(idle_memory, "_a_model_waits", lambda: False)
    monkeypatch.setattr(idle_memory, "_resident_bytes", lambda: 740 * MB)
    monkeypatch.setattr(idle_memory.time, "process_time", lambda: 0.0)
    monkeypatch.setattr(idle_memory.asyncio, "sleep", sleep)
    with pytest.raises(KeyboardInterrupt):
        asyncio.run(idle_memory.return_idle_memory())
    assert len(tried) > 1


def test_the_switch_turns_it_off(monkeypatch):
    monkeypatch.setenv(idle_memory.ENV_VAR, "0")
    asyncio.run(asyncio.wait_for(idle_memory.return_idle_memory(), 5))


@pytest.mark.skipif(sys.platform != "win32", reason = "working sets are a Windows matter")
def test_windows_takes_unused_pages_out_of_the_process():
    give_back = idle_memory._give_back()
    block = bytearray(200 * MB)
    block[::4096] = b"x" * len(block[::4096])
    before = idle_memory._resident_bytes()
    give_back()
    assert idle_memory._resident_bytes() < before - 150 * MB
    assert block[4096 * 1000] == ord("x")
