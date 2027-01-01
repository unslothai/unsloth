# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import logging
import os
import signal
import sys
import time
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
psutil = pytest.importorskip("psutil")
if sys.platform != "linux":
    pytest.skip("PyTorch compiles in the main process there", allow_module_level = True)
subproc_pool = pytest.importorskip("torch._inductor.compile_worker.subproc_pool")

from core.inference import diffusion_compile_helper as helper


@pytest.fixture
def pool(monkeypatch):
    class Pool(subproc_pool.SubprocPool):
        pass

    monkeypatch.delenv(helper.LIMIT_ENV, raising = False)
    for name in ("submit", "wakeup", "quiesce"):
        plain = getattr(subproc_pool.SubprocPool, name, None)
        if plain is not None:
            setattr(Pool, name, getattr(plain, "__wrapped__", plain))
    assert helper.cover(SimpleNamespace(SubprocPool = Pool)) is True
    assert helper.cover(SimpleNamespace(SubprocPool = Pool)) is False
    pool = Pool(2)
    assert pool.submit(os.getpid).result(120) != os.getpid()
    yield pool
    for process in helper._processes(pool.process.pid):
        process.kill()


def _stop(pool, whole):
    found = helper._processes(pool.process.pid)
    pool.seen = found
    assert len(found) >= 3
    for process in found if whole else found[:-1]:
        os.kill(process.pid, signal.SIGSTOP)


@pytest.mark.parametrize("whole", [True, False], ids = ["helper", "workers"])
def test_a_helper_that_stands_still_is_ended_and_the_work_goes_on(pool, monkeypatch, caplog, whole):
    _stop(pool, whole)
    monkeypatch.setenv(helper.LIMIT_ENV, "1.2")
    with caplog.at_level(logging.WARNING, helper.__name__):
        jobs = [pool.submit(os.getpid) for _ in range(5)]
        bad = pool.submit(int, "x")
        assert [job.result(60) for job in jobs] == [os.getpid()] * 5
        with pytest.raises(ValueError):
            bad.result(60)
    assert [r.levelno for r in caplog.records if "stood still" in r.getMessage()] == [
        logging.WARNING
    ]
    _gone, alive = psutil.wait_procs([*pool.seen, *helper._processes(pool.process.pid)], timeout = 20)
    assert not alive
    assert pool.submit(os.getpid).result(5) == os.getpid()
    pool.wakeup()  # every later compile calls it


def test_a_full_pipe_to_a_helper_that_stands_still(pool, monkeypatch):
    _stop(pool, True)
    monkeypatch.setenv(helper.LIMIT_ENV, "1.2")
    assert pool.submit(len, b"x" * 2_000_000).result(60) == 2_000_000


def test_a_working_helper_is_left_alone(pool, monkeypatch):
    monkeypatch.setenv(helper.LIMIT_ENV, "0.6")
    spin = "[t := __import__('time').time(), [0 for _ in iter(lambda: __import__('time').time() - t > 3, True)], __import__('os').getpid()][-1]"
    assert pool.submit(eval, spin, {}).result(60) != os.getpid()
    with pytest.raises(Exception, match = "invalid literal"):
        pool.submit(int, "x").result(60)
    assert not pool._unsloth_helper_guard.ended


def test_a_helper_that_dies_is_reported_by_pytorch(pool):
    job = pool.submit(time.sleep, 30)
    for process in helper._processes(pool.process.pid):
        process.kill()
    with pytest.raises(Exception):  # noqa: B017
        job.result(60)
    assert not pool._unsloth_helper_guard.ended


def test_no_limit(monkeypatch):
    monkeypatch.setenv(helper.LIMIT_ENV, "0")
    fake = type("Pool", (), {"submit": lambda self, job: job})
    assert helper.cover(SimpleNamespace(SubprocPool = fake)) is False


@pytest.mark.parametrize(
    "before, now, want",
    [
        ({1: (1.0, 0)}, {1: (1.01, 100)}, True),
        ({1: (1.0, 0)}, {1: (1.5, 0)}, False),  # builds a kernel
        ({1: (1.0, 0)}, {1: (1.0, 1 << 20)}, False),  # reads its modules
        ({1: (1.0, 0)}, {1: (1.0, 0), 2: (0.0, 0)}, False),  # a new worker
        ({1: (1.0, 0)}, None, False),  # waits for the disk
        (None, {1: (1.0, 0)}, False),
    ],
)
def test_what_counts_as_standing_still(before, now, want):
    assert helper._stood_still(before, now) is want


def test_the_caches_of_the_running_compile_stay(monkeypatch):
    cleared = []
    tasks = SimpleNamespace(clear_caches = lambda: cleared.append(1))
    monkeypatch.setitem(sys.modules, "torch._inductor.runtime.compile_tasks", tasks)
    with helper._as_a_worker():
        tasks.clear_caches()
    assert cleared == []
    tasks.clear_caches()
    assert cleared == [1]


def test_studio_covers_pytorchs_helper():
    from core.inference import diffusion_triton_prefetch as prefetch
    assert prefetch._POST_IMPORT[prefetch._INDUCTOR_POOL_MODULE] is prefetch._cover_inductor_pool
