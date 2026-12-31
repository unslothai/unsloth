# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import sys
import time
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_bg_compile as bg


def _pool(duration = 60):
    return SimpleNamespace(timer = SimpleNamespace(duration = duration, sleep_time = duration / 2))


@pytest.fixture(autouse = True)
def _default(monkeypatch):
    monkeypatch.delenv(bg.IDLE_WORKERS_ENV, raising = False)


def test_the_warm_up_shortens_the_idle_time_before_the_first_job(monkeypatch):
    from torch._inductor import async_compile

    seen: list = []
    pool = _pool()

    class Pools(set):
        def __iter__(self):
            return iter([pool] if seen else [])

    monkeypatch.setattr(async_compile, "_pool_set", Pools(), raising = False)
    monkeypatch.setattr(
        async_compile.AsyncCompile, "warm_pool", classmethod(lambda cls: seen.append("pool"))
    )
    monkeypatch.setattr(
        async_compile.AsyncCompile,
        "wakeup",
        classmethod(lambda cls: seen.append(pool.timer.duration)),
    )
    monkeypatch.setattr(bg, "_POOL_WARMED", False)
    monkeypatch.delenv(bg.WARM_POOL_ENV, raising = False)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_BG_COMPILE", raising = False)
    assert bg.warm_compile_pool() is True
    assert seen == ["pool", 3.0] and pool.timer.sleep_time == 1.5


@pytest.mark.parametrize("raw, want", [("0", 60), ("10", 10.0), ("90", 60), ("x", 3.0), ("", 3.0)])
def test_the_switch(monkeypatch, raw, want):
    monkeypatch.setenv(bg.IDLE_WORKERS_ENV, raw)
    pool = _pool()
    bg.end_idle_workers_soon([pool])
    assert pool.timer.duration == want and pool.timer.sleep_time == want / 2


def test_another_pytorch_layout_is_left_alone():
    assert bg.end_idle_workers_soon(()) == 0
    assert bg.end_idle_workers_soon([object(), SimpleNamespace(timer = None)]) == 0


def test_the_knob_would_change_the_kernel_cache_key():
    """Why the pool is set and not the knob: with it here, the knob is the simpler way."""
    from torch._inductor import config
    if hasattr(config, "quiesce_async_compile_time"):
        assert "quiesce_async_compile_time" not in config._cache_config_ignore_prefix


def _children(pid):
    found = []
    for name in os.listdir("/proc"):
        if name.isdigit():
            try:
                with open(f"/proc/{name}/stat") as f:
                    parent = int(f.read().rsplit(")", 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                continue
            if parent == pid:
                found.append(int(name))
    return found


@pytest.mark.skipif(sys.platform != "linux", reason = "Inductor compiles in the main process there")
def test_real_workers_end_after_the_last_job_and_start_again():
    from torch._inductor.compile_worker.subproc_pool import SubprocPool
    try:
        pool = SubprocPool(3, quiesce = True)
    except TypeError:
        pytest.skip("this PyTorch never ends idle workers")
    try:
        assert bg.end_idle_workers_soon([pool]) == 1
        pool.submit(os.getpid).result(120)
        sidecar = pool.process.pid
        assert len(_children(sidecar)) >= 3
        # a job longer than the idle time is finished, and its answer still comes
        slow = pool.submit(time.sleep, 6)
        pool.submit(os.getpid).result(120)
        slow.result(120)
        done = time.monotonic()
        while _children(sidecar) and time.monotonic() - done < 60:
            time.sleep(0.1)
        assert time.monotonic() - done < 20  # 60 to 90 s before; 3 to 4.5 s on an idle machine
        assert pool.submit(os.getpid).result(120) in _children(sidecar)
    finally:
        pool.shutdown()
