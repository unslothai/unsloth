# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import sys
import threading
import time
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
if sys.platform != "linux":
    pytest.skip("PyTorch compiles in the main process there", allow_module_level = True)
try:
    from core.inference import diffusion_compile_workers as workers
except ImportError:
    pytest.skip("this PyTorch keeps its own workers", allow_module_level = True)

from core.inference import diffusion_bg_compile as bg
from core.inference import diffusion_memory as dm
from core.inference import diffusion_small_host as small_host


@pytest.fixture(autouse = True)
def _defaults(monkeypatch):
    for name in (workers.PRELOAD_ENV, workers.IDLE_ENV, "TORCH_CUSTOM_PYTHONPATH"):
        monkeypatch.delenv(name, raising = False)


@pytest.fixture
def _host(monkeypatch):
    def host(
        *,
        free,
        mapped = 0,
        total = 16_000,
    ):
        pipe = SimpleNamespace()
        monkeypatch.setattr(dm, "PLACED_PIPES", [pipe])
        monkeypatch.setattr(dm, "_mapped_denoiser_mib", lambda p: mapped if p is pipe else 0)
        monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: free)
        monkeypatch.setattr(dm, "_pin_available_mib", lambda available: available)
        monkeypatch.setattr(dm, "_host_ram_capacity_mib", lambda: total)

    return host


def test_ram_is_short_counts_the_weights_read_in_every_step(_host):
    reserve = small_host.host_reserve_mib(16_000)
    _host(free = reserve + 100)
    assert not workers.ram_is_short()
    _host(free = reserve + 100, mapped = 200)
    assert workers.ram_is_short()
    _host(free = 60_000, mapped = 20_000, total = 96_000)
    assert not workers.ram_is_short()
    _host(free = None)
    assert not workers.ram_is_short()


def test_a_placed_pipeline_is_known_until_it_is_unloaded():
    class Pipe:
        pass

    pipe = Pipe()
    with pytest.raises(Exception):  # noqa: B017 - the stand-in plan ends right after the note
        dm.apply_memory_plan(pipe, SimpleNamespace(), device = "cpu")
    assert pipe in dm.PLACED_PIPES
    count = len(dm.PLACED_PIPES)
    del pipe
    import gc

    gc.collect()
    assert len(dm.PLACED_PIPES) < count


def _stand_in(
    monkeypatch,
    *,
    short,
    pending = (),
    torch_idle = 0.4,
):
    ended = []
    timer = SimpleNamespace(duration = 0.05, last_called = None, exit = False)
    pool = SimpleNamespace(
        timer = timer,
        _torch_idle_s = torch_idle,
        pending_jobs = dict.fromkeys(pending),
        quiesce = lambda: ended.append(time.monotonic()),
    )
    monkeypatch.setattr(workers, "ram_is_short", short if callable(short) else lambda: short)
    return pool, ended


def _run(pool):
    start = time.monotonic()
    workers.WorkerPool._end_when_short(pool)
    return time.monotonic() - start


def test_workers_end_at_once_only_while_ram_is_short(monkeypatch):
    pool, ended = _stand_in(monkeypatch, short = True)
    assert _run(pool) < 0.3 and len(ended) == 1
    pool, ended = _stand_in(monkeypatch, short = False)
    assert _run(pool) >= 0.3 and len(ended) == 1  # PyTorch's own time


def test_ram_that_gets_short_later_ends_them(monkeypatch):
    asked = []
    pool, ended = _stand_in(
        monkeypatch, short = lambda: asked.append(1) or len(asked) > 2, torch_idle = 60
    )
    _run(pool)
    assert len(asked) == 3 and len(ended) == 1


def test_a_running_compile_keeps_them(monkeypatch):
    pool, ended = _stand_in(monkeypatch, short = True, pending = (1,))
    threading.Timer(0.6, pool.pending_jobs.clear).start()
    assert _run(pool) >= 0.55 and len(ended) == 1


@pytest.mark.parametrize("field, value", [("last_called", 1.0), ("exit", True)])
def test_the_next_timer_or_a_closed_pool_takes_over(monkeypatch, field, value):
    pool, ended = _stand_in(monkeypatch, short = True)
    setattr(pool.timer, field, value)
    _run(pool)
    assert not ended


def test_an_older_look_ends_when_a_later_job_has_its_own(monkeypatch):
    pool, ended = _stand_in(monkeypatch, short = False, torch_idle = 0.6)
    older = threading.Thread(target = _run, args = (pool,))
    older.start()
    time.sleep(0.3)
    start = time.monotonic()
    _run(pool)
    older.join(5)
    assert len(ended) == 1 and ended[0] - start >= 0.5


def test_studios_warm_up_makes_the_small_workers(monkeypatch):
    from torch._inductor import async_compile

    monkeypatch.setattr(async_compile, "SubprocPool", workers.SubprocPool)
    monkeypatch.setattr(async_compile, "_pool_set", type(async_compile._pool_set)())
    seen = []
    monkeypatch.setattr(
        async_compile.AsyncCompile,
        "warm_pool",
        classmethod(lambda cls: seen.append(async_compile.SubprocPool)),
    )
    monkeypatch.setattr(
        async_compile.AsyncCompile, "wakeup", classmethod(lambda cls: None), raising = False
    )
    monkeypatch.setattr(bg, "_POOL_WARMED", False)
    monkeypatch.delenv(bg.WARM_POOL_ENV, raising = False)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_BG_COMPILE", raising = False)
    assert bg.warm_compile_pool() is True
    assert seen == [workers.WorkerPool]


def test_the_knob_would_change_the_kernel_cache_key():
    """Why the timer is set and not the knob: with it here, the knob is the simpler way."""
    from torch._inductor import config
    if hasattr(config, "quiesce_async_compile_time"):
        assert "quiesce_async_compile_time" not in config._cache_config_ignore_prefix


def test_a_helper_that_cannot_import_this_file_gets_pytorchs_own_workers(monkeypatch, tmp_path):
    from torch._inductor import utils

    if not hasattr(utils, "python_subprocess_env"):
        assert not workers._helper_finds_this_file()
        return
    assert workers._helper_finds_this_file()
    monkeypatch.setenv("TORCH_CUSTOM_PYTHONPATH", str(tmp_path))
    assert not workers._helper_finds_this_file()
    (tmp_path / "core").mkdir()
    (tmp_path / "core" / "__init__.py").write_text("")
    assert not workers._helper_finds_this_file()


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


def _pool(nprocs):
    if not workers._helper_finds_this_file():
        pytest.skip("this PyTorch keeps its own workers")
    return workers.WorkerPool(nprocs)


# Runs in a worker: MiB that this process does not share, after a collection.
_OWN_MIB = (
    "[__import__('gc').collect(), sum(int(l.split()[1]) for l in open('/proc/self/smaps_rollup')"
    " if l.startswith('Private_Dirty')) / 1024][1]"
)


def test_real_workers_share_what_they_import(monkeypatch):
    own = {}
    for value in ("1", "0"):
        monkeypatch.setenv(workers.PRELOAD_ENV, value)
        pool = _pool(2)
        try:
            own[value] = pool.submit(eval, _OWN_MIB).result(120)
            loaded = "'torch._inductor.runtime.triton_heuristics' in __import__('sys').modules"
            assert pool.submit(eval, loaded).result(120) is (value == "1")
        finally:
            pool.shutdown()
    assert own["1"] < own["0"] / 2


@pytest.mark.parametrize("preload", ["1", "0"])
@pytest.mark.parametrize(
    "covered, fix, want", [(1, "force", True), (1, "0", False), (0, "force", False)]
)
def test_real_workers_keep_the_triton_prefetch_fix(monkeypatch, preload, covered, fix, want):
    pytest.importorskip("triton")
    from core.inference import diffusion_triton_prefetch as prefetch

    init = workers.SubprocPool.__init__
    if getattr(init, prefetch._TRITON_PREFETCH_SENTINEL, False):
        init = init.__wrapped__
    monkeypatch.setattr(workers.SubprocPool, "__init__", init)
    monkeypatch.setenv(prefetch._TRITON_PREFETCH_ENV, fix)
    monkeypatch.setenv(workers.PRELOAD_ENV, preload)
    if covered:
        assert prefetch._cover_inductor_workers(workers)
    pool = _pool(1)
    try:
        assert pool.submit(prefetch.triton_prefetch_fix_installed).result(120) is want
    finally:
        pool.shutdown()


@pytest.mark.parametrize("error", ["ImportError", "RuntimeError", "SystemExit"])
def test_a_module_that_does_not_load_ahead_is_loaded_by_the_worker(monkeypatch, tmp_path, error):
    (tmp_path / "sitecustomize.py").write_text(
        f"""
import os, sys
class Broken:
    helper = os.getpid()
    def find_spec(self, name, path = None, target = None):
        if name in {workers._PRELOAD!r} and os.getpid() == self.helper:
            raise {error}(name)
sys.meta_path.insert(0, Broken())
"""
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    pool = _pool(2)
    try:
        name = "torch._inductor.runtime.triton_heuristics"
        loaded = f"{name!r} in __import__('sys').modules"
        assert pool.submit(eval, loaded).result(120) is False
        assert pool.submit(eval, f"bool(__import__({name!r}))").result(120) is True
    finally:
        pool.shutdown()


# Read in a worker: what the helper had loaded and opened before the fork.
_HELPER = (
    "(__import__('torch').cuda.is_initialized(), [l.split()[-1] for l in open('/proc/%d/maps' % __import__('os')"
    ".getppid()) if '/dev/nvidia' in l or '/dev/kfd' in l or l.rstrip().endswith(('.safetensors', '.gguf'))],"
    " sorted(__import__('sys').modules))"
)


def test_the_helper_starts_no_gpu_and_opens_no_model(monkeypatch):
    modules = {}
    for value in ("1", "0"):
        monkeypatch.setenv(workers.PRELOAD_ENV, value)
        pool = _pool(1)
        try:
            started, opened, modules[value] = pool.submit(eval, _HELPER).result(120)
            assert started is False and opened == []
        finally:
            pool.shutdown()
    added = {name.partition(".")[0] for name in set(modules["1"]) - set(modules["0"])}
    # utils: the helper's own folder has a file of that name
    allowed = {"torch", "triton", "core", "utils"} | set(sys.stdlib_module_names)
    assert not added - allowed, added - allowed


def test_real_workers_end_after_the_last_job_and_start_again(monkeypatch):
    monkeypatch.setattr(workers, "ram_is_short", lambda: True)
    try:
        pool = workers.WorkerPool(3, quiesce = True)
    except TypeError:
        pytest.skip("this PyTorch never ends idle workers")
    try:
        pool.submit(os.getpid).result(120)
        helper = pool.process.pid
        assert len(_children(helper)) >= 3
        # a job longer than the idle time keeps its workers
        slow = pool.submit(time.sleep, 6)
        pool.submit(os.getpid).result(120)
        before = set(_children(helper))
        slow.result(120)
        assert set(_children(helper)) == before
        done = time.monotonic()
        while _children(helper) and time.monotonic() - done < 60:
            time.sleep(0.1)
        assert time.monotonic() - done < 20
        assert pool.submit(os.getpid).result(120) in _children(helper)
    finally:
        pool.shutdown()
