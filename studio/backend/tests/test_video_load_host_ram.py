# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A video load frees its heap before the pins and compile workers take theirs, and sizes the workers to the host
RAM left (CPU only). Wan 2.2 5B on a 16 GB card held ~35 GiB anonymous + pinned through its first render."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import core.inference.video_load_host_ram as H

BACKEND = Path(__file__).resolve().parents[1]


class _Log:
    def __init__(self):
        self.infos = []

    def info(self, msg, *args):
        self.infos.append(msg % args)

    def debug(self, msg, *args):
        pass


def _load_pipeline():
    tree = ast.parse((BACKEND / "core/inference/video.py").read_text(encoding = "utf-8"))
    return next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "load_pipeline"
    )


def _call_lines(fn, names):
    out: dict = {}
    for node in ast.walk(fn):
        if not isinstance(node, ast.Call):
            continue
        name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
        if name in names:
            out.setdefault(name, []).append(node.lineno)
    return out


def test_compile_workers_are_capped_before_they_start():
    """Before: the workers started at Inductor's count (32 on a big host, ~12 GiB) whatever host RAM was left."""
    lines = _call_lines(
        _load_pipeline(), {"start_background_pins", "cap_compile_workers", "_start_compile_prewarm"}
    )
    assert "cap_compile_workers" in lines
    assert max(lines["cap_compile_workers"]) < min(lines["_start_compile_prewarm"])


def test_the_first_onload_pin_trims_the_heap_it_freed():
    """Before: the pageable copies a pin replaced stayed in glibc's heap until the render's end trim."""
    tree = ast.parse((BACKEND / "core/inference/diffusion_memory.py").read_text(encoding = "utf-8"))
    names = [getattr(n.func, "id", None) for n in ast.walk(tree) if isinstance(n, ast.Call)]
    assert "trim_host_heap_after_pin" in names


def test_trim_after_pin_switches(monkeypatch):
    import core.inference.diffusion_memory as dm

    calls = []
    monkeypatch.setattr(dm, "_resolve_host_memory_reclaimer", lambda: lambda: calls.append(1))
    # RssAnon is read from Linux procfs; fixed readings keep the logged reduction host independent
    readings = iter([5_000, 1_000])
    monkeypatch.setattr(dm, "_rss_anon_mib", lambda: next(readings, None))
    monkeypatch.delenv(dm.PIN_HEAP_TRIM_ENV, raising = False)
    log = _Log()
    assert dm.trim_host_heap_after_pin(7 << 30, "UMT5EncoderModel", log) is True
    assert "returned 4000 MiB of heap" in log.infos[0]
    assert calls == [1] and "after pinning UMT5EncoderModel" in log.infos[0]
    # the denoiser's first onload opens step 0 (the CUDA-graph race window): never trimmed there
    for name in ("WanTransformer3DModel", "QwenImageTransformer2DModel", "UNet2DConditionModel"):
        assert dm.trim_host_heap_after_pin(4 << 30, name, log) is False
    assert dm.trim_host_heap_after_pin(1 << 30, "AutoencoderKLWan", log) is True
    calls.clear()
    assert dm.trim_host_heap_after_pin(1 << 20, "x", log) is False  # too little freed
    monkeypatch.setenv(dm.PIN_HEAP_TRIM_ENV, "0")
    assert dm.trim_host_heap_after_pin(4 << 30, "x", log) is False
    assert calls == []


def test_trim_after_pin_reclaims_without_procfs(monkeypatch):
    """Before: the switch test indexed the measured-reduction log, which a host without /proc/self/status (macOS,
    Windows) never writes, so it failed there although the trim itself ran."""
    import core.inference.diffusion_memory as dm

    calls = []
    monkeypatch.setattr(dm, "_resolve_host_memory_reclaimer", lambda: lambda: calls.append(1))
    monkeypatch.setattr(dm, "_rss_anon_mib", lambda: None)
    monkeypatch.delenv(dm.PIN_HEAP_TRIM_ENV, raising = False)
    log = _Log()
    assert dm.trim_host_heap_after_pin(7 << 30, "UMT5EncoderModel", log) is True
    assert calls == [1] and log.infos == []


@pytest.mark.parametrize(
    "current, available, pending, reserve, want",
    [
        (32, 200_000, 12_000, 20_000, None),  # roomy host: Inductor's count
        (32, 28_000, 12_400, 3_200, 31),  # 32 GB PC: 12.4 GiB of pins to come
        (16, 28_000, 12_400, 3_200, None),  # 16 CPUs already fit
        (32, 14_000, 12_400, 3_200, 1),  # no room: compile in-process
        (32, None, 0, 0, None),  # host unreadable
        (1, 1_000, 0, 0, None),  # already in-process
        ("x", 1_000, 0, 0, None),
    ],
)
def test_compile_workers_for_host(current, available, pending, reserve, want):
    got = H.compile_workers_for_host(
        current, available_mib = available, pending_mib = pending, reserve_mib = reserve
    )
    assert got == want


class _Knobs:
    def __init__(self, value):
        self.value = value
        self.sets = []

    def set_knob(self, module, attr, value):
        assert (module, attr) == ("torch._inductor.config", "compile_threads")
        self.sets.append(value)
        self.value = value
        return True

    def get_knob(
        self,
        module,
        attr,
        default = None,
    ):
        return self.value


def _patch(
    monkeypatch,
    *,
    available,
    pending,
    threads = 32,
    total = 32_000,
    knobs = None,
):
    import core.inference.diffusion_compile_config as cc
    import core.inference.diffusion_small_host as small_host

    knobs = knobs or _Knobs(threads)
    monkeypatch.setattr(cc, "set_knob", knobs.set_knob)
    monkeypatch.setattr(cc, "get_knob", knobs.get_knob)
    monkeypatch.setattr(small_host, "host_ram_mib", lambda: (total, available))
    monkeypatch.setattr(H, "_inductor_default_threads", lambda: threads)
    monkeypatch.setattr(H, "mapped_host_mib", lambda modules: pending)
    monkeypatch.delenv(H.COMPILE_POOL_HOST_RAM_ENV, raising = False)
    monkeypatch.delenv("TORCHINDUCTOR_COMPILE_THREADS", raising = False)
    monkeypatch.setattr(H, "_capped_to", None)
    monkeypatch.setattr(H, "_original_threads", None)
    return knobs


def test_cap_sets_inductor_threads_and_a_roomy_load_lifts_it(monkeypatch):
    knobs = _patch(monkeypatch, available = 20_000, pending = 12_000)
    log = _Log()
    # 20000 - 12000 - 3200 reserve = 4800 MiB -> 12 workers of 400 MiB
    assert H.cap_compile_workers(object(), log) == 12
    assert knobs.sets == [12]
    assert log.infos and "12 Inductor compile worker(s) instead of 32" in log.infos[0]
    _patch(monkeypatch, available = 300_000, pending = 12_000, knobs = knobs)
    monkeypatch.setattr(H, "_capped_to", 12)
    monkeypatch.setattr(H, "_original_threads", 32)
    assert H.cap_compile_workers(object(), _Log()) is None
    assert knobs.sets[-1] == 32  # restored


@pytest.mark.parametrize(
    "env", [(H.COMPILE_POOL_HOST_RAM_ENV, "0"), ("TORCHINDUCTOR_COMPILE_THREADS", "8")]
)
def test_kill_switch_and_explicit_threads_keep_inductors_count(monkeypatch, env):
    knobs = _patch(monkeypatch, available = 10_000, pending = 9_000)
    monkeypatch.setenv(*env)
    assert H.cap_compile_workers(object(), _Log()) is None
    assert knobs.sets == []


@pytest.mark.parametrize(
    "env", [(H.COMPILE_POOL_HOST_RAM_ENV, "0"), ("TORCHINDUCTOR_COMPILE_THREADS", "8")]
)
def test_kill_switch_lifts_a_cap_an_earlier_load_set(monkeypatch, env):
    """Before: the switch returned before the earlier load's cap was restored, so it stayed in effect."""
    knobs = _patch(monkeypatch, available = 4_000, pending = 0)
    assert H.cap_compile_workers(object(), _Log()) == 2
    monkeypatch.setenv(*env)
    assert H.cap_compile_workers(object(), _Log()) is None
    assert knobs.value == 32 and H._capped_to is None


def test_mapped_host_mib_counts_only_file_mapped_weights(tmp_path):
    import sys

    import torch

    if not sys.platform.startswith("linux"):
        pytest.skip(reason = "reads /proc/self/maps")
    path = tmp_path / "w.bin"
    path.write_bytes(b"\0" * (6 << 20))
    mapped = torch.nn.Linear(1, 1, bias = False)
    mapped.weight = torch.nn.Parameter(
        torch.from_file(str(path), shared = True, size = 6 << 20, dtype = torch.uint8),
        requires_grad = False,
    )
    anon = torch.nn.Linear(
        1024, 1024, bias = False
    )  # 4 MiB in anonymous memory: MemAvailable already has it
    assert H.mapped_host_mib({"text_encoder": mapped, "vae": anon, "x": None}) == 6
    assert H.mapped_host_mib({"vae": anon}) == 0
    assert H.mapped_host_mib({}) == 0


def _packed_weight_cls():
    import torch
    class PackedWeight(torch.Tensor):
        @staticmethod
        def __new__(cls, qdata):
            return torch.Tensor._make_wrapper_subclass(
                cls, qdata.shape, dtype = torch.bfloat16, device = qdata.device
            )

        def __init__(self, qdata):
            self.qdata = qdata

        def __tensor_flatten__(self):
            return ["qdata"], None

        @classmethod
        def __torch_dispatch__(
            cls,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            raise NotImplementedError(func)

    return PackedWeight


def test_mapped_host_mib_counts_a_quantized_subclass_by_its_packed_data(tmp_path):
    """Before: the wrapper's own storage (none, or a null pointer) was read, so a mapped int8 / fp8 weight counted as 0 MiB."""
    import sys

    import torch

    if not sys.platform.startswith("linux"):
        pytest.skip(reason = "reads /proc/self/maps")
    path = tmp_path / "q.bin"
    path.write_bytes(b"\0" * (4 << 20))
    qdata = torch.from_file(str(path), shared = True, size = 4 << 20, dtype = torch.int8)
    weight = _packed_weight_cls()(qdata)
    mod = torch.nn.Module()
    mod.register_buffer("weight", weight)
    assert H.mapped_host_mib({"transformer": mod}) == 4


def test_native_stream_prices_the_mapped_injected_weights():
    """Before: an injected text encoder read from its mmap beside the dense denoisers was not priced at all."""
    import core.inference.video_native_stream as VS

    # Wan2.2-TI2V-5B's dense load (10903 MiB) on a 24 GB host: fits alone, not with a 7.2 GiB mapped encoder
    engaged, why = VS.decide(10_903, available_mib = 20_000, reserve_mib = 3_072)
    assert engaged is False and "mapped" not in why
    engaged, why = VS.decide(10_903, available_mib = 20_000, reserve_mib = 3_072, held_mib = 7_373)
    assert engaged is True and "7373 MiB of mapped injected weights" in why
    # a 32 GB PC keeps the dense load
    engaged, why = VS.decide(10_903, available_mib = 28_000, reserve_mib = 3_277, held_mib = 7_373)
    assert engaged is False and "fits" in why


def test_the_stream_build_is_told_the_injected_components():
    tree = ast.parse((BACKEND / "core/inference/video.py").read_text(encoding = "utf-8"))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", None) == "_video_native_stream_build"
    ]
    assert calls and all(any(k.arg == "injected" for k in c.keywords) for c in calls)


class _FakeSubprocPool:
    """Stands in for Inductor's SubprocPool (no worker processes): records the worker count it was built with."""

    built: list = []

    def __init__(self, nprocs, *args, **kwargs):
        self.nprocs = nprocs
        self.closed = False
        _FakeSubprocPool.built.append(self)

    def submit(self, fn, *args, **kwargs):
        from concurrent.futures import Future

        fut = Future()
        fut.set_result(fn(*args, **kwargs))
        return fut

    def shutdown(self, *args, **kwargs):
        self.closed = True


class _InductorKnobs(_Knobs):
    """``set_knob`` that also reaches Inductor's config, as ``diffusion_compile_config`` does."""

    def set_knob(self, module, attr, value):
        import torch._inductor.config as inductor_config

        super().set_knob(module, attr, value)
        inductor_config.compile_threads = value
        return True


@pytest.fixture
def inductor_pool(monkeypatch):
    """Inductor's real AsyncCompile pool cache, built from a fake subprocess pool at config.compile_threads."""
    import torch._inductor.config as inductor_config
    from torch._inductor import async_compile as ac

    import core.inference.diffusion_bg_compile as bg

    ac.after_fork()
    _FakeSubprocPool.built = []
    monkeypatch.setattr(ac, "SubprocPool", _FakeSubprocPool)
    monkeypatch.setattr(inductor_config, "worker_start_method", "subprocess")
    monkeypatch.setattr(inductor_config, "compile_threads", 8)
    monkeypatch.setattr(bg, "_POOL_WARMED", False)
    yield ac.AsyncCompile
    ac.after_fork()


def test_a_cap_restarts_a_pool_an_earlier_compile_started(monkeypatch, inductor_pool):
    """Before: the cap only rewrote compile_threads; AsyncCompile's lru_cache kept the 8-worker pool alive."""
    old = inductor_pool.process_pool()
    assert old.nprocs == 8
    _patch(monkeypatch, available = 4_000, pending = 0, threads = 8, knobs = _InductorKnobs(8))
    # 4000 - 3200 reserve = 800 MiB -> 2 workers of 400 MiB
    assert H.cap_compile_workers(object(), _Log()) == 2
    assert old.closed
    new = inductor_pool.process_pool()
    assert new is not old and new.nprocs == 2


def test_a_lifted_cap_restarts_the_smaller_pool_and_rewarms_it(monkeypatch, inductor_pool):
    import core.inference.diffusion_bg_compile as bg

    knobs = _InductorKnobs(8)
    _patch(monkeypatch, available = 4_000, pending = 0, threads = 8, knobs = knobs)
    assert H.cap_compile_workers(object(), _Log()) == 2
    small = inductor_pool.process_pool()
    assert small.nprocs == 2
    import threading

    warmed = threading.Event()
    monkeypatch.setattr(bg, "_POOL_WARMED", True)
    monkeypatch.setattr(bg, "warm_compile_pool", lambda logger = None: warmed.set())
    monkeypatch.setattr(small_host_module(), "host_ram_mib", lambda: (32_000, 300_000))
    assert H.cap_compile_workers(object(), _Log()) is None
    assert small.closed and inductor_pool.process_pool().nprocs == 8
    assert warmed.wait(5)


def small_host_module():
    import core.inference.diffusion_small_host as small_host
    return small_host


def test_an_unchanged_count_keeps_the_pool(monkeypatch, inductor_pool):
    pool = inductor_pool.process_pool()
    _patch(monkeypatch, available = 300_000, pending = 0, threads = 8, knobs = _InductorKnobs(8))
    assert H.cap_compile_workers(object(), _Log()) is None
    assert not pool.closed and inductor_pool.process_pool() is pool


def test_a_running_compile_keeps_its_pool(monkeypatch, inductor_pool):
    import threading

    from torch._dynamo import convert_frame

    pool = inductor_pool.process_pool()
    held, release = threading.Event(), threading.Event()

    def compile_running():
        with convert_frame.compile_lock:
            held.set()
            release.wait(10)

    t = threading.Thread(target = compile_running)
    t.start()
    try:
        held.wait(5)
        _patch(monkeypatch, available = 4_000, pending = 0, threads = 8, knobs = _InductorKnobs(8))
        assert H.cap_compile_workers(object(), _Log()) == 2
        assert not pool.closed and inductor_pool.process_pool() is pool
    finally:
        release.set()
        t.join()


def test_unloading_the_video_model_lifts_its_cap(monkeypatch, inductor_pool):
    """Before: a cap a tight video load set stayed for every later image compile in the process."""
    import core.inference.diffusion_bg_compile as bg

    knobs = _InductorKnobs(8)
    _patch(monkeypatch, available = 4_000, pending = 0, threads = 8, knobs = knobs)
    assert H.cap_compile_workers(object(), _Log()) == 2
    small = inductor_pool.process_pool()
    monkeypatch.setattr(bg, "_POOL_WARMED", True)
    rewarms = []
    monkeypatch.setattr(bg, "warm_compile_pool", lambda logger = None: rewarms.append(1))
    assert H.lift_compile_worker_cap(_Log()) is True
    assert knobs.value == 8 and small.closed
    assert rewarms == [] and bg._POOL_WARMED is False  # nothing loaded: the next load warms it
    assert H.lift_compile_worker_cap(_Log()) is False


def test_video_unload_lifts_the_compile_worker_cap():
    tree = ast.parse((BACKEND / "core/inference/video.py").read_text(encoding = "utf-8"))
    unload = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "unload"
    )
    assert "lift_compile_worker_cap" in _call_lines(unload, {"lift_compile_worker_cap"})
