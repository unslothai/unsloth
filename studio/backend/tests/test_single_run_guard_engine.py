# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Permanent G1 guard (engine side): a lone request is never held, is byte-identical to the batching kill switch,
reserves no batch VRAM / host RAM, and never loses a CUDA graph or compile entry to batch shapes."""

from __future__ import annotations

import ast
import inspect
import sys
import threading
import time
import types
from pathlib import Path

import pytest

from core.inference import diffusion_batch_race as race
from core.inference import diffusion_cuda_graph as cg

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_diffusion_cuda_graph import _FakeDiT, _build_stub_torch, _t  # noqa: E402
from test_image_batching_followups import _CopyCounted, _plan  # noqa: E402

BACKEND = Path(__file__).resolve().parents[1]
KILL_SWITCH = "UNSLOTH_STUDIO_IMAGE_BATCH_MAX"


def _no_wait(monkeypatch):
    def boom(*_a, **_k):
        raise AssertionError("a single request waited")

    monkeypatch.setattr(threading.Condition, "wait", boom)
    monkeypatch.setattr(threading.Event, "wait", boom)
    monkeypatch.setattr(time, "sleep", boom)


def _engine(**state):
    from core.inference.diffusion import DiffusionBackend

    engine = DiffusionBackend()
    base = dict(
        family = types.SimpleNamespace(name = "flux.2-klein"),
        pipe = None,
        speed_optims = (),
        speed_mode = "off",
        cuda_graphs = (),
        compile_cache_ctx = None,
        offload_policy = "none",
    )
    base.update(state)
    engine._state = types.SimpleNamespace(**base)
    return engine


@pytest.fixture
def no_verdicts(monkeypatch):
    monkeypatch.setattr(race, "lookup", lambda *a, **k: {})
    monkeypatch.setattr(race, "any_promoted", lambda state: False)


@pytest.mark.parametrize("offload_policy", ["none", "sequential"])
def test_engine_batch_policy_calls_never_wait(monkeypatch, no_verdicts, offload_policy):
    engine = _engine(offload_policy = offload_policy)
    _no_wait(monkeypatch)
    engine.request_batching()
    engine.coalesce_plan("a fox", False)
    engine.coalesce_batch_sizes(1024, 1024, 4.0, 8)
    engine.coalesce_seeded_ok(1024, 1024, 4.0, 1, 8)
    engine.coalesce_seeded_sizes(1024, 1024, 4.0, 2, 8)


def test_the_batch_race_is_never_reached_from_a_render():
    from core.inference.diffusion import DiffusionBackend

    for name in ("generate", "_generation_slot", "load_model", "coalesce_plan", "request_batching"):
        fn = getattr(DiffusionBackend, name, None)
        if fn is None:
            continue
        tree = ast.parse(inspect.cleandoc("\n" + inspect.getsource(fn)))
        called = {
            getattr(node.func, "attr", getattr(node.func, "id", None))
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
        }
        assert not called & {"batch_race", "run_race"}, name
    callers = []
    for path in [*(BACKEND / "routes").rglob("*.py"), *(BACKEND / "core").rglob("*.py")]:
        text = path.read_text(encoding = "utf-8")
        if "batch_race" not in text:
            continue
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for inner in ast.walk(node):
                    hit = (
                        (isinstance(inner, ast.Attribute) and inner.attr == "batch_race")
                        or (  # routes call it as getattr(backend, "batch_race"): only route files' strings count
                            path.parts[-2] == "routes"
                            and isinstance(inner, ast.Constant)
                            and inner.value == "batch_race"
                        )
                    )
                    if hit:
                        callers.append((path.relative_to(BACKEND).as_posix(), node.name))
    # The idle race (diffusion_batch_idle_race) calls it from its own worker thread, never from a render.
    assert set(callers) <= {
        ("routes/inference.py", "images_batching_race"),
        ("core/inference/diffusion.py", "idle_batch_race"),
        ("core/inference/diffusion_worker.py", "batch_race"),  # forwards the route's call
    }, callers


def test_the_race_refuses_while_a_request_waits():
    engine = _engine(offload_policy = "sequential")
    engine._queued_generate_cancels.add(threading.Event())
    with pytest.raises(race.RaceRefused):
        engine.batch_race(width = 512, height = 512, sizes = (2,), repeats = 1)


def test_wait_render_host_never_holds_a_lone_request():
    engine = _engine()
    calls = []
    real = threading.Condition.wait

    def counted(self, *a, **k):
        calls.append(1)
        return real(self, *a, **k)

    threading.Condition.wait = counted
    try:
        cancel = threading.Event()
        engine._set_prelaunch(cancel, True)  # this request's own render, then it steps / leaves
        engine._set_prelaunch(cancel, False)
        start = time.monotonic()
        waited = engine.wait_render_host(1.0)
        took = time.monotonic() - start
    finally:
        threading.Condition.wait = real
    # No Condition.wait is the claim; the clock only rules out a full 1 s wait on a loaded runner.
    assert calls == [] and waited < 0.5 and took < 0.5


def test_static_compile_shapes_are_read_never_written(monkeypatch, no_verdicts):
    from core.inference import diffusion

    monkeypatch.setattr(diffusion, "compiled_shapes_are_static", lambda *a, **k: True)
    shapes = {(1024, 1024, 1), (512, 512, 1)}
    engine = _engine(
        offload_policy = "sequential",
        speed_optims = ("compiled",),
        compile_cache_ctx = types.SimpleNamespace(shapes = shapes),
    )
    before = set(shapes)
    assert engine.request_batching()["mode"] == "compiled_sizes"
    sizes = engine.coalesce_batch_sizes(1024, 1024, 4.0, 8)
    assert not any(size > 1 for size in sizes), "a single N=1 request has no batch size to wait for"
    engine.coalesce_seeded_ok(1024, 1024, 4.0, 1, 8)
    engine.coalesce_seeded_sizes(1024, 1024, 4.0, 1, 8)
    assert shapes == before


@pytest.mark.parametrize("count,batch_size", [(1, 1), (2, 2), (4, 2), (3, 1)])
def test_in_request_chunks_and_seeds_match_batching_off(monkeypatch, count, batch_size):
    from core.inference.diffusion import _generation_chunks
    from core.inference.diffusion_batched import (
        SEED_MASK,
        chunk_jobs,
        oom_split_blocked,
        resolve_batch_jobs,
    )

    family = types.SimpleNamespace(name = "flux.2-klein")

    def run():
        out = []
        for prompts, seeds in (
            (None, None),
            ([f"p{i}" for i in range(count)], None),
            (None, [7 + i for i in range(count)]),
        ):
            jobs, base = resolve_batch_jobs(
                prompt = "a fox",
                prompts = prompts,
                seed = SEED_MASK - 1,
                seeds = seeds,
                batch_size = count,
                draw_seed = lambda: 123,
            )
            assert all(0 <= s <= SEED_MASK for _p, s in jobs)
            chunks = _generation_chunks(family, jobs, batch_size, pipe = None)
            assert chunks == chunk_jobs(jobs, batch_size)
            out.append((jobs, base, chunks))
        return out

    monkeypatch.delenv(KILL_SWITCH, raising = False)
    on = run()
    monkeypatch.setenv(KILL_SWITCH, "1")
    off = run()
    assert on == off
    assert oom_split_blocked() is False


@pytest.fixture
def graph_env(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _build_stub_torch())
    monkeypatch.setenv(cg.REAL_WARMUP_ENV, "0")

    def clean():
        cg._POOL_BOX[0] = None
        cg._BATCH_POOL_BOX[0] = None
        cg._LIVE_WRAPPERS.clear()
        cg._CAPTURE_STREAMS.clear()

    clean()
    yield
    clean()


def _single_request_run(monkeypatch, pool):
    if pool is None:
        monkeypatch.delenv(cg.BATCH_POOL_ENV, raising = False)
    else:
        monkeypatch.setenv(cg.BATCH_POOL_ENV, pool)
    cg._POOL_BOX[0] = None
    cg._BATCH_POOL_BOX[0] = None
    cg._LIVE_WRAPPERS.clear()
    handle = cg.GraphedForward(_FakeDiT()).enable()
    values = []
    for rows in (
        1,
        1,
        1,
        2,
        2,
        2,
    ):
        assert cg.current_batch_rows() is None
        out = handle(_t((rows, 4)), timestep = _t((rows,)), return_dict = False)
        values.append(out[0].value)
    stats = {k: v for k, v in handle.stats.items() if "bytes" not in k and "seconds" not in k}
    return values, stats, len(handle.cache), dict(handle._batched), cg._BATCH_POOL_BOX[0]


def test_a_single_request_graphs_ignore_the_batch_pool_split(monkeypatch, graph_env):
    def boom(*_a, **_k):
        raise AssertionError("a single request priced batch headroom")

    monkeypatch.setattr(cg.GraphedForward, "_batched_refusal", boom)
    monkeypatch.setattr(cg, "_batch_pool_budget_bytes", boom)
    monkeypatch.setattr(cg, "_free_device_bytes", boom)
    split = _single_request_run(monkeypatch, None)
    shared = _single_request_run(monkeypatch, "shared")
    assert split == shared
    values, stats, cached, batched, batch_pool = split
    assert batched == {} and batch_pool is None
    assert stats["batch_captures"] == 0 and stats["batch_eager"] == 0
    assert cached == 2 and stats["captures"] == 2, "one size-1 graph per in-request row count"


def test_a_losing_race_size_never_takes_a_graph_a_single_request_replays(graph_env):
    handle = cg.GraphedForward(_FakeDiT()).enable()
    handle(_t((1, 4)), timestep = _t((1,)), return_dict = False)
    with cg.batch_rows(2, capture = True):
        handle(_t((2, 4)), timestep = _t((2,)), return_dict = False)
    assert handle.stats["batch_captures"] == 1 and len(handle.cache) == 2
    replays = handle.stats["replays"]
    handle(_t((2, 4)), timestep = _t((2,)), return_dict = False)  # one user's batch_size=2
    assert handle.stats["replays"] == replays + 1
    assert handle._batched == {}
    assert handle.drop_batched(2) == 0 and handle.drop_batched() == 0
    assert len(handle.cache) == 2
    replays = handle.stats["replays"]
    handle(_t((1, 4)), timestep = _t((1,)), return_dict = False)
    handle(_t((2, 4)), timestep = _t((2,)), return_dict = False)
    assert handle.stats["replays"] == replays + 2


def test_the_trace_is_free_and_exact_with_its_env_off(monkeypatch):
    import torch

    from core.inference import diffusion_batch_trace as trace

    monkeypatch.delenv(trace.TRACE_ENV, raising = False)
    torch.manual_seed(0)

    class DiT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer_blocks = torch.nn.ModuleList(
                [torch.nn.Linear(8, 8), torch.nn.Linear(8, 8)]
            )

        def forward(self, x):
            for block in self.transformer_blocks:
                x = block(x)
            return x

    pipe = types.SimpleNamespace(transformer = DiT())
    x = torch.randn(2, 8)
    with torch.no_grad():
        want = pipe.transformer(x)
        with trace.denoiser_calls(pipe, 2):
            assert not pipe.transformer._forward_pre_hooks
            assert not any(b._forward_pre_hooks for b in pipe.transformer.transformer_blocks)
            got = pipe.transformer(x)
    assert torch.equal(want, got)


def test_memory_planners_never_price_batch_headroom(monkeypatch):
    from core.inference.diffusion_measured_peaks import resolution_bucket

    for name in (
        "core/inference/diffusion_memory.py",
        "core/inference/diffusion_measured_peaks.py",
        "core/inference/gpu_residency.py",
        "core/inference/memory_contract.py",
    ):
        src = (BACKEND / name).read_text(encoding = "utf-8")
        for needle in (
            "image_request_batching",
            "batch_max",
            KILL_SWITCH,
            "current_batch_rows",
            "diffusion_batch_race",
        ):
            assert needle not in src, (name, needle)
    monkeypatch.delenv(KILL_SWITCH, raising = False)
    on = [resolution_bucket(1024, 1024, n) for n in (1, 2)]
    monkeypatch.setenv(KILL_SWITCH, "1")
    assert on == [resolution_bucket(1024, 1024, n) for n in (1, 2)]


_FLUX1 = types.SimpleNamespace(name = "flux.1", textual_inversion = None)


def test_the_kill_switch_makes_no_coalescing_tokenizer_copy(monkeypatch):
    from core.inference import diffusion

    monkeypatch.setenv(KILL_SWITCH, "1")
    tok = _CopyCounted()
    _CopyCounted.copies = 0
    backend = types.SimpleNamespace()
    _plan(backend, _FLUX1, types.SimpleNamespace(tokenizer_2 = tok), offload_policy = "sequential")
    diffusion.prime_coalesce_tokenizers_for(backend._state)
    assert _CopyCounted.copies == 0
    assert tok not in diffusion._KEY_TOKENIZERS


def test_a_lone_render_on_a_batchable_load_makes_no_tokenizer_copy(monkeypatch):
    from core.inference import diffusion

    monkeypatch.delenv(KILL_SWITCH, raising = False)
    tok = _CopyCounted()
    _CopyCounted.copies = 0
    backend = types.SimpleNamespace()
    _plan(backend, _FLUX1, types.SimpleNamespace(tokenizer_2 = tok), offload_policy = "sequential")
    diffusion.prime_coalesce_tokenizers_for(backend._state)
    assert _CopyCounted.copies == 0, "a lone render paid for the coalescing tokenizer copies"
    assert backend.coalesce_plan("a red fox", False) is None
    assert tok.calls == 0
    diffusion.prime_coalesce_tokenizers_for(backend._state)
    assert _CopyCounted.copies == 1
    assert backend.coalesce_plan("a red fox", False) is not None
    assert tok.calls == 0
