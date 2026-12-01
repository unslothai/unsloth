# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Permanent G1 guard (engine side): batched runs never regress single runs. Any PR touching these files must keep
it green: core/inference/diffusion.py (request_batching, coalesce_*, batch_race, coalesce_prompt_key and the
coalescing tokenizer copies, _generation_chunks, _measured_sizes, wait_render_host), diffusion_cuda_graph.py
(batch_rows, batched graph keys, the split batch pool), diffusion_batch_adapters.py, diffusion_batch_race.py,
diffusion_batch_quality.py, diffusion_batched.py, diffusion_batch_trace.py and the memory planners
(diffusion_memory.py, gpu_residency.py, memory_contract.py, diffusion_measured_peaks.py).

G1, a single run: one request alone (batch_size > 1 and a prompts / seeds list inside one request included) is
(a) never held by a coalescing wait or timer, (b) byte-identical to the batching-off kill switch on the same device
and seed, (c) reserves no VRAM / host RAM for batch headroom and never loses a CUDA graph or compile entry to batch
shapes. CPU only: stub pipelines, a fake torch for the graph layer, no weights."""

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
    """Every blocking primitive a coalescing hold could use raises."""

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


# ------------------------------------------------------------------------------------------- engine policy


@pytest.mark.parametrize("offload_policy", ["none", "sequential"])
def test_engine_batch_policy_calls_never_wait(monkeypatch, no_verdicts, offload_policy):
    """G1 (a): request_batching / coalesce_plan / coalesce_batch_sizes / coalesce_seeded_* (diffusion.py ~L18833-18970)
    are pure lookups: none sleeps, waits on a Condition or an Event, so no single request can be held by them."""
    engine = _engine(offload_policy = offload_policy)
    _no_wait(monkeypatch)
    engine.request_batching()
    engine.coalesce_plan("a fox", False)
    engine.coalesce_batch_sizes(1024, 1024, 4.0, 8)
    engine.coalesce_seeded_ok(1024, 1024, 4.0, 1, 8)
    engine.coalesce_seeded_sizes(1024, 1024, 4.0, 2, 8)


def test_the_batch_race_is_never_reached_from_a_render():
    """G1 (a)(c): the race (diffusion.py batch_race ~L18972) runs only from its explicit owner endpoint
    (POST /images/batching/race); no render, slot or load path calls it or run_race, so it never runs on idle by
    itself and never records batch graphs inside a single request."""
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
                        or (  # getattr(backend, "batch_race") in a route; core names its probe-cache file so
                            path.parts[-2] == "routes"
                            and isinstance(inner, ast.Constant)
                            and inner.value == "batch_race"
                        )
                    )
                    if hit:
                        callers.append((path.relative_to(BACKEND).as_posix(), node.name))
    assert set(callers) <= {("routes/inference.py", "images_batching_race")}, callers


def test_the_race_refuses_while_a_request_waits():
    """G1 (a): a request queued for the slot makes the explicit race refuse up front (diffusion.py batch_race idle())."""
    engine = _engine(offload_policy = "sequential")
    engine._queued_generate_cancels.add(threading.Event())
    with pytest.raises(race.RaceRefused):
        engine.batch_race(width = 512, height = 512, sizes = (2,), repeats = 1)


def test_wait_render_host_never_holds_a_lone_request():
    """G1 (a), #20401: the persist yield waits only while ANOTHER render is pending its first step; a lone request's
    persist returns at once and never touches the Condition."""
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
    assert calls == [] and waited < 0.05 and took < 0.05


def test_static_compile_shapes_are_read_never_written(monkeypatch, no_verdicts):
    """G1 (c): coalesce_batch_sizes / coalesce_seeded_* read compile_cache_ctx.shapes; they never add a batch shape a
    single request would then compile or evict for."""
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


# ------------------------------------------------------------------------------------------- in-request chunks


@pytest.mark.parametrize("count,batch_size", [(1, 1), (2, 2), (4, 2), (3, 1)])
def test_in_request_chunks_and_seeds_match_batching_off(monkeypatch, count, batch_size):
    """G1 (b): _generation_chunks (diffusion.py L1903) and resolve_batch_jobs (diffusion_batched.py) for one request,
    batch_size > 1 and a prompts / seeds list included, are identical with the coalescing kill switch
    (UNSLOTH_STUDIO_IMAGE_BATCH_MAX=1); seeds stay inside SEED_MASK; OOM halving is only blocked in an explicit scope."""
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


# ------------------------------------------------------------------------------------------- CUDA graphs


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
    ):  # N=1, then N=2 in one request: no batch_rows context either way
        assert cg.current_batch_rows() is None
        out = handle(_t((rows, 4)), timestep = _t((rows,)), return_dict = False)
        values.append(out[0].value)
    stats = {k: v for k, v in handle.stats.items() if "bytes" not in k and "seconds" not in k}
    return values, stats, len(handle.cache), dict(handle._batched), cg._BATCH_POOL_BOX[0]


def test_a_single_request_graphs_ignore_the_batch_pool_split(monkeypatch, graph_env):
    """G1 (b)(c): diffusion_cuda_graph BATCH_POOL_ENV split (default) vs shared: a single request (N=1 and N=2 rows)
    records and replays the same size-1 graphs with the same outputs, opens no batch pool, records nothing under
    _batched, and never prices batch headroom (_batched_refusal / free-memory / pool-budget reads)."""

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
    """G1 (c): a batched graph the race recorded at a shape a single N=2 request also uses becomes a size-1 graph on
    that request's replay; the race later dropping its losing size 2 (drop_batched) keeps it, and keeps size 1."""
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


# ------------------------------------------------------------------------------------------- trace


def test_the_trace_is_free_and_exact_with_its_env_off(monkeypatch):
    """G1 (b): diffusion_batch_trace.denoiser_calls with UNSLOTH_STUDIO_IMAGE_BATCH_TRACE unset installs no hook and
    leaves a single call's tensor bit-identical."""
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


# ------------------------------------------------------------------------------------------- memory


def test_memory_planners_never_price_batch_headroom(monkeypatch):
    """G1 (c): the planners price a request's own rows only: none reads the coalescing cap, the batch_rows context or
    the race verdicts, and a single request's bucket is the same with batching killed."""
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


# ------------------------------------------------------------------------------------------- tokenizer copies


_FLUX1 = types.SimpleNamespace(name = "flux.1", textual_inversion = None)


def test_the_kill_switch_makes_no_coalescing_tokenizer_copy(monkeypatch):
    """G1 (a)(c): with coalescing off (UNSLOTH_STUDIO_IMAGE_BATCH_MAX=1) no request can ever read a batch key, so a
    render of a streamed FLUX.1 load must not deep-copy its tokenizers (host RAM and first-render latency inside the
    slot, diffusion.py prime_coalesce_tokenizers_for ~L5138, called from generate ~L17309)."""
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
    """G1 (a)(c): a streamed FLUX.1 load CAN batch, but a single run that no other request ever met reads no batch
    key, so its render must not pay the tokenizer deep copies; the first request that wants a key (coalesce_plan)
    asks for them and the next render makes them, after which keys work as before."""
    from core.inference import diffusion

    monkeypatch.delenv(KILL_SWITCH, raising = False)
    tok = _CopyCounted()
    _CopyCounted.copies = 0
    backend = types.SimpleNamespace()
    _plan(backend, _FLUX1, types.SimpleNamespace(tokenizer_2 = tok), offload_policy = "sequential")
    diffusion.prime_coalesce_tokenizers_for(backend._state)  # the lone render
    assert _CopyCounted.copies == 0, "a lone render paid for the coalescing tokenizer copies"
    assert (
        backend.coalesce_plan("a red fox", False) is None
    )  # a concurrent request: no copy yet, renders alone
    assert tok.calls == 0
    diffusion.prime_coalesce_tokenizers_for(backend._state)  # the next render, inside the slot
    assert _CopyCounted.copies == 1
    assert backend.coalesce_plan("a red fox", False) is not None
    assert tok.calls == 0
