# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import pathlib
import re
import sys
import threading

import pytest
import torch

from core.inference import diffusion_cfg_batch as cb
from core.inference import diffusion_precision as dp

_TESTS_DIR = str(pathlib.Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from test_diffusion_cfg_batch import (  # noqa: E402
    Flux2Transformer2DModel,
    _armed,
    _flux_loop,
    _offloaded,
)

_NATIVE_SESSION = hasattr(torch.compiler, "_compile_session_context")
# Later torch keeps the flag per thread and has no process-wide one.
_PER_THREAD = _NATIVE_SESSION and not hasattr(torch.compiler, "_is_compiling_flag")


def _torch_213_session():
    @contextlib.contextmanager
    def _compile_session_context():
        old = torch.compiler._is_compiling_flag
        try:
            torch.compiler._is_compiling_flag = True
            yield
        finally:
            torch.compiler._is_compiling_flag = old

    return _compile_session_context


def _reinstall(monkeypatch):
    try:
        from core.inference import diffusion_compiling as dc
    except ImportError:
        return None
    monkeypatch.setitem(dc._STATE, "installed", False)
    monkeypatch.setitem(dc._STATE, "per_thread", False)
    dc.install()
    return dc


@pytest.fixture(
    params = [
        "process-wide flag",
        pytest.param(
            "flag per thread",
            marks = pytest.mark.skipif(not _PER_THREAD, reason = "this torch has no flag per thread"),
        ),
    ]
)
def parked_compile(monkeypatch, request):
    """Another thread is inside a compile session, with the flag as torch 2.13 has it and as this torch has it."""
    shared = request.param == "process-wide flag"
    if shared and _PER_THREAD:
        monkeypatch.setattr(torch.compiler, "_is_compiling_flag", False, raising = False)
        monkeypatch.setattr(
            torch.compiler, "is_compiling", lambda: torch.compiler._is_compiling_flag
        )
    if shared and (_PER_THREAD or not _NATIVE_SESSION):
        monkeypatch.setattr(
            torch.compiler, "_compile_session_context", _torch_213_session(), raising = False
        )
    else:
        monkeypatch.setattr(
            torch.compiler, "_compile_session_context", torch.compiler._compile_session_context
        )
    dc = _reinstall(monkeypatch)
    inside, release = threading.Event(), threading.Event()
    seen = {}

    def run():
        with torch.compiler._compile_session_context():
            seen["global"] = torch.compiler.is_compiling()
            seen["thread"] = dc.is_compiling() if dc is not None else torch.compiler.is_compiling()
            inside.set()
            release.wait(30)

    t = threading.Thread(target = run, daemon = True)
    t.start()
    assert inside.wait(30)
    assert torch.compiler.is_compiling() is shared
    try:
        yield seen
    finally:
        release.set()
        t.join(30)
    assert not torch.compiler.is_compiling()


def test_cfg_batching_engages_while_another_thread_compiles(monkeypatch, parked_compile):
    ref, _ = _flux_loop(_offloaded(Flux2Transformer2DModel()))
    model = Flux2Transformer2DModel()
    _, router = _armed(model, monkeypatch)
    got, _ = _flux_loop(model)
    assert torch.equal(got, ref)
    assert router.stats["batched_steps"] == 5 and router.stats["hits"] == 5
    assert model.calls == [1, 1] + [2] * 5
    assert parked_compile == {"global": True, "thread": True}


def test_eager_checks_read_false_on_the_render_thread(parked_compile):
    from core.inference.diffusion_compiling import is_compiling, thread_compiling
    assert not is_compiling() and not thread_compiling()
    assert dp._is_compiling() is False


def test_wan_fused_trace_check_reads_false_on_the_render_thread(parked_compile):
    from core.inference import video_wan_fused as wf
    assert wf._traced(torch.zeros(2, 4)) is False
    assert parked_compile == {"global": True, "thread": True}


def test_ltx25_row_index_path_engages_while_another_thread_compiles(monkeypatch, parked_compile):
    from core.inference import video_ltx25 as lx

    monkeypatch.delenv("UNSLOTH_LTX25_INDEX_ROWS", raising = False)
    mask = torch.tensor([[1, 1, 0, 1], [0, 1, 1, 0]])
    rows = torch.arange(15.0).reshape(5, 3)
    scattered = []
    orig = torch.Tensor.masked_scatter_
    monkeypatch.setattr(
        torch.Tensor, "masked_scatter_", lambda *a, **k: scattered.append(1) or orig(*a, **k)
    )
    got = lx.expand_valid_rows(rows, mask, device = "cpu", dtype = torch.float32)
    ref = torch.zeros(2, 4, 3)
    ref[mask.bool()] = rows
    assert torch.equal(got, ref)
    assert scattered == []
    assert parked_compile == {"global": True, "thread": True}


@torch.no_grad()
def test_ltx2_deferred_columns_engage_while_another_thread_compiles(monkeypatch, parked_compile):
    from types import SimpleNamespace

    from core.inference import video_ltx2_vae_tiles as vt

    z = torch.randn(1, 3, 17, 6, 40, generator = torch.Generator().manual_seed(7))
    vae = SimpleNamespace(
        decoder = lambda part, temb, causal: (part + part[..., :1]).to(torch.bfloat16),
        spatial_compression_ratio = 1,
    )
    monkeypatch.setenv(vt.DEFER_COLUMNS_ENV, "0")
    ref = vt._decode_tiles(vae, z, 5, False, 6, 24, True)
    blended = []
    orig = vt._blend_columns
    monkeypatch.setattr(vt, "_blend_columns", lambda *a, **k: blended.append(1) or orig(*a, **k))
    monkeypatch.setenv(vt.DEFER_COLUMNS_ENV, "1")
    got = vt._decode_tiles(vae, z, 5, False, 6, 24, True)
    assert blended == [1]
    assert torch.equal(got.view(torch.uint8), ref.view(torch.uint8))
    assert parked_compile == {"global": True, "thread": True}


def test_an_uncounted_global_flag_is_still_trusted(monkeypatch):
    from core.inference.diffusion_compiling import is_compiling

    monkeypatch.setattr(torch.compiler, "_is_compiling_flag", True, raising = False)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert is_compiling()


@pytest.mark.skipif(not _PER_THREAD, reason = "this torch has no flag per thread")
def test_a_flag_per_thread_is_trusted_beside_another_threads_compile(monkeypatch, parked_compile):
    """An export sets the flag of its own thread without a compile session: Studio read False there while another
    thread compiled, because it still took the flag for the process-wide one."""
    from core.inference import diffusion_compiling as dc

    if hasattr(torch.compiler, "_is_compiling_flag"):
        pytest.skip("the process-wide flag cannot say whose session is open")
    with torch.compiler._session_flags(torch.compiler._IS_COMPILING):
        assert dc.is_compiling()
    assert not dc.is_compiling()


def test_dynamo_traces_the_check_as_true():
    from core.inference.diffusion_compiling import is_compiling

    @torch.compile(backend = "eager", fullgraph = True)
    def f(x):
        return x + 1 if is_compiling() else x - 1

    torch._dynamo.reset()
    assert f(torch.zeros(1)).item() == 1.0
    assert not is_compiling()


def test_a_first_call_inside_a_fullgraph_trace(monkeypatch):
    from core.inference import diffusion_compiling as dc

    monkeypatch.setitem(dc._STATE, "torch", None)
    monkeypatch.setitem(dc._STATE, "installed", False)

    @torch.compile(backend = "eager", fullgraph = True)
    def f(x):
        return x + 1 if dc.is_compiling() else x - 1

    torch._dynamo.reset()
    assert f(torch.zeros(1)).item() == 1.0
    assert not dc.is_compiling() and dc._STATE["torch"] is torch


def test_no_window_where_the_flag_is_set_but_the_session_uncounted(monkeypatch):
    from core.inference import diffusion_compiling as dc

    seen = []

    def read_elsewhere():
        t = threading.Thread(target = lambda: seen.append(dc.is_compiling()))
        t.start()
        t.join(30)

    @contextlib.contextmanager
    def session():
        old = torch.compiler._is_compiling_flag
        torch.compiler._is_compiling_flag = True
        try:
            read_elsewhere()
            yield
        finally:
            read_elsewhere()
            torch.compiler._is_compiling_flag = old

    monkeypatch.setattr(torch.compiler, "_is_compiling_flag", False, raising = False)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: torch.compiler._is_compiling_flag)
    monkeypatch.setattr(torch.compiler, "_compile_session_context", session, raising = False)
    monkeypatch.setitem(dc._STATE, "installed", False)
    dc.install()
    with torch.compiler._compile_session_context():
        read_elsewhere()
    assert seen == [False, False, False]


@pytest.mark.skipif(
    not _NATIVE_SESSION, reason = "torch <= 2.12 keeps the flag off other threads natively"
)
def test_a_real_compile_parked_in_its_backend(monkeypatch):
    dc = _reinstall(monkeypatch)
    inside, release = threading.Event(), threading.Event()
    seen = []

    def slow_backend(gm, example_inputs):
        seen.append(dc.is_compiling())
        inside.set()
        release.wait(30)
        return gm.forward

    @torch.compile(backend = slow_backend)
    def f(x):
        return x * 3

    torch._dynamo.reset()
    t = threading.Thread(target = f, args = (torch.ones(3),), daemon = True)
    t.start()
    try:
        assert inside.wait(30)
        assert torch.compiler.is_compiling() is not _PER_THREAD and not dc.is_compiling()
    finally:
        release.set()
        t.join(30)
    assert seen == [True]


def test_no_studio_check_reads_the_process_wide_flag():
    root = pathlib.Path(__file__).resolve().parents[1] / "core"
    pat = re.compile(
        r"(?:torch|_torch\(\)|compiler)\.(?:compiler\.|_dynamo\.)?is_compiling\(\)|\"is_compiling\""
    )
    bad = [
        f"{p.relative_to(root)}:{i}"
        for p in root.rglob("*.py")
        if p.name != "diffusion_compiling.py"
        for i, line in enumerate(p.read_text(encoding = "utf-8").splitlines(), 1)
        if pat.search(line)
        and "is_dynamo_compiling" not in line
        and ("hasattr(" not in line or ".is_compiling()" in line)
        and "# per-thread below" not in line
    ]
    assert bad == []
