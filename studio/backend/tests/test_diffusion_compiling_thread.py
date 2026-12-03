# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A compile parked on another thread must not read as "compiling" on the render thread (pytorch#202042).

torch 2.13 sets one process-wide flag for a whole compile session. The idle-only background compile parks its thread
inside that session, so without a per-thread answer the render took the traced branch of every check. On torch without
``_compile_session_context`` (<= 2.12) the fixture installs a copy of 2.13's to reproduce the same global flag.
"""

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


def _torch_213_session():
    """torch 2.13's ``torch.compiler._compile_session_context``: a process-wide flag."""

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
    except ImportError:  # no per-thread answer: the render reads the global flag
        return None
    monkeypatch.setitem(dc._STATE, "installed", False)
    dc.install()
    return dc


@pytest.fixture
def parked_compile(monkeypatch):
    """Another thread inside a compile session, parked the way the background compile freezes."""
    if not _NATIVE_SESSION:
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
    assert (
        torch.compiler.is_compiling()
    )  # the leak the fix works around: the flag reads True here too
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
    # the compiling thread itself still reads True
    assert parked_compile == {"global": True, "thread": True}


def test_eager_checks_read_false_on_the_render_thread(parked_compile):
    from core.inference.diffusion_compiling import is_compiling, thread_compiling
    assert not is_compiling() and not thread_compiling()
    assert dp._is_compiling() is False


def test_an_uncounted_global_flag_is_still_trusted(monkeypatch):
    # torch.export sets the flag itself; a session opened before install() is not counted either
    from core.inference.diffusion_compiling import is_compiling

    monkeypatch.setattr(torch.compiler, "_is_compiling_flag", True, raising = False)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert is_compiling()


def test_dynamo_traces_the_check_as_true():
    from core.inference.diffusion_compiling import is_compiling

    @torch.compile(backend = "eager", fullgraph = True)
    def f(x):
        return x + 1 if is_compiling() else x - 1

    torch._dynamo.reset()
    assert f(torch.zeros(1)).item() == 1.0
    assert not is_compiling()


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
        assert torch.compiler.is_compiling() and not dc.is_compiling()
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
        for i, line in enumerate(p.read_text().splitlines(), 1)
        if pat.search(line)
        and "is_dynamo_compiling" not in line
        and "hasattr(" not in line
        and "# per-thread below" not in line
    ]
    assert bad == []
