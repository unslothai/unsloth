# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import contextlib
import threading

import pytest
import torch
from real_accelerator import has_real_cuda  # tests/_shared, on sys.path via tests/conftest.py

from unsloth.models import diffusion_infer, diffusion_infer_block


@pytest.fixture
def modes(monkeypatch):
    seen = []

    class Stream:
        def wait_stream(self, other):
            pass

    def graph(
        cuda_graph,
        pool = None,
        stream = None,
        capture_error_mode = "global",
        **kwargs,
    ):
        seen.append(capture_error_mode)
        return contextlib.nullcontext()

    null = lambda *args, **kwargs: contextlib.nullcontext()
    for name, value in dict(
        graph = graph,
        CUDAGraph = object,
        graph_pool_handle = object,
        device = null,
        stream = null,
        current_stream = Stream,
        current_device = lambda: 0,
    ).items():
        monkeypatch.setattr(torch.cuda, name, value)
    for module in (diffusion_infer, diffusion_infer_block):
        monkeypatch.setattr(module, "side_stream", lambda device: Stream())
        monkeypatch.setattr(module, "capture_lock", lambda device: contextlib.nullcontext())
    return seen


def test_whole_forward(modes):
    diffusion_infer.GraphedForward(lambda x: x + 1)._capture(torch.zeros(2))
    assert modes == ["thread_local"]


def test_block_forward(modes):
    class Everything:
        def __getattr__(self, name):
            return self if name != "layers" else []

        def __call__(self, *args, **kwargs):
            return torch.zeros(1)

    base = Everything()
    diffusion_infer_block._Llada2Graph(base, 1, 4, 8, torch.float32, torch.device("cpu"))
    assert modes == ["thread_local"]


@pytest.mark.gpu
@pytest.mark.skipif(not has_real_cuda(), reason = "needs a GPU")
def test_another_thread_keeps_working():
    recording, stop, errors, done = threading.Event(), threading.Event(), [], []

    def other():
        recording.wait(60)
        while not stop.is_set():
            try:
                size = 8 * 2**20 + 4096 * len(done)
                done.append(torch.ones(size, device = "cuda", dtype = torch.uint8)[-1].cpu())
                torch.cuda.empty_cache()
            except Exception as error:
                return errors.append(repr(error)[:300])

    thread = threading.Thread(target = other)
    thread.start()
    weight = torch.eye(256, device = "cuda")

    def forward(x):
        for _ in range(400):
            x = x @ weight
        if torch.cuda.is_current_stream_capturing():
            recording.set()
            for _ in range(20000):
                x = x + 0
        return x

    graphed = diffusion_infer.GraphedForward(forward)
    x = torch.randn(4, 256, device = "cuda")
    first, second = graphed(x), graphed(x)
    stop.set()
    thread.join()
    assert not errors, errors
    assert graphed.failed is None and done
    assert torch.equal(first, second)
