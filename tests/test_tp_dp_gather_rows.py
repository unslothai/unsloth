# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os

import pytest
import torch
import torch.distributed as dist

from unsloth.models import tp_native


@pytest.fixture
def gloo_group():
    if dist.is_initialized():
        pytest.skip("a process group is already initialized")
    from tests._rendezvous_port import free_port

    port = free_port()
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank = 0, world_size = 1)
    try:
        yield dist.group.WORLD
    finally:
        dist.destroy_process_group()


def _cases():
    return [
        torch.tensor(1.5),
        torch.randn(5),
        torch.randn(3, 4).t(),
        torch.randn(2, 3).bfloat16(),
        torch.tensor([True, False]),
        torch.arange(4),
    ]


@pytest.mark.parametrize("backend", [None, "cpu:gloo,cuda:nccl"])
def test_rows_gather_into_one_tensor_without_list_gather(gloo_group, monkeypatch, backend):
    if backend is not None:
        monkeypatch.setattr(dist, "get_backend", lambda group = None: backend)

    def no_list_gather(*args, **kwargs):
        raise AssertionError("list all_gather used for a non-empty tensor")

    monkeypatch.setattr(dist, "all_gather", no_list_gather)
    for t in _cases():
        out = tp_native._dp_gather_rows(t, 1, gloo_group)
        expected = t.reshape(1) if t.ndim == 0 else t.contiguous()
        assert out.dtype == expected.dtype
        assert out.shape == expected.shape
        assert out.is_contiguous()
        assert torch.equal(out, expected)


def test_empty_and_unsupported_backends_keep_the_list_gather(gloo_group, monkeypatch):
    calls = []
    real = dist.all_gather

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(dist, "all_gather", counting)
    out = tp_native._dp_gather_rows(torch.empty(0, 3), 1, gloo_group)
    assert out.shape == (0, 3)
    assert len(calls) == 1

    monkeypatch.setattr(dist, "get_backend", lambda group = None: "mpi")
    out = tp_native._dp_gather_rows(torch.arange(3), 1, gloo_group)
    assert torch.equal(out, torch.arange(3))
    assert len(calls) == 2


@pytest.mark.parametrize("path", ["gather_into", "list"])
def test_a_tensor_that_requires_grad_gathers_detached(gloo_group, monkeypatch, path):
    # Trainer metrics (the loss, a router aux loss) can still require grad when gather_for_metrics sees them.
    if path == "list":
        monkeypatch.setattr(dist, "get_backend", lambda group = None: "mpi")
    leaf = torch.randn(3, requires_grad = True)
    for t in (leaf, leaf * 2, (leaf**2).mean()):
        out = tp_native._dp_gather_rows(t, 1, gloo_group)
        assert not out.requires_grad
        assert torch.equal(out, (t.reshape(1) if t.ndim == 0 else t).detach())
    assert leaf.grad is None
