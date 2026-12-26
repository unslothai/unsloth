# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A trainable weight the loader keeps in host RAM (Qwen4's n-gram table in full finetuning) under tensor parallel:
NCCL carries no CPU tensors, so its broadcast, its gradient average and the clip go through the GPU."""

import pytest
import torch
from real_accelerator import has_real_cuda

from tests._rendezvous_port import free_port
from unsloth.models import tp_native


@pytest.mark.parametrize("dense", [True, False], ids = ["dense", "strided"])
def test_slices_reach_every_element_once(monkeypatch, dense):
    monkeypatch.setattr(tp_native, "_HOST_SLICE_BYTES", 28)
    whole = torch.arange(60.0).view(6, 10)
    weight = whole if dense else whole[:, ::2]
    want, sizes = weight.clone() * 2 + 1, []

    def op(part):
        sizes.append(part.numel())
        part.mul_(2).add_(1)

    tp_native._collective_in_slices(weight, torch.device("cpu"), op)
    assert torch.equal(weight, want) and max(sizes) == 7 and sum(sizes) == weight.numel()


def test_every_exchange_stages_host_weights(monkeypatch):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    from unsloth.models.tp_env import _broadcast_trainable

    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", str(free_port()))
    dist.init_process_group("gloo", rank = 0, world_size = 1)
    try:
        mesh = init_device_mesh("cpu", (1,))
        model, staged = torch.nn.Embedding(8, 4), []
        model.weight.grad = torch.ones(8, 4)
        monkeypatch.setattr(tp_native, "_flag_device", lambda group = None: torch.device("cuda", 0))
        monkeypatch.setattr(
            tp_native,
            "_collective_in_slices",
            lambda tensor, device, op: staged.append(tensor.data_ptr()),
            raising = False,
        )
        tp_native._sync_trainable(model, mesh.get_group(), 0)
        _broadcast_trainable(model, mesh)
        tp_native._dp_average([model.weight], mesh)
        weight = model.weight.data_ptr()
        assert staged == [weight, weight, model.weight.grad.data_ptr()]
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu
@pytest.mark.skipif(not has_real_cuda(), reason = "needs a CUDA GPU")
def test_host_weights_train_over_nccl(monkeypatch):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", str(free_port()))
    dist.init_process_group("nccl", rank = 0, world_size = 1)
    try:
        mesh = init_device_mesh("cuda", (1,))
        group = mesh.get_group()
        model = torch.nn.ModuleList([torch.nn.Embedding(8, 4), torch.nn.Linear(4, 4).cuda()])
        with pytest.raises(RuntimeError, match = "cpu"):
            dist.broadcast(model[0].weight.data, src = 0, group = group)
        before = [p.detach().clone() for p in model.parameters()]
        tp_native._sync_trainable(model, group, 0)
        from unsloth.models.tp_env import _broadcast_trainable

        _broadcast_trainable(model, mesh)
        assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))
        for p in model.parameters():
            p.grad = torch.ones_like(p)
        tp_native._dp_average(list(model.parameters()), mesh)
        count = sum(p.numel() for p in model.parameters())
        total = tp_native.tp_clip_grad_norm_(list(model.parameters()), 1.0, mesh = mesh)
        assert float(total) == pytest.approx(count**0.5, rel = 1e-5)
        for p in model.parameters():
            assert p.grad.device == p.device
            torch.testing.assert_close(p.grad, torch.full_like(p, count**-0.5), rtol = 1e-4, atol = 0)
    finally:
        dist.destroy_process_group()
