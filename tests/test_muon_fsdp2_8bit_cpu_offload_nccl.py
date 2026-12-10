# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Muon 8-bit momentum under FSDP2 CPUOffloadPolicy, two NCCL ranks on two GPUs.

Offloaded weights and gradients keep their local shards on the host while the mesh is CUDA. The 8-bit codes and
absmax must stay on the host beside them (DTensor.from_local would move them to the GPU, and the step then mixed
devices). gloo cannot show this (its mesh is the host), hence two GPUs."""

import importlib.util
import multiprocessing
import os
import sys
import tempfile
import traceback
import types
from pathlib import Path

import pytest
import torch

ROOT = str(Path(__file__).resolve().parents[1])

if (
    not torch.cuda.is_available()
    or torch.cuda.device_count() < 2
    or not torch.distributed.is_available()
    or not torch.distributed.is_nccl_available()
):
    pytest.skip("needs two CUDA GPUs with NCCL", allow_module_level = True)
fsdp = pytest.importorskip("torch.distributed.fsdp")
if not hasattr(fsdp, "fully_shard"):
    pytest.skip("torch has no FSDP2 fully_shard", allow_module_level = True)

STEPS = 3
SHAPES = {"a": (48, 256), "b": (8, 512), "c": (40, 100)}


def _load():
    name, folder = "_muon_fsdp2_8bit_offload_pkg", os.path.join(ROOT, "unsloth", "optimizers")
    if name not in sys.modules:
        pkg = types.ModuleType(name)
        pkg.__path__ = [folder]
        sys.modules[name] = pkg
    for mod in ("muon_8bit", "muon"):
        spec = importlib.util.spec_from_file_location(
            f"{name}.{mod}", os.path.join(folder, f"{mod}.py")
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return module


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        for k, s in SHAPES.items():
            self.register_parameter(k, torch.nn.Parameter(torch.randn(s, generator = g) * 0.1))

    def forward(self, targets):
        # Gradient of each weight = its target (FSDP2 averages identical ranks).
        return sum((getattr(self, k) * t).sum() for k, t in targets.items())


def _run(M, offload):
    from torch.distributed.fsdp import CPUOffloadPolicy, fully_shard

    model = Net().cuda()
    fully_shard(
        model, **({"offload_policy": CPUOffloadPolicy(pin_memory = False)} if offload else {})
    )
    params = dict(model.named_parameters())
    opt = M.UnslothMuon(
        [{"params": list(params.values()), "use_muon": True}], lr = 0.02, momentum_8bit = True
    )
    for step in range(STEPS):
        g = torch.Generator().manual_seed(100 + step)
        model({k: torch.randn(s, generator = g).cuda() for k, s in SHAPES.items()}).backward()
        opt.step()
        opt.zero_grad(set_to_none = False)
    devices = {
        k: sorted(
            {
                M._local_of(v).device.type
                for v in opt.state[p].values()
                if torch.is_tensor(v) and v.ndim
            }
        )
        for k, p in params.items()
    }
    eight = {k: "momentum_q" in opt.state[p] for k, p in params.items()}
    from torch.distributed.tensor import DTensor

    weights = {
        # Gathered over NCCL from a device copy (an offloaded shard is a host tensor).
        k: DTensor.from_local(
            M._local_of(p).detach().cuda(),
            p.device_mesh,
            p.placements,
            shape = p.shape,
            stride = p.stride(),
        )
        .full_tensor()
        .cpu()
        for k, p in params.items()
    }
    grads = {k: M._local_of(p.grad).device.type for k, p in params.items()}
    return dict(devices = devices, eight = eight, weights = weights, grads = grads)


def _worker(rank, port, out):
    try:
        os.environ.update(
            MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port), RANK = str(rank), WORLD_SIZE = "2",
            LOCAL_RANK = str(rank), LOCAL_WORLD_SIZE = "2", UNSLOTH_MUON_8BIT_MIN_NUMEL = "0",
            UNSLOTH_MUON_8BIT_SR = "0",
        )  # fmt: skip
        import torch.distributed as dist

        torch.cuda.set_device(rank)
        dist.init_process_group("nccl")
        M = _load()
        result = dict(offload = _run(M, True), device = _run(M, False))
        torch.save(result, os.path.join(out, f"r{rank}.pt"))
        dist.destroy_process_group()
    except BaseException:
        Path(out, f"r{rank}.err").write_text(traceback.format_exc())
        raise


def test_offloaded_8bit_momentum_stays_on_the_host():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        procs = [ctx.Process(target = _worker, args = (r, port, tmp)) for r in range(2)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(600)
        errors = [Path(tmp, f"r{r}.err") for r in range(2)]
        assert not any(e.exists() for e in errors), "\n".join(
            e.read_text() for e in errors if e.exists()
        )
        assert [p.exitcode for p in procs] == [0, 0]
        results = [torch.load(os.path.join(tmp, f"r{r}.pt")) for r in range(2)]
    for r in results:
        off, dev = r["offload"], r["device"]
        assert off["grads"] == {k: "cpu" for k in SHAPES}, off["grads"]
        # (48, 256) and (8, 512) take 8-bit momentum per row shard; (40, 100) keeps float32.
        assert off["eight"] == dev["eight"] == {"a": True, "b": True, "c": False}
        assert off["devices"] == {k: ["cpu"] for k in SHAPES}, off["devices"]
        assert dev["devices"] == {k: ["cuda"] for k in SHAPES}, dev["devices"]
        initial = Net()
        for k in SHAPES:
            # Host (PyTorch) and device (Triton) 8-bit momentum may round a code differently: close, not equal.
            moved = (dev["weights"][k] - getattr(initial, k).detach()).abs().max()
            assert moved > 1e-3, k
            torch.testing.assert_close(off["weights"][k], dev["weights"][k], rtol = 0, atol = 2e-3)
