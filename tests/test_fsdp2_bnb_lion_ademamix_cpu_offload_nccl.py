# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""bitsandbytes Lion and AdEMAMix on native FSDP2 shards under CPUOffloadPolicy, two NCCL ranks on two GPUs.

Studio plans FSDP2 CPU offload for these optimizers when bitsandbytes steps CPU tensors (0.50+). Offloaded
shards live on the host while the mesh is CUDA, so the optimizer state has to stay on the host beside them and
the step must match the same run without offload. gloo cannot show this (its mesh is the host), hence two GPUs."""

import importlib.util
import multiprocessing
import os
import sys
import tempfile
import traceback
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
pytest.importorskip("bitsandbytes")

STEPS = 3
SHAPES = {"a": (64, 256), "b": (16, 512), "c": (40, 100)}
# name -> (bitsandbytes class, kwargs)
OPTIMS = {
    "lion_8bit": ("Lion", {"optim_bits": 8}),
    "lion_32bit": ("Lion", {"optim_bits": 32}),
    "paged_lion_8bit": ("Lion", {"optim_bits": 8, "is_paged": True}),
    "ademamix_8bit": ("AdEMAMix", {"optim_bits": 8}),
    "ademamix": ("AdEMAMix", {"optim_bits": 32}),
    "paged_ademamix_8bit": ("AdEMAMix", {"optim_bits": 8, "is_paged": True}),
}


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        for k, s in SHAPES.items():
            self.register_parameter(k, torch.nn.Parameter(torch.randn(s, generator = g) * 0.1))

    def forward(self, targets):
        return sum((getattr(self, k) * t).sum() for k, t in targets.items())


def _bnb_optim():
    """fsdp2_bnb_optim.py without importing the unsloth package (it only needs torch)."""
    name = "_fsdp2_bnb_optim_offload_nccl"
    if name not in sys.modules:
        path = os.path.join(ROOT, "unsloth", "models", "fsdp2_bnb_optim.py")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _local(t):
    return getattr(t, "_local_tensor", t)


def _run(name, offload):
    import bitsandbytes as bnb
    from torch.distributed.fsdp import CPUOffloadPolicy, fully_shard
    from torch.distributed.tensor import DTensor

    localize_bnb_optimizer = _bnb_optim().localize_bnb_optimizer
    model = Net().cuda()
    fully_shard(
        model, **({"offload_policy": CPUOffloadPolicy(pin_memory = False)} if offload else {})
    )
    params = dict(model.named_parameters())
    cls, kwargs = OPTIMS[name]
    opt = getattr(bnb.optim, cls)(
        list(params.values()), lr = 1e-2, weight_decay = 0.01, min_8bit_size = 0, **kwargs
    )
    localized = bool(localize_bnb_optimizer(opt))
    for step in range(STEPS):
        g = torch.Generator().manual_seed(100 + step)
        model({k: torch.randn(s, generator = g).cuda() for k, s in SHAPES.items()}).backward()
        opt.step()
        opt.zero_grad(set_to_none = False)
    devices = {
        k: sorted(
            {_local(v).device.type for v in opt.state[p].values() if torch.is_tensor(v) and v.ndim}
        )
        for k, p in params.items()
    }
    dtypes = {k: str(opt.state[p]["state1"].dtype) for k, p in params.items()}
    weights = {
        k: DTensor.from_local(
            _local(p).detach().cuda(), p.device_mesh, p.placements, shape = p.shape, stride = p.stride()
        )
        .full_tensor()
        .cpu()
        for k, p in params.items()
    }
    shard_devices = {k: _local(p).device.type for k, p in params.items()}
    shards = {k: _local(p).detach().cpu().clone() for k, p in params.items()}
    return dict(
        shards_cpu = shards,
        localized = localized,
        devices = devices,
        dtypes = dtypes,
        weights = weights,
        shards = shard_devices,
    )


def _plain_cpu(name, rank):
    """bitsandbytes on plain CPU tensors holding this rank's row shard (FSDP2 Shard(0) = torch.chunk)."""
    import bitsandbytes as bnb

    initial = Net()
    params = {
        k: torch.nn.Parameter(getattr(initial, k).detach().chunk(2)[rank].clone()) for k in SHAPES
    }
    cls, kwargs = OPTIMS[name]
    opt = getattr(bnb.optim, cls)(
        list(params.values()), lr = 1e-2, weight_decay = 0.01, min_8bit_size = 0, **kwargs
    )
    for step in range(STEPS):
        g = torch.Generator().manual_seed(100 + step)
        targets = {k: torch.randn(s, generator = g) for k, s in SHAPES.items()}
        for k, p in params.items():
            p.grad = targets[k].chunk(2)[rank].clone()
        opt.step()
    return {k: p.detach() for k, p in params.items()}


def _worker(rank, port, out):
    try:
        os.environ.update(
            MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port), RANK = str(rank), WORLD_SIZE = "2",
            LOCAL_RANK = str(rank), LOCAL_WORLD_SIZE = "2",
        )  # fmt: skip
        import torch.distributed as dist

        torch.cuda.set_device(rank)
        dist.init_process_group("nccl")
        result = {
            name: dict(
                offload = _run(name, True), device = _run(name, False), plain = _plain_cpu(name, rank)
            )
            for name in OPTIMS
        }
        torch.save(result, os.path.join(out, f"r{rank}.pt"))
        dist.destroy_process_group()
    except BaseException:
        Path(out, f"r{rank}.err").write_text(traceback.format_exc())
        raise


def test_offloaded_lion_and_ademamix_step_on_the_host():
    sys.path.insert(0, ROOT)
    if not _bnb_optim().bnb_steps_cpu_tensors():
        pytest.skip("this bitsandbytes cannot step CPU tensors (< 0.50); Studio keeps Layer split")
    from tests._rendezvous_port import free_port

    port = free_port()
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        procs = [ctx.Process(target = _worker, args = (r, port, tmp)) for r in range(2)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(900)
        errors = [Path(tmp, f"r{r}.err") for r in range(2)]
        assert not any(e.exists() for e in errors), "\n".join(
            e.read_text() for e in errors if e.exists()
        )
        assert [p.exitcode for p in procs] == [0, 0]
        results = [torch.load(os.path.join(tmp, f"r{r}.pt")) for r in range(2)]
    initial = Net()
    for r in results:
        for name, (cls, kwargs) in OPTIMS.items():
            off, dev = r[name]["offload"], r[name]["device"]
            assert off["localized"] and dev["localized"], name
            assert off["shards"] == {k: "cpu" for k in SHAPES}, (name, off["shards"])
            assert off["devices"] == {k: ["cpu"] for k in SHAPES}, (name, off["devices"])
            assert dev["devices"] == {k: ["cuda"] for k in SHAPES}, (name, dev["devices"])
            want = "torch.uint8" if kwargs["optim_bits"] == 8 else "torch.float32"
            assert set(off["dtypes"].values()) == {want}, (name, off["dtypes"])
            for k in SHAPES:
                moved = (dev["weights"][k] - getattr(initial, k).detach()).abs().max()
                assert moved > 1e-3, (name, k)
                # The offloaded shard steps exactly as bitsandbytes on a plain CPU tensor does.
                torch.testing.assert_close(
                    off["shards_cpu"][k], r[name]["plain"][k], rtol = 0, atol = 1e-6, msg = f"{name} {k}"
                )
                # bitsandbytes' CPU and CUDA kernels quantize 8-bit AdEMAMix state differently (CPU is up to
                # ~2x further from 32-bit on a 3-step run; CUDA also keeps ragged shards in float32).
                torch.testing.assert_close(
                    off["weights"][k], dev["weights"][k], rtol = 0, atol = 2e-2, msg = f"{name} {k}"
                )
