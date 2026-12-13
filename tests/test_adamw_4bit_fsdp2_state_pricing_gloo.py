# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The FSDP2 plan's AdamW4bit state price equals what AdamW4bit allocates on each rank's shard after a step: a
weight above min_4bit_numel whose shard is below it still gets 4-bit state (the full weight picks the bits)."""

import importlib.util
import multiprocessing
import os
import sys
import tempfile

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pytest  # noqa: E402
import torch  # noqa: E402

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_REPO, rel))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _worker(rank, world, tmp):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        store = dist.FileStore(os.path.join(tmp, "rendezvous"), world),
        rank = rank,
        world_size = world,
    )
    try:
        A = _load("_adamw_4bit_pricing", "unsloth/optimizers/adamw_4bit.py")
        S = _load("_state_size_pricing", "unsloth/optimizers/state_size.py")
        mesh = init_device_mesh("cpu", (world,))
        torch.manual_seed(0)
        # 4096 elements (2048-element shards, under min_4bit_numel) and 8192 elements.
        layers = [torch.nn.Linear(128, 32, bias = False), torch.nn.Linear(128, 64, bias = False)]
        for layer in layers:
            fully_shard(layer, mesh = mesh)
        opt = A.AdamW4bit([p for layer in layers for p in layer.parameters()], lr = 1e-3)
        x = torch.randn(4, 128)
        sum(layer(x).sum() for layer in layers).backward()
        opt.step()
        price = S.state_bytes_fn("adamw_4bit_unsloth", world = world, sharded = True)
        out = []
        for layer in layers:
            p = layer.weight
            st = opt.state[p]
            real = sum(t.numel() * t.element_size() for k, t in st.items() if k != "step")
            priced = price(torch.nn.Parameter(torch.zeros(p.shape))) / world
            out.append((tuple(p.shape), "m_codes" in st, real, priced))
        res = {"out": out}
    except BaseException as exc:
        import traceback
        res = {"error": f"{exc!r}\n{traceback.format_exc()[-3000:]}"}
    torch.save(res, os.path.join(tmp, f"r{rank}.pt"))
    dist.destroy_process_group()


def test_adamw_4bit_fsdp2_shard_state_matches_the_plan_price():
    pytest.importorskip("torch.distributed.fsdp")
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        procs = [ctx.Process(target = _worker, args = (r, 2, tmp)) for r in range(2)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(300)
        results = [torch.load(os.path.join(tmp, f"r{r}.pt"), weights_only = False) for r in range(2)]
    for rank, res in enumerate(results):
        assert "error" not in res, (rank, res.get("error"))
        for shape, quantized, real, priced in res["out"]:
            assert quantized, (rank, shape)
            assert real == priced, (rank, shape, real, priced)
