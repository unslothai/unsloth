# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""DDP replicas step Muon identically with the half-Gram dispatch: a rank-local fallback (out of memory) or other
kernel numerics on one rank must not make the replicas drift apart. CPU / gloo, the kernel replaced by a
numerically different stand-in (its Gram summed over two halves of the columns, as another tile split would)."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import datetime  # noqa: E402
import importlib.util  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

ROOT = str(Path(__file__).resolve().parents[1])
STEPS = 3


def _load(name, filename):
    path = os.path.join(ROOT, "unsloth", "optimizers", filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _split_gram(
    X,
    Y = None,
    alpha = 1.0,
    beta = 0.0,
):
    half = X.size(-1) // 2
    G = (
        torch.bmm(X[..., :half], X[..., :half].mT) + torch.bmm(X[..., half:], X[..., half:].mT)
    ).to(X.dtype)
    return G if Y is None else (alpha * G.float() + beta * Y.float()).to(X.dtype)


def _worker(rank, world, port, out, mode):
    try:
        torch.set_num_threads(2)
        os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port))
        os.environ.pop("UNSLOTH_MUON_HALF_GRAM", None)
        import torch.distributed as dist

        dist.init_process_group(
            "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 60)
        )
        M = _load("_muon_hg_ddp", "muon.py")
        kernel = _load("_muon_hg_ddp_kernel", "muon_half_gram.py")
        # CPU tensors stand in for CUDA ones on a measured card; small matrices qualify.
        M._on_cuda = lambda Y: True
        M._capturing = lambda device: False
        M._half_gram_kernel = lambda: kernel
        M._HALF_GRAM_MIN_ROWS = (("A100", 8),)
        M._HALF_GRAM_ROWS_BY_DEVICE.clear()
        torch.cuda.get_device_name = lambda index = None: "NVIDIA A100-SXM4-40GB"
        torch.cuda.current_device = lambda: 0
        torch.version.hip = None
        calls = [0]

        def gram(
            X,
            Y = None,
            **kwargs,
        ):
            calls[0] += 1
            if rank == 1 and calls[0] == 1:
                raise torch.cuda.OutOfMemoryError("injected: this rank only, first Gram")
            return _split_gram(X, Y, **kwargs)

        kernel.sym_gram = gram
        torch.manual_seed(0)
        model = torch.nn.parallel.DistributedDataParallel(torch.nn.Linear(48, 16, bias = False))
        opt = M.UnslothMuon(
            [{"params": list(model.parameters()), "use_muon": True}],
            lr = 0.05,
            ns_dtype = torch.bfloat16,
            distributed_ns = mode == "owned",
        )
        g = torch.Generator().manual_seed(
            100 + rank
        )  # different data per rank, DDP averages the gradients
        for _ in range(STEPS):
            opt.zero_grad()
            model(torch.randn(8, 48, generator = g)).square().mean().backward()
            opt.step()
        weight = model.module.weight.detach().clone()
        every = [torch.empty_like(weight) for _ in range(world)]
        dist.all_gather(every, weight)
        out.put(
            dict(
                rank = rank,
                same = all(torch.equal(w, every[0]) for w in every),
                calls = calls[0],
                triton = M._HALF_GRAM_CALLS["triton"],
            )
        )
        dist.destroy_process_group()
    except Exception:
        out.put(dict(rank = rank, error = traceback.format_exc()))
        raise


def _spawn(world, mode):
    import torch.multiprocessing as mp

    sys.path.insert(0, ROOT)
    from tests._rendezvous_port import free_port

    out = mp.get_context("spawn").Queue()
    try:
        mp.start_processes(
            _worker,
            args = (world, free_port(), out, mode),
            nprocs = world,
            join = True,
            start_method = "spawn",
        )
    finally:
        rows = []
        while not out.empty():
            rows.append(out.get(timeout = 5))
        errors = [r["error"] for r in rows if "error" in r]
        assert not errors, errors
    assert len(rows) == world
    return sorted(rows, key = lambda r: r["rank"])


@pytest.fixture(autouse = True)
def _needs_triton():
    pytest.importorskip("triton")
    if not torch.distributed.is_available():
        pytest.skip("torch.distributed unavailable")


def test_replicas_stay_identical_when_one_rank_falls_back():
    """Each replica runs its own Newton-Schulz: they all take cuBLAS (the kernel never runs), so one rank's
    out-of-memory fallback or another rank's tile choice cannot split their updates."""
    rows = _spawn(2, "replicated")
    assert all(r["same"] for r in rows), rows
    assert all(r["calls"] == 0 and r["triton"] == 0 for r in rows), rows


def test_owned_newton_schulz_keeps_the_half_gram():
    """distributed_ns: one rank computes each stack and shares it, so the half-Gram stays on there."""
    rows = _spawn(2, "owned")
    assert all(r["same"] for r in rows), rows
    assert sum(r["triton"] for r in rows) >= 1, rows
