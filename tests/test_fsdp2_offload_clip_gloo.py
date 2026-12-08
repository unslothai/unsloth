# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Gradient clipping of CPU-resident (CPUOffloadPolicy) FSDP2 gradients on a 2-rank gloo world:

* _group_reduces_cpu tells a group with a CPU backend (gloo) from one without ("cuda:gloo", which is to a
  CPU tensor what a NCCL-only group is): the native clip then reduces only the scalar norms on the GPU;
* accelerate's FSDP2 clip_grad_norm_ routes CPU-resident DTensor gradients to the native clip (no
  CPU DTensor all_reduce), returning the same norm and clipping the same way as accelerate's own."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import importlib.util  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_units import REPO, _load_native  # noqa: E402
from test_fsdp2_native_trainer_ckpt_gloo import _free_port  # noqa: E402

pytest.importorskip("accelerate")


def _load_fsdp2():
    name = "unsloth.models.fsdp2"
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(REPO, "unsloth", "models", "fsdp2.py")
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _model():
    torch.manual_seed(0)
    return torch.nn.Sequential(
        torch.nn.Linear(8, 16), torch.nn.Tanh(), torch.nn.Linear(16, 8), torch.nn.Linear(8, 3)
    )


def _sharded_grads(mesh):
    from torch.distributed.fsdp import fully_shard

    model = _model()
    for layer in model:
        if isinstance(layer, torch.nn.Linear):
            fully_shard(layer, mesh = mesh)
    fully_shard(model, mesh = mesh)
    x = torch.randn(5, 8, generator = torch.Generator().manual_seed(1)) * 4
    model(x).square().sum().backward()
    return model


def _case(native, fsdp2):
    import torch.distributed as dist
    from accelerate import Accelerator
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor

    res = {}
    res["default_reduces_cpu"] = native._group_reduces_cpu(dist)
    cuda_only = dist.new_group(backend = "cuda:gloo")
    res["cuda_only_reduces_cpu"] = native._group_reduces_cpu(dist, cuda_only)

    mesh = init_device_mesh("cpu", (2,))
    want_model = _sharded_grads(mesh)
    want_params = list(want_model.parameters())
    res["grads_on_cpu_dtensors"] = all(
        isinstance(p.grad, DTensor) and p.grad.to_local().device.type == "cpu" for p in want_params
    )
    want = Accelerator._clip_grad_norm_dtensor_aware(None, want_params, 0.5)

    assert fsdp2.install_fsdp2_offload_clip()
    calls = []
    original = native.native_clip_grad_norm_

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    native.native_clip_grad_norm_ = counting
    try:
        fake = types.SimpleNamespace(is_fsdp2 = True, unscale_gradients = lambda: calls.append(0))
        got_model = _sharded_grads(mesh)
        got_params = list(got_model.parameters())
        got = Accelerator.clip_grad_norm_(fake, got_params, 0.5)
    finally:
        native.native_clip_grad_norm_ = original
    res["native_calls"] = calls.count(1)
    res["unscaled"] = calls.count(0)
    res["got"] = float(got)
    res["want"] = float(want)
    res["got_plain"] = not isinstance(got, DTensor)
    res["grads_equal"] = all(
        torch.allclose(a.grad.to_local(), b.grad.to_local(), rtol = 1e-6, atol = 1e-7)
        for a, b in zip(got_params, want_params)
    )
    return res


def _worker(rank, world, port, out):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
    )
    import datetime

    import torch.distributed as dist

    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 30)
    )
    try:
        native = _load_native()
        out.put((rank, _case(native, _load_fsdp2())))
    except Exception as exc:
        import traceback
        out.put((rank, {"crash": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"}))
    finally:
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def test_offloaded_fsdp2_clip_reduces_local_shard_norms(timeout = 180):
    import torch.multiprocessing as mp

    out = mp.get_context("spawn").Queue()
    procs = mp.start_processes(
        _worker, args = (2, _free_port(), out), nprocs = 2, join = False, start_method = "spawn"
    )
    deadline = time.time() + timeout
    try:
        while not procs.join(timeout = 5):
            if time.time() > deadline:
                for p in procs.processes:
                    p.kill()
                pytest.fail(f"the ranks did not finish within {timeout} s")
    except mp.ProcessExitedException as exc:
        pytest.fail(f"a rank died ({exc})")
    results = {}
    while not out.empty():
        rank, r = out.get(timeout = 5)
        results[rank] = r
    assert sorted(results) == [0, 1], results
    for rank, r in results.items():
        assert "crash" not in r, r["crash"]
        assert r["default_reduces_cpu"] is True, (rank, r)
        assert r["cuda_only_reduces_cpu"] is False, (rank, r)
        assert r["grads_on_cpu_dtensors"], (rank, r)
        assert r["native_calls"] == 1 and r["unscaled"] == 1, (rank, r)
        assert r["got_plain"], (rank, r)
        assert abs(r["got"] - r["want"]) <= 1e-5 * max(1.0, r["want"]), (rank, r)
        assert r["grads_equal"], (rank, r)
