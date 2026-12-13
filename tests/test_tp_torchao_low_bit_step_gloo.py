# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""torchao low-bit AdamW on bf16 Shard DTensors needs _tp_localize_bnb (unprepared: aten.view.dtype fails)."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import math  # noqa: E402
import sys  # noqa: E402
import types  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_CLASSES = ("AdamW8bit", "AdamW4bit")
_STEPS = 3
_SHAPE = (256, 128)


def _tpn():
    from test_tp_native_oracle import tpn

    tree = os.path.join(REPO, "unsloth") + os.sep
    assert os.path.abspath(tpn.__file__).startswith(tree), tpn.__file__
    return tpn


def _data():
    g = torch.Generator().manual_seed(0)
    weights = [torch.randn(*_SHAPE, generator = g).to(torch.bfloat16) for _ in range(2)]
    grads = [
        [torch.randn(*_SHAPE, generator = g).to(torch.bfloat16) for _ in range(2)]
        for _ in range(_STEPS)
    ]
    return weights, grads


def _step_plain(cls, weights, grads, slices):
    params = [torch.nn.Parameter(w[s].clone().contiguous()) for w, s in zip(weights, slices)]
    opt = cls(params, lr = 1e-2, weight_decay = 0.01)
    for step in range(_STEPS):
        for p, g, s in zip(params, grads[step], slices):
            p.grad = g[s].clone().contiguous()
        opt.step()
    return [p.detach().float() for p in params]


def _case(rank, world):
    import torchao.optim as ao
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard, distribute_tensor

    tpn = _tpn()
    mesh = init_device_mesh("cpu", (world,))
    placements = [Shard(0), Shard(1)]
    rows, cols = _SHAPE
    local = [
        (slice(rank * rows // world, (rank + 1) * rows // world), slice(None)),
        (slice(None), slice(rank * cols // world, (rank + 1) * cols // world)),
    ]
    full = [(slice(None), slice(None))] * 2
    results = {}
    for class_name in _CLASSES:
        cls = getattr(ao, class_name)
        weights, grads = _data()
        try:
            params = [
                torch.nn.Parameter(distribute_tensor(w.clone(), mesh, [pl]))
                for w, pl in zip(weights, placements)
            ]
            opt = cls(params, lr = 1e-2, weight_decay = 0.01)
            tpn._tp_localize_bnb(types.SimpleNamespace(optimizer = opt))
            for step in range(_STEPS):
                for i, p in enumerate(params):
                    p.grad = distribute_tensor(grads[step][i].clone(), mesh, [placements[i]])
                opt.step()
            got_local = [p.detach().to_local().float() for p in params]
            got_full = [p.detach().full_tensor().float() for p in params]
            # Oracles: plain-tensor steps of the shard (same quant blocks) and of the full tensors (blocks differ).
            shard_ref = _step_plain(cls, weights, grads, local)
            full_ref = _step_plain(cls, weights, grads, full)
            moved = max((f - w.float()).abs().max().item() for f, w in zip(full_ref, weights))
            top = max(f.abs().max().item() for f in full_ref)
            results[class_name] = {
                "shard_diff": max((a - b).abs().max().item() for a, b in zip(got_local, shard_ref)),
                "full_diff": max((a - b).abs().max().item() for a, b in zip(got_full, full_ref)),
                "full_mean_diff": max(
                    (a - b).abs().mean().item() for a, b in zip(got_full, full_ref)
                ),
                "mean_update": min(
                    (f - w.float()).abs().mean().item() for f, w in zip(full_ref, weights)
                ),
                "ulp": 2.0 ** (math.floor(math.log2(top)) - 7),
                "moved": moved,
                "finite": all(bool(torch.isfinite(t).all()) for t in got_full),
            }
        except Exception as exc:
            results[class_name] = f"{type(exc).__name__}: {str(exc)[:300]}"
    return results


def _block_size_case(rank, world):
    """Warm the AOT cache with one block size, then step a fresh optimizer with another."""
    import torchao.optim as ao
    from torch._dynamo.utils import counters
    from torch._functorch import config as functorch_config
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard, distribute_tensor

    tpn = _tpn()
    mesh = init_device_mesh("cpu", (world,))
    g = torch.Generator().manual_seed(31)
    weight = torch.randn(*_SHAPE, generator = g).to(torch.bfloat16)
    grads = [torch.randn(*_SHAPE, generator = g).to(torch.bfloat16) for _ in range(2)]

    def step(cls, block, use_cache):
        torch._dynamo.reset()
        counters.clear()
        param = torch.nn.Parameter(distribute_tensor(weight.clone(), mesh, [Shard(0)]))
        opt = cls([param], lr = 1e-2, block_size = block)
        tpn._tp_localize_bnb(types.SimpleNamespace(optimizer = opt))
        with functorch_config.patch(enable_autograd_cache = use_cache):
            for grad in grads:
                param.grad = distribute_tensor(grad.clone(), mesh, [Shard(0)])
                opt.step()
        return param.detach().to_local().clone(), dict(counters["aot_autograd"])

    results = {}
    for class_name in _CLASSES:
        cls = getattr(ao, class_name)
        try:
            step(cls, 256, True)
            warm, warm_counters = step(cls, 512, True)
            cold, _ = step(cls, 512, False)
            # Same layout again: the cache must still hit.
            again, again_counters = step(cls, 512, True)
            results[class_name] = {
                "equal": bool(torch.equal(warm, cold)) and bool(torch.equal(again, cold)),
                "hit_again": again_counters.get("autograd_cache_hit", 0) > 0,
                "moved": bool(not torch.equal(cold, weight.chunk(world)[rank])),
                "counters": warm_counters,
            }
        except Exception as exc:
            results[class_name] = f"{type(exc).__name__}: {str(exc)[:300]}"
    return results


def _worker(
    rank,
    port,
    out,
    cache,
    case = "_case",
):
    import torch.distributed as dist

    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        TORCHINDUCTOR_CACHE_DIR = cache,
    )
    dist.init_process_group("gloo", rank = rank, world_size = 2)
    try:
        out.put((rank, globals()[case](rank, 2)))
    except BaseException as exc:
        out.put((rank, {"crash": f"{type(exc).__name__}: {exc}"}))
    finally:
        dist.destroy_process_group()


def _run(tmp_path, case = "_case"):
    import queue

    import torch.multiprocessing as mp

    sys.path.insert(0, REPO)
    from tests._rendezvous_port import free_port

    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    port = free_port()
    cache = str(tmp_path / "inductor")
    procs = [ctx.Process(target = _worker, args = (r, port, out, cache, case)) for r in range(2)]
    for p in procs:
        p.start()
    results = {}
    try:
        for _ in procs:
            rank, r = out.get(timeout = 900)
            results[rank] = r
    except queue.Empty:
        pass
    finally:
        for p in procs:
            p.join(timeout = 60)
            if p.is_alive():
                p.kill()
    return results


def test_tp_torchao_low_bit_steps_bf16_dtensors(tmp_path):
    pytest.importorskip("torchao.optim")
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip(
            reason = "torch.distributed without the gloo backend: the two CPU ranks cannot rendezvous"
        )
    results = _run(tmp_path)
    assert set(results) == {0, 1}, results
    for rank, r in results.items():
        assert "crash" not in r, (rank, r)
        assert set(r) == set(_CLASSES), (rank, r)
        for name, res in r.items():
            assert isinstance(res, dict), (rank, name, res)
            assert res["finite"], (rank, name, res)
            assert res["moved"] > 0.01, (rank, name, res)
            assert res["shard_diff"] <= 0.02 * res["moved"] + 1e-6, (rank, name, res)
            assert res["full_diff"] <= 2 * res["ulp"], (rank, name, res)
            assert res["full_mean_diff"] <= 0.25 * res["mean_update"], (rank, name, res)


def test_tp_torchao_block_size_change_misses_warm_aot_cache(tmp_path):
    # Block size only shows in the packed inner tensor shapes; a cache key without
    # them reuses the old graph and fails with "expected size 32==64".
    pytest.importorskip("torchao.optim")
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip(
            reason = "torch.distributed without the gloo backend: the two CPU ranks cannot rendezvous"
        )
    results = _run(tmp_path, "_block_size_case")
    assert set(results) == {0, 1}, results
    for rank, r in results.items():
        assert "crash" not in r, (rank, r)
        assert set(r) == set(_CLASSES), (rank, r)
        for name, res in r.items():
            assert isinstance(res, dict), (rank, name, res)
            assert res["moved"] and res["equal"] and res["hit_again"], (rank, name, res)


def test_tp_trainer_args_accept_torchao_low_bit():
    tpn = _tpn()

    def args(optim):
        return types.SimpleNamespace(optim = optim, optim_args = None)

    for optim in ("adamw_torch_8bit", "adamw_torch_4bit"):
        tpn._refuse_tp_trainer_args(args(optim))
    for optim in ("lomo", "galore_adamw", "rmsprop_bnb"):
        with pytest.raises(RuntimeError, match = optim):
            tpn._refuse_tp_trainer_args(args(optim))
