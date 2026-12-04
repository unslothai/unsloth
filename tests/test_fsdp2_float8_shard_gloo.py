# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""fsdp2_float8.ShardableFloat8Tensor under plain fully_shard, gloo world of 2, CPU only.

Per-row (load_in_fp8 = True), 128 x 128 block scaled (load_in_fp8 = "block", FP8 checkpoints) and 3D
per-expert weights: each rank holds half the codes and half the scale rows, every unshard gives back the
loaded codes and scales bitwise (also on the second step, when FSDP2 reuses its all-gather buffers), the
linear output equals the unsharded weight's, and a save gather returns a plain Float8Tensor. A split that
would cut a scale block is refused, and such weights stay replicated."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import datetime  # noqa: E402
import importlib.util  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _float8_module():
    spec = importlib.util.spec_from_file_location(
        "_unsloth_fsdp2_float8_test", os.path.join(REPO, "unsloth", "models", "fsdp2_float8.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _weights():
    from torchao.quantization import Float8Tensor, PerRow

    g = torch.Generator().manual_seed(0)
    per_row = Float8Tensor.from_hp(torch.randn(32, 64, generator = g), granularity = PerRow())
    codes = (torch.randn(256, 256, generator = g) * 8).to(torch.float8_e4m3fn)
    block = Float8Tensor(
        codes, torch.rand(2, 2, generator = g) + 0.5, [128, 128], None, None, dtype = torch.float32
    )
    expert_codes = (torch.randn(4, 16, 32, generator = g) * 8).to(torch.float8_e4m3fn)
    experts = Float8Tensor(
        expert_codes,
        torch.rand(4, 16, 1, generator = g) + 0.5,
        [1, 1, 32],
        None,
        None,
        dtype = torch.float32,
    )
    return {"per_row": per_row, "block": block, "experts": experts}


class _Holder(torch.nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad = False)

    def forward(self, x):
        return x


def _worker(rank, world, port, out):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port), RANK = str(rank), WORLD_SIZE = str(world)
    )
    import torch.distributed as dist

    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 60)
    )
    try:
        from torch.distributed.fsdp import fully_shard
        from torch.distributed.tensor import DTensor

        f8 = _float8_module()
        res = {}
        for name, w in _weights().items():
            holder = _Holder(w)
            codes, scale = w.qdata.view(torch.uint8).clone(), w.scale.clone()
            problem = f8.float8_shard_problem(holder.weight, world)
            f8.make_float8_shardable(holder, [holder.weight])
            fully_shard(holder)
            local = holder.weight.to_local()
            r = {
                "problem": problem,
                "dtensor": isinstance(holder.weight, DTensor),
                "local_codes": local.qdata.numel(),
                "codes": codes.numel(),
                "local_scale_rows": local.scale.shape[0],
                "scale_rows": scale.shape[0],
            }
            same = []
            for _ in range(2):  # the second unshard reuses FSDP2's all-gather storage (out=)
                holder.unshard()
                full = holder.weight
                same.append(
                    isinstance(full, f8.float8_tensor_class())
                    and torch.equal(full.qdata.view(torch.uint8), codes)
                    and torch.equal(full.scale, scale)
                )
                if name == "per_row":
                    x = torch.randn(3, 64, generator = torch.Generator().manual_seed(1))
                    same.append(
                        torch.equal(
                            torch.nn.functional.linear(x, full),
                            torch.nn.functional.linear(x, w),
                        )
                    )
                holder.reshard()
            r["unshard_bitwise"] = all(same)
            saved = f8.gather_full_float8(holder.weight, DTensor)
            r["save_type"] = type(saved).__name__
            r["save_bitwise"] = torch.equal(saved.qdata.view(torch.uint8), codes) and torch.equal(
                saved.scale, scale
            )
            res[name] = r
        # 3 x 128 = 384 rows: 192 per rank would cut a 128-row scale block.
        from torchao.quantization import Float8Tensor

        odd = Float8Tensor(
            torch.zeros(384, 128, dtype = torch.float8_e4m3fn),
            torch.ones(3, 1),
            [128, 128],
            None,
            None,
            dtype = torch.float32,
        )
        res["odd_problem"] = f8.float8_shard_problem(
            torch.nn.Parameter(odd, requires_grad = False), world
        )
        cls = f8.shardable_float8_class()
        try:
            torch.chunk(
                cls(odd.qdata, odd.scale, [128, 128], None, None, dtype = torch.float32), 2, 0
            )
            res["odd_split"] = "split"
        except NotImplementedError as exc:
            res["odd_split"] = str(exc)
        out.put((rank, res))
    except Exception as exc:
        import traceback
        out.put((rank, {"crash": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"}))
    finally:
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def _run(timeout = 120):
    import torch.multiprocessing as mp
    from test_fsdp2_native_trainer_ckpt_gloo import _free_port

    out = mp.get_context("spawn").Queue()
    procs = mp.start_processes(
        _worker, args = (2, _free_port(), out), nprocs = 2, join = False, start_method = "spawn"
    )
    deadline = time.time() + timeout
    results = {}
    try:
        while not procs.join(timeout = 2):
            while not out.empty():
                rank, r = out.get(timeout = 5)
                results[rank] = r
            if time.time() > deadline:
                for p in procs.processes:
                    p.kill()
                pytest.fail(f"the ranks did not finish (hung collective) {results}")
    except mp.ProcessExitedException as exc:
        pytest.fail(f"a rank died ({exc}) {results}")
    while not out.empty():
        rank, r = out.get(timeout = 5)
        results[rank] = r
    assert sorted(results) == [0, 1], results
    for rank, r in results.items():
        print("FP8_SHARD", rank, r)
        assert "crash" not in r, r["crash"]
    return results


def test_float8tensor_shards_and_gathers_bitwise():
    pytest.importorskip("torchao.quantization").Float8Tensor  # noqa: B018
    for rank, res in _run().items():
        for name in ("per_row", "block", "experts"):
            r = res[name]
            assert r["problem"] is None and r["dtensor"], (rank, name, r)
            assert 2 * r["local_codes"] == r["codes"], (rank, name, r)
            assert 2 * r["local_scale_rows"] == r["scale_rows"], (rank, name, r)
            assert r["unshard_bitwise"] and r["save_bitwise"], (rank, name, r)
            assert r["save_type"] == "Float8Tensor", (rank, name, r)
        assert "not a multiple" in res["odd_problem"], res
        assert "cut a float8 scale block" in res["odd_split"], res
