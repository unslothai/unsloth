# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import multiprocessing
import os

_CHILD = multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
)
if _CHILD:
    # Spawned gloo ranks import the real package on CPU; conftest refuses CPU fallback by default.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["UNSLOTH_ZOO_DISABLE_GPU_INIT"] = "1"
    os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")
    os.environ.pop("UNSLOTH_DISABLE_CPU_FALLBACK", None)

import ast  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import sys  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_RL = os.path.join(_HERE, "..", "unsloth", "models", "rl.py")


# trl 1.20.0 trainer/utils.py hash_module, verbatim.
def _trl_hash_module(module):
    h = hashlib.sha256()
    for _, tensor in sorted(module.state_dict().items()):
        tensor = tensor.cpu()
        h.update(str(tensor.dtype).encode())
        if tensor.dtype in [torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2]:
            tensor = tensor.to(torch.float32)
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def _free_port():
    sys.path.insert(0, os.path.dirname(_HERE))
    from tests._rendezvous_port import free_port
    return free_port()


def _hash_local_tensor_fn():
    tree = ast.parse(open(_RL, encoding = "utf-8").read())
    fn = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_hash_local_tensor"
    )
    ns = {"torch": torch}
    exec(compile(ast.Module(body = [fn], type_ignores = []), _RL, "exec"), ns)
    return ns["_hash_local_tensor"]


def _digest(fn, tensor):
    h = hashlib.sha256()
    fn(h, tensor)
    return h.hexdigest()


def test_float8_wrapper_weights_hash_by_inner_tensors():
    pytest.importorskip("torchao.quantization")
    path = os.path.join(_HERE, "..", "unsloth", "models", "fsdp2_float8.py")
    spec = importlib.util.spec_from_file_location("_unsloth_fsdp2_float8_under_test", path)
    f8 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(f8)
    base, shardable = f8.float8_tensor_class(), f8.shardable_float8_class()
    if base is None or shardable is None:
        pytest.skip("torchao has no Float8Tensor")
    fn = _hash_local_tensor_fn()
    torch.manual_seed(0)
    w = base.from_hp(torch.randn(32, 64, dtype = torch.bfloat16))
    s = f8._make(shardable, w.qdata, w.scale, f8._attrs(w), w.dtype)
    for t in (w, s):
        first = _digest(fn, t)
        assert len(first) == 64 and first == _digest(fn, t)
    w2 = base.from_hp(torch.randn(32, 64, dtype = torch.bfloat16))
    assert _digest(fn, w2) != _digest(fn, w)


def test_plain_models_hash_as_in_trl_without_whole_copies(monkeypatch):
    from unsloth.models import rl

    model = torch.nn.Module()
    table = torch.randn(4097, 1031, dtype = torch.bfloat16)
    tensors = dict(
        table = table,
        turned = table[:300].T,
        steps = torch.arange(24).reshape(4, 6)[:, ::2],
        fp8 = torch.randn(9, 5).to(torch.float8_e4m3fn),
        packed = torch.arange(200, dtype = torch.uint8),
        f16 = torch.randn(7, 3).half(),
        empty = torch.empty(0, 4),
        scalar = torch.tensor(1.0),
        flag = torch.tensor(True),
    )
    for name, tensor in tensors.items():
        model.register_buffer(name, tensor)
    expected, real, sizes = _trl_hash_module(model), hashlib.sha256(), []

    class Digest:
        def update(self, data):
            sizes.append(memoryview(data).nbytes)
            real.update(data)

        def hexdigest(self):
            return real.hexdigest()

    monkeypatch.setattr(hashlib, "sha256", Digest)
    assert rl._sharded_reference_hash(_trl_hash_module, model) == expected
    assert max(sizes) == 16 << 20 < 4 * table.numel()


def _worker(rank, world, port, queue):
    os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port))
    dist.init_process_group("gloo", rank = rank, world_size = world)
    try:
        import unsloth.models.rl as rl
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import Shard, distribute_tensor

        unsharded = []
        for dtype in (torch.float32, torch.bfloat16):
            torch.manual_seed(0)
            plain = torch.nn.Linear(8, 4, dtype = dtype)
            unsharded.append(
                rl._sharded_reference_hash(_trl_hash_module, plain) == _trl_hash_module(plain)
            )

        mesh = init_device_mesh("cpu", (world,))
        torch.manual_seed(0)
        module = torch.nn.Linear(8, 4, bias = False)
        weight = distribute_tensor(module.weight.detach().clone(), mesh, [Shard(0)])
        module.weight = torch.nn.Parameter(weight, requires_grad = False)
        module.__dict__["_unsloth_tp"] = True

        try:
            _trl_hash_module(module)
            raised = False
        except RuntimeError:
            raised = True

        first = rl._sharded_reference_hash(_trl_hash_module, module)
        again = rl._sharded_reference_hash(_trl_hash_module, module)
        with torch.no_grad():
            if rank == 1:
                module.weight.to_local().add_(1.0)
        changed = rl._sharded_reference_hash(_trl_hash_module, module)
        queue.put(
            (
                rank,
                dict(unsharded = unsharded, raised = raised, first = first, again = again, changed = changed),
            )
        )
    except Exception as e:  # noqa: BLE001
        import traceback
        queue.put((rank, dict(error = f"{e!r}\n{traceback.format_exc()}")))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not (dist.is_available() and dist.is_gloo_available()),
    reason = "torch.distributed gloo unavailable",
)
def test_sharded_hash_matches_across_ranks_and_sees_remote_shards():
    import torch.multiprocessing as mp

    world = 2
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    mp.start_processes(
        _worker, args = (world, _free_port(), queue), nprocs = world, join = True, start_method = "spawn"
    )
    results = dict(queue.get(timeout = 60) for _ in range(world))
    assert sorted(results) == [0, 1], results
    for r in results.values():
        assert "error" not in r, r.get("error")
        assert r["unsharded"] == [True, True]
        assert r["raised"], "TRL's hash_module is expected to fail on DTensors"
        assert len(r["first"]) == 64 and r["first"] == r["again"]
        assert r["changed"] != r["first"]
    assert results[0]["first"] == results[1]["first"]
    assert results[0]["changed"] == results[1]["changed"]
