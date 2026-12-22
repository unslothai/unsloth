# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import importlib.util  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CLASSES = ("AdamW8bit", "AdamW4bit", "AdamWFp8")
_DTYPES = ("bfloat16", "float16", "float32")
_RANK_TIMEOUT = 900
# Both ranks compile the optimizer from a cold cache. Leave time to reap both after the shared deadline.
pytestmark = pytest.mark.timeout(_RANK_TIMEOUT + 2 * 60 + 30)


def _load():
    sys.modules.setdefault("unsloth", types.ModuleType("unsloth")).__path__ = [
        os.path.join(REPO, "unsloth")
    ]
    sys.modules.setdefault("unsloth.models", types.ModuleType("unsloth.models")).__path__ = [
        os.path.join(REPO, "unsloth", "models")
    ]
    name = "unsloth.models.fsdp2_torchao_optim"
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(REPO, "unsloth", "models", "fsdp2_torchao_optim.py")
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _case(prepare, rank):
    import torchao.optim as ao
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    mesh = init_device_mesh("cpu", (2,))
    results = {}
    for dtype_name in _DTYPES:
        dtype = getattr(torch, dtype_name)
        for class_name in _CLASSES:
            cls = getattr(ao, class_name)
            torch.manual_seed(0)
            model = torch.nn.Linear(256, 128, bias = False).to(dtype)
            ref = torch.nn.Linear(256, 128, bias = False).to(dtype)
            ref.load_state_dict(model.state_dict())
            fully_shard(model, mesh = mesh)
            opt = cls(model.parameters(), lr = 1e-3)
            ref_opt = cls(ref.parameters(), lr = 1e-3)
            if prepare is not None:
                assert prepare(opt) is True
            try:
                for step in range(2):
                    torch.manual_seed(step)
                    x = torch.randn(4, 256, dtype = dtype)
                    model(x).float().sum().backward()
                    opt.step()
                    opt.zero_grad()
                    ref(x).float().sum().backward()
                    ref_opt.step()
                    ref_opt.zero_grad()
                local = opt.state[model.weight]["exp_avg"].to_local()
                diff = (model.weight.full_tensor().float() - ref.weight.float()).abs().max().item()
                results[f"{dtype_name}/{class_name}"] = (
                    "ok" if diff == 0 and type(local) is not torch.Tensor else f"diff {diff}"
                )
            except Exception as exc:
                results[f"{dtype_name}/{class_name}"] = f"{type(exc).__name__}"
    return results


def _worker(rank, port, out, cache, fixed):
    import torch.distributed as dist

    # The cache collision only reproduces with the AOTAutograd cache enabled.
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        TORCHINDUCTOR_CACHE_DIR = cache,
        TORCHINDUCTOR_AUTOGRAD_CACHE = "1",
        TORCHINDUCTOR_FX_GRAPH_CACHE = "1",
    )
    dist.init_process_group("gloo", rank = rank, world_size = 2)
    try:
        prepare = _load().prepare_torchao_dtensor_optimizer if fixed else None
        out.put((rank, _case(prepare, rank)))
    except BaseException as exc:
        out.put((rank, {"crash": f"{type(exc).__name__}: {exc}"}))
    finally:
        dist.destroy_process_group()


def _run(tmp_path, fixed):
    import queue

    import torch.multiprocessing as mp

    sys.path.insert(0, REPO)
    from tests._rendezvous_port import free_port

    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    cache = str(tmp_path / "inductor")
    port = free_port()
    procs = [ctx.Process(target = _worker, args = (r, port, out, cache, fixed)) for r in range(2)]
    for p in procs:
        p.start()
    results = {}
    deadline = time.monotonic() + _RANK_TIMEOUT
    try:
        while len(results) < len(procs):
            try:
                rank, r = out.get(timeout = 1)
            except queue.Empty:
                codes = [p.exitcode for p in procs]
                if any(c not in (None, 0) for c in codes) or time.monotonic() >= deadline:
                    pytest.fail(f"Missing rank results, exit codes {codes}, received {results}")
                continue
            results[rank] = r
    finally:
        for p in procs:
            p.join(timeout = 60 if len(results) == len(procs) else 0)
            if p.is_alive():
                p.kill()
                p.join()
    return results


def _requirements():
    pytest.importorskip("torchao.optim")
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("needs gloo")
    try:
        from torch.distributed.fsdp import fully_shard  # noqa: F401
    except ImportError:
        pytest.skip("needs FSDP2 fully_shard")


def test_torchao_low_bit_steps_dtensor_weights(tmp_path):
    _requirements()
    results = _run(tmp_path, fixed = True)
    assert set(results) == {0, 1}, results
    for rank, r in results.items():
        assert "crash" not in r, r
        bad = {k: v for k, v in r.items() if v != "ok"}
        assert not bad, (rank, bad)
        assert len(r) == len(_CLASSES) * len(_DTYPES)


def test_unprepared_dtensor_step_fails(tmp_path):
    """Negative control: the unprepared bfloat16/AdamW8bit step must fail, or the test above could pass vacuously."""
    _requirements()
    results = _run(tmp_path, fixed = False)
    assert set(results) == {0, 1}, results
    r = results[0]
    assert r["bfloat16/AdamW8bit"] != "ok", r
