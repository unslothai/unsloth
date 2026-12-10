# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Two-rank CPU (gloo) checks of FSDP2 8-bit Muon: a compiled fullgraph step whose sharded 8-bit group has no
gradients, and native resume of a one-process 8-bit checkpoint into weights that step full momentum."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import copy  # noqa: E402
import datetime  # noqa: E402
import importlib  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import traceback  # noqa: E402
import types  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_pp_native_gloo import _free_port  # noqa: E402


def _load():
    # This checkout's modules without the hardware-gated package initializer (spawned workers only).
    package_dir = ROOT / "unsloth"
    for name, directory in (
        ("unsloth", package_dir),
        ("unsloth.models", package_dir / "models"),
        ("unsloth.optimizers", package_dir / "optimizers"),
    ):
        package = types.ModuleType(name)
        package.__path__ = [str(directory)]
        sys.modules[name] = package
    muon = importlib.import_module("unsloth.optimizers.muon")
    assert Path(muon.__file__).resolve().is_relative_to(package_dir)
    return muon, importlib.import_module("unsloth.models.fsdp2_native")


def _make(
    muon,
    native,
    mesh,
    initial,
    placement = None,
    eight = True,
):
    from torch.distributed.fsdp import fully_shard

    model = torch.nn.Module()
    model.register_parameter("weight", torch.nn.Parameter(initial.clone()))
    if placement is not None:
        fully_shard(model, mesh = mesh, shard_placement_fn = lambda _: placement)
    optimizer = muon.UnslothMuon(
        [{"params": list(model.parameters()), "use_muon": True}],
        lr = 0.02, momentum_8bit = eight, ns_dtype = torch.float32,
    )  # fmt: skip
    setattr(model, native._NATIVE_FLAG, True)
    return model, optimizer


def _compiled_no_grad(muon, native, mesh):
    from torch.distributed.tensor import Shard

    torch._dynamo.reset()
    model, optimizer = _make(muon, native, mesh, torch.zeros(8, 256), Shard(0))
    before = model.weight.to_local().clone()
    torch.compile(optimizer.step, backend = "eager", fullgraph = True)()
    assert torch.equal(model.weight.to_local(), before)
    assert not optimizer.state.get(model.weight)
    return "passed"


def _compiled_dynamic_with_grads(muon, native, mesh):
    # dynamic=True with gradients still falls back to the eager sharded step, matching an eager reference bitwise.
    from torch.distributed.tensor import Shard, distribute_tensor

    torch._dynamo.reset()
    model, optimizer = _make(muon, native, mesh, torch.zeros(8, 256), Shard(0))
    reference, ref_opt = _make(muon, native, mesh, torch.zeros(8, 256), Shard(0))
    step = torch.compile(optimizer.step, backend = "eager", dynamic = True)
    rng = torch.Generator().manual_seed(959)
    for _ in range(3):
        grad = torch.randn(8, 256, generator = rng)
        model.weight.grad = distribute_tensor(grad, mesh, [Shard(0)])
        reference.weight.grad = distribute_tensor(grad, mesh, [Shard(0)])
        step()
        ref_opt.step()
    assert torch.equal(model.weight.to_local(), reference.weight.to_local())
    for key in ("momentum_q", "momentum_absmax"):
        left = optimizer.state[model.weight][key].to_local()
        assert torch.equal(left, ref_opt.state[reference.weight][key].to_local()), key
    return "passed"


def _resume(muon, native, mesh, columns, dim, target_eight):
    from torch.distributed.tensor import Shard, distribute_tensor

    placement = Shard(dim)
    shape = (8, columns)
    rng = torch.Generator().manual_seed(1729)
    model, optimizer = _make(muon, native, mesh, torch.randn(shape, generator = rng))
    for _ in range(3):
        model.weight.grad = torch.randn(shape, generator = rng)
        optimizer.step()
    saved = copy.deepcopy(optimizer.state_dict())
    assert "momentum_q" in saved["state"][0]
    next_grad = torch.randn(shape, generator = rng)
    resumed, resumed_opt = _make(muon, native, mesh, model.weight.detach(), placement, target_eight)
    eligible = target_eight and muon._q8_eligible(resumed.weight, 0, None)
    if not eligible:
        # Reference: the decoded momentum stepped as full momentum.
        decoded = muon._full_momentum(dict(optimizer.state[model.weight]), next_grad)
        optimizer.momentum_8bit = False
        optimizer.state[model.weight] = {"momentum_buffer": decoded}
    model.weight.grad = next_grad.clone()
    optimizer.step()
    native.native_load_optimizer(resumed, resumed_opt, saved)
    kinds = sorted(resumed_opt.state[resumed.weight])
    resumed.weight.grad = distribute_tensor(next_grad, mesh, [placement])
    resumed_opt.step()
    delta = (resumed.weight.full_tensor() - model.weight).abs().max().item()
    return {"kinds": kinds, "delta": delta, "eligible": eligible}


def _worker(rank, world, port, out, case):
    try:
        os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port))
        os.environ["UNSLOTH_MUON_8BIT_MIN_NUMEL"] = "0"
        os.environ["UNSLOTH_MUON_8BIT_SR"] = "0"
        torch.set_num_threads(1)
        import torch.distributed as dist
        from torch.distributed.device_mesh import init_device_mesh

        dist.init_process_group(
            "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 120)
        )
        mesh = init_device_mesh("cpu", (world,))
        muon, native = _load()
        if case["kind"] == "compiled_no_grad":
            result = _compiled_no_grad(muon, native, mesh)
        elif case["kind"] == "compiled_dynamic_with_grads":
            result = _compiled_dynamic_with_grads(muon, native, mesh)
        else:
            result = _resume(muon, native, mesh, case["columns"], case["dim"], case["eight"])
        torch.save(result, os.path.join(out, f"r{rank}.pt"))
        dist.destroy_process_group()
    except BaseException:
        Path(os.path.join(out, f"r{rank}.err")).write_text(traceback.format_exc())
        raise


def _launch(case, world = 2):
    ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, port, tmp, case)) for r in range(world)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(300)
        errors = [Path(tmp, f"r{r}.err") for r in range(world)]
        assert not any(e.exists() for e in errors), "\n".join(
            e.read_text() for e in errors if e.exists()
        )
        assert [p.exitcode for p in procs] == [0] * world
        return [torch.load(os.path.join(tmp, f"r{r}.pt")) for r in range(world)]


def test_compiled_fullgraph_step_without_grads_on_sharded_8bit_group():
    # Every rank joins the empty step inside the graph instead of the compiler-disabled eager helper.
    assert [r for r in _launch(dict(kind = "compiled_no_grad"))] == ["passed", "passed"]


def test_compiled_dynamic_step_with_grads_on_sharded_8bit_group():
    assert [r for r in _launch(dict(kind = "compiled_dynamic_with_grads"))] == ["passed", "passed"]


@pytest.mark.parametrize(
    "columns, dim, eight",
    [
        (256, 1, True),  # column shards: blocks split across ranks
        (192, 0, True),  # rows not whole 256-value blocks
        (256, 0, False),  # 8-bit momentum off on the target
        (256, 0, True),  # control: stays 8-bit
    ],
)
def test_native_resume_one_process_8bit_into_sharded(columns, dim, eight):
    results = _launch(dict(kind = "resume", columns = columns, dim = dim, eight = eight))
    for r in results:
        if r["eligible"]:
            assert "momentum_q" in r["kinds"], r
        else:
            assert r["kinds"] == ["momentum_buffer"], r
        assert r["delta"] < 1e-5, r
