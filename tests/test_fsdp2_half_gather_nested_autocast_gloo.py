# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A decoder Linear that runs outside float16 autocast (an autocast disabled or bfloat16 region inside its
block) must not keep a float16 all-gathered weight (fsdp2_half_gather): once seen, it is all-gathered in
float32 again, so later steps are bitwise equal to FSDP2's float32 gather. Two gloo ranks."""

from __future__ import annotations

import datetime
import importlib.util
import multiprocessing
import os
import sys

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pytest  # noqa: E402

torch = pytest.importorskip("torch")
dist = pytest.importorskip("torch.distributed")
fsdp_pkg = pytest.importorskip("torch.distributed.fsdp")

if not dist.is_available() or not dist.is_gloo_available():
    pytest.skip("gloo backend unavailable", allow_module_level = True)
if not hasattr(fsdp_pkg, "MixedPrecisionPolicy"):
    pytest.skip("torch without FSDP2", allow_module_level = True)
if not hasattr(torch.cpu.current_stream(), "record_event"):
    pytest.skip("this torch has no CPU FSDP2 path", allow_module_level = True)

_ENV = "UNSLOTH_FSDP2_HALF_GATHER"


def _half_module():
    # Loaded by path: importing the unsloth package wants an accelerator.
    name = "_unsloth_fsdp2_half_gather_nested_under_test"
    if name not in sys.modules:
        path = os.path.join(
            os.path.dirname(__file__), "..", "unsloth", "models", "fsdp2_half_gather.py"
        )
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
    return sys.modules[name]


class _Block(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.up_proj = torch.nn.Linear(32, 32, bias = False)
        self.proj = torch.nn.Linear(32, 32, bias = False)

    def forward(self, x):
        h = self.up_proj(x)
        with torch.autocast(x.device.type, dtype = torch.bfloat16, enabled = self.inner == "bf16"):
            return h.float() + self.proj(x.float())


class _Model(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.layers = torch.nn.ModuleList([_Block(inner)])

    def forward(self, x):
        return self.layers[0](x)


def _worker(rank, world, queue, cfg):
    torch.set_num_threads(1)
    os.environ[_ENV] = "1" if cfg["enabled"] else "0"
    dist.init_process_group(
        "gloo",
        init_method = cfg["init"],
        rank = rank,
        world_size = world,
        timeout = datetime.timedelta(seconds = 120),
    )
    try:
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

        half = _half_module()
        half._SKIP_DEVICE_TYPES = ()
        mesh = init_device_mesh("cpu", (world,))
        torch.manual_seed(7)
        model = _Model(cfg["inner"])
        if cfg["compiled"]:
            # Like _block_compile: the block forward is compiled, FSDP's hooks stay on the module call.
            # fullgraph: the Linear pre-hook must trace without a graph break.
            block = model.layers[0]
            block.forward = torch.compile(block.forward, fullgraph = True, backend = "aot_eager")
        policy = MixedPrecisionPolicy(param_dtype = None)
        fully_shard(model.layers[0], mesh = mesh, mp_policy = policy)
        fully_shard(model, mesh = mesh, mp_policy = policy)
        marked = half.install_half_gather(model, None)
        x = torch.randn(8, 32)
        outs, grads = [], []
        for _ in range(3):
            with torch.autocast("cpu", dtype = torch.float16):
                y = model(x)
                loss = y.float().square().mean()
            loss.backward()
            outs.append(y.detach().clone())
            grads.append(model.layers[0].proj.weight.grad.to_local().clone())
            model.zero_grad(set_to_none = True)
        if rank == 0:
            import io

            buffer = io.BytesIO()
            out = dict(marked = marked, outs = outs, grads = grads, stats = half.half_gather_stats())
            torch.save(out, buffer)  # bytes: shared-memory tensor handles die with this process
            queue.put(buffer.getvalue())
    finally:
        dist.destroy_process_group()


def _run(tmp_path, **cfg):
    world = 2
    cfg["init"] = "file://" + str(
        tmp_path / f"rdzv_{cfg['inner']}_{int(cfg['enabled'])}_{int(cfg['compiled'])}"
    )
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    procs = [ctx.Process(target = _worker, args = (r, world, queue, cfg)) for r in range(world)]
    for p in procs:
        p.start()
    import io

    result = torch.load(io.BytesIO(queue.get(timeout = 180)))
    for p in procs:
        p.join(timeout = 60)
        assert p.exitcode == 0
    return result


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("inner", ["fp32", "bf16"])
def test_linear_outside_float16_autocast_goes_back_to_float32_gather(tmp_path, inner, compiled):
    if compiled and not hasattr(torch, "compile"):
        pytest.skip("no torch.compile")
    off = _run(tmp_path, inner = inner, enabled = False, compiled = compiled)
    on = _run(tmp_path, inner = inner, enabled = True, compiled = compiled)
    # Both Linears are marked and the first forward gathers them in float16: the path is engaged.
    assert on["marked"] == 2 and on["stats"]["half_gathers"] >= 2, on["stats"]
    assert off["marked"] == 0
    # The step that saw it already used the rounded weight; every later step matches the float32 gather.
    for step in (1, 2):
        assert torch.equal(on["outs"][step], off["outs"][step]), step
        assert torch.equal(on["grads"][step], off["grads"][step]), step
    # proj runs outside float16 autocast: it falls back once; up_proj keeps the float16 gather.
    assert on["stats"].get("precision_fallbacks") == 1, on["stats"]
    assert on["stats"]["half_gathers"] > 2, on["stats"]
