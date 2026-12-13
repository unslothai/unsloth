# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The forward hooks that install local views of DTensor params (FSDP2 float32 replicas, TP head / conv1d
params) must drop them even when the forward does not return: a non-reentrant checkpoint recompute that stops
early inside the module, or a forward that raises. A stale view shadows the Parameter between steps and makes
copy.deepcopy(model) fail on a non-leaf tensor. gloo CPU, 2 ranks."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import copy  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_tp_gdn_gloo as gdn  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _deepcopies(module):
    try:
        copy.deepcopy(module)
        return True
    except RuntimeError:
        return False


class _Decay(nn.Module):
    def __init__(self):
        super().__init__()
        self.A_log = nn.Parameter(torch.full((4,), 0.5))
        self.boom = False

    def forward(self, x):
        y = x * self.A_log.exp()
        z = y.sin()  # the region's last saved tensor: an early-stopped recompute ends here
        if self.boom:
            raise RuntimeError("boom")
        return z + 1


def _case_fsdp2(rank, world):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.utils.checkpoint import checkpoint

    from test_fsdp2_native_units import _load_native

    fn = _load_native()
    mesh = init_device_mesh("cpu", (world,))
    m = _Decay()
    m.A_log._unsloth_fsdp2_float32_replicate = True
    fn._replicate_float32_kept(m, mesh, set())
    x = torch.randn(2, 4, requires_grad = True)
    checkpoint(m, x, use_reentrant = False).sum().backward()
    res = {
        "source": fn.__file__,
        "ckpt_stale": "A_log" in m.__dict__,
        "ckpt_deepcopy": _deepcopies(m),
        "grad": m._parameters["A_log"].grad is not None,
    }
    m.__dict__.pop("A_log", None)
    m.boom = True
    with pytest.raises(RuntimeError, match = "boom"):
        m(x)
    res["raise_stale"] = "A_log" in m.__dict__
    return res


def _arch():
    return next((a for a in ("qwen3_5", "qwen3_next") if gdn._available(a)), None)


def _case_tp(rank, world):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.utils.checkpoint import checkpoint

    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))["tp"]
    model = gdn.build(_arch(), lora = False)
    gdn.tpn.apply_tensor_parallel(model, mesh)
    region = next(m for m in model.modules() if m.__dict__.get("_unsloth_tp_child_params"))
    owners = [owner for owner, _ in region.__dict__["_unsloth_tp_child_params"]]
    names = [name for _, name in region.__dict__["_unsloth_tp_child_params"]]

    def stale():
        return any(name in owner.__dict__ for owner, name in zip(owners, names))

    hidden = torch.randn(1, 6, model.config.hidden_size, requires_grad = True)
    out = checkpoint(region, hidden, use_reentrant = False)
    out = out[0] if isinstance(out, tuple) else out
    after_forward = stale()
    out.sum().backward()
    res = {
        "source": gdn.tpn.__file__,
        "after_forward": after_forward,
        "ckpt_stale": stale(),
        "ckpt_deepcopy": all(
            _deepcopies(owner) for owner in owners
        ),  # the region holds a process group
    }
    for owner, name in zip(owners, names):
        owner.__dict__.pop(name, None)
    row = region._unsloth_tp_row_projs[0]

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    row.__dict__["forward"] = boom
    with pytest.raises(RuntimeError, match = "boom"):
        region(hidden)
    res["raise_stale"] = stale()
    return res


CASES = {"fsdp2": _case_fsdp2, "tp": _case_tp}


def _worker(rank, world, port, case, tmp):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        LOCAL_WORLD_SIZE = str(world),
    )
    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank = rank, world_size = world)
    try:
        torch.save(CASES[case](rank, world), os.path.join(tmp, f"result_{rank}.pt"))
    finally:
        dist.destroy_process_group()


def _spawn(case, world = 2):
    from tests._rendezvous_port import free_port

    ctx = multiprocessing.get_context("spawn")
    port = free_port()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, port, case, tmp)) for r in range(world)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(600)
        assert [p.exitcode for p in procs] == [0] * world
        return [torch.load(os.path.join(tmp, f"result_{r}.pt")) for r in range(world)]


def _check(results):
    for res in results:
        assert res["source"].startswith(REPO), res["source"]
        assert not res.get("after_forward", False), res
        assert not res["ckpt_stale"], res
        assert res["ckpt_deepcopy"], res
        assert not res["raise_stale"], res


def test_fsdp2_float32_views_dropped_on_early_stop_and_raise():
    results = _spawn("fsdp2")
    assert all(res["grad"] for res in results)
    _check(results)


def test_tp_head_views_dropped_on_early_stop_and_raise():
    if _arch() is None:
        pytest.skip("transformers has no Gated DeltaNet model")
    _check(_spawn("tp"))
