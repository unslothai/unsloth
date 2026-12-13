# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Saved-layout tensor parallel resume with offloaded optimizer state: moments reach the host loader on the host,
never all on the GPU first. CPU tests use a meta local shard as the GPU stand-in."""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_native_oracle import tpn  # noqa: E402


class _Offloader:
    def __init__(self, optimizer):
        self.calls, self.handed = [], set()
        self.optimizer = optimizer
        load = optimizer.load_state_dict
        optimizer.load_state_dict = lambda state_dict: self.load_on_host(load, state_dict)
        optimizer._unsloth_state_offloader = self

    def load_on_host(self, load, state_dict):
        self.calls.append("load_on_host")
        for entry in state_dict["state"].values():
            for key, value in entry.items():
                if key != "step":
                    self.handed.add(getattr(value, "_local_tensor", value).device.type)
        self.state_dict = state_dict
        return None


def _setup():
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    if not dist.is_initialized():
        from tests._rendezvous_port import free_port
        os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(free_port()))
        dist.init_process_group("gloo", rank = 0, world_size = 1)
    DTensor, Shard = tpn._dtensor_api()[0], tpn._dtensor_api()[3]
    mesh = init_device_mesh("cpu", (1,), mesh_dim_names = ("tp",))
    shape = (4, 3)
    param = torch.nn.Parameter(
        DTensor.from_local(
            torch.empty(shape, device = "meta"),
            mesh,
            [Shard(0)],
            run_check = False,
            shape = shape,
            stride = (3, 1),
        )
    )
    optimizer = torch.optim.AdamW([param], lr = 1e-3)
    group = {k: v for k, v in optimizer.param_groups[0].items() if k != "params"}
    moments = {"exp_avg": torch.full(shape, 0.5), "exp_avg_sq": torch.full(shape, 0.25)}
    saved = {
        "state": {0: {"step": torch.tensor(3.0), **moments}},
        "param_groups": [{**group, "params": [0]}],
        "dtensor": [(0, "exp_avg"), (0, "exp_avg_sq")],
    }
    return optimizer, saved, moments


def test_tp_resume_hands_offloaded_moments_to_the_host_loader():
    print("tp_native", tpn.__file__)
    optimizer, saved, moments = _setup()
    offloader = _Offloader(optimizer)
    tpn._load_optimizer_local_state(optimizer, saved)
    assert offloader.calls == ["load_on_host"], offloader.calls
    assert offloader.handed == {"cpu"}, offloader.handed
    loaded = offloader.state_dict["state"][0]
    for key, value in moments.items():
        assert type(loaded[key]).__name__ == "DTensor", key
        assert loaded[key].shape == value.shape, key
        assert torch.equal(loaded[key]._local_tensor, value), key


def test_tp_resume_without_offload_still_places_moments_on_the_device():
    optimizer, saved, _ = _setup()
    seen = []
    load = optimizer.load_state_dict

    def recording(state_dict):
        seen.extend(
            v._local_tensor.device.type for k, v in state_dict["state"][0].items() if k != "step"
        )
        return None

    optimizer.load_state_dict = recording
    try:
        tpn._load_optimizer_local_state(optimizer, saved)
    finally:
        optimizer.load_state_dict = load
    assert seen == ["meta", "meta"], seen


def test_tp_resume_real_offloader_keeps_moments_off_the_gpu():
    import importlib.util

    import pytest

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_shared"))
    from real_accelerator import has_real_cuda

    if not has_real_cuda():
        pytest.skip("needs CUDA")
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location(
        "_unsloth_state_offload", os.path.join(root, "unsloth", "optimizers", "state_offload.py")
    )
    offload = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(offload)
    if not dist.is_initialized():
        from tests._rendezvous_port import free_port
        os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(free_port()))
        dist.init_process_group("gloo", rank = 0, world_size = 1)
    DTensor, Shard = tpn._dtensor_api()[0], tpn._dtensor_api()[3]
    mesh = init_device_mesh("cuda", (1,), mesh_dim_names = ("tp",))
    torch.manual_seed(0)
    shape = (1024, 1024)
    params = [
        torch.nn.Parameter(
            DTensor.from_local(torch.randn(shape, device = "cuda"), mesh, [Shard(0)], run_check = False)
        )
        for _ in range(4)
    ]
    optimizer = torch.optim.AdamW(params, lr = 1e-3)
    group = {k: v for k, v in optimizer.param_groups[0].items() if k != "params"}
    saved = {
        "state": {
            i: {
                "step": torch.tensor(3.0),
                "exp_avg": torch.randn(shape),
                "exp_avg_sq": torch.rand(shape),
            }
            for i in range(4)
        },
        "param_groups": [{**group, "params": list(range(4))}],
        "dtensor": [(i, k) for i in range(4) for k in ("exp_avg", "exp_avg_sq")],
    }
    assert offload.offload_optimizer_state(optimizer, chunk_bytes = 9 << 20) is not None
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    tpn._load_optimizer_local_state(optimizer, saved)
    torch.cuda.synchronize()
    peak, held = torch.cuda.max_memory_allocated() - base, torch.cuda.memory_allocated() - base
    states = [optimizer.state[p][k] for p in params for k in ("exp_avg", "exp_avg_sq")]
    assert {v._local_tensor.device.type for v in states} == {"cpu"}
    # Device-first moments would be 32 MiB at once.
    assert peak < 1 << 20 and held < 1 << 20, (peak, held)
    for i, p in enumerate(params):
        for k in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(optimizer.state[p][k]._local_tensor, saved["state"][i][k])
    reference = [torch.nn.Parameter(p._local_tensor.detach().clone()) for p in params]
    ref_opt = torch.optim.AdamW(reference, lr = 1e-3)
    ref_opt.load_state_dict(
        {
            "state": {i: {k: v.clone() for k, v in e.items()} for i, e in saved["state"].items()},
            "param_groups": saved["param_groups"],
        }
    )
    for a, b in zip(params, reference):
        g = torch.randn(shape, device = "cuda")
        b.grad = g
        a.grad = DTensor.from_local(g.clone(), mesh, [Shard(0)], run_check = False)
    optimizer.step()
    ref_opt.step()
    for a, b in zip(params, reference):
        torch.testing.assert_close(a._local_tensor, b.detach())
