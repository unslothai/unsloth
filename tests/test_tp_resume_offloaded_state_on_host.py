# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Tensor parallel resume on the saved layout (tp_native._load_optimizer_local_state) with the optimizer state
offloaded (UNSLOTH_OFFLOAD_OPTIMIZER_STATE / the CPU optimizer step): each saved moment is handed to the
offloader's host loader as a host tensor, as the portable resume does. It moved every moment to the parameter's
device first, so the whole optimizer state sat on the GPU at once before the offloader put it back (8 bytes per
parameter / tp, about 16 GB per GPU for a Qwen3-4B full finetune at tp = 2).

gloo world of 1 on the CPU; the parameter's local shard is on the meta device, standing in for the GPU."""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_native_oracle import tpn  # noqa: E402


class _Offloader:
    """What offload_optimizer_state attaches: an instance load_state_dict routed through load_on_host."""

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
        return None  # the real one loads with a host policy, then offloads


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
    # Never on the parameter's device ("meta" here, the GPU in a run) before the host load.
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
