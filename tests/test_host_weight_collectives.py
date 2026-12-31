# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Weights the loader keeps in host RAM (Qwen4's n-gram table) train under every layout: NCCL carries no CPU tensors,
so whatever sends such a weight or its gradient stages it on the GPU. gloo hides a miss, hence the stand-in."""

import types

import pytest
import torch
from real_accelerator import has_real_cuda

from tests._rendezvous_port import free_port
from unsloth.models import _ddp_defaults, ep_native, fsdp2_save, pp_env, pp_native, rl
from unsloth.models import tp_native, tp_replica


@pytest.fixture
def one_rank(monkeypatch):
    import torch.distributed as dist

    def start(backend):
        monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
        monkeypatch.setenv("MASTER_PORT", str(free_port()))
        dist.init_process_group(backend, rank = 0, world_size = 1)
        return dist.group.WORLD

    yield start
    if dist.is_initialized():
        dist.destroy_process_group()


def _stage(
    model,
    group,
    device,
    kept = (),
):
    # Two stages on paper, so the exchange runs in one process.
    return types.SimpleNamespace(
        model = model, group = group, num_stages = 2, _global_ranks = [0, 0], device = device, _kept = kept
    )


def _all_from_stage_0(monkeypatch):
    import torch.distributed as dist
    def gather(
        out,
        own,
        group = None,
    ):
        out[:] = [own, []]

    monkeypatch.setattr(dist, "all_gather_object", gather)


@pytest.fixture
def nccl_like(one_rank, monkeypatch):
    """Two ranks on paper whose collectives refuse every tensor that was not staged; ops record what they carried."""
    import torch.distributed as dist

    group, on_card, carried = one_rank("gloo"), [], []

    def stage(t):
        on_card.append(t)
        return t

    def op(name):
        def run(*args, **kwargs):
            for t in args[:2]:
                for x in t if isinstance(t, (list, tuple)) else [t]:
                    if isinstance(x, torch.Tensor):
                        ptr = x.untyped_storage().data_ptr()
                        if not any(ptr == c.untyped_storage().data_ptr() for c in on_card):
                            raise RuntimeError("No backend type associated with device type cpu")
                        carried.append((name, x.numel()))

        return run

    for name in ("broadcast", "all_reduce", "all_gather", "gather", "send", "recv"):
        monkeypatch.setattr(dist, name, op(name))
    monkeypatch.setattr(dist, "get_backend", lambda group = None: "nccl")
    monkeypatch.setattr(dist, "get_world_size", lambda group = None: 2)
    monkeypatch.setattr(tp_native, "_flag_device", lambda group = None: torch.device("cuda", 0))
    slices = tp_native._collective_in_slices
    monkeypatch.setattr(
        tp_native,
        "_collective_in_slices",
        lambda tensor, device, op: slices(tensor, torch.device("cpu"), lambda t: op(stage(t))),
    )
    monkeypatch.setattr(tp_native, "_on_wire", lambda t, group: stage(t.clone()), raising = False)
    # Receive buffers made from a staged tensor lie on the GPU too.
    empty_like = torch.empty_like
    monkeypatch.setattr(
        torch,
        "empty_like",
        lambda t, *a, **k: (stage if any(t is c for c in on_card) else lambda x: x)(
            empty_like(t, *a, **k)
        ),
    )
    return types.SimpleNamespace(group = group, carried = carried, monkeypatch = monkeypatch)


def _table():
    model = torch.nn.Embedding(8, 4)
    model.weight.grad = torch.ones(8, 4)
    return model


def _start_sync(rig, model):
    pp_native._sync_trainable(model, rig.group, 0)
    pp_native._sync_trainable(model, rig.group, 0, {id(model.weight): {0, 1}})


def _replica_sync(rig, model):
    _all_from_stage_0(rig.monkeypatch)
    pp_env._sync_trained(_stage(model, rig.group, torch.device("cpu")), ["weight"])


def _tied(first):
    def run(rig, model):
        stage = types.SimpleNamespace(
            _tied_weight = lambda: model.weight,
            _tied_grad_sent = False,
            is_first = first,
            _global_ranks = [0, 1],
            group = rig.group,
        )
        pp_native.PipelineParallel.send_tied_grad(stage)
        pp_native.PipelineParallel.send_tied_weight(stage)

    return run


def _expert(run):
    def go(rig, model):
        mesh = types.SimpleNamespace(get_group = lambda: rig.group)
        model.weight._unsloth_ep = (1, 1, 2, 4, 4, 2)
        model.__dict__[ep_native._EP_REP] = mesh
        return run(rig, model, mesh)

    return go


def _ddp(rig, model):
    import torch.distributed as dist

    ddp = types.SimpleNamespace(process_group = rig.group, module = model)
    assert dist.get_world_size(ddp.process_group) == 2
    rl._unsloth_average_gradients(ddp)


@pytest.mark.parametrize(
    "exchange",
    [
        pytest.param(_start_sync, id = "pp start"),
        pytest.param(_replica_sync, id = "pp replica"),
        pytest.param(_tied(True), id = "pp tied, first stage"),
        pytest.param(_tied(False), id = "pp tied, last stage"),
        pytest.param(
            _expert(lambda rig, model, mesh: ep_native._sync_replica_adapters(model, mesh)),
            id = "ep start",
        ),
        pytest.param(
            _expert(lambda rig, model, mesh: ep_native.ep_sync_expert_grads(model)), id = "ep grads"
        ),
        pytest.param(
            _expert(
                lambda rig, model, mesh: ep_native._gather_expert(model.weight, rig.group, dst = 0)
            ),
            id = "ep gather",
        ),
        pytest.param(
            lambda rig, model: tp_replica._gather_cat(model.weight.data, 0, rig.group, 2),
            id = "tp gather",
        ),
        pytest.param(
            lambda rig, model: tp_native._clip_over_world([model.weight], 1.0, 1e-6), id = "tp clip"
        ),
        pytest.param(
            lambda rig, model: fsdp2_save.mesh_all_reduce(
                model.weight.grad, None, torch.distributed
            ),
            id = "fsdp2 whole weights",
        ),
        pytest.param(_ddp, id = "ddp of rl"),
        pytest.param(
            lambda rig, model: _ddp_defaults._broadcast_tower_params([model.weight], rig.group),
            id = "ddp start",
        ),
        pytest.param(
            lambda rig, model: _ddp_defaults._all_reduce_tower_grads([model.weight], rig.group),
            id = "ddp grads",
        ),
    ],
)
def test_no_exchange_hands_nccl_a_host_tensor(nccl_like, exchange):
    exchange(nccl_like, _table())
    assert nccl_like.carried


def test_the_stand_in_refuses_what_nccl_refuses(nccl_like):
    with pytest.raises(RuntimeError, match = "device type cpu"):
        torch.distributed.broadcast(torch.ones(2), 0)


def test_ddp_leaves_trained_host_weights_to_unsloth(monkeypatch):
    model = torch.nn.ModuleDict({"table": torch.nn.Embedding(8, 4), "proj": torch.nn.Linear(4, 4)})
    model["table"].register_buffer("scale", torch.ones(1))
    assert _ddp_defaults._host_weights(model) == ([], [])  # all of it on the CPU: nothing to do
    assert _ddp_defaults._exclude_towers_from_ddp(model) is False
    card = [("proj.weight", types.SimpleNamespace(device = torch.device("cuda", 0)))]
    real = list(model.named_parameters())
    fake = types.SimpleNamespace(
        parameters = lambda: [p for _, p in card + real],
        named_parameters = lambda: card + real[:1],
        named_buffers = model.named_buffers,
    )
    host = _ddp_defaults._host_weights(fake)
    assert [n for n, _ in host[0]] == ["table.weight"] and host[1] == ["table.scale"]
    monkeypatch.setattr(_ddp_defaults, "_host_weights", lambda model: host)
    assert _ddp_defaults._exclude_towers_from_ddp(model, towers = False)
    assert {"table.weight", "table.scale"} <= set(model._ddp_params_and_buffers_to_ignore)
    assert [p is model["table"].weight for p in model._unsloth_ddp_tower_params] == [True]


def test_a_replica_leaves_host_weights_in_host_ram():
    # meta stands in for the GPU; the live linear cannot come back from it, so the offload skips it.
    table, live = torch.nn.Embedding(8, 4), torch.nn.Linear(4, 4, device = "meta")
    table.register_buffer("scale", torch.ones(1))
    layer = torch.nn.ModuleDict(
        {"table": table, "proj": live, "far": torch.nn.BatchNorm1d(4, affine = False)}
    )
    host = table.weight, table.scale
    far = layer["far"]
    layer["far"] = torch.nn.Identity()
    stage = _stage(live, None, torch.device("meta"), [(None, None, layer, None)])
    pp_env.offload_kept(stage)
    layer["far"] = far  # tensors the offload brought to the CPU
    assert pp_env._kept_bytes(stage) == sum(b.nbytes for b in far.buffers())
    pp_env._move(layer, stage.device, pp_env._host_ids(stage))
    assert table.weight is host[0] and table.scale is host[1]
    assert host[0].device.type == host[1].device.type == "cpu"
    assert all(b.device.type == "meta" for b in far.buffers())


@pytest.mark.gpu
@pytest.mark.skipif(not has_real_cuda(), reason = "needs a CUDA GPU")
def test_host_weights_cross_nccl(one_rank, monkeypatch):
    group = one_rank("nccl")
    model = torch.nn.ModuleList([torch.nn.Embedding(8, 4), torch.nn.Linear(4, 4).cuda()])
    before = [p.detach().clone() for p in model.parameters()]
    pp_native._sync_trainable(model, group, 0)
    names = [name for name, _ in model.named_parameters()]
    _all_from_stage_0(monkeypatch)
    pp_env._sync_trained(_stage(model, group, torch.device("cuda", 0)), names)
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))
    assert model[0].weight.device.type == "cpu"
