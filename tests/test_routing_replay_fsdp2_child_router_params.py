# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""Routing replay priming under native FSDP2 gathers DTensor parameters of the router's child modules too.
Gemma 4's router projects through router.proj; with that weight left as a DTensor shard, priming raised
"mixed torch.Tensor and DTensor" and the router lost its replay hook. CPU only, one-rank gloo mesh."""

import types
import warnings

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional
rr = pytest.importorskip("unsloth_zoo.routing_replay")
if not hasattr(rr, "_expert_scale"):
    pytest.skip(
        reason = "installed unsloth_zoo predates _expert_scale (Gemma 4 routing replay formula)",
        allow_module_level = True,
    )
dist = pytest.importorskip("torch.distributed")
tensor_api = pytest.importorskip("torch.distributed.tensor")

from unsloth.models._routing_replay import prepare_routing_replay, routing_replay_hook_snapshot  # noqa: E402

HIDDEN, EXPERTS, TOP_K, LAYERS = 16, 8, 2, 2


class Gemma4TextRouter(torch.nn.Module):
    """transformers Gemma4TextRouter (norm without scale, proj, fp32 softmax, top-k, renorm, per_expert_scale)."""

    def __init__(self):
        super().__init__()
        self.hidden_size = HIDDEN
        self.proj = torch.nn.Linear(HIDDEN, EXPERTS, bias = False)
        self.scale = torch.nn.Parameter(torch.ones(HIDDEN))
        self.per_expert_scale = torch.nn.Parameter(torch.linspace(0.5, 2.0, EXPERTS))

    def forward(self, hidden_states):
        hidden_states = hidden_states * torch.rsqrt(
            hidden_states.pow(2).mean(-1, keepdim = True) + 1e-6
        )
        hidden_states = hidden_states * self.scale * HIDDEN**-0.5
        probs = F.softmax(self.proj(hidden_states), dim = -1, dtype = torch.float32)
        top_k_weights, top_k_index = torch.topk(probs, k = TOP_K, dim = -1)
        top_k_weights /= top_k_weights.sum(dim = -1, keepdim = True)
        top_k_weights = top_k_weights * self.per_expert_scale[top_k_index]
        return probs, top_k_weights, top_k_index


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        inner = torch.nn.Module()
        inner.embed_tokens = torch.nn.Embedding(32, HIDDEN)
        inner.layers = torch.nn.ModuleList()
        for _ in range(LAYERS):
            layer = torch.nn.Module()
            layer.router = Gemma4TextRouter()
            inner.layers.append(layer)
        self.model = inner


@pytest.fixture
def mesh(monkeypatch):
    monkeypatch.setenv(rr.ROUTING_REPLAY_ENV, "1")
    rr.reset_routing_replay()
    created = not dist.is_initialized()
    if created:
        from tests._rendezvous_port import free_port
        dist.init_process_group(
            "gloo", init_method = f"tcp://127.0.0.1:{free_port()}", rank = 0, world_size = 1
        )
    try:
        from torch.distributed.device_mesh import init_device_mesh
        yield init_device_mesh("cpu", (1,))
    finally:
        rr.reset_routing_replay()
        if created:
            dist.destroy_process_group()


def _shard(module, name, mesh):
    param = getattr(module, name)
    shard = torch.nn.Parameter(
        tensor_api.distribute_tensor(param.detach(), mesh, [tensor_api.Shard(0)])
    )
    setattr(module, name, shard)
    return shard


def test_sharded_gemma4_router_keeps_its_replay_hook(mesh):
    model = _Model()
    shards = []
    for layer in model.model.layers:
        router = layer.router
        shards.append((router.proj, _shard(router.proj, "weight", mesh)))
        shards.append((router, _shard(router, "per_expert_scale", mesh)))
        shards.append((router, _shard(router, "scale", mesh)))
    before = routing_replay_hook_snapshot(model)
    assert rr.install_routing_replay(model, None, types.SimpleNamespace(pad_token_id = 0)) == LAYERS
    with warnings.catch_warnings(record = True) as caught:
        warnings.simplefilter("always")
        prepare_routing_replay(model, before)
    off = [str(w.message) for w in caught if "routing replay is off" in str(w.message)]
    assert not off, off
    for layer in model.model.layers:
        assert layer.router._forward_hooks, "the sharded router lost its replay hook"
        assert layer.router._unsloth_replay_formula == "probs_renorm"
    # The shards are put back after priming.
    names = {id(s): n for m in model.modules() for n, s in m._parameters.items()}
    for owner, shard in shards:
        assert any(p is shard for p in owner._parameters.values()), names.get(id(shard))
