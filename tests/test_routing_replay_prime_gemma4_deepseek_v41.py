# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""GRPO routing replay primes Gemma 4 and DeepSeek-V4.1 routers instead of dropping their hooks. Gemma 4's router
projects through router.proj and scales each top-k weight by per_expert_scale; DeepSeek-V4.1's returns
(logits, weights, indices) with sqrt-softplus scores. CPU only; the Gemma 4 router is a copy of transformers'."""

import types
import warnings

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional
rr = pytest.importorskip("unsloth_zoo.routing_replay")
if not (hasattr(rr, "_expert_scale") and hasattr(rr, "_sqrtsoftplus_gather")):
    pytest.skip(
        "needs unslothai/unsloth-zoo#3212: this zoo has no Gemma 4 / DeepSeek-V4 formulas",
        allow_module_level = True,
    )

from unsloth.models._routing_replay import prepare_routing_replay, routing_replay_hook_snapshot  # noqa: E402
from unsloth.models.deepseek_v41 import modeling as dsv41  # noqa: E402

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


def _dsv41_router():
    config = types.SimpleNamespace(
        scoring_func = "sqrtsoftplus",
        gate_temperature = 1.0,
        norm_topk_prob = True,
        routed_scaling_factor = 1.5,
        hidden_size = HIDDEN,
    )
    router = dsv41.DeepseekV41TopKRouter(config, n_experts = EXPERTS, top_k = TOP_K)
    with torch.no_grad():
        router.weight.normal_()
    return router


class _Model(torch.nn.Module):
    """model.layers.N.<router_name>: the layout routing replay finds decoder layers and routers by."""

    def __init__(self, make_router, router_name):
        super().__init__()
        torch.manual_seed(0)
        inner = torch.nn.Module()
        inner.embed_tokens = torch.nn.Embedding(32, HIDDEN)
        inner.layers = torch.nn.ModuleList()
        for _ in range(LAYERS):
            layer = torch.nn.Module()
            setattr(layer, router_name, make_router())
            inner.layers.append(layer)
        self.model = inner


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.setenv(rr.ROUTING_REPLAY_ENV, "1")
    rr.reset_routing_replay()
    yield
    rr.reset_routing_replay()


@pytest.mark.parametrize(
    "make_router,router_name,formula",
    [(Gemma4TextRouter, "router", "probs_renorm"), (_dsv41_router, "gate", "sqrtsoftplus_renorm")],
    ids = ["gemma4", "deepseek_v41"],
)
def test_router_is_primed_and_keeps_its_replay_hook(replay, make_router, router_name, formula):
    model = _Model(make_router, router_name)
    before = routing_replay_hook_snapshot(model)
    assert rr.install_routing_replay(model, None, types.SimpleNamespace(pad_token_id = 0)) == LAYERS
    with warnings.catch_warnings(record = True) as caught:
        warnings.simplefilter("always")
        prepare_routing_replay(model, before)
    off = [str(w.message) for w in caught if "routing replay is off" in str(w.message)]
    assert not off, off
    for layer in model.model.layers:
        router = getattr(layer, router_name)
        assert router._forward_hooks, "the replay hook was removed"
        assert router._unsloth_replay_formula == formula


def test_prime_input_stays_on_cpu_under_a_default_device(replay):
    # The synthetic routing input is drawn on the CPU (its generator's device) and then moved to the router, so
    # torch.set_default_device("cuda" / "meta") neither mismatches the generator nor yields an empty input.
    model = _Model(Gemma4TextRouter, "router")
    before = routing_replay_hook_snapshot(model)
    assert rr.install_routing_replay(model, None, types.SimpleNamespace(pad_token_id = 0)) == LAYERS
    torch.set_default_device("meta")
    try:
        with warnings.catch_warnings(record = True) as caught:
            warnings.simplefilter("always")
            prepare_routing_replay(model, before)
    finally:
        torch.set_default_device(None)
    off = [str(w.message) for w in caught if "routing replay is off" in str(w.message)]
    assert not off, off
    for layer in model.model.layers:
        assert layer.router._forward_hooks, "the replay hook was removed"
        assert layer.router._unsloth_replay_formula == "probs_renorm"
