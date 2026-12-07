# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""DeepSeek-V4.1's router returns (logits, weights, indices) like transformers' TopKRouter modules, so GRPO routing
replay (unsloth_zoo.routing_replay) can recompute its weights over forced experts. A (weights, indices) pair left
every DeepSeek-V4.1 layer on natural routing with a warning."""

import types

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from unsloth.models.deepseek_v41 import modeling as dsv41  # noqa: E402

NUM_EXPERTS, TOP_K, HIDDEN = 8, 2, 32


def _router(
    score_func = "sqrtsoftplus",
    scale = 1.5,
    gate_temperature = 2.0,
):
    config = types.SimpleNamespace(
        scoring_func = score_func,
        gate_temperature = gate_temperature,
        norm_topk_prob = True,
        routed_scaling_factor = scale,
        hidden_size = HIDDEN,
    )
    router = dsv41.DeepseekV41TopKRouter(config, n_experts = NUM_EXPERTS, top_k = TOP_K)
    torch.manual_seed(0)
    with torch.no_grad():
        router.weight.normal_()
        # Large enough to change which experts win: the weights still come from the unbiased scores.
        router.e_score_correction_bias.copy_(torch.linspace(-1.0, 1.0, NUM_EXPERTS))
    return router


@pytest.mark.parametrize("score_func", ["sqrtsoftplus", "sigmoid", "softmax"])
def test_router_returns_logits_weights_and_indices(score_func):
    router = _router(score_func)
    x = torch.randn(6, HIDDEN)
    out = router(x)
    assert isinstance(out, tuple) and len(out) == 3
    logits, weights, indices = out
    assert logits.shape == (6, NUM_EXPERTS) and logits.dtype == torch.float32
    torch.testing.assert_close(logits, F.linear(x, router.weight) / router.gate_temp)
    scores = {
        "sqrtsoftplus": lambda v: F.softplus(v).sqrt(),
        "sigmoid": torch.sigmoid,
        "softmax": lambda v: v.softmax(-1),
    }[score_func](logits)
    w = scores.gather(1, indices)
    torch.testing.assert_close(weights, w / (w.sum(-1, keepdim = True) + 1e-20) * router.route_scale)


def test_sparse_moe_block_reads_the_router_weights_and_indices():
    seen = {}

    class Experts(torch.nn.Module):
        def forward(self, flat, indices, weights):
            seen["indices"], seen["weights"] = indices, weights
            return torch.zeros_like(flat)

    block = dsv41.DeepseekV41SparseMoeBlock.__new__(dsv41.DeepseekV41SparseMoeBlock)
    torch.nn.Module.__init__(block)
    block.gate = _router()
    block.experts = Experts()
    block.shared_experts = torch.nn.Identity()
    x = torch.randn(1, 6, HIDDEN)
    block(x)
    _, weights, indices = block.gate(x.reshape(-1, HIDDEN))
    assert torch.equal(seen["indices"], indices)
    torch.testing.assert_close(seen["weights"], weights)


def test_routing_replay_forces_the_rollout_experts(monkeypatch):
    rr = pytest.importorskip("unsloth_zoo.routing_replay")
    if not hasattr(rr, "_sqrtsoftplus_gather"):
        pytest.skip("needs unslothai/unsloth-zoo#3212: this zoo has no sqrt-softplus weights")
    monkeypatch.setenv(rr.ROUTING_REPLAY_ENV, "1")
    rr.reset_routing_replay()
    try:
        router = _router()
        assert rr._is_router(router)
        x = torch.randn(6, HIDDEN)
        natural = router(x)
        forced = torch.stack(
            [(natural[2][:, 0] + 3) % NUM_EXPERTS, (natural[2][:, 0] + 5) % NUM_EXPERTS], -1
        )
        rr._STATE.current = forced[:, None, :].clone()
        out = rr._router_hook(0)(router, (x,), natural)
        assert out is not None, "routing replay kept natural routing"
        logits, weights, ids = out
        assert router._unsloth_replay_formula == "sqrtsoftplus_renorm"
        assert torch.equal(ids, forced)
        s = F.softplus(logits).sqrt().gather(-1, forced)
        torch.testing.assert_close(
            weights, s / (s.sum(-1, keepdim = True) + 1e-20) * router.route_scale
        )
        assert rr.routing_replay_stats()["router_calls_replayed"] == 1
    finally:
        rr.reset_routing_replay()


def test_any_zoo_primes_the_router_or_leaves_natural_routing(monkeypatch):
    # Zoo main (no sqrt-softplus formula) must drop the hook, not replay with a wrong formula.
    import warnings

    rr = pytest.importorskip("unsloth_zoo.routing_replay")
    from unsloth.models._routing_replay import prepare_routing_replay, routing_replay_hook_snapshot

    monkeypatch.setenv(rr.ROUTING_REPLAY_ENV, "1")
    rr.reset_routing_replay()
    try:
        model = torch.nn.Module()
        model.model = torch.nn.Module()
        model.model.embed_tokens = torch.nn.Embedding(32, HIDDEN)
        model.model.layers = torch.nn.ModuleList()
        for _ in range(2):
            layer = torch.nn.Module()
            layer.gate = _router()
            model.model.layers.append(layer)
        x = torch.randn(6, HIDDEN)
        natural = [layer.gate(x) for layer in model.model.layers]
        before = routing_replay_hook_snapshot(model)
        rr.install_routing_replay(model, None, types.SimpleNamespace(pad_token_id = 0))
        with warnings.catch_warnings(record = True):
            warnings.simplefilter("always")
            prepare_routing_replay(model, before)
        for layer, ref in zip(model.model.layers, natural):
            if layer.gate._forward_hooks:
                assert layer.gate._unsloth_replay_formula == "sqrtsoftplus_renorm"
            out = layer.gate(x)
            for a, b in zip(out, ref):
                assert torch.equal(a, b)
        if not hasattr(rr, "_sqrtsoftplus_gather"):
            assert not any(layer.gate._forward_hooks for layer in model.model.layers)
    finally:
        rr.reset_routing_replay()
