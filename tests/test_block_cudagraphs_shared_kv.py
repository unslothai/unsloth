# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_block_cudagraphs_auto as auto  # noqa: E402
from real_accelerator import has_real_cuda  # noqa: E402

bc = auto.bc


@pytest.fixture(autouse = True)
def _block_env(monkeypatch):
    for key in (
        "UNSLOTH_BLOCK_COMPILE",
        "UNSLOTH_COMPILE_DISABLE",
        "UNSLOTH_FORCE_FLOAT32",
        "UNSLOTH_BLOCK_CUDAGRAPHS",
    ):
        monkeypatch.delenv(key, raising = False)
    monkeypatch.setattr(bc, "_CUDAGRAPH_STATE", bc._new_cudagraph_state())
    monkeypatch.setattr(bc, "_CUDAGRAPH_MODE", "auto")


def test_stored_kv_leave_the_pool():
    kept = torch.randn(2, 3)
    shared = {"sliding_attention": (kept, kept), bc._SHARED_KV_LEAVES_KEY: {"x": (kept,)}}
    before = bc._shared_kv_before({"shared_kv_states": shared})
    pool_k = torch.randn(2, 3)
    shared["full_attention"] = (pool_k, pool_k + 1)
    bc._shared_kv_out_of_pool(before)
    k, v = shared["full_attention"]
    assert k is not pool_k and k.data_ptr() != pool_k.data_ptr()
    torch.testing.assert_close(k, pool_k)
    assert shared["sliding_attention"][0] is kept
    assert shared[bc._SHARED_KV_LEAVES_KEY]["x"][0] is kept
    assert bc._CUDAGRAPH_STATE["shared_kv_writes"] == 1


def test_no_dict_or_an_unknown_one_is_left_alone():
    assert bc._shared_kv_before({}) is None
    assert bc._shared_kv_before({"shared_kv_states": {"x": [[torch.ones(1)]]}}) is None
    bc._shared_kv_out_of_pool(None)
    assert bc._CUDAGRAPH_STATE["shared_kv_writes"] == 0


def test_a_stored_kv_clone_keeps_the_gradient():
    k = torch.randn(2, 3, requires_grad = True)
    shared = {}
    before = bc._shared_kv_before({"shared_kv_states": shared})
    shared["full_attention"] = (k * 2, k * 3)
    bc._shared_kv_out_of_pool(before)
    a, b = shared["full_attention"]
    (a + b).sum().backward()
    torch.testing.assert_close(k.grad, torch.full_like(k, 5.0))


H = 8


def _kv_layers(monkeypatch):
    calls, stored, seen = [], [], []

    def fake_compile(fn, **kwargs):
        tag = "graphs" if kwargs.get("options", {}).get("triton.cudagraphs") else "plain"

        def run(*args, **kw):
            calls.append(tag)
            return fn(*args, **kw)

        return run

    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setattr(bc, "_CUDAGRAPH_MODE", "on")

    class SharedKVDecoderLayer(torch.nn.Module):
        def __init__(self, reader):
            super().__init__()
            self.self_attn = torch.nn.Module()
            self.self_attn.is_kv_shared_layer = reader
            self.k = torch.nn.Linear(H, H)
            self.o = torch.nn.Linear(H, H)

        def forward(
            self,
            hidden_states,
            shared_kv_states = None,
            **kwargs,
        ):
            if self.self_attn.is_kv_shared_layer:
                k, v = shared_kv_states["full_attention"]
                seen.append(k)
            else:
                k = self.k(hidden_states)
                v = k * 2
                shared_kv_states["full_attention"] = (k, v)
                stored.append(k)
            return self.o(hidden_states) + (k * v).tanh()

    bc._wrap(SharedKVDecoderLayer, {**bc._COMPILE_OPTIONS, "triton.cudagraphs": True})
    torch.manual_seed(0)
    layers = torch.nn.ModuleList(SharedKVDecoderLayer(i > 0) for i in range(3)).train()
    return layers, calls, stored, seen


def _g(p):
    return None if p.grad is None else p.grad.clone()


def test_forced_graphs_copy_stored_kv_out_and_match_eager(monkeypatch):
    import copy

    layers, calls, stored, seen = _kv_layers(monkeypatch)
    x = torch.randn(2, 4, H)
    ref = copy.deepcopy(layers)
    xr, shared = x.clone().requires_grad_(True), {}
    h = xr
    for layer in ref:
        h = type(layer).forward.__wrapped__(layer, h, shared_kv_states = shared)  # the stock body
    h.square().sum().backward()
    want = [_g(p) for p in ref.parameters()] + [xr.grad.clone()]

    seen.clear()
    xg, shared = x.clone().requires_grad_(True), {}
    h = xg
    for layer in layers:
        h = layer(h, shared_kv_states = shared)
    h.square().sum().backward()
    got = [_g(p) for p in layers.parameters()] + [xg.grad.clone()]
    # The writer graphs; readers take K/V needing a gradient, so they stay plain.
    assert calls == ["graphs", "plain", "plain"]
    assert shared["full_attention"][0] is not stored[-1]
    assert all(k is shared["full_attention"][0] for k in seen)
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b)
    assert bc._CUDAGRAPH_STATE["shared_kv_writes"] == 1


def test_kv_nobody_reads_are_not_copied_out(monkeypatch):
    """A Gemma 4 layer that does not store its K/V runs the graph of the layers that do; its K/V are thrown away."""
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: fn)
    monkeypatch.setattr(bc, "_CUDAGRAPH_MODE", "on")
    copied = []
    clone = bc._clone_outputs
    monkeypatch.setattr(bc, "_clone_outputs", lambda out: copied.append(type(out)) or clone(out))

    class Gemma4TextAttention(torch.nn.Module):
        def __init__(self, store):
            super().__init__()
            self.is_kv_shared_layer, self.store_full_length_kv = False, store
            self.k = torch.nn.Linear(H, H)

    class KVDecoderLayer(torch.nn.Module):
        def __init__(self, store):
            super().__init__()
            self.self_attn = Gemma4TextAttention(store)

        def forward(
            self,
            hidden_states,
            shared_kv_states = None,
            **kwargs,
        ):
            k = self.self_attn.k(hidden_states)
            if self.self_attn.store_full_length_kv:
                shared_kv_states["full_attention"] = (k, k * 2)
            return hidden_states + k.tanh()

    bc._wrap(KVDecoderLayer, {**bc._COMPILE_OPTIONS, "triton.cudagraphs": True})
    for store in (False, True):
        shared = {}
        copied.clear()
        KVDecoderLayer(store).train()(
            torch.randn(2, 4, H, requires_grad = True), shared_kv_states = shared
        )
        assert list(shared) == (["full_attention"] if store else [])
        assert copied.count(tuple) == int(store)
    assert bc._CUDAGRAPH_STATE["shared_kv_writes"] == 1


def _gpu_init(self, reader, layer_type):
    torch.nn.Module.__init__(self)
    self.self_attn = torch.nn.Module()
    self.self_attn.is_kv_shared_layer = reader
    self.self_attn.layer_type = layer_type
    self.q, self.k, self.v, self.o = (torch.nn.Linear(GH, GH) for _ in range(4))


def _gpu_forward(
    self,
    hidden_states,
    shared_kv_states = None,
    **kwargs,
):
    attn = self.self_attn
    if attn.is_kv_shared_layer:
        k, v = shared_kv_states[attn.layer_type]
    else:
        k, v = self.k(hidden_states), self.v(hidden_states)
        shared_kv_states[attn.layer_type] = (k, v)
    scores = torch.softmax(self.q(hidden_states) @ k.transpose(-1, -2) / GH**0.5, -1)
    return hidden_states + self.o(scores @ v)


GH = 64


class EagerSharedKV(torch.nn.Module):
    __init__ = _gpu_init
    forward = _gpu_forward


class GraphedSharedKVDecoderLayer(torch.nn.Module):
    __init__ = _gpu_init
    forward = _gpu_forward


_PLAN = [
    (False, "full_attention"),
    (False, "sliding_attention"),
    (True, "full_attention"),
    (True, "sliding_attention"),
    (True, "full_attention"),
    (True, "sliding_attention"),
]


@pytest.mark.skipif(not has_real_cuda(), reason = "needs a CUDA GPU")
@pytest.mark.parametrize(
    "writer_checkpoint", [True, False], ids = ["writers_recompute", "writers_kept"]
)
def test_gpu_forced_graphs_with_shared_kv_train_like_eager(monkeypatch, writer_checkpoint):
    from torch.utils.checkpoint import checkpoint as ckpt

    monkeypatch.setattr(bc, "_CUDAGRAPH_MODE", "on")
    torch._dynamo.reset()
    bc._wrap(GraphedSharedKVDecoderLayer, {**bc._COMPILE_OPTIONS, "triton.cudagraphs": True})
    torch.manual_seed(0)
    graphed = torch.nn.ModuleList(GraphedSharedKVDecoderLayer(*p) for p in _PLAN).cuda().train()
    eager = torch.nn.ModuleList(EagerSharedKV(*p) for p in _PLAN).cuda().train()
    eager.load_state_dict(graphed.state_dict())
    for step in range(4):
        g = torch.Generator(device = "cuda").manual_seed(step)
        x = torch.randn(2, 16, GH, device = "cuda", generator = g)
        grads, losses = {}, {}
        for name, layers in (("graphed", graphed), ("eager", eager)):
            shared, y = {}, x.clone().requires_grad_(True)
            for p, layer in zip(_PLAN, layers):
                call = lambda t, layer = layer: layer(t, shared_kv_states = shared)
                y = ckpt(call, y, use_reentrant = True) if writer_checkpoint and not p[0] else call(y)
            loss = y.float().square().mean()
            loss.backward()
            losses[name] = loss.detach()
            grads[name] = [_g(p) for p in layers.parameters()]
            for p in layers.parameters():
                if p.grad is not None:
                    p.data.add_(p.grad, alpha = -0.05)
                p.grad = None
        torch.testing.assert_close(losses["graphed"], losses["eager"], rtol = 2e-3, atol = 2e-4)
        for a, b in zip(grads["graphed"], grads["eager"]):
            torch.testing.assert_close(a, b, rtol = 2e-3, atol = 2e-4)
    state = bc._CUDAGRAPH_STATE
    print("SHARED_KV_ENGAGEMENT", writer_checkpoint, state.get("shared_kv_writes"))
    assert state["shared_kv_writes"] > 0
    torch._dynamo.reset()
